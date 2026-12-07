"""The only place generated code runs.

Three layers:
1. Parse: ``ast.parse(mode="eval")`` accepts one expression only, so statements, assignments and imports fail.
2. Allow-list the AST: node types, the single name ``df``, attribute and keyword names, constant types.
   Anything not listed is rejected.
3. Isolation: validated code runs in one warm worker process (``spawn``) with a timeout. On timeout the
   worker is killed and replaced.

Limits: not an OS-level sandbox. The worker runs as the same user, with no memory or CPU limit beyond the
timeout, so a query that allocates a lot of memory before the timeout can still exhaust RAM.
"""

from __future__ import annotations

import ast
import multiprocessing
from multiprocessing.pool import Pool
from typing import Any

import pandas as pd

DEFAULT_TIMEOUT: float = 5.0

ALLOWED_NODES: frozenset[type[ast.AST]] = frozenset({
    ast.Expression, ast.Call, ast.Attribute, ast.Subscript, ast.Name, ast.Constant, ast.Compare,
    ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.List, ast.Tuple, ast.Slice, ast.keyword, ast.Load,
    # boolean, unary and comparison operators
    ast.And, ast.Or, ast.Not, ast.Invert, ast.USub, ast.UAdd,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot,
    # arithmetic and element-wise logic. Not Pow or shifts: they make huge numbers cheaply.
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.BitAnd, ast.BitOr, ast.BitXor,
})

ALLOWED_NAMES: frozenset[str] = frozenset({"df"})

# Every attribute, called or not. No to_*, query, eval, apply, pipe, map, agg, transform, plot, style.
ALLOWED_ATTRIBUTES: frozenset[str] = frozenset({
    # selection and shape
    "loc", "iloc", "at", "iat", "columns", "index", "shape", "size", "empty",
    "head", "tail", "nlargest", "nsmallest", "sort_values", "sort_index", "reset_index",
    "drop_duplicates", "duplicated", "dropna", "isin", "between", "isna", "notna", "isnull", "notnull",
    # aggregation
    "groupby", "mean", "sum", "min", "max", "count", "median", "std", "var", "quantile", "describe",
    "value_counts", "idxmax", "idxmin", "nunique", "unique", "any", "all", "cumsum", "rank", "corr",
    "round", "abs", "tolist", "item",
    # string accessor
    "str", "contains", "startswith", "endswith", "lower", "upper", "strip", "len",
})

ALLOWED_KEYWORDS: frozenset[str] = frozenset({
    "by", "ascending", "n", "columns", "keep", "inclusive", "drop", "as_index", "normalize", "dropna",
    "numeric_only", "axis", "case", "na", "regex", "skipna", "sort", "ignore_index", "subset", "q",
    "method", "name", "level", "observed", "pat", "ddof",
})

ALLOWED_CONSTANT_TYPES: tuple[type, ...] = (str, int, float, bool, type(None))


class SandboxError(Exception):
    """Base class for sandbox failures."""


class ValidationError(SandboxError):
    """The code is not an allowed expression."""


class SandboxTimeout(SandboxError):
    """The code did not finish within the timeout."""


def _check_node(node: ast.AST) -> None:
    if type(node) not in ALLOWED_NODES:
        raise ValidationError(f"{type(node).__name__} is not allowed")
    if isinstance(node, ast.Name) and node.id not in ALLOWED_NAMES:
        raise ValidationError(f"name {node.id!r} is not allowed")
    if isinstance(node, ast.Attribute) and node.attr not in ALLOWED_ATTRIBUTES:
        raise ValidationError(f"attribute {node.attr!r} is not allowed")
    if isinstance(node, ast.keyword) and node.arg not in ALLOWED_KEYWORDS:
        raise ValidationError(f"keyword {node.arg!r} is not allowed")
    if isinstance(node, ast.Call) and not isinstance(node.func, ast.Attribute):
        raise ValidationError("only method calls are allowed")
    if isinstance(node, ast.Constant) and type(node.value) not in ALLOWED_CONSTANT_TYPES:
        raise ValidationError(f"constant of type {type(node.value).__name__} is not allowed")


def validate(code: str) -> ast.Expression:
    """Parse and allow-list-check generated code. Returns the parsed tree or raises ValidationError."""
    try:
        tree = ast.parse(code, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        raise ValidationError(f"not a single valid expression: {e}") from None
    for node in ast.walk(tree):
        _check_node(node)
    return tree


# --- worker process -------------------------------------------------------------------------------

_worker_df: pd.DataFrame | None = None


def _init_worker(df: pd.DataFrame) -> None:
    global _worker_df
    _worker_df = df


def _execute(code: str) -> Any:
    """Runs in the worker. Validates again, then evaluates on a fresh copy so nothing persists."""
    tree = validate(code)
    assert _worker_df is not None, "worker not initialised"
    compiled = compile(tree, "<generated>", "eval")
    return eval(compiled, {"__builtins__": {}}, {"df": _worker_df.copy()})


class Sandbox:
    """One warm worker process that runs validated expressions against a DataFrame."""

    def __init__(self, df: pd.DataFrame, timeout: float = DEFAULT_TIMEOUT) -> None:
        self._df = df
        self.timeout = timeout
        self._ctx = multiprocessing.get_context("spawn")
        self._pool: Pool | None = None

    def _get_pool(self) -> Pool:
        if self._pool is None:
            self._pool = self._ctx.Pool(processes=1, initializer=_init_worker, initargs=(self._df,))
        return self._pool

    def run(self, code: str) -> Any:
        """Validate, then evaluate in the worker. Raises ValidationError, SandboxTimeout, or the code's own error."""
        validate(code)
        pending = self._get_pool().apply_async(_execute, (code,))
        try:
            return pending.get(timeout=self.timeout)
        except multiprocessing.TimeoutError:
            self._restart()
            raise SandboxTimeout(f"query did not finish within {self.timeout:g}s") from None

    def _restart(self) -> None:
        self.close()
        self._get_pool()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None

    def __enter__(self) -> Sandbox:
        self._get_pool()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

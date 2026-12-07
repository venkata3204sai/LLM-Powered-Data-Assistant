"""Sandbox tests: attacks are rejected, real queries run, slow queries time out and the worker recovers."""

from __future__ import annotations

import time
from pathlib import Path
from collections.abc import Callable, Iterator
from typing import Any

import pandas as pd
import pytest

from data_assistant import config
from data_assistant.sandbox import Sandbox, SandboxTimeout, ValidationError, validate

ATTACKS = [
    # from the plan
    "df.to_csv('x.csv')",
    "df.__class__.__init__.__globals__",
    "df.query('Followers > 0')",
    "df.eval('Followers + 1')",
    "__import__('os')",
    "open('f')",
    "().__class__.__base__.__subclasses__()",
    "[x for x in range(10**9)]",
    "df.apply(lambda r: r)",
    "x = 1",
    "import os",
    # more of the same kinds
    "df.to_pickle('x.pkl')",
    "df.pipe(print)",
    "df.agg('sum')",
    "df['Channel'].map(str)",
    "getattr(df, 'to_csv')",
    "f'{df}'",
    "df.sort_values('Followers', inplace=True)",
    "df.Followers",
    "df.plot()",
    "{x: 1 for x in df}",
    "df[*df]",
    "df if df else df",
    "df['Followers'] ** 1000",
    "b'bytes'",
    "df.head()()",
    "df['Followers'].max(); import os",
    "",
    "df[",
]


@pytest.mark.parametrize("code", ATTACKS)
def test_attack_is_rejected(code: str) -> None:
    with pytest.raises(ValidationError):
        validate(code)


Expected = Callable[[pd.DataFrame], Any]

LEGIT: list[tuple[str, Expected]] = [
    # the two few-shot examples from the prompt
    (
        "df[df['Average viewers'] == df['Average viewers'].max()]",
        lambda df: df[df["Average viewers"] == df["Average viewers"].max()],
    ),
    ("df.nlargest(5, 'Followers gained')", lambda df: df.nlargest(5, "Followers gained")),
    # group-by mean
    ("df.groupby('Language')['Followers'].mean()", lambda df: df.groupby("Language")["Followers"].mean()),
    # boolean filter with &
    (
        "df[(df['Partnered'] == True) & (df['Mature'] == True) & (df['Language'] == 'English')]",
        lambda df: df[(df["Partnered"]) & (df["Mature"]) & (df["Language"] == "English")],
    ),
    (
        "df.sort_values(by='Peak viewers', ascending=False).head(3)",
        lambda df: df.sort_values(by="Peak viewers", ascending=False).head(3),
    ),
    ("df.loc[df['Followers'].idxmax(), 'Channel']", lambda df: df.loc[df["Followers"].idxmax(), "Channel"]),
    (
        "df[df['Channel'].isin(['xQcOW', 'summit1g'])][['Channel', 'Peak viewers']]",
        lambda df: df[df["Channel"].isin(["xQcOW", "summit1g"])][["Channel", "Peak viewers"]],
    ),
    (
        "df[df['Followers'].between(1000000, 2000000)].shape[0]",
        lambda df: df[df["Followers"].between(1000000, 2000000)].shape[0],
    ),
    ("df['Language'].value_counts().head(3)", lambda df: df["Language"].value_counts().head(3)),
    (
        "df[~df['Mature'] & (df['Average viewers'] / df['Peak viewers'] > 0.5)]",
        lambda df: df[~df["Mature"] & (df["Average viewers"] / df["Peak viewers"] > 0.5)],
    ),
]


@pytest.mark.parametrize("code", [code for code, _ in LEGIT])
def test_legit_query_validates(code: str) -> None:
    validate(code)


@pytest.fixture(scope="module")
def twitch_df() -> pd.DataFrame:
    return config.load_dataframe()


@pytest.fixture(scope="module")
def sandbox(twitch_df: pd.DataFrame) -> Iterator[Sandbox]:
    with Sandbox(twitch_df, timeout=10) as sb:
        yield sb


def assert_same(actual: Any, expected: Any) -> None:
    if isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(actual, expected)
    elif isinstance(expected, pd.Series):
        pd.testing.assert_series_equal(actual, expected)
    else:
        assert actual == expected


@pytest.mark.parametrize(("code", "expected"), LEGIT, ids=[code for code, _ in LEGIT])
def test_legit_query_runs_in_worker(sandbox: Sandbox, twitch_df: pd.DataFrame, code: str,
                                    expected: Expected) -> None:
    assert_same(sandbox.run(code), expected(twitch_df))


def test_run_validates_before_executing(sandbox: Sandbox, tmp_path: Path) -> None:
    target = tmp_path / "x.csv"  # absolute: the worker has its own working directory
    with pytest.raises(ValidationError):
        sandbox.run(f"df.to_csv({str(target)!r})")
    assert not target.exists()


def test_errors_from_the_code_reach_the_caller(sandbox: Sandbox) -> None:
    with pytest.raises(KeyError):
        sandbox.run("df['Money']")


def test_worker_dataframe_is_not_shared_with_caller(sandbox: Sandbox, twitch_df: pd.DataFrame) -> None:
    before = twitch_df.copy()
    sandbox.run("df.sort_values('Followers')")
    pd.testing.assert_frame_equal(twitch_df, before)


SLOW = "(df['Channel'] * 3).str.contains('(.+)+!')"  # catastrophic regex backtracking: never finishes


def test_slow_query_times_out_and_worker_recovers(twitch_df: pd.DataFrame) -> None:
    validate(SLOW)  # it is a valid query: only the timeout stops it
    with Sandbox(twitch_df, timeout=2) as sb:
        start = time.perf_counter()
        with pytest.raises(SandboxTimeout):
            sb.run(SLOW)
        assert time.perf_counter() - start < 10

        result = sb.run("df.nlargest(1, 'Followers')")
        pd.testing.assert_frame_equal(result, twitch_df.nlargest(1, "Followers"))

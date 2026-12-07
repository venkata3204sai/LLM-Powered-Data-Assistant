"""results_equal: compares executed results, ignoring presentation differences only."""

from __future__ import annotations

import pandas as pd
import pytest

from data_assistant.compare import results_equal

A = pd.DataFrame({"Channel": ["x", "y", "z"], "Followers": [30, 20, 10], "Ratio": [0.5, 0.25, 0.125]})


def test_identical_frames_are_equal() -> None:
    assert results_equal(A, A.copy())


def test_row_order_matters_only_when_ordered() -> None:
    reversed_rows = A.iloc[::-1]
    assert not results_equal(A, reversed_rows, ordered=True)
    assert results_equal(A, reversed_rows, ordered=False)


def test_ordered_is_the_default() -> None:
    assert not results_equal(A, A.iloc[::-1])


def test_float_noise_below_six_decimals_is_ignored() -> None:
    noisy = A.assign(Ratio=A["Ratio"] + 1e-9)
    assert results_equal(A, noisy)


def test_float_difference_above_six_decimals_counts() -> None:
    different = A.assign(Ratio=A["Ratio"] + 1e-4)
    assert not results_equal(A, different)


def test_different_columns_are_not_equal() -> None:
    assert not results_equal(A, A[["Channel", "Followers"]])
    assert not results_equal(A, A.rename(columns={"Ratio": "Share"}))


def test_column_order_is_ignored() -> None:
    assert results_equal(A, A[["Ratio", "Channel", "Followers"]])


def test_different_values_are_not_equal() -> None:
    assert not results_equal(A, A.assign(Followers=[30, 20, 11]))


def test_row_numbers_are_ignored() -> None:
    """A filter keeps original row numbers; a reset_index() version of it is the same answer."""
    filtered = A[A["Followers"] > 15]
    assert results_equal(filtered, filtered.reset_index(drop=True))


def test_named_index_is_part_of_the_result() -> None:
    """Group-by keys live in a named index: the same values under different keys are different answers."""
    by_channel = A.set_index("Channel")["Followers"]
    relabelled = by_channel.rename(index={"x": "q"})
    assert results_equal(by_channel, by_channel.copy())
    assert not results_equal(by_channel, relabelled)


def test_named_index_matches_same_data_as_column() -> None:
    grouped = A.set_index("Channel")[["Followers"]]
    assert results_equal(grouped, A[["Channel", "Followers"]])


def test_int_and_float_with_same_values_are_equal() -> None:
    assert results_equal(A, A.astype({"Followers": "float64"}))
    assert results_equal(A, A.astype({"Followers": "float64"}).iloc[::-1], ordered=False)


def test_scalars_and_series_are_compared() -> None:
    assert results_equal(3, 3.0)
    assert not results_equal(3, 4)
    assert results_equal(A["Followers"], A["Followers"].copy())


def test_mixed_type_column_can_be_compared_unordered() -> None:
    mixed = pd.DataFrame({"v": [1, "a", None]})
    assert results_equal(mixed, mixed.iloc[::-1], ordered=False)


@pytest.mark.parametrize(("a", "b"), [(None, A), (A, None), (None, None)])
def test_missing_result_is_never_equal(a: object, b: object) -> None:
    assert not results_equal(a, b)


def test_index_named_like_a_column_does_not_crash() -> None:
    # e.g. df['Partnered'].groupby(df['Partnered']).sum(): index and values are both named Partnered
    s = pd.Series([1, 2], index=pd.Index([False, True], name="Partnered"), name="Partnered")
    other = pd.Series([1, 3], index=pd.Index([False, True], name="Partnered"), name="Partnered")
    assert results_equal(s, s.copy(), ordered=False)
    assert not results_equal(s, other, ordered=False)


def test_frame_with_index_named_like_a_column_does_not_crash() -> None:
    frame = pd.DataFrame({"Partnered": [3, 4]}, index=pd.Index([False, True], name="Partnered"))
    assert results_equal(frame, frame.copy())

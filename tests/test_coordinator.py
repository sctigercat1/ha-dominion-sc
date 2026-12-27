"""
Unit tests for statistic row building, including correction handling.

These test the pure/static helper methods on DominionSCCoordinator directly
(``_build_statistic_rows``, ``_build_corrected_statistic_rows``, and the
module-level ``_values_match``) without needing a running coordinator
instance, recorder, or API client -- they operate purely on dicts/floats.
"""

from __future__ import annotations

from datetime import UTC, datetime

from custom_components.dominionsc.coordinator import (
    DominionSCCoordinator,
    _values_match,
)

H0 = datetime(2026, 9, 18, 0, tzinfo=UTC)
H1 = datetime(2026, 9, 18, 1, tzinfo=UTC)
H2 = datetime(2026, 9, 18, 2, tzinfo=UTC)
H3 = datetime(2026, 9, 18, 3, tzinfo=UTC)


def test_values_match_exact() -> None:
    """Identical values match."""
    assert _values_match(100.0, 100.0) is True


def test_values_match_within_tolerance() -> None:
    """Tiny floating-point noise still counts as a match."""
    assert _values_match(100.0, 100.0000001) is True


def test_values_match_real_difference() -> None:
    """A real difference is not a match."""
    assert _values_match(100.0, 175.0) is False


def test_values_match_none_existing() -> None:
    """A brand-new hour (no existing value) never matches."""
    assert _values_match(100.0, None) is False


def test_build_statistic_rows_appends_sequentially() -> None:
    """Backfill path: every hour appended in order, sum accumulates."""
    hourly = {H0: 100.0, H1: 150.0, H2: 200.0}
    rows, final_sum = DominionSCCoordinator._build_statistic_rows(hourly, 0.0)

    assert [r["start"] for r in rows] == [H0, H1, H2]
    assert [r["state"] for r in rows] == [100.0, 150.0, 200.0]
    assert [r["sum"] for r in rows] == [100.0, 250.0, 450.0]
    assert final_sum == 450.0


def test_corrected_rows_no_change_writes_nothing() -> None:
    """When fetched values exactly match what's stored, nothing is written."""
    existing = {H0: 100.0, H1: 150.0, H2: 200.0}
    fresh = {H0: 100.0, H1: 150.0, H2: 200.0}

    rows, final_sum, corrected = DominionSCCoordinator._build_corrected_statistic_rows(
        fresh, existing, baseline_sum=1000.0
    )

    assert rows == []
    assert corrected is False
    assert final_sum == 1000.0 + 100.0 + 150.0 + 200.0


def test_corrected_rows_mid_window_correction() -> None:
    """A changed hour triggers a rewrite from that hour forward only."""
    existing = {H0: 100.0, H1: 150.0, H2: 200.0}
    fresh = {H0: 100.0, H1: 175.0, H2: 200.0}  # H1 revised by Dominion

    rows, final_sum, corrected = DominionSCCoordinator._build_corrected_statistic_rows(
        fresh, existing, baseline_sum=1000.0
    )

    assert corrected is True
    # H0 is untouched (matches); H1 and H2 are rewritten.
    assert [r["start"] for r in rows] == [H1, H2]
    assert rows[0]["state"] == 175.0
    assert rows[0]["sum"] == 1000.0 + 100.0 + 175.0
    assert rows[1]["state"] == 200.0
    assert rows[1]["sum"] == 1000.0 + 100.0 + 175.0 + 200.0
    assert final_sum == rows[-1]["sum"]


def test_corrected_rows_new_hour_appended() -> None:
    """A brand-new hour beyond what's stored is appended; earlier hours are kept."""
    existing = {H0: 100.0, H1: 150.0}
    fresh = {H0: 100.0, H1: 150.0, H2: 200.0}  # H2 is new

    rows, final_sum, _corrected = DominionSCCoordinator._build_corrected_statistic_rows(
        fresh, existing, baseline_sum=1000.0
    )

    assert [r["start"] for r in rows] == [H2]
    assert rows[0]["sum"] == 1000.0 + 100.0 + 150.0 + 200.0
    assert final_sum == rows[0]["sum"]


def test_corrected_rows_correction_and_new_hour_combined() -> None:
    """A correction earlier in the window plus a new hour after it both apply."""
    existing = {H0: 100.0, H1: 150.0, H2: 200.0}
    fresh = {H0: 100.0, H1: 175.0, H2: 200.0, H3: 50.0}  # H1 revised, H3 new

    rows, final_sum, corrected = DominionSCCoordinator._build_corrected_statistic_rows(
        fresh, existing, baseline_sum=1000.0
    )

    assert corrected is True
    assert [r["start"] for r in rows] == [H1, H2, H3]
    running = 1000.0 + 100.0
    for row, expected_value in zip(rows, [175.0, 200.0, 50.0], strict=True):
        running += expected_value
        assert row["state"] == expected_value
        assert row["sum"] == running
    assert final_sum == running


def test_corrected_rows_empty_fresh_fetch() -> None:
    """No data returned for the window: no rows written, sum still correct."""
    existing = {H0: 100.0, H1: 150.0}

    rows, final_sum, corrected = DominionSCCoordinator._build_corrected_statistic_rows(
        {}, existing, baseline_sum=1000.0
    )

    assert rows == []
    assert corrected is False
    assert final_sum == 1000.0 + 100.0 + 150.0


def test_corrected_rows_empty_existing_is_all_new() -> None:
    """No prior data at all: every fetched hour is treated as new and written."""
    fresh = {H0: 100.0, H1: 150.0}

    rows, final_sum, _corrected = DominionSCCoordinator._build_corrected_statistic_rows(
        fresh, {}, baseline_sum=0.0
    )

    assert [r["start"] for r in rows] == [H0, H1]
    assert [r["sum"] for r in rows] == [100.0, 250.0]
    assert final_sum == 250.0


def test_build_statistic_rows_preserves_legitimate_zero_values() -> None:
    """
    A whole day of genuine zero usage (e.g. gas, nobody home) is written as
    zero, not discarded.

    Dominion releases data in complete day-chunks; a day that hasn't been
    reported yet never produces any hourly entries at all (it's absent from
    the source data, not present-with-zeros), so there is nothing upstream
    of statistic-row building that needs to special-case a zero value --
    every value that reaches this method is a real, reported value and
    should be written as-is.
    """
    # A full day (24 hours) of legitimate zero gas usage.
    all_zero_day = {datetime(2026, 9, 18, h, tzinfo=UTC): 0.0 for h in range(24)}

    rows, final_sum = DominionSCCoordinator._build_statistic_rows(all_zero_day, 500.0)

    assert len(rows) == 24
    assert all(r["state"] == 0.0 for r in rows)
    # Sum is unchanged since every added value is zero, but rows still exist.
    assert final_sum == 500.0
    assert rows[-1]["sum"] == 500.0


def test_corrected_rows_preserves_legitimate_zero_values() -> None:
    """
    The correction path also writes newly-reported all-zero hours, not just
    non-zero ones.
    """
    existing = {H0: 120.0}
    # H1 and H2 are newly reported, both legitimately zero.
    fresh = {H0: 120.0, H1: 0.0, H2: 0.0}

    rows, final_sum, _corrected = DominionSCCoordinator._build_corrected_statistic_rows(
        fresh, existing, baseline_sum=1000.0
    )

    assert [r["start"] for r in rows] == [H1, H2]
    assert [r["state"] for r in rows] == [0.0, 0.0]
    assert final_sum == 1000.0 + 120.0 + 0.0 + 0.0

#!/usr/bin/env python
# -*- coding: utf-8 -*-

#  Copyright 2014-2025 OpenDSM contributors
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import calendar
import json

import numpy as np
import pandas as pd
import pytest

from opendsm.comparison_groups.common.ledger import empty_ledger
from opendsm.comparison_groups.population import ComparisonPool, TreatmentGroup
from opendsm.comparison_groups.correction.correction import (
    CorrectionResult,
    correct_reporting_model,
)
from opendsm.comparison_groups.savings.savings import SavingsResult, compute_savings
from opendsm.eemeter.models import BillingReportingData

from ..pinned_variants import _one_cluster_selection



_TZ = "America/Chicago"


def _index(n, start="2019-01-01", freq="h"):
    return pd.date_range(start, periods=n, freq=freq, tz=_TZ)


def _meter_frame(
    meter_id,
    index,
    observed,
    corrected,
    corrected_unc,
    modeled=None,
    modeled_unc=None,
    observed_unc=0.0,
):
    if modeled is None:
        modeled = corrected

    if modeled_unc is None:
        modeled_unc = corrected_unc

    n = len(index)
    frame = pd.DataFrame(
        {
            "id": [meter_id] * n,
            "datetime": index,
            "observed": np.asarray(observed, dtype=np.float64) * np.ones(n),
            "modeled": np.asarray(modeled, dtype=np.float64) * np.ones(n),
            "modeled_unc": np.asarray(modeled_unc, dtype=np.float64) * np.ones(n),
            "corrected": np.asarray(corrected, dtype=np.float64) * np.ones(n),
            "corrected_unc": np.asarray(corrected_unc, dtype=np.float64) * np.ones(n),
            "observed_unc": np.asarray(observed_unc, dtype=np.float64) * np.ones(n),
        }
    )

    return frame


def _empty_corrected():
    frame = pd.DataFrame(
        {
            "id": pd.Series([], dtype="object"),
            "datetime": pd.Series([], dtype=f"datetime64[ns, {_TZ}]"),
            "observed": pd.Series([], dtype="float64"),
            "modeled": pd.Series([], dtype="float64"),
            "modeled_unc": pd.Series([], dtype="float64"),
            "corrected": pd.Series([], dtype="float64"),
            "corrected_unc": pd.Series([], dtype="float64"),
            "observed_unc": pd.Series([], dtype="float64"),
        }
    )

    return frame


def _correction(
    corrected, tz=_TZ, model_frequency="hourly", correction_periods=(), treatment_id="m1"
):
    result = CorrectionResult(
        treatment_id=treatment_id,
        corrected=corrected,
        cg_meters_used=pd.DataFrame(columns=["id", "datetime", "meters_used_fraction"]),
        ledger=empty_ledger(),
        settings={},
        covered_window=None,
        tz=tz,
        model_frequency=model_frequency,
        correction_periods=list(correction_periods),
        cg_ids=[],
    )

    return result


def _billing_read(meter_id, start, end, observed, corrected, corrected_unc):
    """One read-period row for a billing treatment meter: ``datetime`` is the
    period start, and the matching ``correction_periods`` entry supplies the inclusive
    ``(start, end)`` daily bounds ``_expand_read_periods`` spreads the read over."""
    start = pd.Timestamp(start, tz=_TZ)
    end = pd.Timestamp(end, tz=_TZ)
    frame = _meter_frame(meter_id, pd.DatetimeIndex([start]), observed, corrected, corrected_unc)
    periods = [(start, end)]

    return frame, periods


def _row(frame, meter_id, period):
    matches = frame[(frame["id"] == meter_id) & (frame["period"] == period)]
    assert len(matches) == 1, (
        f"expected exactly one row for ({meter_id}, {period}), got {len(matches)}"
    )

    return matches.iloc[0]


# ── sign convention & closed-form uncertainty ────────────────────────────────


@pytest.mark.parametrize(
    ("observed", "corrected", "expected"),
    [(10.0, 12.0, 2.0), (12.0, 10.0, -2.0)],
    ids=["positive", "negative"],
)
def test_savings_sign_is_corrected_minus_observed(observed, corrected, expected):
    frame = _meter_frame("m1", _index(3), observed=observed, corrected=corrected, corrected_unc=0.0)
    result = compute_savings(_correction(frame))

    np.testing.assert_allclose(result.savings["savings"].to_numpy(), expected)


def test_savings_unc_matches_quadrature_closed_form():
    frame = _meter_frame(
        "m1", _index(1), observed=0.0, corrected=10.0, corrected_unc=3.0, observed_unc=4.0
    )
    result = compute_savings(_correction(frame))

    assert result.savings["savings_unc"].to_numpy()[0] == pytest.approx(5.0)


def test_observed_unc_column_enters_each_timestep():
    """With zero corrected uncertainty each native savings_unc is the
    correction's ``observed_unc`` at that timestep."""
    index = _index(3, freq="D")
    frame = _meter_frame(
        "m1", index, observed=0.0, corrected=10.0, corrected_unc=0.0, observed_unc=[3.0, 4.0, 5.0]
    )
    result = compute_savings(_correction(frame), aggregation="native")

    savings_rows = result.savings.sort_values("period").reset_index(drop=True)
    np.testing.assert_allclose(savings_rows["savings_unc"].to_numpy(), [3.0, 4.0, 5.0])


def test_blanked_row_leaves_the_total_savings_unc_finite():
    """A row whose ``observed`` and ``observed_unc`` are NaN is left out of the
    total, whose ``savings_unc`` stays finite."""
    frame = _meter_frame(
        "m1",
        _index(3, freq="D"),
        observed=[1.0, np.nan, 1.0],
        corrected=10.0,
        corrected_unc=3.0,
        observed_unc=[4.0, np.nan, 4.0],
    )
    result = compute_savings(_correction(frame), aggregation="total")

    row = result.savings.iloc[0]
    assert row["savings"] == pytest.approx(18.0)
    assert row["savings_unc"] == pytest.approx(np.sqrt(2 * 25.0))
    assert row["coverage"] == pytest.approx(2 / 3)


# ── savings_fraction and its zero-corrected guard ─────────────────────────────


def test_savings_fraction_is_savings_over_corrected():
    frame = _meter_frame("m1", _index(1), observed=8.0, corrected=10.0, corrected_unc=0.0)
    result = compute_savings(_correction(frame))

    assert result.savings["savings_fraction"].to_numpy()[0] == pytest.approx(0.2)


def test_savings_fraction_is_nan_when_corrected_is_zero():
    frame = _meter_frame("m1", _index(1), observed=0.0, corrected=0.0, corrected_unc=0.0)
    result = compute_savings(_correction(frame))

    assert np.isnan(result.savings["savings_fraction"].to_numpy()[0])
    assert result.savings["savings"].to_numpy()[0] == pytest.approx(0.0)


# ── float64 accumulation ──────────────────────────────────────────────────────


def test_total_aggregation_accumulates_in_float64_not_float32():
    n = 200_000
    corrected32 = np.full(n, 0.1, dtype=np.float32)
    frame = pd.DataFrame(
        {
            "id": ["m1"] * n,
            "datetime": _index(n),
            "observed": np.zeros(n, dtype=np.float32),
            "modeled": corrected32,
            "modeled_unc": np.zeros(n, dtype=np.float32),
            "corrected": corrected32,
            "corrected_unc": np.zeros(n, dtype=np.float32),
            "observed_unc": np.zeros(n, dtype=np.float32),
        }
    )
    result = compute_savings(_correction(frame), aggregation="total")

    total_savings = result.savings["savings"].to_numpy()[0]
    # A float32 sum of these inputs misses by ~2e-3; a float64 sum misses by ~3e-4, the float32
    # rounding of 0.1.
    assert total_savings == pytest.approx(n * 0.1, abs=5e-4)


# ── coverage and NaN propagation ──────────────────────────────────────────────


def test_nan_corrected_timestep_excluded_from_sum_with_partial_coverage():
    index = _index(4, freq="D")
    corrected = np.array([10.0, np.nan, 10.0, 10.0])
    corrected_unc = np.array([1.0, np.nan, 1.0, 1.0])
    frame = _meter_frame(
        "m1", index, observed=np.zeros(4), corrected=corrected, corrected_unc=corrected_unc
    )
    result = compute_savings(_correction(frame), aggregation="total")
    row = result.savings.iloc[0]

    assert row["coverage"] == pytest.approx(0.75)
    assert row["savings"] == pytest.approx(30.0)
    assert row["corrected"] == pytest.approx(30.0)
    assert row["savings_unc"] == pytest.approx(np.sqrt(3.0))


def test_nan_observed_timestep_excluded_from_sum_with_partial_coverage():
    """A timestep whose ``observed`` is NaN leaves every period sum and
    ``savings_unc``, and lowers ``coverage``."""
    index = _index(4, freq="D")
    observed = np.array([2.0, np.nan, 2.0, 2.0])
    frame = _meter_frame("m1", index, observed=observed, corrected=10.0, corrected_unc=1.0)
    result = compute_savings(_correction(frame), aggregation="total")
    row = result.savings.iloc[0]

    assert row["coverage"] == pytest.approx(0.75)
    assert row["observed"] == pytest.approx(6.0)
    assert row["corrected"] == pytest.approx(30.0)
    assert row["savings"] == pytest.approx(24.0)
    assert row["savings_unc"] == pytest.approx(np.sqrt(3.0))


def test_all_nan_period_reports_nan_not_zero():
    index = _index(3, freq="D")
    corrected = np.full(3, np.nan)
    frame = _meter_frame(
        "m1", index, observed=np.zeros(3), corrected=corrected, corrected_unc=np.full(3, np.nan)
    )
    result = compute_savings(_correction(frame), aggregation="total")
    row = result.savings.iloc[0]

    assert row["coverage"] == pytest.approx(0.0)
    assert np.isnan(row["savings"])
    assert np.isnan(row["corrected"])
    assert np.isnan(row["observed"])
    assert np.isnan(row["savings_fraction"])
    assert np.isnan(row["savings_unc"])


def test_nan_unc_timestep_propagates_nan_to_aggregate_unc_even_with_full_coverage():
    index = _index(2, freq="D")
    corrected = np.array([10.0, 10.0])
    corrected_unc = np.array([1.0, np.nan])
    frame = _meter_frame(
        "m1", index, observed=np.zeros(2), corrected=corrected, corrected_unc=corrected_unc
    )
    result = compute_savings(_correction(frame), aggregation="total")
    row = result.savings.iloc[0]

    assert row["coverage"] == pytest.approx(1.0)
    assert row["savings"] == pytest.approx(20.0)
    assert np.isnan(row["savings_unc"])


def test_nan_corrected_timesteps_lower_only_their_own_months_coverage():
    """Timesteps whose ``corrected`` is NaN lower their own month's ``coverage``
    to its finite fraction, and every other month stays at 1."""
    corrected = np.full(365, 10.0)
    corrected[20:23] = np.nan
    frame = _meter_frame(
        "m1", _index(365, freq="D"), observed=0.0, corrected=corrected, corrected_unc=1.0
    )
    correction = _correction(frame, model_frequency="daily")

    monthly = compute_savings(correction, aggregation="monthly").savings.set_index("period")

    assert monthly.loc["2019-01", "coverage"] == pytest.approx(28 / 31)
    assert (monthly.drop("2019-01")["coverage"] == 1.0).all()


def test_partial_final_month_is_a_complete_period_over_its_rows():
    """A series ending mid-month reports that month at full ``coverage``, with
    ``savings`` and ``savings_unc`` taken over the rows it has."""
    # 300 days from 2019-01-01 end on 2019-10-27
    frame = _meter_frame(
        "m1", _index(300, freq="D"), observed=8.0, corrected=10.0, corrected_unc=1.0
    )
    correction = _correction(frame, model_frequency="daily")

    october = _row(compute_savings(correction, aggregation="monthly").savings, "m1", "2019-10")

    assert october["coverage"] == pytest.approx(1.0)
    assert october["savings"] == pytest.approx(27 * 2.0)
    assert october["savings_unc"] == pytest.approx(np.sqrt(27.0))


# ── aggregation boundaries ────────────────────────────────────────────────────


def test_monthly_aggregation_groups_by_calendar_month():
    index = pd.DatetimeIndex(
        [
            pd.Timestamp("2019-01-15", tz=_TZ),
            pd.Timestamp("2019-01-20", tz=_TZ),
            pd.Timestamp("2019-02-01", tz=_TZ),
        ]
    )
    frame = _meter_frame(
        "m1",
        index,
        observed=np.zeros(3),
        corrected=np.array([10.0, 10.0, 5.0]),
        corrected_unc=np.zeros(3),
    )
    result = compute_savings(_correction(frame), aggregation="monthly")

    assert _row(result.savings, "m1", "2019-01")["savings"] == pytest.approx(20.0)
    assert _row(result.savings, "m1", "2019-02")["savings"] == pytest.approx(5.0)


def test_seasonal_aggregation_labels_a_winter_by_the_year_it_ends_in():
    """Under the default season definition one winter runs November to
    February: November 2019 and January 2020 share ``2020-winter``, and January
    2019 belongs to the winter before it."""
    index = pd.DatetimeIndex(
        [
            pd.Timestamp("2019-01-15", tz=_TZ),
            pd.Timestamp("2019-06-15", tz=_TZ),
            pd.Timestamp("2019-11-15", tz=_TZ),
            pd.Timestamp("2020-01-15", tz=_TZ),
        ]
    )
    frame = _meter_frame(
        "m1",
        index,
        observed=np.zeros(4),
        corrected=np.array([10.0, 20.0, 30.0, 5.0]),
        corrected_unc=np.zeros(4),
    )
    result = compute_savings(_correction(frame), aggregation="seasonal")

    assert _row(result.savings, "m1", "2019-winter")["savings"] == pytest.approx(10.0)
    assert _row(result.savings, "m1", "2019-summer")["savings"] == pytest.approx(20.0)
    assert _row(result.savings, "m1", "2020-winter")["savings"] == pytest.approx(35.0)


def test_seasonal_aggregation_uses_a_given_season_def():
    """A season_def whose seasons do not cross New Year labels each season by
    its own calendar year."""
    halves = {
        month: ("first" if i < 6 else "second")
        for i, month in enumerate(pd.date_range("2019-01-01", periods=12, freq="MS").month_name())
    }
    index = pd.DatetimeIndex(
        [
            pd.Timestamp("2019-01-15", tz=_TZ),
            pd.Timestamp("2019-06-15", tz=_TZ),
            pd.Timestamp("2019-07-15", tz=_TZ),
            pd.Timestamp("2019-12-15", tz=_TZ),
        ]
    )
    frame = _meter_frame(
        "m1",
        index,
        observed=np.zeros(4),
        corrected=np.array([10.0, 20.0, 30.0, 5.0]),
        corrected_unc=np.zeros(4),
    )
    result = compute_savings(_correction(frame), aggregation="seasonal", season_def=halves)

    assert sorted(result.savings["period"]) == ["2019-first", "2019-second"]
    assert _row(result.savings, "m1", "2019-first")["savings"] == pytest.approx(30.0)
    assert _row(result.savings, "m1", "2019-second")["savings"] == pytest.approx(35.0)


def test_seasonal_aggregation_labels_a_year_round_season_by_calendar_year():
    """A season_def giving all twelve months one label has no season running
    across New Year, so each row keeps its calendar year."""
    year_round = {month: "all" for month in calendar.month_name[1:]}
    index = pd.DatetimeIndex(
        [pd.Timestamp("2019-01-15", tz=_TZ), pd.Timestamp("2019-12-15", tz=_TZ)]
    )
    frame = _meter_frame(
        "m1", index, observed=0.0, corrected=np.array([10.0, 5.0]), corrected_unc=0.0
    )
    result = compute_savings(_correction(frame), aggregation="seasonal", season_def=year_round)

    assert list(result.savings["period"]) == ["2019-all"]
    assert result.savings["savings"].to_numpy()[0] == pytest.approx(15.0)


def test_seasonal_aggregation_raises_naming_the_months_season_def_lacks():
    """A seasonal aggregation is rejected when ``season_def`` lacks a month, even
    one the correction has no rows in."""
    season_def = {
        month: "all" for month in calendar.month_name[1:] if month not in ("July", "December")
    }
    frame = _meter_frame("m1", _index(1), observed=0.0, corrected=1.0, corrected_unc=0.0)

    with pytest.raises(ValueError, match=r"\['July', 'December'\]"):
        compute_savings(_correction(frame), aggregation="seasonal", season_def=season_def)


def test_annual_aggregation_groups_by_calendar_year():
    index = pd.DatetimeIndex(
        [
            pd.Timestamp("2019-12-31", tz=_TZ),
            pd.Timestamp("2020-01-01", tz=_TZ),
        ]
    )
    frame = _meter_frame(
        "m1",
        index,
        observed=np.zeros(2),
        corrected=np.array([10.0, 5.0]),
        corrected_unc=np.zeros(2),
    )
    result = compute_savings(_correction(frame), aggregation="annual")

    assert _row(result.savings, "m1", "2019")["savings"] == pytest.approx(10.0)
    assert _row(result.savings, "m1", "2020")["savings"] == pytest.approx(5.0)


def test_total_aggregation_collapses_to_a_single_period_per_meter():
    frame = _meter_frame(
        "m1",
        _index(5, freq="D"),
        observed=np.zeros(5),
        corrected=np.full(5, 2.0),
        corrected_unc=np.zeros(5),
    )
    result = compute_savings(_correction(frame), aggregation="total")

    assert len(result.savings) == 1
    assert result.savings["savings"].to_numpy()[0] == pytest.approx(10.0)


def test_tables_exposes_the_savings_frame_as_a_copy():
    index = _index(2, freq="D")
    frame = _meter_frame("m1", index, observed=1.0, corrected=2.0, corrected_unc=0.5)
    result = compute_savings(_correction(frame))

    tables = result.tables
    tables["savings"].loc[0, "savings"] = 99.0

    assert set(tables) == {"savings"}
    assert result.savings.loc[0, "savings"] == pytest.approx(1.0)


def test_invalid_aggregation_raises():
    frame = _meter_frame("m1", _index(1), observed=0.0, corrected=1.0, corrected_unc=0.0)

    with pytest.raises(ValueError, match="not a valid SavingsAggregation"):
        compute_savings(_correction(frame), aggregation="not_a_real_aggregation")


# ── billing read-period expansion ─────────────────────────────────────────────


def test_billing_native_output_is_per_read_rows():
    """Native cadence equals correction cadence: a billing meter's native output
    is one row per read period, each carrying that read's own total savings."""
    frame1, read_periods1 = _billing_read("m1", "2019-01-01", "2019-01-31", 10.0, 15.0, 1.0)
    frame2, read_periods2 = _billing_read("m1", "2019-02-01", "2019-02-28", 20.0, 25.0, 1.0)
    frame = pd.concat([frame1, frame2], ignore_index=True)
    correction_periods = read_periods1 + read_periods2
    result = compute_savings(
        _correction(frame, model_frequency="billing", correction_periods=correction_periods),
        aggregation="native",
    )

    assert len(result.savings) == 2
    savings = result.savings.sort_values("period")["savings"].to_numpy()
    np.testing.assert_allclose(savings, [5.0, 5.0])


def test_billing_straddling_read_prorated_into_calendar_months():
    """A read spanning two calendar months gives each month its day-count share
    of the read's savings and of its ``savings_unc``, at full ``coverage``."""
    frame, read_periods = _billing_read(
        "m1",
        "2019-01-20",
        "2019-02-08",
        observed=60.0,
        corrected=100.0,
        corrected_unc=np.sqrt(20.0),
    )
    correction = _correction(frame, model_frequency="billing", correction_periods=read_periods)
    result = compute_savings(correction, aggregation="monthly")

    jan = _row(result.savings, "m1", "2019-01")
    feb = _row(result.savings, "m1", "2019-02")

    # The read holds 12 January days and 8 February days.
    assert jan["savings"] == pytest.approx(24.0)  # 40 * 12/20
    assert jan["corrected"] == pytest.approx(60.0)  # 100 * 12/20
    assert jan["observed"] == pytest.approx(36.0)  # 60 * 12/20
    assert jan["savings_unc"] == pytest.approx(np.sqrt(7.2))  # 20 * (12/20)^2
    assert jan["coverage"] == pytest.approx(1.0)
    assert jan["savings_fraction"] == pytest.approx(0.4)

    assert feb["savings"] == pytest.approx(16.0)  # 40 * 8/20
    assert feb["corrected"] == pytest.approx(40.0)  # 100 * 8/20
    assert feb["savings_unc"] == pytest.approx(np.sqrt(3.2))  # 20 * (8/20)^2
    assert feb["coverage"] == pytest.approx(1.0)


def test_billing_monthly_aggregation_preserves_read_savings_and_savings_unc():
    """One read's monthly ``savings_unc`` values sum to the read's own, and the
    total reproduces the read's ``savings`` and ``savings_unc``."""
    frame, read_periods = _billing_read(
        "m1",
        "2019-01-20",
        "2019-02-08",
        observed=60.0,
        corrected=100.0,
        corrected_unc=np.sqrt(20.0),
    )
    correction = _correction(frame, model_frequency="billing", correction_periods=read_periods)

    monthly = compute_savings(correction, aggregation="monthly").savings
    total = compute_savings(correction, aggregation="total").savings

    assert monthly["savings_unc"].sum() == pytest.approx(np.sqrt(20.0))

    assert total["savings"].to_numpy()[0] == pytest.approx(40.0)
    assert total["savings_unc"].to_numpy()[0] == pytest.approx(np.sqrt(20.0))
    assert total["corrected"].to_numpy()[0] == pytest.approx(100.0)


def test_billing_read_within_single_month_is_exact():
    """A read that lands entirely inside one calendar month contributes its
    total and full variance to that month, unmodified by the read-period
    expansion."""
    frame, read_periods = _billing_read(
        "m1", "2019-02-01", "2019-02-28", observed=50.0, corrected=80.0, corrected_unc=3.0
    )
    correction = _correction(frame, model_frequency="billing", correction_periods=read_periods)
    result = compute_savings(correction, aggregation="monthly")
    feb = _row(result.savings, "m1", "2019-02")

    assert feb["savings"] == pytest.approx(30.0)
    assert feb["savings_unc"] == pytest.approx(3.0)
    assert feb["coverage"] == pytest.approx(1.0)


def test_billing_read_matching_no_correction_period_raises():
    frame, _ = _billing_read(
        "m1", "2019-02-01", "2019-02-28", observed=50.0, corrected=80.0, corrected_unc=3.0
    )
    _, other_read_periods = _billing_read("m1", "2019-03-01", "2019-03-31", 0.0, 0.0, 0.0)
    correction = _correction(
        frame, model_frequency="billing", correction_periods=other_read_periods
    )

    with pytest.raises(ValueError, match="no read period starts at 2019-02-01"):
        compute_savings(correction, aggregation="monthly")


def test_billing_whole_reads_in_one_month_add_their_variances():
    """Two finite reads landing in the same month sum their savings and add
    their variances."""
    frame1, read_periods1 = _billing_read("m1", "2019-01-01", "2019-01-15", 0.0, 15.0, 3.0)
    frame2, read_periods2 = _billing_read("m1", "2019-01-16", "2019-01-31", 0.0, 16.0, 4.0)
    frame = pd.concat([frame1, frame2], ignore_index=True)
    correction_periods = read_periods1 + read_periods2
    correction = _correction(
        frame, model_frequency="billing", correction_periods=correction_periods
    )
    result = compute_savings(correction, aggregation="monthly")
    jan = _row(result.savings, "m1", "2019-01")

    assert jan["savings"] == pytest.approx(31.0)
    assert jan["savings_unc"] == pytest.approx(5.0)  # sqrt(9 + 16)
    assert jan["coverage"] == pytest.approx(1.0)


def test_billing_month_adds_the_variances_of_partial_reads():
    """A month holding 8 of a 20-day read's days and 20 of a 30-day read's days
    takes ``(8/20)^2`` of the first read's variance plus ``(20/30)^2`` of the
    second's."""
    frame1, read_periods1 = _billing_read(
        "m1", "2019-01-20", "2019-02-08", 0.0, 20.0, np.sqrt(20.0)
    )
    frame2, read_periods2 = _billing_read(
        "m1", "2019-02-09", "2019-03-10", 0.0, 30.0, np.sqrt(90.0)
    )
    frame = pd.concat([frame1, frame2], ignore_index=True)
    correction = _correction(
        frame, model_frequency="billing", correction_periods=read_periods1 + read_periods2
    )
    result = compute_savings(correction, aggregation="monthly")
    feb = _row(result.savings, "m1", "2019-02")

    assert feb["savings"] == pytest.approx(28.0)  # 20 * 8/20 + 30 * 20/30
    assert feb["savings_unc"] == pytest.approx(np.sqrt(43.2))  # 3.2 + 90 * (20/30)^2


def test_billing_nan_read_lowers_day_grain_coverage_and_leaves_savings_unc_to_the_finite_read():
    """A month split between a finite and a NaN read has the finite days'
    fraction as ``coverage``, and its ``savings`` and ``savings_unc`` come from
    the finite read alone."""
    frame1, read_periods1 = _billing_read("m1", "2019-01-01", "2019-01-15", 0.0, 15.0, 1.0)
    frame2, read_periods2 = _billing_read("m1", "2019-01-16", "2019-01-31", 0.0, np.nan, np.nan)
    frame = pd.concat([frame1, frame2], ignore_index=True)
    correction_periods = read_periods1 + read_periods2
    correction = _correction(
        frame, model_frequency="billing", correction_periods=correction_periods
    )
    result = compute_savings(correction, aggregation="monthly")
    jan = _row(result.savings, "m1", "2019-01")

    assert jan["coverage"] == pytest.approx(15.0 / 31.0)
    assert jan["savings"] == pytest.approx(15.0)
    assert jan["savings_unc"] == pytest.approx(1.0)


# ── monthly aggregation of billing reads, end to end ──────────────────────────


@pytest.fixture(scope="module")
def straddling_read_billing_correction(comstock, serialized_models):
    """A real ComStock billing correction whose treatment meter is read on the
    5th of each month from February, after a first read starting January 1, so
    every read but the last straddles two calendar months."""
    ids = comstock.ids("billing")

    treatment_id = ids[0]
    _, df_r = comstock.frames("billing")
    raw = df_r.xs(treatment_id, level="id").reset_index()

    later_read_starts = [f"2019-{month:02d}-05" for month in range(2, 13)]
    read_starts = pd.DatetimeIndex(["2019-01-01", *later_read_starts], tz=raw["datetime"].dt.tz)
    daily = comstock.reporting("billing", treatment_id).df["observed"]
    read_of_day = read_starts.searchsorted(daily.index, side="right") - 1
    usage = daily.groupby(read_of_day).sum().set_axis(read_starts)

    meters = comstock.meters(serialized_models, "billing", [treatment_id])
    meters[str(treatment_id)]["reporting_data"] = BillingReportingData(
        raw.assign(observed=raw["datetime"].map(usage)), is_electricity_data=True
    )
    treatment = TreatmentGroup.from_fit_models(meters)
    pool = ComparisonPool.from_fit_models(comstock.meters(serialized_models, "billing", ids[2:8]))
    selection = _one_cluster_selection(treatment, pool)

    correction = correct_reporting_model(selection, treatment, pool, treatment.ids[0])

    return correction


@pytest.mark.slow
def test_billing_monthly_aggregation_has_twelve_months_per_meter(
    straddling_read_billing_correction,
):
    """A year of reads that straddle calendar months gives exactly twelve
    monthly rows per meter."""
    monthly = compute_savings(straddling_read_billing_correction, aggregation="monthly").savings
    month_counts = monthly.groupby("id").size()

    assert (month_counts == 12).all(), f"months per meter: {month_counts.to_dict()}"


@pytest.mark.slow
def test_billing_monthly_aggregation_reproduces_native_total_end_to_end(
    straddling_read_billing_correction,
):
    """A real correction whose reads straddle calendar months has monthly
    savings that sum to its native (per-read) total and to its ``total``
    aggregation."""
    native = compute_savings(straddling_read_billing_correction, aggregation="native").savings
    monthly = compute_savings(straddling_read_billing_correction, aggregation="monthly").savings
    total = compute_savings(straddling_read_billing_correction, aggregation="total").savings

    for tid in straddling_read_billing_correction.corrected["id"].unique():
        native_total = native.loc[native["id"] == tid, "savings"].sum()
        monthly_total = monthly.loc[monthly["id"] == tid, "savings"].sum()
        expected_total = total.loc[total["id"] == tid, "savings"].to_numpy()[0]

        assert monthly_total == pytest.approx(native_total, rel=1e-6)
        assert monthly_total == pytest.approx(expected_total, rel=1e-6)


# ── empty / degenerate ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("model_frequency", "aggregation"),
    [("hourly", "native"), ("billing", "monthly")],
    ids=["hourly_native", "billing_monthly"],
)
def test_empty_correction_yields_an_empty_savings_frame(model_frequency, aggregation):
    correction = _correction(_empty_corrected(), model_frequency=model_frequency)
    result = compute_savings(correction, aggregation=aggregation)

    assert result.savings.empty
    assert list(result.savings.columns) == [
        "id",
        "period",
        "observed",
        "corrected",
        "savings",
        "savings_unc",
        "savings_fraction",
        "coverage",
    ]


# ── serialization ─────────────────────────────────────────────────────────────


def test_from_json_rejects_an_unsupported_schema_version():
    frame = _meter_frame("m1", _index(1), observed=0.0, corrected=10.0, corrected_unc=3.0)
    payload = json.loads(compute_savings(_correction(frame)).to_json())
    payload["header"]["schema_version"] = -1

    with pytest.raises(ValueError, match="Unsupported schema_version -1"):
        SavingsResult.from_json(json.dumps(payload))


@pytest.mark.parametrize("aggregation", ["native", "monthly", "seasonal", "annual", "total"])
def test_json_roundtrip_preserves_tables(aggregation):
    index = pd.DatetimeIndex(
        [pd.Timestamp("2019-01-15", tz=_TZ), pd.Timestamp("2019-06-15", tz=_TZ)]
    )
    frame = _meter_frame(
        "m1",
        index,
        observed=np.array([1.0, 2.0]),
        corrected=np.array([3.0, 5.0]),
        corrected_unc=np.array([0.5, np.nan]),
    )
    result = compute_savings(_correction(frame), aggregation=aggregation)

    restored = SavingsResult.from_json(result.to_json())

    pd.testing.assert_frame_equal(
        restored.savings.reset_index(drop=True), result.savings.reset_index(drop=True)
    )
    assert restored.tz == result.tz
    assert restored.aggregation == result.aggregation

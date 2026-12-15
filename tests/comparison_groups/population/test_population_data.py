#!/usr/bin/env python
# -*- coding: utf-8 -*-

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from opendsm.comparison_groups.common import Data_Settings
from opendsm.comparison_groups.common import const as _const
from opendsm.comparison_groups.population.population_data import (
    OFFCYCLE_READS_WARNING,
    PopulationData,
    ModelFacts,
    _daily_values,
    window_coverage,
)
from opendsm.comparison_groups.common.ledger import append, empty_ledger
from opendsm.eemeter.common.warnings import EEMeterWarning
from opendsm.eemeter.models import (
    BillingReportingData,
    DailyReportingData,
    HourlyBaselineData,
)


def _hourly_population_data(tz, observed_of_index):
    """A ``PopulationData`` of one hourly meter ``m`` in ``tz`` over three July
    days, its observed load ``observed_of_index`` of the local index."""
    index = pd.date_range("2020-07-01", periods=72, freq="h", tz=tz)
    frame = pd.DataFrame(
        {"datetime": index, "observed": observed_of_index(index), "temperature": 70.0}
    )
    baseline = HourlyBaselineData(frame, is_electricity_data=True)
    population_data = PopulationData(
        {"m": baseline},
        {"m": None},
        {"m": None},
        {"m": ModelFacts(model_frequency="hourly", tz=tz, disqualification=[], uses_ghi=False)},
        "hourly",
        is_electricity_data=None,
        ignore_disqualification=True,
        disqualification_ledger=empty_ledger(),
    )

    return population_data


def test_loadshape_set_bins_hours_by_local_hour():
    """A meter in a non-UTC zone whose load is one more than its local hour
    has, at each hour-of-day loadshape time, one more than that local hour."""
    # Nonzero loads, as eemeter's hourly data class fills a zero reading.
    population_data = _hourly_population_data(
        "America/New_York", lambda index: index.hour.to_numpy(dtype=float) + 1
    )
    settings = Data_Settings(time_period=_const.TimePeriod.HOUR)

    data = population_data.loadshape_set(["m"], "observed", settings, "hourly")

    np.testing.assert_array_equal(data.loadshape.loc["m"].to_numpy(), np.arange(1.0, 25.0))


@pytest.mark.parametrize(
    "tz, first_hour, shift_day, shift_day_hours",
    [
        # 2022-09-11 has no local midnight in America/Santiago
        ("America/Santiago", "2022-09-09 12:00", "2022-09-11", 23),
        # 2022-11-06 has two local midnights in America/Havana
        ("America/Havana", "2022-11-04 12:00", "2022-11-06", 25),
    ],
)
def test_daily_values_count_the_hours_of_a_day_whose_midnight_daylight_saving_shifts(
    tz, first_hour, shift_day, shift_day_hours
):
    """A constant hourly load of 2.0 gives each local day twice its hour count,
    where daylight saving skips or repeats local midnight too."""
    index = pd.date_range(pd.Timestamp(first_hour, tz="UTC"), periods=96, freq="h").tz_convert(tz)
    values = pd.DataFrame({"observed": 2.0}, index=index)
    baseline = pd.DataFrame({"interpolated_observed": False}, index=index)

    daily = _daily_values(values, ["observed"], baseline)

    by_day = dict(zip(daily.index.strftime("%Y-%m-%d"), daily["observed"]))
    expected = dict.fromkeys(by_day, 48.0)
    expected[shift_day] = 2.0 * shift_day_hours
    assert by_day == expected


_COVERAGE_WINDOW = (
    pd.Timestamp("2020-01-01", tz="America/New_York"),
    pd.Timestamp("2020-12-30", tz="America/New_York"),
)


def _coverage_data(span=365, start="2020-01-01", observed_nan=(), temperature_nan=()):
    """Daily data on the ``window_coverage`` grid: finite rows except the
    ``observed_nan`` and ``temperature_nan`` positions."""
    index = pd.date_range(start, periods=span, freq="D", tz="America/New_York")
    frame = pd.DataFrame({"observed": 1.0, "temperature": 60.0}, index=index)
    frame.iloc[list(observed_nan), 0] = np.nan
    frame.iloc[list(temperature_nan), 1] = np.nan

    return SimpleNamespace(df=frame)


@pytest.mark.parametrize(
    "data_kwargs, expected",
    [
        ({}, 1.0),
        ({"observed_nan": range(100, 160)}, 305 / 365),
        ({"temperature_nan": [10]}, 364 / 365),
        ({"span": 300, "start": "2020-02-01"}, 300 / 365),
        ({"start": "2021-03-01"}, 0.0),
    ],
    ids=["clean", "observed_gap", "temperature_nan_day", "span_short_of_window", "outside"],
)
def test_window_coverage_is_finite_fraction_over_window_length(data_kwargs, expected):
    """Coverage is the rows inside the window with finite observed and
    temperature, over the window's 365 days."""
    coverage = window_coverage(_coverage_data(**data_kwargs), _COVERAGE_WINDOW, "D")

    assert coverage == pytest.approx(expected)


_TZ = "America/Chicago"


def _population_data(model_frequency, reporting=None, observed_unc=None):
    """A ``PopulationData`` of one meter ``m`` in ``_TZ`` with no baseline data,
    ``reporting`` as its reporting data and ``observed_unc`` as given."""
    population_data = PopulationData(
        {"m": None},
        {"m": reporting},
        {"m": observed_unc},
        {
            "m": ModelFacts(
                model_frequency=model_frequency, tz=_TZ, disqualification=[], uses_ghi=False
            )
        },
        model_frequency,
        is_electricity_data=True,
        ignore_disqualification=False,
        disqualification_ledger=empty_ledger(),
    )

    return population_data


def _rows(index, missing=(), observed_unc=0.0):
    """Prediction rows on ``index``: observed 1.0, modeled 2.0, modeled_unc
    0.5 and ``observed_unc``, with observed NaN at the ``missing`` positions."""
    frame = pd.DataFrame(
        {"observed": 1.0, "modeled": 2.0, "modeled_unc": 0.5, "observed_unc": observed_unc},
        index=index,
    )
    frame.iloc[list(missing), 0] = np.nan

    return frame


def _bounds(*edges):
    """``(starts, ends)`` of the consecutive local-day periods between ``edges``."""
    stamps = pd.DatetimeIndex([pd.Timestamp(edge, tz=_TZ) for edge in edges]).as_unit("ns")
    bounds = (stamps.asi8[:-1], stamps.asi8[1:])

    return bounds


@pytest.mark.parametrize("missing_column", ["observed", "modeled", "modeled_unc"])
def test_period_totals_scale_a_covered_period_and_void_one_below_the_floor(missing_column):
    """A period's totals are scaled by expected over present rows, or NaN when under 0.9 of them
    are present, a row missing any of observed, modeled or modeled_unc counting as absent, and
    each outcome is one advisory row that keeps the meter."""
    index = pd.date_range("2019-07-01", periods=48, freq="h", tz=_TZ)
    frame = _rows(index, observed_unc=0.3)
    # 22 of the first day's 24 hours are present (0.92), and 21 of the second's (0.88)
    missing = index[[3, 4, 30, 31, 32]]
    frame.loc[missing] = 100.0
    frame.loc[missing, missing_column] = np.nan

    totals, ledger = _population_data("hourly").period_totals(
        "m", frame, _bounds("2019-07-01", "2019-07-02", "2019-07-03"), 0.9
    )

    f = 24 / 22
    np.testing.assert_allclose(totals.observed, [24.0, np.nan])
    np.testing.assert_allclose(totals.modeled, [48.0, np.nan])
    np.testing.assert_allclose(totals.modeled_unc, [np.sqrt(22 * 0.25) * f, np.nan])
    np.testing.assert_allclose(totals.observed_unc, [np.sqrt(22 * 0.09) * f, np.nan])
    assert sorted(ledger["reason"]) == [
        "period totals scaled up for missing rows",
        "period totals voided below min_interval_coverage",
    ]
    assert (ledger["severity"] == "advisory").all()
    assert not ledger["excluded"].any()


def test_period_totals_take_a_read_observed_unc_unscaled():
    """An observed uncertainty given once per read is each kept read's
    uncertainty as given, though its totals are scaled up."""
    index = pd.date_range("2019-07-01", periods=30, freq="D", tz=_TZ)

    bounds = _bounds("2019-07-01", "2019-07-31")

    totals, _ = _population_data("billing", observed_unc=5.0).period_totals(
        "m", _rows(index, missing=[0], observed_unc=4.0), bounds, 0.9
    )

    assert totals.scale[0] == pytest.approx(30 / 29)
    np.testing.assert_array_equal(totals.observed_unc, [5.0])


@pytest.mark.parametrize(
    "day, hours", [("2019-11-03", 25), ("2019-03-10", 23)], ids=["fall_back", "spring_forward"]
)
def test_period_totals_expect_a_daylight_saving_days_local_hours(day, hours):
    """A daylight-saving day expects its 23 or 25 local hours, so a fully
    present day is summed unscaled."""
    start = pd.Timestamp(day, tz=_TZ)
    index = pd.date_range(start, periods=hours, freq="h")
    bounds = _bounds(day, str((start + pd.Timedelta(days=1, hours=2)).date()))

    totals, ledger = _population_data("hourly").period_totals(
        "m", _rows(index), bounds, 0.9
    )

    np.testing.assert_array_equal(totals.scale, [1.0])
    np.testing.assert_array_equal(totals.observed, [float(hours)])
    assert ledger.empty


def test_matched_period_totals_judge_a_pool_meter_on_the_matched_days():
    """A pool meter's read is judged on the treatment's 28 matched days of 30
    (26 present: 0.93), so a day it misses outside them does not count; its
    total is scaled by 28/26 inside them, then by 30/28 to the read."""
    index = pd.date_range("2019-06-01", periods=30, freq="D", tz=_TZ)
    bounds = _bounds("2019-06-01", "2019-07-01")
    treatment, _ = _population_data("billing").period_totals(
        "m", _rows(index, missing=[0, 1]), bounds, 0.9
    )
    matched_days = index[2:].as_unit("ns").asi8

    frame = _rows(index, missing=[0, 10, 11])

    totals, ledger = _population_data("billing").matched_period_totals(
        "m", frame, bounds, matched_days, treatment.scale, 0.9
    )

    assert totals.scale[0] == pytest.approx(30 / 26)
    assert totals.observed[0] == pytest.approx(30.0)
    assert list(ledger["reason"]) == ["period totals scaled up for missing rows"]


@pytest.mark.parametrize(
    "pool_missing, expected_scale",
    [
        pytest.param(9, 100 / 81, id="both_at_the_floor"),
        pytest.param(10, np.nan, id="pool_below_the_floor"),
    ],
)
def test_matched_period_totals_compound_to_at_most_1_over_0_81(pool_missing, expected_scale):
    """With the treatment at the floor (90 of 100 days) and the pool meter at
    the floor inside them (81 of 90), the compounded factor is 1/0.81; one more
    missing pool day voids the read."""
    index = pd.date_range("2019-01-01", periods=100, freq="D", tz=_TZ)
    bounds = _bounds("2019-01-01", "2019-04-11")
    treatment, _ = _population_data("billing").period_totals(
        "m", _rows(index, missing=list(range(10))), bounds, 0.9
    )
    matched_days = index[10:].as_unit("ns").asi8
    frame = _rows(index, missing=list(range(10, 10 + pool_missing)))

    totals, _ = _population_data("billing").matched_period_totals(
        "m", frame, bounds, matched_days, treatment.scale, 0.9
    )

    np.testing.assert_allclose(totals.scale[0], expected_scale)


def test_matched_period_totals_leave_a_read_the_treatment_voided_nan_without_a_row():
    """A read whose treatment matched days fall below the floor (26 of 30) is
    voided for the treatment with an advisory row, and NaN for the pool meter
    with no row of its own."""
    index = pd.date_range("2019-06-01", periods=30, freq="D", tz=_TZ)
    bounds = _bounds("2019-06-01", "2019-07-01")
    treatment, treatment_ledger = _population_data("billing").period_totals(
        "m", _rows(index, missing=[0, 1, 2, 3]), bounds, 0.9
    )
    matched_days = index[4:].as_unit("ns").asi8

    totals, ledger = _population_data("billing").matched_period_totals(
        "m", _rows(index), bounds, matched_days, treatment.scale, 0.9
    )

    assert np.isnan(treatment.observed[0])
    assert list(treatment_ledger["reason"]) == ["period totals voided below min_interval_coverage"]
    assert np.isnan(totals.observed[0])
    assert ledger.empty


@pytest.fixture(scope="module")
def daily_reporting_frame():
    index = pd.date_range("2020-01-01", periods=366, freq="D", tz=_TZ)
    frame = pd.DataFrame(
        {"datetime": index, "observed": 1.0 + np.arange(366) % 7, "temperature": 60.0}
    )

    return frame


def _warning(qualified_name):
    return EEMeterWarning(qualified_name=qualified_name, description="constructed", data=None)


@pytest.mark.parametrize(
    "names, ignore_disqualification, expected",
    [
        ([], False, []),
        (["eemeter.sufficiency_criteria.missing_monthly_temperature_data"], False, [True]),
        (["eemeter.sufficiency_criteria.missing_monthly_temperature_data"], True, [False]),
        ([OFFCYCLE_READS_WARNING], False, []),
    ],
    ids=["clean", "temperature", "temperature_ignored", "billing_offcycle_reads"],
)
def test_reporting_ledger_excludes_a_meter_for_any_reporting_disqualification_but_offcycle_reads(
    daily_reporting_frame, names, ignore_disqualification, expected
):
    """Each reporting disqualification warning but billing off-cycle reads is a
    ``reporting_data`` row that excludes its meter, unless
    ``ignore_disqualification`` keeps it."""
    reporting = DailyReportingData(daily_reporting_frame, is_electricity_data=True)
    reporting.disqualification.clear()
    reporting.disqualification.extend(_warning(name) for name in names)
    population_data = PopulationData(
        {"m": None},
        {"m": reporting},
        {"m": None},
        {"m": ModelFacts(model_frequency="daily", tz=_TZ, disqualification=[], uses_ghi=False)},
        "daily",
        is_electricity_data=True,
        ignore_disqualification=ignore_disqualification,
        disqualification_ledger=empty_ledger(),
    )
    window = (daily_reporting_frame["datetime"].iloc[0], daily_reporting_frame["datetime"].iloc[-1])

    ledger = population_data.reporting_ledger(["m"], window, 0.9, "reporting_data")

    assert list(ledger["excluded"]) == expected
    assert (ledger["origin"] == "reporting_data").all()


# -- rows off local midnight -------------------------------------------------


def _billing_reads_at_eight(temperature_start):
    """Billing reporting data of 12 monthly reads opening at 08:00 local, read
    ``n`` using ``n`` times its days, with hourly temperature from
    ``temperature_start``."""
    reads = pd.date_range("2019-01-01 08:00", periods=13, freq="MS", tz=_TZ)
    days = (reads[1:].normalize() - reads[:-1].normalize()).round("D").days
    usage = pd.Series([*(np.arange(1.0, 13.0) * days), np.nan], index=reads)
    hours = pd.date_range(
        pd.Timestamp(temperature_start, tz=_TZ), pd.Timestamp("2019-12-31 23:00", tz=_TZ), freq="h"
    )
    frame = pd.DataFrame({"observed": usage.reindex(hours), "temperature": 60.0}, index=hours)

    return BillingReportingData(frame, is_electricity_data=True)


# temperature starting at midnight gives eemeter's data two rows a day
@pytest.mark.parametrize(
    "temperature_start", ["2019-01-01 08:00", "2019-01-01 00:00"], ids=["with_reads", "at_midnight"]
)
def test_billing_rows_and_read_starts_are_held_at_local_midnights(temperature_start):
    """Billing data read at 08:00 is held, on a copy, as one row per local day with its read's
    mean daily usage and with its reads opening at local midnights."""
    reporting = _billing_reads_at_eight(temperature_start)
    given = reporting.df

    held = _population_data("billing", reporting).reporting_data("m")

    days = pd.date_range("2019-01-01", "2019-12-31", freq="D", tz=_TZ)
    assert list(held.df.index) == list(days)
    np.testing.assert_allclose(held.df["observed"], days.month, rtol=0.05)
    assert list(held.read_starts) == list(days[days.day == 1])
    pd.testing.assert_frame_equal(reporting.df, given)


def test_a_day_held_from_two_rows_keeps_the_temperature_of_either():
    """Daily temperature at midnight and reads at 08:00 put each day's values on two rows, and
    the held day has both."""
    reads = pd.date_range("2019-01-01 08:00", periods=13, freq="MS", tz=_TZ)
    nights = pd.date_range("2019-01-01", "2020-01-01", freq="D", tz=_TZ)
    frame = pd.DataFrame(
        {
            "observed": pd.Series([*np.full(12, 300.0), np.nan], index=reads),
            "temperature": pd.Series(60.0, index=nights),
        }
    )
    reporting = BillingReportingData(frame, is_electricity_data=True)
    values = reporting.df[["observed", "temperature"]]
    given_by_day = values.notna().groupby(values.index.normalize()).any()

    held = _population_data("billing", reporting).reporting_data("m").df

    # eemeter itself leaves the 12 days a read starts on without a temperature
    assert values.dropna().empty
    assert given_by_day["temperature"].sum() == 354
    pd.testing.assert_frame_equal(
        held[["observed", "temperature"]].notna(), given_by_day, check_names=False, check_freq=False
    )


@pytest.mark.parametrize(
    "tz, start",
    [
        # 2022-09-11 has no local midnight in America/Santiago
        ("America/Santiago", "2022-09-01 08:00"),
        # 2022-11-06 has two local midnights in America/Havana
        ("America/Havana", "2022-11-01 08:00"),
    ],
    ids=["skipped_midnight", "repeated_midnight"],
)
def test_days_whose_midnight_daylight_saving_shifts_count_once(tz, start):
    """Daily rows at 08:00 over a span holding a skipped or repeated local
    midnight cover every local day of that span once."""
    index = pd.date_range(start, periods=20, freq="D", tz=tz)
    frame = pd.DataFrame(
        {"datetime": index, "observed": 1.0 + np.arange(20), "temperature": 60.0}
    )
    reporting = DailyReportingData(frame, is_electricity_data=True)
    population_data = PopulationData(
        {"m": None},
        {"m": reporting},
        {"m": None},
        {"m": ModelFacts(model_frequency="daily", tz=tz, disqualification=[], uses_ghi=False)},
        "daily",
        is_electricity_data=True,
        ignore_disqualification=False,
        disqualification_ledger=empty_ledger(),
    )
    held = population_data.reporting_data("m")
    bounds = (
        held.df.index[:1].as_unit("ns").asi8,
        np.array([(index[-1] + pd.Timedelta(days=1)).normalize().as_unit("ns").value]),
    )

    coverage = window_coverage(held, (index[0], index[-1]), "D")
    totals, _ = population_data.period_totals("m", _rows(held.df.index), bounds, 1.0)

    assert coverage == 1.0
    np.testing.assert_array_equal(totals.observed, [20.0])


# -- observed_unc ------------------------------------------------------------


@pytest.fixture(scope="module")
def daily_reporting(daily_reporting_frame):
    return DailyReportingData(daily_reporting_frame, is_electricity_data=True)


_DAYS = pd.date_range("2020-01-01", periods=3, freq="D", tz=_TZ)


@pytest.mark.parametrize(
    "model_frequency, observed_unc",
    [
        ("daily", -1.0),
        ("daily", np.inf),
        ("daily", pd.Series(1.0, index=_DAYS.tz_localize(None))),
        ("daily", pd.Series(1.0, index=_DAYS[[0, 0, 1]])),
        ("daily", pd.Series(1.0, index=_DAYS[:2].append(_DAYS[1:2] + pd.Timedelta(hours=12)))),
        (
            "hourly",
            pd.Series(1.0, index=pd.date_range("2020-01-01 00:30", periods=3, freq="h", tz=_TZ)),
        ),
    ],
    ids=[
        "negative",
        "infinite",
        "naive_index",
        "repeated_time",
        "two_rows_on_one_day",
        "off_hourly_grid",
    ],
)
def test_invalid_observed_unc_raises_at_construction(model_frequency, observed_unc):
    """A negative or infinite scalar, or a Series with a finite value on a naive,
    repeating or off-grid index, raises when the meters are built."""
    with pytest.raises(ValueError, match="Meter m: .*observed_unc"):
        _population_data(model_frequency, observed_unc=observed_unc)


def test_daily_observed_unc_at_another_hour_reads_by_local_day(daily_reporting):
    """Each row of a daily Series is its local calendar day's uncertainty,
    whatever time of day it and the meter's data are given at."""
    index = daily_reporting.df.index
    unc = pd.Series(np.arange(len(index), dtype=float), index=index + pd.Timedelta(hours=12))

    rows = _population_data("daily", daily_reporting, unc).correction_frame("m", _rows(index))

    np.testing.assert_array_equal(rows["observed_unc"].to_numpy(), np.arange(len(index)))


@pytest.mark.parametrize(
    "observed_unc",
    [np.nan, pd.Series([], dtype=float), pd.Series(np.nan, index=range(3))],
    ids=["nan_scalar", "empty_series", "all_nan_series_on_any_index"],
)
def test_observed_unc_without_a_value_is_stored_as_none(observed_unc):
    assert _population_data("daily", observed_unc=observed_unc).observed_unc["m"] is None


def test_observed_unc_series_in_another_zone_reads_at_its_instants(daily_reporting):
    index = daily_reporting.df.index
    unc = pd.Series(np.arange(len(index), dtype=float), index=index.tz_convert("UTC"))

    rows = _population_data("daily", daily_reporting, unc).correction_frame("m", _rows(index))

    np.testing.assert_array_equal(rows["observed_unc"].to_numpy(), np.arange(len(index)))


@pytest.mark.parametrize(
    "observed_unc, expected",
    [
        (None, 0.0),
        (2.0, 2.0),
        (pd.Series(2.0, index=pd.date_range("2019-01-01", periods=365, freq="D", tz=_TZ)), 0.0),
    ],
    ids=["none", "scalar", "series_outside_reporting"],
)
def test_correction_frame_reads_observed_unc_without_blanking(
    daily_reporting, observed_unc, expected
):
    """A meter reads its scalar at every reporting row, and 0 when it carries none or its Series
    has no value at any reporting row, and no row is blanked."""
    frame = _rows(daily_reporting.df.index)

    rows = _population_data("daily", daily_reporting, observed_unc).correction_frame("m", frame)

    np.testing.assert_array_equal(rows["observed_unc"].to_numpy(), np.full(len(frame), expected))
    np.testing.assert_array_equal(rows["observed"].to_numpy(), frame["observed"].to_numpy())


def test_correction_frame_blanks_a_row_the_series_lacks_or_holds_nan_on_a_copy(daily_reporting):
    index = daily_reporting.df.index
    unc = pd.Series(2.0, index=index)
    unc.iloc[10] = np.nan
    unc = unc.drop(index[5])
    frame = _rows(index)
    expected = np.ones(len(index))
    expected[[5, 10]] = np.nan

    rows = _population_data("daily", daily_reporting, unc).correction_frame("m", frame)

    np.testing.assert_array_equal(rows["observed"].to_numpy(), expected)
    np.testing.assert_array_equal(rows["observed_unc"].to_numpy(), 2.0 * expected)
    assert frame["observed"].notna().all()


_GAP_DAYS = slice(100, 160)


def _drop_gap_days(unc):
    return unc.drop(unc.index[_GAP_DAYS])


def _nan_at_gap(unc):
    with_gap = unc.copy()
    with_gap.iloc[_GAP_DAYS] = np.nan

    return with_gap


def _coverage_details(population_data, window):
    ledger = population_data.reporting_ledger(["m"], window, 0.9, "reporting_data")
    details = list(ledger.loc[ledger["origin"] == "reporting_coverage", "detail"])

    return details


@pytest.mark.parametrize("make_gap", [_drop_gap_days, _nan_at_gap], ids=["lacks", "nan"])
def test_observed_unc_series_gap_counts_against_coverage_as_missing_observed(
    daily_reporting_frame, daily_reporting, make_gap
):
    """Days a Series with reporting values lacks or holds NaN at lower reporting
    coverage exactly as the same days missing ``observed`` do."""
    index = daily_reporting.df.index
    window = (index[0], index[-1])
    unc = make_gap(pd.Series(1.0, index=index))
    missing_observed = daily_reporting_frame.copy()
    missing_observed.iloc[_GAP_DAYS, 1] = np.nan
    missing_reporting = DailyReportingData(missing_observed, is_electricity_data=True)
    expected = _coverage_details(_population_data("daily", missing_reporting), window)

    details = _coverage_details(_population_data("daily", daily_reporting, unc), window)

    assert len(expected) == 1
    assert details == expected


def test_a_dropped_meter_is_not_checked_against_the_kept_ones():
    """A disqualified meter that the ledger drops is left out before the solar
    and ``observed_unc`` checks: its ghi use and its tz-naive ``observed_unc``
    Series do not fail the build."""
    facts = {
        "m": ModelFacts(model_frequency="daily", tz=_TZ, disqualification=[], uses_ghi=False),
        "x": ModelFacts(model_frequency="daily", tz=_TZ, disqualification=[], uses_ghi=True),
    }
    naive_unc = pd.Series([1.0], index=pd.DatetimeIndex(["2020-01-01"]))
    disqualification_ledger = append(
        empty_ledger(),
        ["x"],
        "population",
        "model",
        "fitted model disqualified",
        severity="disqualified",
        excluded=True,
    )

    population_data = PopulationData(
        {"m": None, "x": None},
        {"m": None, "x": None},
        {"m": None, "x": naive_unc},
        facts,
        "daily",
        is_electricity_data=True,
        ignore_disqualification=False,
        disqualification_ledger=disqualification_ledger,
    )

    assert population_data.ids == ["m"]
    assert list(population_data.observed_unc) == ["m"]

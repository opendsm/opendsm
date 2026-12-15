#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import copy
from typing import NamedTuple

import numpy as np
import pandas as pd

from opendsm.comparison_groups.common.ledger import (
    append,
    distinct_details,
    empty_ledger,
    kept_ids,
)
from opendsm.comparison_groups.common import (
    Data,
    Data_Settings,
)
from opendsm.comparison_groups.common import const as _const
from opendsm.comparison_groups.common.local_time import (
    local_days,
    local_midnights,
    next_local_midnight,
)
from opendsm.eemeter.models import (
    BillingBaselineData,
    BillingReportingData,
    DailyBaselineData,
    DailyReportingData,
    HourlyBaselineData,
    HourlyReportingData,
)



BASELINE_TYPES = {
    "hourly": HourlyBaselineData,
    "daily": DailyBaselineData,
    "billing": BillingBaselineData,
}

_REPORTING_TYPES = {
    "hourly": HourlyReportingData,
    "daily": DailyReportingData,
    "billing": BillingReportingData,
}

# The Data_Settings fields a loadshape build takes from its caller.
# PopulationData.loadshape_set sets the loadshape type itself.
CALLER_DATA_SETTINGS_FIELDS = frozenset(
    {
        "agg_type",
        "time_period",
        "interpolate_missing",
        "min_data_pct_required",
        "season",
        "weekday_weekend",
    }
)

# eemeter files this reporting disqualification for billing reads off the
# monthly cycle. It keeps an off-cycle read in ``read_starts`` with its days
# NaN, so the read voids only its own period and the warning removes no meter.
OFFCYCLE_READS_WARNING = "eemeter.sufficiency_criteria.offcycle_reads_in_billing_monthly_data"

# Billing predictions and data sit on a daily grid, so a billing window counts days.
COVERAGE_FREQ = {"hourly": "h", "daily": "D", "billing": "D"}


def window_coverage(data, window, freq, observed_unc=None):
    """Fraction of ``window`` that ``data`` covers: the in-window rows where both
    ``observed`` and ``temperature`` are finite, over the number of ``freq``
    steps from start to end.

    ``window`` is ``(start, end)``, inclusive at both ends. On the ``"D"`` grid
    it is every local day from ``start``'s through ``end``'s. ``data.df`` must
    have a ``temperature`` column and sit on the ``freq`` grid (local midnights
    for ``"D"``) with no duplicate rows; otherwise the result can pass 1. A
    frame without an ``observed`` column covers nothing.
    ``observed_unc``, when given, is a Series on ``data.df``'s index, and a row
    counts only where it is finite too.
    """
    start, end = window

    if freq == "D":
        steps = local_days(start, end)
        start = steps[0]
    else:
        steps = pd.date_range(start, end, freq=freq)

    n_steps = len(steps)
    df = data.df
    if "observed" not in df.columns:
        return 0.0

    in_window = (df.index >= start) & (df.index <= end)
    observed = df.loc[in_window, "observed"].to_numpy(dtype=float)
    temperature = df.loc[in_window, "temperature"].to_numpy(dtype=float)
    finite = np.isfinite(observed) & np.isfinite(temperature)

    if observed_unc is not None:
        finite &= np.isfinite(observed_unc.to_numpy(dtype=float)[in_window])

    coverage = float(finite.sum()) / n_steps

    return coverage


def _on_local_days(data):
    """A meter's daily or billing ``data`` with each row, and each billing read
    start, at its local midnight: ``data`` itself when its rows are there
    already, else a shallow copy, so ``data`` is not changed.

    eemeter's billing data holds two rows on one local day when a meter's
    temperature starts at another time of day than its reads. Such a day keeps
    the first row whose ``observed`` is not NaN, or its first row when none is,
    with each value that row lacks taken from the other."""
    frame = data.df
    days = local_midnights(frame.index)
    if days.equals(frame.index):
        return data

    missing = frame["observed"].isna().to_numpy()
    order = np.lexsort((missing, days.asi8))
    ordered = frame.iloc[order]
    ordered.index = days[order].rename(frame.index.name)
    frame = ordered.groupby(level=0).first()

    on_days = copy.copy(data)
    on_days._df = frame
    if isinstance(data, (BillingBaselineData, BillingReportingData)):
        on_days._read_starts = local_midnights(data.read_starts)

    return on_days


def _stored_observed_unc(meter_id, observed_unc, model_frequency, tz):
    """Meter ``meter_id``'s ``observed_unc`` as ``PopulationData`` holds it: ``None``
    when it carries none (``None``, a NaN scalar, or a Series with no finite
    value), a float, or a float64 Series converted to ``tz``. A daily or
    billing Series has each row moved to its local midnight.

    Raises:
        TypeError or ValueError: ``observed_unc`` is neither a number nor a
            numeric Series.
        ValueError: A scalar is infinite or negative; or a Series with a
            finite value is not on a unique tz-aware ``DatetimeIndex`` on the
            meter's grid: on the hour for hourly, one row per local day for
            daily and billing.
    """
    if observed_unc is None:
        return None

    if not isinstance(observed_unc, pd.Series):
        value = float(observed_unc)

        if np.isnan(value):
            return None

        if not np.isfinite(value) or value < 0:
            raise ValueError(
                f"Meter {meter_id}: a scalar observed_unc must be finite and non-negative; "
                f"got {value}."
            )

        return value

    values = observed_unc.to_numpy(dtype=np.float64)
    if not np.isfinite(values).any():
        return None

    index = observed_unc.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError(
            f"Meter {meter_id}: an observed_unc Series needs a tz-aware DatetimeIndex."
        )

    if not index.is_unique:
        raise ValueError(f"Meter {meter_id}: the observed_unc Series index repeats a time.")

    local = index.tz_convert(tz)

    if model_frequency == "hourly":
        wall = local.tz_localize(None)
        on_grid = bool((wall == wall.floor("h")).all())
    else:
        local = local_midnights(local)
        on_grid = local.is_unique

    if not on_grid:
        raise ValueError(
            f"Meter {meter_id}: the observed_unc Series is not on the meter's "
            f"{model_frequency} grid."
        )

    stored = pd.Series(values, index=local)

    return stored


def uses_daily_totals(model_frequency, treatment_model_frequency):
    daily_totals_used = model_frequency == "hourly" and treatment_model_frequency in (
        "daily",
        "billing",
    )

    return daily_totals_used


def pool_coverage_window(window, treatment, pool):
    """The coverage window for a meter of ``pool``, given the tz-aware inclusive
    ``window`` that judges ``treatment``. Both ``treatment`` and ``pool`` have a
    ``model_frequency``, and the pool is at the treatment's or finer. If the
    pool is summed to local days (``uses_daily_totals``), the window runs to the
    last pool step of its final local day, because the daily sum takes that
    whole day."""
    if not uses_daily_totals(pool.model_frequency, treatment.model_frequency):
        return window

    start, end = window
    end = next_local_midnight(end) - pd.tseries.frequencies.to_offset(
        COVERAGE_FREQ[pool.model_frequency]
    )
    pool_window = (start, end)

    return pool_window


def _daily_values(values, required_columns, baseline):
    """Hourly ``values`` (tz-aware index) as one row per local calendar day,
    labelled at local midnight. Each column is its mean over the day's usable
    hours times the day's hour count (23, 24 or 25), so a partial day becomes
    a full-day total. A day with no usable hour is NaN.

    An hour is usable when every column in ``required_columns`` is finite and
    no ``interpolated_*`` column of ``baseline`` (the meter's baseline data
    frame) flags it. All columns use the same usable hours."""
    flag_columns = [column for column in baseline.columns if column.startswith("interpolated_")]
    interpolated = baseline[flag_columns].eq(True).any(axis=1)
    interpolated = interpolated.reindex(values.index, fill_value=False).to_numpy()
    finite = np.isfinite(values[required_columns].to_numpy(dtype=float)).all(axis=1)

    usable_values = values.copy()
    usable_values.loc[~(finite & ~interpolated)] = np.nan
    daily = usable_values.resample("D").mean()

    # Hours are counted on an elapsed-hour range, because adding a calendar day
    # to a label raises where DST skips or repeats local midnight. The range
    # runs past the last day, so all of that day's hours are counted.
    day_starts = daily.index
    hours = pd.date_range(day_starts[0], day_starts[-1] + pd.Timedelta(hours=49), freq="h")
    hours_per_day = pd.Series(hours.tz_localize(None).normalize()).value_counts()
    day_hours = hours_per_day.reindex(day_starts.tz_localize(None).normalize())
    daily = daily.mul(day_hours.to_numpy(), axis=0)

    return daily


def present_rows(frame):
    """Bool array over ``frame``'s rows: True where ``observed``, ``modeled``
    and ``modeled_unc`` are all finite."""
    values = frame[["observed", "modeled", "modeled_unc"]].to_numpy(dtype=np.float64)
    present = np.isfinite(values).all(axis=1)

    return present


def _period_codes(times, starts, ends):
    codes = np.searchsorted(starts, times, side="right") - 1
    inside = (codes >= 0) & (times < ends[np.clip(codes, 0, None)])
    codes = np.where(inside, codes, -1)

    return codes


def _restrict_to_days(codes, index, days):
    row_days = local_midnights(index).as_unit("ns").asi8
    restricted = np.where(np.isin(row_days, days), codes, -1)

    return restricted


class PeriodTotals(NamedTuple):
    observed: np.ndarray
    modeled: np.ndarray
    modeled_unc: np.ndarray
    observed_unc: np.ndarray
    scale: np.ndarray


def _period_sums(frame, codes, n_periods):
    """``frame``'s present rows summed per period: ``(observed, modeled,
    modeled_unc, observed_unc, present count)``. The uncertainties combine in
    quadrature, which treats the errors of different rows as independent, so it
    understates the band when one model's errors in adjacent rows are
    correlated."""
    present = present_rows(frame) & (codes >= 0)
    period = codes[present]

    def total(values):
        values = np.asarray(values, dtype=np.float64)[present]

        return np.bincount(period, weights=values, minlength=n_periods)

    observed = total(frame["observed"])
    modeled = total(frame["modeled"])
    modeled_unc = np.sqrt(total(frame["modeled_unc"].to_numpy(dtype=np.float64) ** 2))
    observed_unc = np.sqrt(total(frame["observed_unc"].to_numpy(dtype=np.float64) ** 2))
    count = np.bincount(period, minlength=n_periods).astype(np.float64)

    return observed, modeled, modeled_unc, observed_unc, count


def _coverage_scale(present, expected, min_interval_coverage):
    """``expected / present`` per period, NaN where ``present`` covers less
    than ``min_interval_coverage`` of ``expected`` or nothing is expected."""
    with np.errstate(divide="ignore", invalid="ignore"):
        coverage = present / expected
        scale = np.where(coverage >= min_interval_coverage, expected / present, np.nan)

    return scale


def _scaled(sums, scale, read_observed_unc):
    """``PeriodTotals`` of ``_period_sums``' ``sums`` scaled by ``scale``. Each
    uncertainty scales linearly, because the total is ``scale`` times the
    present rows' sum. ``read_observed_unc``, when given, replaces the observed
    uncertainty, unscaled, at every period kept."""
    observed, modeled, modeled_unc, observed_unc, _ = sums
    observed_unc = observed_unc * scale

    if read_observed_unc is not None:
        observed_unc = np.where(np.isfinite(scale), read_observed_unc, np.nan)

    totals = PeriodTotals(
        observed * scale, modeled * scale, modeled_unc * scale, observed_unc, scale
    )

    return totals


def _period_ledger(meter_id, scale, judged, min_interval_coverage):
    ledger = empty_ledger()
    n_judged = int(judged.sum())
    n_voided = int((judged & ~np.isfinite(scale)).sum())
    n_scaled_up = int((judged & (scale > 1.0)).sum())

    if n_voided:
        ledger = append(
            ledger,
            [meter_id],
            "correction",
            "reporting_data",
            "period totals voided below min_interval_coverage",
            severity="advisory",
            excluded=False,
            detail=f"{n_voided} of {n_judged} periods below min_interval_coverage "
            f"{min_interval_coverage}",
        )

    if n_scaled_up:
        ledger = append(
            ledger,
            [meter_id],
            "correction",
            "reporting_data",
            "period totals scaled up for missing rows",
            severity="advisory",
            excluded=False,
            detail=f"{n_scaled_up} of {n_judged} periods scaled by expected over present rows",
        )

    return ledger


class ModelFacts(NamedTuple):
    model_frequency: str
    tz: str
    disqualification: list
    uses_ghi: bool


def _check_types(baseline, reporting, facts, model_frequency, is_electricity_data):
    for meter_id, fact in facts.items():
        if fact.model_frequency != model_frequency:
            raise TypeError(
                f"Meter {meter_id}: model type does not match population model frequency "
                f"{model_frequency!r}."
            )

        data = baseline[meter_id]

        if data is None:
            if is_electricity_data is None:
                raise ValueError(f"Meter {meter_id}: baseline_data is required.")

        elif not isinstance(data, BASELINE_TYPES[model_frequency]):
            raise TypeError(
                f"Meter {meter_id}: baseline_data must be "
                f"{BASELINE_TYPES[model_frequency].__name__}."
            )

        data = reporting[meter_id]
        reporting_cls = _REPORTING_TYPES[model_frequency]

        if data is not None and not isinstance(data, reporting_cls):
            raise TypeError(f"Meter {meter_id}: reporting_data must be {reporting_cls.__name__}.")


def _check_meters(baseline, reporting, facts, is_electricity_data):
    timezones = set()
    electricity_flags = set()
    ghi_flags = set()

    for meter_id, fact in facts.items():
        data = baseline[meter_id]

        if data is None:
            electricity_flags.add(bool(is_electricity_data))

        else:
            if fact.tz != str(data.tz):
                raise ValueError(
                    f"Meter {meter_id}: model timezone {fact.tz} does not match baseline data "
                    f"timezone {data.tz}."
                )

            electricity_flags.add(bool(data.is_electricity_data))

        data = reporting[meter_id]

        if data is not None and str(data.tz) != fact.tz:
            raise ValueError(
                f"Meter {meter_id}: reporting data timezone {data.tz} does not match model "
                f"timezone {fact.tz}."
            )

        timezones.add(fact.tz)
        ghi_flags.add(fact.uses_ghi)

    if len(timezones) != 1:
        raise ValueError(f"All meters must share one timezone; found {sorted(timezones)}.")

    if len(electricity_flags) != 1:
        raise ValueError(
            "All meters must share one is_electricity_data flag; "
            f"found {sorted(electricity_flags)}."
        )

    # Solar and non-solar meters behave differently and are not corrected together.
    if len(ghi_flags) > 1:
        raise ValueError("Population mixes solar (using ghi) and non-solar meters.")

    tz = timezones.pop()
    is_electricity_data = electricity_flags.pop()

    return tz, is_electricity_data


class PopulationData:
    """A population's meters' baseline and reporting data, each an eemeter data
    object or ``None``, checked once when built and not changed afterwards.
    Meter ids are strings.

    A daily or billing row is its whole local calendar day, whatever time of day
    it is given at. The data, billing ``read_starts`` and ``observed_unc`` Series
    are put on local midnights when built (``_on_local_days``), so the held data
    is a shallow copy, not the caller's object. A data object already on local
    midnights, or hourly, is held by reference.

    A meter is dropped when a row of ``disqualification_ledger`` excludes it;
    ``ids`` are the meters kept, in input order. The type checks run on every
    meter; the timezone, ``is_electricity_data``, solar and ``observed_unc``
    checks run on the kept meters only.

    A meter's ``observed_unc`` bears only on its reporting rows. A scalar applies
    to every row. A Series with a finite value at a row of the reporting data
    is read like ``observed``: a reporting row it lacks or holds NaN at is
    missing, for reporting coverage and wherever ``correction_frame``'s rows
    are summed. A meter with neither reads 0.

    Args:
        baseline: ``{id: BaselineData or None}``.
        reporting: ``{id: ReportingData or None}`` over the same ids.
        observed_unc: ``{id: observed_unc}`` over the same ids, each ``None``,
            a scalar in the meter's energy unit per original row (an hour, a
            day or a billing read), or a Series of per-row values (per day for
            billing, each read as its local day).
        facts: ``{id: ModelFacts}`` over the same ids, in the meters' order.
        model_frequency: The population's model frequency.
        is_electricity_data: The ``is_electricity_data`` flag of a meter without
            baseline data; ``None`` requires baseline data of every meter. A
            meter with baseline data takes the data's flag.
        ignore_disqualification: Disqualification rows keep their meters,
            reporting disqualification at correction included.
        disqualification_ledger: The disqualification rows of these meters,
            empty on a reload, held as ``ledger``.

    Raises:
        TypeError: A model's frequency is not ``model_frequency``, a data object
            is not that frequency's data class, or a kept meter's
            ``observed_unc`` is neither a number nor a Series.
        ValueError: A meter has neither baseline data nor
            ``is_electricity_data``; a meter's model and data timezones differ;
            the kept meters disagree on timezone, ``is_electricity_data`` or
            solar; every meter is dropped; or a kept meter's ``observed_unc`` is
            invalid, as ``_stored_observed_unc`` describes.
    """

    def __init__(
        self,
        baseline,
        reporting,
        observed_unc,
        facts,
        model_frequency,
        is_electricity_data,
        ignore_disqualification,
        disqualification_ledger,
    ):
        _check_types(baseline, reporting, facts, model_frequency, is_electricity_data)
        self.ids = kept_ids(list(facts), disqualification_ledger)

        if not self.ids:
            raise ValueError(
                f"No meter remains: every meter left is disqualified ({list(facts)}); "
                "ignore_disqualification=True keeps them."
            )

        # Only the kept meters go through these checks, so a dropped meter cannot
        # fail them.
        kept_facts = {meter_id: facts[meter_id] for meter_id in self.ids}
        self.tz, self.is_electricity_data = _check_meters(
            baseline, reporting, kept_facts, is_electricity_data
        )
        self.observed_unc = {
            meter_id: _stored_observed_unc(
                meter_id, observed_unc[meter_id], model_frequency, self.tz
            )
            for meter_id in self.ids
        }
        self.model_frequency = model_frequency
        self.ignore_disqualification = ignore_disqualification
        self.ledger = disqualification_ledger
        self._baseline = self._held(baseline)
        self._reporting = self._held(reporting)

    def _held(self, data_by_id):
        held = {}

        for meter_id in self.ids:
            data = data_by_id[meter_id]
            if data is not None and self.model_frequency != "hourly":
                data = _on_local_days(data)

            held[meter_id] = data

        return held

    def baseline_data(self, meter_id):
        """Meter ``meter_id``'s baseline data object, or ``None`` when it has none."""
        return self._baseline[meter_id]

    def reporting_data(self, meter_id):
        """Meter ``meter_id``'s reporting data object, or ``None`` when it has none."""
        return self._reporting[meter_id]

    def missing_baseline_ledger(self, ids):
        """One selection-stage ``baseline_data`` row, ``infeasible`` and
        excluding, per id of ``ids`` whose meter carries no baseline data, in
        order."""
        without = [meter_id for meter_id in ids if self._baseline[meter_id] is None]
        ledger = append(
            empty_ledger(),
            without,
            "selection",
            "baseline_data",
            "no baseline data attached",
            severity="infeasible",
            excluded=True,
        )

        return ledger

    def baseline_coverage(self, ids, window, min_baseline_coverage):
        """Each meter's ``window_coverage`` of ``window``, and the ledger of the
        meters below ``min_baseline_coverage``.

        Args:
            ids: Meter ids, each carrying baseline data.
            window: Tz-aware ``(start, end)``, inclusive.
            min_baseline_coverage: Coverage floor, a fraction in [0, 1].

        Returns:
            ``({id: coverage}, ledger)``: one selection-stage
            ``baseline_coverage`` row, ``disqualified`` and excluding, per meter
            whose coverage is below ``min_baseline_coverage``.
        """
        freq = COVERAGE_FREQ[self.model_frequency]
        coverage = {
            meter_id: window_coverage(self._baseline[meter_id], window, freq) for meter_id in ids
        }
        ledger = empty_ledger()

        for meter_id, value in coverage.items():
            if value >= min_baseline_coverage:
                continue

            ledger = append(
                ledger,
                [meter_id],
                "selection",
                "baseline_coverage",
                "baseline coverage below minimum over the group window",
                severity="disqualified",
                excluded=True,
                detail=f"baseline coverage {value:.4f} < min_baseline_coverage "
                f"{min_baseline_coverage}",
            )

        return coverage, ledger

    def loadshape_set(
        self,
        ids,
        loadshape_type,
        settings,
        treatment_model_frequency,
        predictions=None,
        features=None,
    ):
        """The ``Data`` of the ``ids`` meters' baselines: observed data on the
        ``"observed"`` loadshape type, ``predictions`` otherwise. Each meter's
        times are its local wall times, so ``Data`` bins on local time. On the
        ``"error"`` loadshape type a time whose modeled value is zero is NaN in
        both columns.

        Args:
            ids: Meter ids, each carrying baseline data.
            loadshape_type: ``"observed"``, ``"modeled"`` or ``"error"``.
            settings: ``Data_Settings``; only its ``CALLER_DATA_SETTINGS_FIELDS``
                are read.
            treatment_model_frequency: Model frequency of the treatment. If it is
                ``"daily"`` or ``"billing"`` and these meters are hourly, each
                meter's hours become daily totals (see ``_daily_values``) before
                the loadshapes are built.
            predictions: ``{id: baseline prediction frame}`` over ``ids``, each
                with ``observed`` and ``modeled`` columns on a tz-aware index;
                required on the ``"modeled"`` and ``"error"`` types only. The
                frames are not changed.
            features: Stratification features indexed by meter id, compared as
                strings; only rows of ``ids`` are kept, and a meter without a
                row is excluded.

        Raises:
            ValueError: ``loadshape_type`` is not a loadshape type, or as
                ``Data.from_time_series``.
        """
        loadshape_type = _const.LoadshapeType(loadshape_type)
        as_daily_totals = uses_daily_totals(self.model_frequency, treatment_model_frequency)
        frames = [
            self._loadshape_frame(meter_id, loadshape_type, as_daily_totals, predictions)
            for meter_id in ids
        ]
        time_series = pd.concat(frames, ignore_index=True)

        features_df = None
        if features is not None:
            features_df = features.rename_axis("id").reset_index()
            features_df["id"] = features_df["id"].astype(str)
            features_df = features_df[features_df["id"].isin(ids)]

        caller_settings = settings.model_dump(include=CALLER_DATA_SETTINGS_FIELDS)
        data_settings = Data_Settings(**caller_settings, loadshape_type=loadshape_type)
        data = Data.from_time_series(time_series, data_settings, features_df=features_df)

        return data

    def _loadshape_frame(self, meter_id, loadshape_type, as_daily_totals, predictions):
        baseline = None
        if loadshape_type == _const.LoadshapeType.OBSERVED or as_daily_totals:
            baseline = self._baseline[meter_id].df

        if loadshape_type == _const.LoadshapeType.OBSERVED:
            values = baseline[["observed"]]
            required_columns = ["observed"]
        elif loadshape_type == _const.LoadshapeType.ERROR:
            values = predictions[meter_id][["observed", "modeled"]]
            required_columns = ["observed", "modeled"]
        else:
            values = predictions[meter_id][["observed", "modeled"]]
            required_columns = ["modeled"]

        if as_daily_totals:
            values = _daily_values(values, required_columns, baseline)

        columns = {column: values[column].to_numpy().copy() for column in values.columns}

        # The error loadshape divides by modeled, so a zero modeled value is NaN.
        if loadshape_type == _const.LoadshapeType.ERROR:
            zero_modeled = columns["modeled"] == 0
            columns["observed"][zero_modeled] = np.nan
            columns["modeled"][zero_modeled] = np.nan

        local_times = values.index.tz_convert(self.tz).tz_localize(None)
        frame = pd.DataFrame({"id": meter_id, "datetime": local_times, **columns})

        return frame

    def shared_baseline_span(self, ids):
        """``(latest start, earliest end)`` over the ``ids`` that carry
        baseline data, or ``None`` when none do. Start is after end when two
        baselines do not overlap.

        Raises:
            KeyError: An id is not held.
        """
        starts = []
        ends = []

        for meter_id in ids:
            data = self._baseline[meter_id]
            if data is None:
                continue

            index = data.df.index
            starts.append(index.min())
            ends.append(index.max())

        if not starts:
            return None

        span = (max(starts), min(ends))

        return span

    def reporting_ledger(self, ids, window, min_reporting_coverage, missing_origin):
        """Correction-stage rows for the reporting data of the ``ids`` meters,
        every check run on every meter, in meter order:

        - no reporting data: a ``missing_origin`` row, ``infeasible`` and
          excluding;
        - one ``reporting_data`` row, ``disqualified``, per distinct warning of
          the reporting data's disqualification except
          ``OFFCYCLE_READS_WARNING``; it excludes its meter unless
          ``ignore_disqualification`` is set;
        - a ``reporting_coverage`` row, ``disqualified`` and excluding, when
          ``window_coverage`` of ``window`` is below ``min_reporting_coverage``;
          a row counts only where an ``observed_unc`` Series with a finite
          reporting value is finite too.

        Args:
            ids: Meter ids, each held.
            window: Tz-aware ``(start, end)``, inclusive: the treatment meter's
                reporting span, on this population's grid.
            min_reporting_coverage: Coverage floor, a fraction in [0, 1].
            missing_origin: The origin of a missing-reporting-data row.
        """
        freq = COVERAGE_FREQ[self.model_frequency]
        ledger = empty_ledger()

        for meter_id in ids:
            data = self._reporting[meter_id]

            if data is None:
                ledger = append(
                    ledger,
                    [meter_id],
                    "correction",
                    missing_origin,
                    "missing reporting data",
                    severity="infeasible",
                    excluded=True,
                )
                continue

            warnings = [
                warning
                for warning in data.disqualification
                if warning.qualified_name != OFFCYCLE_READS_WARNING
            ]
            for detail in distinct_details(warnings):
                ledger = append(
                    ledger,
                    [meter_id],
                    "correction",
                    "reporting_data",
                    "reporting data disqualified",
                    severity="disqualified",
                    excluded=not self.ignore_disqualification,
                    detail=detail,
                )

            coverage = window_coverage(data, window, freq, self._reporting_unc(meter_id))
            if coverage < min_reporting_coverage:
                ledger = append(
                    ledger,
                    [meter_id],
                    "correction",
                    "reporting_coverage",
                    "reporting coverage below minimum over the treatment meter's reporting span",
                    severity="disqualified",
                    excluded=True,
                    detail=f"reporting span coverage {coverage:.4f} < {min_reporting_coverage}",
                )

        return ledger

    def _reporting_unc(self, meter_id):
        """Meter ``meter_id``'s ``observed_unc`` Series on its reporting data's index
        when it holds a finite value at one of those rows, else ``None``."""
        unc = self.observed_unc[meter_id]
        data = self._reporting[meter_id]

        if not isinstance(unc, pd.Series) or data is None:
            return None

        values = unc.reindex(data.df.index)
        if not np.isfinite(values.to_numpy()).any():
            return None

        return values

    def correction_frame(self, meter_id, frame):
        """A copy of meter ``meter_id``'s reporting prediction ``frame`` with an
        ``observed_unc`` column: its scalar at every row, its Series read at each
        row when the Series has a finite reporting value, else 0. Where such a
        Series lacks a row or holds NaN, the row's ``observed`` and
        ``observed_unc`` are NaN, so the row is missing wherever it is summed.

        Args:
            meter_id: A held meter id.
            frame: ``observed``, ``modeled`` and ``modeled_unc`` on the
                meter's tz-aware reporting index; not changed.
        """
        unc = self.observed_unc[meter_id]
        series = self._reporting_unc(meter_id)
        rows = frame.copy()

        if series is not None:
            observed_unc = series.reindex(frame.index).to_numpy(dtype=np.float64)
            missing = ~np.isfinite(observed_unc)
            values = np.where(missing, np.nan, observed_unc)
            observed = rows["observed"].to_numpy(dtype=np.float64)
            rows["observed"] = np.where(missing, np.nan, observed)
        elif isinstance(unc, float):
            values = np.full(len(rows), unc)
        else:
            values = np.zeros(len(rows))

        rows["observed_unc"] = values

        return rows

    def read_observed_unc(self, meter_id):
        """The observed uncertainty that applies once per billing read: meter
        ``meter_id``'s scalar ``observed_unc`` when the meters are billing, else
        ``None``."""
        unc = self.observed_unc[meter_id]

        if self.model_frequency != "billing" or not isinstance(unc, float):
            return None

        return unc

    def _expected_row_counts(self, bounds, days=None):
        """Rows of this population's grid in each period of ``bounds``, counted
        on local time so a daylight-saving day holds 23 or 25 hours; only rows
        on ``days`` (int64 nanosecond local midnights) when given."""
        starts, ends = bounds
        first = pd.Timestamp(starts[0], tz="UTC").tz_convert(self.tz)
        last = pd.Timestamp(ends[-1], tz="UTC").tz_convert(self.tz)
        freq = COVERAGE_FREQ[self.model_frequency]

        if freq == "D":
            grid = local_days(first, last)
        else:
            grid = pd.date_range(first, last, freq=freq, inclusive="left")

        codes = _period_codes(grid.as_unit("ns").asi8, starts, ends)

        if days is not None:
            codes = _restrict_to_days(codes, grid, days)

        expected = np.bincount(codes[codes >= 0], minlength=len(starts)).astype(np.float64)

        return expected

    def _totals_and_ledger(
        self, meter_id, frame, bounds, extra_scale, min_interval_coverage, days=None
    ):
        """The steps ``period_totals`` and ``matched_period_totals`` share. The
        coverage rule is judged on the rows of ``days`` (every row when ``None``),
        and the totals are scaled by the meter's own factor times
        ``extra_scale``. A period whose ``extra_scale`` is NaN is NaN and is left
        out of the ledger."""
        codes = _period_codes(frame.index.as_unit("ns").asi8, *bounds)

        if days is not None:
            codes = _restrict_to_days(codes, frame.index, days)

        sums = _period_sums(frame, codes, len(extra_scale))
        expected = self._expected_row_counts(bounds, days)
        own_scale = _coverage_scale(sums[-1], expected, min_interval_coverage)
        totals = _scaled(sums, own_scale * extra_scale, self.read_observed_unc(meter_id))
        judged = np.isfinite(extra_scale)
        ledger = _period_ledger(meter_id, own_scale, judged, min_interval_coverage)

        return totals, ledger

    def period_totals(self, meter_id, frame, bounds, min_interval_coverage):
        """Meter ``meter_id``'s totals over each period of ``bounds``.

        A row is present when its ``observed``, ``modeled`` and ``modeled_unc``
        are all finite. A period whose present rows cover at least
        ``min_interval_coverage`` of its expected rows (this population's grid
        over the period on local time) gets its sums and uncertainties scaled
        by f = expected / present. Below that floor the period is voided (NaN).
        The scaling assumes the missing rows match the present rows' mean, and
        no uncertainty covers that assumption.

        Args:
            meter_id: The meter's id.
            frame: The meter's rows, ``observed``, ``modeled``,
                ``modeled_unc`` and per-row ``observed_unc`` (finite at every
                present row) on a tz-aware index. When
                ``read_observed_unc(meter_id)`` is not ``None``, it is each period's
                observed uncertainty, unscaled, in place of the per-row values.
            bounds: ``(starts, ends)``, int64 nanosecond arrays, each period
                ``[start, end)``, sorted and not overlapping.
            min_interval_coverage: Fraction in (0, 1].

        Returns:
            ``(PeriodTotals, ledger)``. ``PeriodTotals.scale`` is f, NaN where
            voided. The ledger rows are advisory and exclude no meter.
        """
        no_extra_scale = np.ones(len(bounds[0]))
        totals, ledger = self._totals_and_ledger(
            meter_id, frame, bounds, no_extra_scale, min_interval_coverage
        )

        return totals, ledger

    def matched_period_totals(
        self, meter_id, frame, bounds, matched_days, read_scale, min_interval_coverage
    ):
        """Meter ``meter_id``'s totals over each billing read of ``bounds``, summed
        over the ``matched_days`` only, so the treatment meter's missing days
        never count against this meter.

        Inside the matched days the period rule of ``period_totals`` applies
        with this meter's own factor. The total is then scaled from the matched
        days to the whole read by ``read_scale``, compounding the two factors.
        A read whose ``read_scale`` is NaN is NaN and recorded in no ledger row.

        Args:
            matched_days: int64 nanosecond local midnights of the days the
                treatment meter's rows are present.
            read_scale: Per read, read days over matched days, NaN where the
                treatment meter's read is voided.

        The other arguments are as ``period_totals``'s.

        Returns:
            ``(PeriodTotals, ledger)`` as ``period_totals``, ``scale`` the
            compounded factor.
        """
        totals, ledger = self._totals_and_ledger(
            meter_id, frame, bounds, read_scale, min_interval_coverage, matched_days
        )

        return totals, ledger

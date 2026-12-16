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

from __future__ import annotations

import calendar
import json
from enum import Enum
from io import StringIO

import numpy as np
import pandas as pd

from opendsm.common.const import default_season_def
from opendsm.comparison_groups.common.local_time import local_days



SCHEMA_VERSION = 1

_OUTPUT_COLUMNS = [
    "id",
    "period",
    "observed",
    "corrected",
    "savings",
    "savings_unc",
    "savings_fraction",
    "coverage",
]


class SavingsAggregation(str, Enum):
    """Periods ``compute_savings`` sums over: each native timestep, month, season,
    year, or the whole window."""

    NATIVE = "native"
    MONTHLY = "monthly"
    SEASONAL = "seasonal"
    ANNUAL = "annual"
    TOTAL = "total"


def _season_years(datetime, season_def):
    """The year each row's season is labelled by: its calendar year, except that
    a season running across New Year (December and January share it) takes the
    year it ends in, so its months from the start of that run through December
    count toward the next year."""
    years = datetime.dt.year
    months = list(calendar.month_name)[1:]
    december_season = season_def["December"]

    if season_def["January"] != december_season:
        return years

    run = []
    for name in reversed(months):
        if season_def[name] != december_season:
            break
        run.append(name)

    if len(run) == len(months):
        return years

    shifted = years + datetime.dt.month_name().isin(run).astype(int)

    return shifted


def _period_labels(datetime, aggregation, season_def):
    if aggregation == SavingsAggregation.NATIVE:
        labels = datetime
    elif aggregation == SavingsAggregation.MONTHLY:
        labels = datetime.dt.strftime("%Y-%m")
    elif aggregation == SavingsAggregation.SEASONAL:
        season = datetime.dt.month_name().map(season_def)
        labels = _season_years(datetime, season_def).astype(str) + "-" + season
    elif aggregation == SavingsAggregation.ANNUAL:
        labels = datetime.dt.year.astype(str)
    elif aggregation == SavingsAggregation.TOTAL:
        labels = pd.Series("total", index=datetime.index)
    else:
        raise ValueError(f"unsupported aggregation {aggregation!r}.")

    return labels


def _expand_read_periods(native, read_periods, aggregation, season_def):
    """Spread each billing read period's totals uniformly over its calendar
    days, labelled with their ``aggregation`` period, so calendar rollups sum
    whole days into each period.

    A read is one measurement, so its error is shared by its days: the days of
    one read add their standard deviations linearly, and reads add variances. A
    period holding ``k`` of a read's ``n`` days takes ``(k / n) ** 2`` of the
    read's variance, which each of those days carries as ``k / n ** 2`` of it;
    a period holding a whole read takes its full variance. Coverage is measured
    at day grain: every expanded day inherits its read's finite flag.
    """
    period_ends = dict(read_periods)
    frames = []

    for row in native.itertuples(index=False):
        start = row.datetime

        if start not in period_ends:
            raise ValueError(f"no read period starts at {start}.")

        days = local_days(start, period_ends[start])
        n = len(days)

        frame = pd.DataFrame(
            {
                "id": row.id,
                "datetime": days,
                "observed": row.observed / n,
                "corrected": row.corrected / n,
                "savings": row.savings / n,
                "savings_var": row.savings_var,
                "finite": row.finite,
                "read": start,
                "read_days": n,
            }
        )
        frames.append(frame)

    if not frames:
        return native.assign(period=_period_labels(native["datetime"], aggregation, season_def))

    expanded = pd.concat(frames, ignore_index=True)
    expanded["period"] = _period_labels(expanded["datetime"], aggregation, season_def)
    read_days_in_period = expanded.groupby(["id", "read", "period"])["datetime"].transform("size")
    expanded["savings_var"] = (
        expanded["savings_var"] * read_days_in_period / expanded["read_days"] ** 2
    )
    expanded = expanded.drop(columns=["read", "read_days"])

    return expanded


def _aggregate(native):
    """Roll native meter-timesteps up to ``(id, period)``; a covered timestep
    whose uncertainty is non-finite makes its period's ``savings_unc`` NaN."""
    masked = ["masked_observed", "masked_corrected", "masked_savings", "masked_savings_var"]
    rows = native.astype({column: np.float64 for column in masked})
    grouped = rows.groupby(["id", "period"], sort=True)
    agg = grouped.agg(
        observed=("masked_observed", "sum"),
        corrected=("masked_corrected", "sum"),
        savings=("masked_savings", "sum"),
        # pandas' "sum" skips NaN.
        savings_var=("masked_savings_var", lambda s: s.to_numpy().sum()),
        coverage=("finite", "mean"),
    ).reset_index()

    no_coverage = agg["coverage"].to_numpy(dtype=np.float64) == 0.0
    agg.loc[no_coverage, ["observed", "corrected", "savings", "savings_var"]] = np.nan

    agg["savings_unc"] = np.sqrt(agg["savings_var"].to_numpy(dtype=np.float64))
    agg = agg.drop(columns=["savings_var"])

    denom = agg["corrected"].to_numpy(dtype=np.float64)
    fraction = np.full(len(agg), np.nan)
    np.divide(agg["savings"].to_numpy(dtype=np.float64), denom, out=fraction, where=denom != 0.0)
    agg["savings_fraction"] = fraction
    savings = agg[_OUTPUT_COLUMNS]

    return savings


def compute_savings(correction, aggregation="native", season_def=None):
    """Avoided energy and its uncertainty for one treatment meter, from a
    ``CorrectionResult``.

    Per meter-timestep: ``savings = corrected - observed``; ``savings_unc`` is
    ``corrected_unc`` combined in quadrature with the ``observed_unc`` column
    of ``correction.corrected``, the treatment meter's observed uncertainty as
    its population reads it.
    ``savings_fraction`` is each period's ``savings / corrected`` (NaN where
    corrected is 0).

    Every energy column is a sum over its ``period``, never an average. Native
    rows are the correction's timesteps, so a billing treatment's are its read
    periods. Calendar rollups (monthly and coarser) of a billing meter spread
    each read period's totals uniformly over its calendar days and sum whole
    days into each ``period``: exact for a read that lands inside one
    ``period``, pro-rated by day count for a read that straddles a boundary (an
    approximation).
    Rollups of hourly and daily meters group native rows directly.

    Time roll-up sums float64; uncertainty aggregates in quadrature across
    timesteps and across billing reads (variance sums, then a single final
    square root).

    Args:
        correction: ``CorrectionResult`` to compute savings from.
        aggregation: ``"native" | "monthly" | "seasonal" | "annual" | "total"``.
        season_def: month-name to season-label mapping over all twelve months,
            read only by the seasonal aggregation; defaults to
            ``opendsm.common.const.default_season_def``. A seasonal label is
            ``"<year>-<season>"``, the year a season running across New Year
            ends in (November 2024 to February 2025 is ``"2025-winter"``).

    Returns:
        ``SavingsResult`` with a ``savings`` frame for this meter.

    Raises:
        ValueError: ``aggregation`` is not a ``SavingsAggregation`` value, or it
            is seasonal and ``season_def`` lacks a month.
    """
    aggregation = SavingsAggregation(aggregation)

    if season_def is None:
        season_def = default_season_def

    if aggregation == SavingsAggregation.SEASONAL:
        missing_months = [month for month in calendar.month_name[1:] if month not in season_def]

        if missing_months:
            raise ValueError(f"season_def has no season for {missing_months}.")

    native = correction.corrected[
        ["id", "datetime", "observed", "corrected", "corrected_unc", "observed_unc"]
    ].copy()
    native["datetime"] = native["datetime"].dt.as_unit("ns")

    native["savings"] = native["corrected"] - native["observed"]
    native["savings_var"] = native["corrected_unc"] ** 2 + native["observed_unc"] ** 2
    corrected_values = native["corrected"].to_numpy(dtype=np.float64)
    observed_values = native["observed"].to_numpy(dtype=np.float64)
    native["finite"] = np.isfinite(corrected_values) & np.isfinite(observed_values)

    calendar_rollup = aggregation != SavingsAggregation.NATIVE

    if correction.model_frequency == "billing" and calendar_rollup:
        rows = _expand_read_periods(native, correction.correction_periods, aggregation, season_def)
    else:
        rows = native
        rows["period"] = _period_labels(rows["datetime"], aggregation, season_def)

    rows["masked_observed"] = np.where(rows["finite"], rows["observed"], 0.0)
    rows["masked_corrected"] = np.where(rows["finite"], rows["corrected"], 0.0)
    rows["masked_savings"] = np.where(rows["finite"], rows["savings"], 0.0)
    rows["masked_savings_var"] = np.where(rows["finite"], rows["savings_var"], 0.0)

    savings = _aggregate(rows)

    result = SavingsResult(
        treatment_id=correction.treatment_id,
        savings=savings,
        aggregation=aggregation.value,
        tz=correction.tz,
    )

    return result


class SavingsResult:
    """Avoided energy for one treatment meter, at ``aggregation`` grain.

    ``treatment_id`` is the treatment meter this result belongs to.

    ``savings`` has columns ``id``, ``period``, ``observed``, ``corrected``,
    ``savings``, ``savings_unc``, ``savings_fraction`` and ``coverage``. ``id``
    is a string. ``period`` is a tz-aware datetime at native aggregation and
    otherwise a label (``"2025-01"``, ``"2025-winter"``, ``"2025"``,
    ``"total"``). The other columns are float64.

    ``coverage`` is the fraction of the period's native timesteps (of its days,
    in a billing meter's calendar rollup) with finite corrected and observed
    values; the others leave every sum, ``savings_unc`` included. Periods with
    zero coverage report NaN rather than a zero built from no data.

    ``savings_unc`` is the quadrature sum of the timesteps' ``corrected_unc``
    and ``observed_unc``, which treats the timesteps' errors as independent. In
    a billing meter's calendar rollup, a read that straddles periods gives each
    one the share of its uncertainty that its days there are of the read's days.
    ``savings_unc`` is not a calibrated (1 - alpha) interval.
    """

    def __init__(self, treatment_id, savings, aggregation, tz):
        self.treatment_id = treatment_id
        self.savings = savings
        self.aggregation = aggregation
        self.tz = tz

    @property
    def tables(self):
        """``{"savings": frame}``, a copy with id as a column, for tabular
        storage."""
        frames = {
            "savings": self.savings.copy(),
        }

        return frames

    def to_json(self):
        """Serialize to JSON.

        Returns:
            A JSON string holding the header and the savings table.
        """
        payload = {
            "header": {
                "schema_version": SCHEMA_VERSION,
                "treatment_id": self.treatment_id,
                "tz": self.tz,
                "aggregation": self.aggregation,
            },
            "savings": self.savings.to_json(orient="table", double_precision=15),
        }

        return json.dumps(payload, allow_nan=False)

    @classmethod
    def from_json(cls, str_data):
        """Rebuild from ``to_json()`` output.

        Args:
            str_data: JSON string written by ``to_json()``.

        Returns:
            The rebuilt ``SavingsResult``.

        Raises:
            ValueError: The payload's ``schema_version`` is not supported.
        """
        payload = json.loads(str_data)
        header = payload["header"]

        if header["schema_version"] != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version {header['schema_version']}; expected {SCHEMA_VERSION}."
            )

        treatment_id = header["treatment_id"]
        tz = header["tz"]
        aggregation = header["aggregation"]
        savings = _frame_from_payload(payload["savings"], tz, aggregation)

        result = cls(
            treatment_id=treatment_id,
            savings=savings,
            aggregation=aggregation,
            tz=tz,
        )

        return result


def _frame_from_payload(payload, tz, aggregation):
    frame = pd.read_json(StringIO(payload), orient="table")
    frame["id"] = frame["id"].astype(str)

    if aggregation == SavingsAggregation.NATIVE.value:
        period = pd.to_datetime(frame["period"], utc=True)
        frame["period"] = period.dt.tz_convert(tz).dt.as_unit("ns")
    else:
        frame["period"] = frame["period"].astype(str)

    return frame

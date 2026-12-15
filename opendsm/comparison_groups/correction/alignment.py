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

"""Alignment of one treatment meter and its comparison group on the treatment's
output rows, with the checks that decide whether the meter can be corrected."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from opendsm.comparison_groups.common.ledger import (
    MeterCorrectionError,
    append,
    empty_ledger,
    excluded_meter_ids,
    extended,
)
from opendsm.comparison_groups.common.local_time import (
    local_midnights,
    next_local_midnight,
)
from opendsm.comparison_groups.population.population_data import (
    uses_daily_totals,
    pool_coverage_window,
    present_rows,
)
from opendsm.eemeter.common.exceptions import EEMeterError



def meter_error(ledger, treatment_id):
    rows = ledger[(ledger["id"] == treatment_id) & ledger["excluded"]]
    reasons = []

    for row in rows.itertuples():
        if row.detail:
            reasons.append(f"{row.reason} ({row.detail})")
        else:
            reasons.append(row.reason)

    message = f"treatment meter {treatment_id} cannot be corrected: {'; '.join(reasons)}"

    return MeterCorrectionError(message, ledger)


def _ns(index):
    i8 = index.as_unit("ns").asi8

    return i8


def native_bounds(index):
    """``(starts, ends)`` of the periods ``index``'s rows open, as int64
    nanoseconds: each ends where the next starts. Of hourly and daily
    treatments only a daily one has a pool summed to local days
    (``uses_daily_totals``), so the last row's period closes at the next local
    midnight, which also holds on 23- and 25-hour DST days."""
    starts = _ns(index)
    tail = next_local_midnight(index[-1]).as_unit("ns").value
    ends = np.append(starts[1:], tail)

    return starts, ends


def periods_from_read_starts(index, read_starts):
    """The read periods a billing meter's read starts open. eemeter spreads a
    read's usage over its daily rows, and each period holds one read's rows.

    Each read opens a period at the daily row of its local calendar day, and
    reads on one day open one. The first row always opens the first period and
    the last row always closes the last, so a read starting after the last row's
    day adds no period. The periods are not checked against the valid read
    length.

    Args:
        index: tz-aware ``DatetimeIndex`` of the meter's daily rows, each at its
            local midnight, one for every day from the first read start's day or
            earlier to the last row's.
        read_starts: The meter's ``read_starts``, a ``DatetimeIndex`` in
            ``index``'s timezone.

    Returns:
        The ordered, non-overlapping ``(start, end)`` periods, both ends
        inclusive rows of ``index``.

    Raises:
        KeyError: A read's day up to the last row's has no row in ``index``.
    """
    days = local_midnights(read_starts)
    starts = {0}

    for day in days[days <= index[-1]]:
        starts.add(index.get_loc(day))

    starts = sorted(starts)
    periods = []

    for i, start in enumerate(starts):
        if i + 1 < len(starts):
            end = starts[i + 1] - 1
        else:
            end = len(index) - 1

        periods.append((index[start], index[end]))

    return periods


def _billing_bounds(periods):
    """``(starts, ends)`` of the inclusive local-day read ``periods``, as int64
    nanoseconds: each read ends at the local midnight after its last day."""
    starts = np.array([start.as_unit("ns").value for start, _ in periods], dtype=np.int64)
    ends = np.array(
        [next_local_midnight(end).as_unit("ns").value for _, end in periods], dtype=np.int64
    )

    return starts, ends


def _align_to_index(arr, row_map, present, n_rows):
    out = np.full((n_rows, arr.shape[1]), np.nan, dtype=np.float64)
    out[present] = arr[row_map[present]]

    return out


def _reporting_span(population, meter_id):
    data = population._data.reporting_data(meter_id)
    if data is None:
        return None

    index = data.df.index
    span = (index.min(), index.max())

    return span


def _pool_members(pool, ids, ledger):
    """The ``ids`` that ``pool`` holds, in order, and ``ledger`` with a
    ``pool_membership`` row for each it does not hold."""
    held = [meter_id for meter_id in ids if pool.meter(meter_id) is not None]
    absent = [meter_id for meter_id in ids if pool.meter(meter_id) is None]
    ledger = append(
        ledger,
        absent,
        "correction",
        "pool_membership",
        "comparison-group member absent from the pool population",
        severity="",
        excluded=True,
    )

    return held, ledger


def _reporting_predictions(population, ids, ledger):
    """The ``ids`` whose reporting prediction succeeds, in order, and ``ledger``
    with a row for each other. Predicting one meter at a time keeps one failed
    model from failing the rest, and fills the prediction cache."""
    predicted = []

    for meter_id in ids:
        try:
            population.prediction_frames("reporting", ids=[meter_id])
        except (EEMeterError, ValueError) as exc:
            ledger = append(
                ledger,
                [meter_id],
                "correction",
                "model",
                "model prediction failed",
                severity="infeasible",
                excluded=True,
                detail=str(exc),
            )
            continue

        predicted.append(meter_id)

    return predicted, ledger


def _pool_totals(p_index, ids, p_obs, p_mod, p_mod_unc, p_obs_unc, n_periods, totals_of):
    """Each pool column's period totals as ``[n_periods, meters]`` float64
    matrices ``(observed, modeled, modeled_unc, observed_unc)``, and their
    ledger rows. ``totals_of(meter_id, frame)`` returns one meter's
    ``(PeriodTotals, ledger)``."""
    columns = []
    ledger = empty_ledger()

    if not ids:
        no_meters = np.empty((n_periods, 0), dtype=np.float64)

        return no_meters, no_meters, no_meters, no_meters, ledger

    for col, meter_id in enumerate(ids):
        frame = pd.DataFrame(
            {
                "observed": p_obs[:, col],
                "modeled": p_mod[:, col],
                "modeled_unc": p_mod_unc[:, col],
                "observed_unc": p_obs_unc[:, col],
            },
            index=p_index,
        )
        totals, rows = totals_of(meter_id, frame)
        columns.append(totals)
        ledger = extended(ledger, rows)

    oCGr = np.column_stack([totals.observed for totals in columns])
    mCGr = np.column_stack([totals.modeled for totals in columns])
    mCGr_unc = np.column_stack([totals.modeled_unc for totals in columns])
    oCGr_unc = np.column_stack([totals.observed_unc for totals in columns])

    return oCGr, mCGr, mCGr_unc, oCGr_unc, ledger


class AlignedRows(NamedTuple):
    """One treatment meter and its comparison group on the treatment's output
    rows (native rows, or billing reads), as float64 arrays: the treatment's
    ``[rows]`` and the pool's ``[rows, meters]``, with columns in ``cg_members``
    order. ``p_obs_unc`` is the pool's observed uncertainty at its own rows.
    ``cg_members`` holds the ``(id, cluster label)`` pairs of the comparison-group
    meters left after the pool, coverage and prediction checks.
    ``active_weights`` maps each of the treatment's cluster labels whose weight is
    above 0 to that weight. For a billing treatment ``correction_periods`` holds
    the reads' ``(start, end)`` periods, both ends inclusive days, and
    ``row_ends`` the reads' exclusive ends in int64 nanoseconds; otherwise they
    are empty and None. ``ledger`` holds every row so far."""

    out_index: pd.DatetimeIndex
    oTr: np.ndarray
    mTr: np.ndarray
    mTr_unc: np.ndarray
    oTr_unc: np.ndarray
    oCGr: np.ndarray
    mCGr: np.ndarray
    mCGr_unc: np.ndarray
    oCGr_unc: np.ndarray
    p_obs_unc: np.ndarray
    cg_members: list
    active_weights: object
    correction_periods: list
    row_ends: object
    ledger: pd.DataFrame


def aligned_rows(selection, treatment, pool, treatment_id, settings):
    """``correct_reporting_model``'s treatment-meter guards, comparison-group
    membership and the alignment of treatment and pool on the treatment's rows,
    as an ``AlignedRows``. Raises ``MeterCorrectionError`` as
    ``correct_reporting_model`` documents, and ``ValueError`` for an unknown model
    frequency."""
    model_frequency = treatment.model_frequency
    ledger = empty_ledger()

    if treatment.meter(treatment_id) is None:
        ledger = append(
            ledger,
            [treatment_id],
            "correction",
            "correction_guard",
            "treatment meter absent from the treatment population",
            severity="",
            excluded=True,
        )

        raise meter_error(ledger, treatment_id)

    weights = selection.treatment_weights
    # with no algorithm ``model_correction_matrix`` reads no comparison meter, so neither
    # the selection, the weights nor the group's size can stop the correction
    uses_group = settings.algorithm is not None

    if uses_group and treatment_id not in weights.index:
        ledger = append(
            ledger,
            [treatment_id],
            "correction",
            "correction_guard",
            "treatment meter absent from selection",
            severity="",
            excluded=True,
        )

        raise meter_error(ledger, treatment_id)

    if uses_group and weights.loc[treatment_id].isna().all():
        ledger = append(
            ledger,
            [treatment_id],
            "correction",
            "correction_guard",
            "all-NaN cluster weights",
            severity="infeasible",
            excluded=True,
        )

        raise meter_error(ledger, treatment_id)

    reporting_span = _reporting_span(treatment, treatment_id)
    floor = settings.min_interval_coverage

    rows = treatment._data.reporting_ledger(
        [treatment_id], reporting_span, settings.min_reporting_coverage, "correction_guard"
    )
    ledger = extended(ledger, rows)

    if excluded_meter_ids(rows):
        raise meter_error(ledger, treatment_id)

    t_predicted, ledger = _reporting_predictions(treatment, [treatment_id], ledger)

    if not t_predicted:
        raise meter_error(ledger, treatment_id)

    membership, active_weights = selection._comparison_group(treatment_id)
    held, ledger = _pool_members(pool, [meter_id for meter_id, _ in membership], ledger)
    rows = pool._data.reporting_ledger(
        held,
        pool_coverage_window(reporting_span, treatment, pool),
        settings.min_reporting_coverage,
        "reporting_data",
    )
    ledger = extended(ledger, rows)
    excluded = set(excluded_meter_ids(rows))
    p_predicted, ledger = _reporting_predictions(
        pool, [meter_id for meter_id in held if meter_id not in excluded], ledger
    )

    # ``model_correction_matrix``'s within-cluster sums can differ in the last ulp with
    # column order, so the columns keep the membership order throughout
    predicted = set(p_predicted)
    cg_members = [(meter_id, label) for meter_id, label in membership if meter_id in predicted]
    cg_ids = [meter_id for meter_id, _ in cg_members]

    p_index, _, p_obs, p_mod, p_mod_unc, p_obs_unc = pool.prediction_matrices(
        "reporting", ids=cg_ids
    )
    finer_pool = uses_daily_totals(pool.model_frequency, model_frequency)

    own_predictions = treatment.prediction_frames("reporting", ids=[treatment_id])[treatment_id]
    own = treatment._data.correction_frame(treatment_id, own_predictions)
    own_obs_unc = own["observed_unc"].to_numpy(dtype=np.float64)

    correction_periods = []
    row_ends = None

    if model_frequency in ("hourly", "daily"):
        out_index = own.index.as_unit("ns")
        n_rows = len(out_index)
        oTr = own["observed"].to_numpy(dtype=np.float64)
        mTr = own["modeled"].to_numpy(dtype=np.float64)
        mTr_unc = own["modeled_unc"].to_numpy(dtype=np.float64)
        oTr_unc = own_obs_unc

        if finer_pool:
            bounds = native_bounds(out_index)
            oCGr, mCGr, mCGr_unc, oCGr_unc, rows = _pool_totals(
                p_index,
                cg_ids,
                p_obs,
                p_mod,
                p_mod_unc,
                p_obs_unc,
                len(bounds[0]),
                lambda meter_id, frame: pool._data.period_totals(meter_id, frame, bounds, floor),
            )
            ledger = extended(ledger, rows)
        else:
            row_map = p_index.get_indexer(out_index)
            present = row_map >= 0
            oCGr = _align_to_index(p_obs, row_map, present, n_rows)
            mCGr = _align_to_index(p_mod, row_map, present, n_rows)
            mCGr_unc = _align_to_index(p_mod_unc, row_map, present, n_rows)
            oCGr_unc = _align_to_index(p_obs_unc, row_map, present, n_rows)
    elif model_frequency == "billing":
        read_starts = treatment._data.reporting_data(treatment_id).read_starts

        if len(read_starts) == 0:
            ledger = append(
                ledger,
                [treatment_id],
                "correction",
                "reporting_data",
                "reporting data holds no billing read",
                severity="infeasible",
                excluded=True,
            )

            raise meter_error(ledger, treatment_id)

        correction_periods = periods_from_read_starts(own.index, read_starts)
        bounds = _billing_bounds(correction_periods)
        row_ends = bounds[1]
        out_index = pd.DatetimeIndex([start for start, _ in correction_periods]).as_unit("ns")

        own_totals, rows = treatment._data.period_totals(treatment_id, own, bounds, floor)
        ledger = extended(ledger, rows)
        oTr = own_totals.observed
        mTr = own_totals.modeled
        mTr_unc = own_totals.modeled_unc
        oTr_unc = own_totals.observed_unc

        # the pool is summed over the days the treatment's rows are present and
        # scaled by the treatment's scale, so both sides of a read cover the same days
        matched_days = _ns(own.index[present_rows(own)])

        def pool_read_totals(meter_id, frame):
            totals = pool._data.matched_period_totals(
                meter_id, frame, bounds, matched_days, own_totals.scale, floor
            )

            return totals

        oCGr, mCGr, mCGr_unc, oCGr_unc, rows = _pool_totals(
            p_index, cg_ids, p_obs, p_mod, p_mod_unc, p_obs_unc, len(bounds[0]), pool_read_totals
        )
        ledger = extended(ledger, rows)
    else:
        raise ValueError(f"Unknown model_frequency {model_frequency!r}.")

    aligned = AlignedRows(
        out_index=out_index,
        oTr=oTr,
        mTr=mTr,
        mTr_unc=mTr_unc,
        oTr_unc=oTr_unc,
        oCGr=oCGr,
        mCGr=mCGr,
        mCGr_unc=mCGr_unc,
        oCGr_unc=oCGr_unc,
        p_obs_unc=p_obs_unc,
        cg_members=cg_members,
        active_weights=active_weights,
        correction_periods=correction_periods,
        row_ends=row_ends,
        ledger=ledger,
    )

    return aligned

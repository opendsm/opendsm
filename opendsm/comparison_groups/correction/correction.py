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

import json
from io import StringIO

import numpy as np
import pandas as pd

from opendsm.comparison_groups.common.ledger import (
    append,
    ledger_from_json,
)
from opendsm.comparison_groups.common.local_time import (
    coerce_window,
    timestamp_in_zone,
    window_to_json,
)
from opendsm.comparison_groups.population.population import (
    check_model_frequency_fineness,
)
from opendsm.comparison_groups.correction.alignment import (
    aligned_rows,
    meter_error,
    native_bounds,
)
from opendsm.comparison_groups.correction.model_correction import (
    MIN_CLUSTER_METERS,
    model_correction_matrix,
)
from opendsm.comparison_groups.correction.settings import CGCorrectionSettings



SCHEMA_VERSION = 2


def _column_correlations(observed, modeled):
    """Per-column Pearson correlation between observed and modeled over finite
    pairs. A column with fewer than two finite pairs or zero variance gets 0.0,
    because ``model_correction_matrix`` drops a meter whose correlation is not
    finite.

    An infinite value is masked as NaN before pandas reduces it, so pandas
    emits no warning."""
    observed = pd.DataFrame(np.where(np.isfinite(observed), observed, np.nan))
    modeled = pd.DataFrame(np.where(np.isfinite(modeled), modeled, np.nan))
    corr = observed.corrwith(modeled).fillna(0.0).to_numpy(dtype=np.float64)

    return corr


def _clusters_used(mask, cg_label):
    # model_correction_matrix keeps a cluster by the same >= MIN_CLUSTER_METERS
    # rule and skips negative (outlier) labels, so this counts the clusters used
    labels = np.unique(cg_label)
    labels = labels[labels >= 0]
    used = np.zeros(mask.shape[0], dtype=int)

    for label in labels:
        used += mask[:, cg_label == label].sum(axis=1) >= MIN_CLUSTER_METERS

    return used


def _cluster_weights(active_weights, labels):
    """Cluster weights in sorted-label order, which is the order of
    ``np.unique(cg_label)`` inside ``model_correction_matrix``.

    A selected cluster with no surviving comparison-group meter contributes no
    label. The weights are renormalized over the clusters present, because the
    kernel requires ``sum(t_weight) == 1``."""
    present = sorted(set(labels))
    t_weight = np.array([active_weights[label] for label in present], dtype=np.float64)
    total = t_weight.sum()
    if total > 0.0:
        t_weight = t_weight / total

    return t_weight


def _cg_correlations(p_obs_unc, oCGr, mCGr):
    # the kernel multiplies the correlation by oCGr_unc, so without observed
    # uncertainty it is never read; NaN carries no uncertainty
    if not np.any(np.nan_to_num(p_obs_unc) != 0.0):
        return None

    corr = _column_correlations(oCGr, mCGr)

    return corr


def _window_mask(datetimes, window, tz, row_ends=None):
    """The rows of ``datetimes`` (row starts) inside the inclusive ``window``.

    Given ``row_ends`` (each row's exclusive end, in nanoseconds), a row is kept
    whole when any part of it overlaps the window, because a daily row is its
    whole day and a billing read is one measurement."""
    if window is None:
        return np.ones(len(datetimes), dtype=bool)

    start, end = window
    mask = np.ones(len(datetimes), dtype=bool)

    if start is not None:
        start = timestamp_in_zone(start, tz)

        if row_ends is None:
            mask &= (datetimes >= start).to_numpy()
        else:
            mask &= row_ends > start.as_unit("ns").value

    if end is not None:
        mask &= (datetimes <= timestamp_in_zone(end, tz)).to_numpy()

    return mask


class CorrectionResult:
    """Corrected reporting-period series for one treatment meter.

    ``corrected`` has one row per timestep or billing read. A row where no
    cluster survived has NaN ``corrected`` and ``corrected_unc``.
    ``observed_unc`` is the treatment meter's observed uncertainty, carried for
    ``compute_savings``; it never enters the correction. ``cg_ids`` is the
    comparison group the correction used, in membership order.
    ``cg_meters_used`` has one row per ``corrected`` row:
    ``meters_used_fraction`` is the fraction of ``cg_ids`` used there and
    ``clusters_used`` the number of clusters used. ``ledger`` holds every ledger
    row written while correcting this meter, for the treatment meter and the
    pool meters. ``settings`` is the settings as a JSON
    dict. ``correction_periods`` is empty for an hourly or daily treatment and
    holds every ``(start, end)`` read period for a billing one, inside the
    window or not. ``covered_window`` is None when no row was emitted. Its end
    is the start of the last row kept, or the last day of the last read kept."""

    def __init__(
        self,
        treatment_id,
        corrected,
        cg_meters_used,
        ledger,
        settings,
        covered_window,
        tz,
        model_frequency,
        correction_periods,
        cg_ids,
    ):
        self.treatment_id = treatment_id
        self.cg_ids = [str(meter_id) for meter_id in cg_ids]
        self.corrected = corrected
        self.cg_meters_used = cg_meters_used
        self.ledger = ledger
        self.settings = settings
        self.covered_window = covered_window
        self.tz = tz
        self.model_frequency = model_frequency
        self.correction_periods = correction_periods

    @property
    def tables(self):
        """Copies of the frames, made on every access."""
        frames = {
            "corrected": self.corrected.copy(),
            "cg_meters_used": self.cg_meters_used.copy(),
            "ledger": self.ledger.copy(),
        }

        return frames

    def _header(self):
        header = {
            "schema_version": SCHEMA_VERSION,
            "treatment_id": self.treatment_id,
            "tz": self.tz,
            "model_frequency": self.model_frequency,
            "covered_window": window_to_json(self.covered_window),
            "settings": self.settings,
            "cg_ids": self.cg_ids,
        }

        return header

    def to_json(self):
        """Serialize to a JSON string.

        pandas caps ``double_precision`` at 15 digits, so a round trip does not
        reproduce float64 values exactly. A non-finite float in the header
        raises ``ValueError``."""
        payload = {
            "header": self._header(),
            "corrected": self.corrected.to_json(orient="table", double_precision=15),
            "cg_meters_used": self.cg_meters_used.to_json(orient="table", double_precision=15),
            "ledger": self.ledger.to_json(orient="table"),
            "correction_periods": _correction_periods_to_json(self.correction_periods),
        }

        return json.dumps(payload, allow_nan=False)

    @classmethod
    def from_json(cls, str_data):
        """Rebuild from ``to_json()`` output.

        Raises:
            ValueError: The payload's ``schema_version`` is not ``SCHEMA_VERSION``.
        """
        payload = json.loads(str_data)
        header = payload["header"]

        if header["schema_version"] != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version {header['schema_version']}; expected {SCHEMA_VERSION}."
            )

        tz = header["tz"]
        corrected = _read_table(payload["corrected"], tz)
        cg_meters_used = _read_table(payload["cg_meters_used"], tz)
        ledger = ledger_from_json(payload["ledger"])

        result = cls(
            treatment_id=header["treatment_id"],
            corrected=corrected,
            cg_meters_used=cg_meters_used,
            ledger=ledger,
            settings=header["settings"],
            covered_window=coerce_window(header["covered_window"], tz),
            tz=tz,
            model_frequency=header["model_frequency"],
            correction_periods=_correction_periods_from_json(payload["correction_periods"], tz),
            cg_ids=header["cg_ids"],
        )

        return result


def _read_table(payload, tz):
    frame = pd.read_json(StringIO(payload), orient="table")
    frame["id"] = frame["id"].astype(str)

    if "datetime" in frame.columns:
        frame["datetime"] = (
            pd.to_datetime(frame["datetime"], utc=True).dt.tz_convert(tz).dt.as_unit("ns")
        )

    return frame


def _correction_periods_to_json(correction_periods):
    payload = [[start.isoformat(), end.isoformat()] for start, end in correction_periods]

    return payload


def _correction_periods_from_json(payload, tz):
    correction_periods = [
        (pd.Timestamp(start).tz_convert(tz), pd.Timestamp(end).tz_convert(tz))
        for start, end in payload
    ]

    return correction_periods


def _too_few_cg_meters_error(ledger, treatment_id, n_meters, settings):
    ledger = append(
        ledger,
        [treatment_id],
        "correction",
        "correction_guard",
        f"fewer than {settings.min_cg_meters} comparison-group meters available",
        severity="",
        excluded=True,
        detail=(
            f"{n_meters} comparison-group meters with a finite period total and uncertainty"
        ),
    )

    return meter_error(ledger, treatment_id)


def _corrected_result(aligned, treatment, treatment_id, settings, window):
    """The ``CorrectionResult`` of ``aligned``: pool meters without a period
    whose totals and uncertainties are finite are dropped, the kernel runs, and
    its rows are filtered to ``window``. Raises ``MeterCorrectionError`` when
    ``settings.algorithm`` is set and fewer than ``settings.min_cg_meters``
    meters remain."""
    tz = treatment.tz

    # the kernel drops a meter from each period where a total or uncertainty is
    # non-finite, so one with no usable period leaves before the guard counts meters
    has_value = np.isfinite(aligned.oCGr) & np.isfinite(aligned.mCGr)
    has_unc = np.isfinite(aligned.mCGr_unc) & np.isfinite(aligned.oCGr_unc)
    has_usable_period = (has_value & has_unc).any(axis=0)
    no_value = ~has_value.any(axis=0)
    ledger = append(
        aligned.ledger,
        [
            meter_id
            for (meter_id, _), lacks_value in zip(aligned.cg_members, no_value)
            if lacks_value
        ],
        "correction",
        "reporting_data",
        "no period with finite observed and modeled totals",
        severity="disqualified",
        excluded=True,
    )
    ledger = append(
        ledger,
        [
            meter_id
            for (meter_id, _), kept, lacks_value in zip(
                aligned.cg_members, has_usable_period, no_value
            )
            if not kept and not lacks_value
        ],
        "correction",
        "reporting_data",
        "no period with finite totals and uncertainties",
        severity="disqualified",
        excluded=True,
    )
    cg_members = [pair for pair, kept in zip(aligned.cg_members, has_usable_period) if kept]
    cg_ids = [meter_id for meter_id, _ in cg_members]
    oCGr = aligned.oCGr[:, has_usable_period]
    mCGr = aligned.mCGr[:, has_usable_period]
    mCGr_unc = aligned.mCGr_unc[:, has_usable_period]
    oCGr_unc = aligned.oCGr_unc[:, has_usable_period]
    p_obs_unc = aligned.p_obs_unc[:, has_usable_period]

    # model_correction_matrix also checks this; here it raises with the ledger
    if settings.algorithm is not None and len(cg_ids) < settings.min_cg_meters:
        raise _too_few_cg_meters_error(ledger, treatment_id, len(cg_ids), settings)

    labels = [label for _, label in cg_members]
    cg_label = np.array(labels, dtype=np.float64)
    t_weight = _cluster_weights(aligned.active_weights, labels)
    cg_corr = _cg_correlations(p_obs_unc, oCGr, mCGr)

    mTrc, mTrc_unc, mask = model_correction_matrix(
        aligned.mTr,
        oCGr,
        mCGr,
        aligned.mTr_unc,
        oCGr_unc,
        mCGr_unc,
        cg_corr,
        cg_label,
        t_weight,
        settings,
    )

    corrected = pd.DataFrame(
        {
            "id": treatment_id,
            "datetime": aligned.out_index,
            "observed": aligned.oTr,
            "modeled": aligned.mTr,
            "modeled_unc": aligned.mTr_unc,
            "corrected": mTrc,
            "corrected_unc": mTrc_unc,
            "observed_unc": aligned.oTr_unc,
        }
    )

    cg_meters_used = pd.DataFrame(
        {
            "id": treatment_id,
            "datetime": aligned.out_index,
            "meters_used_fraction": mask.sum(axis=1) / max(len(cg_ids), 1),
            "clusters_used": _clusters_used(mask, cg_label),
        }
    )

    row_ends = aligned.row_ends
    if treatment.model_frequency == "daily":
        row_ends = native_bounds(aligned.out_index)[1]

    keep = _window_mask(corrected["datetime"], window, tz, row_ends)
    corrected = corrected[keep].reset_index(drop=True)
    cg_meters_used = cg_meters_used[keep].reset_index(drop=True)

    if corrected.empty:
        covered_window = None
    elif aligned.row_ends is not None:
        last_read = np.flatnonzero(keep)[-1]
        covered_window = (
            corrected["datetime"].min(),
            aligned.correction_periods[last_read][1].as_unit("ns"),
        )
    else:
        covered_window = (corrected["datetime"].min(), corrected["datetime"].max())

    result = CorrectionResult(
        treatment_id=treatment_id,
        corrected=corrected,
        cg_meters_used=cg_meters_used,
        ledger=ledger,
        settings=settings.model_dump(mode="json"),
        covered_window=covered_window,
        tz=tz,
        model_frequency=treatment.model_frequency,
        correction_periods=aligned.correction_periods,
        cg_ids=cg_ids,
    )

    return result


def correct_reporting_model(
    selection,
    treatment,
    pool,
    treatment_id,
    settings=None,
    window=None,
):
    """Correct one treatment meter's reporting-period model with its selected
    comparison group.

    An hourly or daily treatment is corrected at its native rows, and a billing
    treatment at the read periods its reporting data's ``read_starts`` open. A
    daily or billing row is its local calendar day, labelled at local midnight
    (``PopulationData``). A finer pool is summed to the treatment's rows or reads
    first, and a billing treatment's days to its reads. Each meter's total
    follows the coverage rule of ``PopulationData.period_totals`` with
    ``settings.min_interval_coverage``. Over a read, each pool meter is summed
    on the days the treatment's rows are present
    (``PopulationData.matched_period_totals``). The correction always spans the
    meter's full reporting data, and coverage is judged over that span.
    ``window`` only filters the emitted rows, so it never changes a corrected
    value.

    Args:
        selection: ``ComparisonGroupSelection`` for this treatment/pool pair.
        treatment: ``TreatmentGroup`` with reporting data attached. Its
            reporting prediction cache is filled.
        pool: ``ComparisonPool`` with reporting data attached and a model
            frequency the same as or finer than the treatment's. Its reporting
            prediction cache is filled.
        treatment_id: id of the treatment meter to correct, read as a string.
        settings: ``CGCorrectionSettings``; defaults to the package defaults.
        window: optional inclusive ``(start, end)`` bounds on the emitted rows.
            A naive bound is read in the treatment's timezone. A daily row or
            billing read is kept whole when any part of it overlaps them, so
            ``covered_window`` can extend past them.

    Raises:
        MeterCorrectionError: the meter cannot be corrected: absent from the
            treatment population, a reporting disqualification, reporting
            coverage below ``min_reporting_coverage``, missing reporting data,
            a failed prediction, reporting data holding no billing read, or,
            unless ``settings.algorithm`` is None, absent from the selection,
            all-NaN cluster weights or fewer than ``settings.min_cg_meters``
            comparison-group meters with a finite period total and uncertainty.
            Its ``ledger`` attribute holds the ledger, including the pool rows
            behind a short comparison group.
        ValueError: a timezone mismatch, a pool coarser than the treatment, a
            window whose start is after its end, a naive window bound that is
            ambiguous or nonexistent in the treatment's timezone, or an unknown
            model frequency.

    Returns:
        ``CorrectionResult``. A pool meter that is absent, disqualified, short
        of coverage, fails to predict, or has no period whose totals and
        uncertainties are finite is dropped and ledgered, not raised.
        Its ``observed_unc`` column is per output row, read from each meter's
        ``PopulationData.correction_frame``: a billing meter's scalar observed
        uncertainty once per read, and per-row values (a series, or an hourly
        or daily scalar) combined in quadrature over a read's days. A row an
        observed uncertainty Series lacks is missing, so its ``observed`` and
        ``observed_unc`` are NaN at native rows and it counts against a read's
        coverage.
    """
    if settings is None:
        settings = CGCorrectionSettings()

    if treatment.tz != pool.tz:
        raise ValueError(
            f"treatment timezone {treatment.tz} does not match pool timezone {pool.tz}."
        )

    if selection.tz != treatment.tz:
        raise ValueError(
            f"selection timezone {selection.tz} does not match treatment timezone {treatment.tz}."
        )

    check_model_frequency_fineness(treatment, pool)

    tz = treatment.tz
    treatment_id = str(treatment_id)

    if window is not None:
        start, end = window
        if (
            start is not None
            and end is not None
            and timestamp_in_zone(start, tz) > timestamp_in_zone(end, tz)
        ):
            raise ValueError(f"invalid window: start {start} is after end {end}.")

    aligned = aligned_rows(selection, treatment, pool, treatment_id, settings)
    result = _corrected_result(aligned, treatment, treatment_id, settings, window)

    return result

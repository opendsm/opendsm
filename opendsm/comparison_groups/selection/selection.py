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
from enum import Enum
from io import StringIO

import pandas as pd

from opendsm.comparison_groups.common.ledger import (
    append,
    empty_ledger,
    excluded_meter_ids,
    extended,
    kept_ids,
    ledger_from_json,
)
from opendsm.comparison_groups.common import Data_Settings
from opendsm.comparison_groups.common import const as _const
from opendsm.comparison_groups.common.data import NoMetersRemainError
from opendsm.comparison_groups.common.local_time import (
    coerce_window,
    window_to_json,
)
from opendsm.comparison_groups.population.population_data import (
    CALLER_DATA_SETTINGS_FIELDS,
    pool_coverage_window,
)
from opendsm.comparison_groups.population.population import (
    check_model_frequency_fineness,
)
from opendsm.comparison_groups.selection.cg_clustering.create_comparison_groups import CG_Clustering
from opendsm.comparison_groups.selection.cg_clustering.settings import CG_Clustering_Settings
from opendsm.comparison_groups.selection.individual_meter_matching.create_comparison_groups import (
    Individual_Meter_Matching,
)
from opendsm.comparison_groups.selection.individual_meter_matching.settings import (
    Settings as Individual_Meter_Matching_Settings,
)
from opendsm.comparison_groups.selection.random_sampling.create_comparison_groups import (
    Random_Sampling,
)
from opendsm.comparison_groups.selection.random_sampling.settings import (
    Settings as Random_Sampling_Settings,
)
from opendsm.comparison_groups.selection.stratified_sampling.create_comparison_groups import (
    Stratified_Sampling,
)
from opendsm.comparison_groups.selection.stratified_sampling.settings import (
    DistanceStratifiedSamplingSettings,
)



SCHEMA_VERSION = 1


class ComparisonGroupMethod(str, Enum):
    """The algorithms ``select_comparison_group`` can run."""

    CG_CLUSTERING = "cg_clustering"
    INDIVIDUAL_METER_MATCHING = "individual_meter_matching"
    STRATIFIED_SAMPLING = "stratified_sampling"
    RANDOM_SAMPLING = "random_sampling"


_ALGORITHM = {
    ComparisonGroupMethod.CG_CLUSTERING: CG_Clustering,
    ComparisonGroupMethod.INDIVIDUAL_METER_MATCHING: Individual_Meter_Matching,
    ComparisonGroupMethod.STRATIFIED_SAMPLING: Stratified_Sampling,
    ComparisonGroupMethod.RANDOM_SAMPLING: Random_Sampling,
}

_DEFAULT_SETTINGS = {
    ComparisonGroupMethod.CG_CLUSTERING: CG_Clustering_Settings,
    ComparisonGroupMethod.INDIVIDUAL_METER_MATCHING: Individual_Meter_Matching_Settings,
    ComparisonGroupMethod.STRATIFIED_SAMPLING: DistanceStratifiedSamplingSettings,
    ComparisonGroupMethod.RANDOM_SAMPLING: Random_Sampling_Settings,
}

# CG clustering is designed for error loadshapes; the other methods are not, so
# they default to modeled ones.
_DEFAULT_LOADSHAPE_TYPE = {
    ComparisonGroupMethod.CG_CLUSTERING: _const.LoadshapeType.ERROR,
    ComparisonGroupMethod.INDIVIDUAL_METER_MATCHING: _const.LoadshapeType.MODELED,
    ComparisonGroupMethod.STRATIFIED_SAMPLING: _const.LoadshapeType.MODELED,
    ComparisonGroupMethod.RANDOM_SAMPLING: _const.LoadshapeType.MODELED,
}

_DEFAULT_TIME_PERIOD = {
    "hourly": _const.TimePeriod.SEASONAL_HOURLY_DAY_OF_WEEK,
    "daily": _const.TimePeriod.SEASONAL_DAY_OF_WEEK,
    "billing": _const.TimePeriod.MONTH,
}

_CLUSTER_DTYPES = {
    "cluster": "int64",
    "weight": "float64",
    "treatment": "string",
    "distance": "float64",
    "duplicated": "bool",
}

_BASE_CLUSTER_COLUMNS = ["cluster", "weight", "treatment"]
_IMM_CLUSTER_COLUMNS = ["cluster", "weight", "treatment", "distance", "duplicated"]


def _default_data_settings(model_frequency):
    if model_frequency not in _DEFAULT_TIME_PERIOD:
        raise ValueError(
            f"model_frequency must be one of {list(_DEFAULT_TIME_PERIOD)}, got {model_frequency!r}"
        )

    settings = Data_Settings(time_period=_DEFAULT_TIME_PERIOD[model_frequency])

    return settings


def _loadshape_set(
    population, ids, removed, method, loadshape_type, data_settings, treatment_model_frequency
):
    """An observed loadshape set is built over every id, so its checks judge the
    ``removed`` meters too; a modeled or error set is predicted and built for the
    meters left in only.

    Raises:
        NoMetersRemainError: No meter remains."""
    features = None
    if method == ComparisonGroupMethod.STRATIFIED_SAMPLING:
        if population.features is None:
            raise ValueError(
                f"stratified_sampling requires stratification features on the {population.role} "
                "population, but none were provided."
            )

        features = population.features


    if loadshape_type == _const.LoadshapeType.OBSERVED:
        data = population._data.loadshape_set(
            ids, loadshape_type, data_settings, treatment_model_frequency, features=features
        )
        data = _without(data, removed, population.role)
    else:
        removed = set(removed)
        kept = [meter_id for meter_id in ids if meter_id not in removed]
        predictions = population.prediction_frames("baseline", kept)
        data = population._data.loadshape_set(
            kept, loadshape_type, data_settings, treatment_model_frequency, predictions, features
        )

    return data


def _without(data, removed, role):
    if not removed:
        return data

    data = data._without_meters(removed)
    if not data.ids:
        raise NoMetersRemainError(
            f"No {role} meters remain: every {role} meter with a loadshape fails another "
            "selection check."
        )

    return data


def _finalize_clusters(flat, method):
    """Only individual meter matching produces a ``treatment`` column, so an
    absent one is filled with NA.

    Raises:
        ValueError: ``flat`` lacks any other column the method's schema holds.
    """
    if method == ComparisonGroupMethod.INDIVIDUAL_METER_MATCHING:
        columns = _IMM_CLUSTER_COLUMNS
    else:
        columns = _BASE_CLUSTER_COLUMNS

    frame = flat.copy()
    if "treatment" not in frame.columns:
        frame["treatment"] = pd.NA

    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{method.value} clusters require columns {missing}.")

    frame["id"] = frame["id"].astype(str)
    dtypes = {column: _CLUSTER_DTYPES[column] for column in columns}
    clusters = frame[["id"] + columns].astype(dtypes).set_index("id")
    # Fresh labels, so the column Index dtype does not depend on the input frame's.
    clusters.columns = pd.Index(columns)

    return clusters


def _normalize_treatment_weights(treatment_weights_raw):
    weights = treatment_weights_raw.copy()
    weights.index = weights.index.astype(str)
    weights.index.name = "id"
    weights.columns = pd.Index([str(column) for column in weights.columns])

    for column in weights.columns:
        weights[column] = weights[column].astype("float64")

    return weights


def _active_clusters(weights_row):
    active = {}

    for column, weight in weights_row.items():
        value = float(weight)
        if value > 0.0:
            label = int(str(column).rsplit("_", 1)[1])
            active[label] = value

    return active


def _data_and_weight_ledger(treatment_data, pool_data, treatment_weights):
    """Each loadshape set's ledger restaged to ``selection``, plus treatment meters
    whose cluster weights are all NaN. Those meters keep their rows in
    ``treatment_weights``."""
    ledger = extended(
        treatment_data.ledger.assign(stage="selection"),
        pool_data.ledger.assign(stage="selection"),
    )
    nan_rows = treatment_weights.index[treatment_weights.isna().all(axis=1)]
    ledger = append(
        ledger,
        nan_rows,
        "selection",
        "treatment_fit",
        "treatment loadshape invalid (all-NaN cluster weights)",
        severity="infeasible",
        excluded=True,
    )

    return ledger


def _pool_overlap_ledger(treatment, pool):
    treatment_ids = {str(meter_id) for meter_id in treatment.ids}
    overlap = [str(meter_id) for meter_id in pool.ids if str(meter_id) in treatment_ids]
    ledger = append(
        empty_ledger(),
        overlap,
        "selection",
        "pool_overlap",
        "pool copy excluded: meter is in the treatment group",
        severity="",
        excluded=True,
    )

    return ledger


def _coverage_exclusion_summary(coverage, coverage_rows):
    if coverage_rows.empty:
        return "no meter was excluded for coverage"

    highest = max(coverage[meter_id] for meter_id in excluded_meter_ids(coverage_rows))

    return f"highest coverage among meters excluded for coverage {highest:.4f}"


def _no_meters_in_window_error(
    label, window, coverage, coverage_rows, min_baseline_coverage, error
):
    error = ValueError(
        f"No {label} meters remain: every {label} meter left after the baseline coverage "
        f"check (min_baseline_coverage {min_baseline_coverage} over the baseline window "
        f"{window[0]} to {window[1]}) fails the loadshape checks; "
        f"{_coverage_exclusion_summary(coverage, coverage_rows)}. {error}"
    )

    return error


class ComparisonGroupSelection:
    """The comparison group chosen for a treatment population, in the normalized
    form the correction kernel consumes.

    ``clusters`` is id-indexed with columns ``cluster``, ``weight``, ``treatment``
    and, for individual meter matching, ``distance`` and ``duplicated``. Under
    individual meter matching an id repeats once per matched treatment meter.
    ``treatment_weights`` is id-indexed with one ``pct_cluster_<label>`` weight
    column per cluster; a treatment meter that could not be matched has an
    all-NaN row and a ``ledger`` row.
    The constructor coerces both tables to str ids, the method's columns in order
    and pinned dtypes, and raises ``ValueError`` when ``clusters`` lacks one of
    the method's columns other than ``treatment``.

    Under individual meter matching the correction is a population-level
    correction: a per-meter result is not meaningful alone and is read summed
    over the treatment population.

    ``ledger`` is the selection-stage ledger only. ``treatment_ids`` and
    ``pool_ids`` list every meter given to selection, excluded meters included.
    ``baseline_window`` is the tz-aware ``(start, end)`` the baseline-coverage
    check used, or ``None``; it is never reapplied.
    """

    def __init__(
        self,
        clusters,
        treatment_weights,
        method,
        loadshape_type,
        method_settings,
        data_settings,
        baseline_window,
        ledger,
        treatment_ids,
        pool_ids,
        tz,
    ):
        self.method = ComparisonGroupMethod(method)
        self.loadshape_type = _const.LoadshapeType(loadshape_type)
        self.clusters = _finalize_clusters(clusters.rename_axis("id").reset_index(), self.method)
        self.treatment_weights = _normalize_treatment_weights(treatment_weights)
        self.method_settings = method_settings
        self.data_settings = data_settings
        self.baseline_window = coerce_window(baseline_window, tz)
        self.ledger = ledger
        self.treatment_ids = [str(x) for x in treatment_ids]
        self.pool_ids = [str(x) for x in pool_ids]
        self.tz = tz

    @property
    def tables(self):
        """``{"clusters", "treatment_weights", "ledger"}`` to copied frames with
        id as a column, for tabular storage."""
        frames = {
            "clusters": self.clusters.reset_index(),
            "treatment_weights": self.treatment_weights.reset_index(),
            "ledger": self.ledger.copy(),
        }

        return frames

    def _comparison_group(self, treatment_id):
        """One treatment meter's raw comparison group as ordered ``(pool_id,
        cluster_label)`` pairs, and the ``{cluster_label: weight}`` map of the
        clusters it draws on (weight > 0).

        Members come in sorted-label order. A pool meter in more than one selection
        row is kept once, under its lowest label. No usability filter is applied.
        A meter absent from the selection, or with all-NaN weights, gets no members
        and no active clusters.

        Under individual meter matching every treatment meter gets the union of the
        matched pool meters."""
        weights = self.treatment_weights
        members = []
        active = {}

        if treatment_id not in weights.index:
            return members, active

        weights_row = weights.loc[treatment_id]
        if weights_row.isna().all():
            return members, active

        clusters = self.clusters
        active = _active_clusters(weights_row)
        seen = set()

        for label in sorted(active):
            for member in clusters.index[clusters["cluster"] == label]:
                meter_id = str(member)
                if meter_id in seen:
                    continue

                seen.add(meter_id)
                members.append((meter_id, label))

        return members, active

    def _table_payload(self):
        # double_precision at its 15-place maximum: the default 10 places drops
        # significant digits from small cluster weights.
        payload = {
            "clusters": self.clusters.reset_index().to_json(orient="table", double_precision=15),
            "treatment_weights": self.treatment_weights.reset_index().to_json(
                orient="table", double_precision=15
            ),
            "ledger": self.ledger.to_json(orient="table"),
        }

        return payload

    def to_json(self):
        """Serialize to a JSON string that ``from_json`` reads back.

        Raises:
            ValueError: ``method_settings`` or ``data_settings`` holds NaN or infinity.
        """
        payload = {
            "schema_version": SCHEMA_VERSION,
            "method": self.method.value,
            "loadshape_type": self.loadshape_type.value,
            "tz": self.tz,
            "treatment_ids": self.treatment_ids,
            "pool_ids": self.pool_ids,
            "method_settings": self.method_settings,
            "data_settings": self.data_settings,
            "baseline_window": window_to_json(self.baseline_window),
            "tables": self._table_payload(),
        }

        return json.dumps(payload, allow_nan=False)

    @classmethod
    def from_json(cls, str_data):
        """Rebuild from ``to_json()`` output. The settings come back as plain dicts.

        Raises:
            ValueError: The payload's ``schema_version`` is not supported.
            KeyError: The payload lacks a field ``to_json`` writes.
        """
        payload = json.loads(str_data)

        if payload["schema_version"] != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version {payload['schema_version']}; "
                f"expected {SCHEMA_VERSION}."
            )

        tables = payload["tables"]
        clusters = pd.read_json(StringIO(tables["clusters"]), orient="table")
        treatment_weights = pd.read_json(StringIO(tables["treatment_weights"]), orient="table")

        selection = cls(
            clusters=clusters.set_index("id"),
            treatment_weights=treatment_weights.set_index("id"),
            method=payload["method"],
            loadshape_type=payload["loadshape_type"],
            method_settings=payload["method_settings"],
            data_settings=payload["data_settings"],
            baseline_window=payload["baseline_window"],
            ledger=ledger_from_json(tables["ledger"]),
            treatment_ids=payload["treatment_ids"],
            pool_ids=payload["pool_ids"],
            tz=payload["tz"],
        )

        return selection


def select_comparison_group(
    treatment,
    pool,
    method="cg_clustering",
    method_settings=None,
    loadshape_type=None,
    data_settings=None,
    baseline_window=None,
    # The baseline data sufficiency fraction CalTRACK sets.
    min_baseline_coverage=0.9,
):
    """Select a comparison group for ``treatment`` from ``pool``.

    The stored method settings, data settings and baseline window reproduce the
    selection only when the method's seed is set and the same
    ``min_baseline_coverage`` is passed. Random and stratified sampling default to
    ``seed=None``, and ``min_baseline_coverage`` is not stored.

    Before the algorithm runs, the checks below record their findings on the
    selection ledger, and the meters a row excludes are left out. Every check
    runs on every meter that has what it needs, so a meter failing several
    checks has a row for each. Neither population's meters or ledger change; a
    modeled or error loadshape fills its baseline prediction cache.

    - A meter with no baseline data gets a ``baseline_data`` row and no other
      check.
    - Baseline coverage: a meter whose finite observed and temperature cover less
      than ``min_baseline_coverage`` of the window gets a ``baseline_coverage``
      row. A pool finer than the treatment is judged through the last native
      step of the window's final local day.
    - The loadshape checks of ``Data`` (such as 12 local months under a
      ``MONTH`` time period, or ``min_data_pct_required``) give
      ``data_validation`` rows, and so does a meter without a features row
      under stratified sampling. An observed loadshape is checked for every
      meter with baseline data. A modeled or error loadshape needs a
      prediction: when ``baseline_window`` is omitted, every treatment meter
      with baseline data is predicted, because the meters these checks keep
      set the window the coverage check judges; otherwise a prediction is made
      only for the meters the checks before it leave in.
    - A meter in both populations stays in the treatment and its pool copy
      gets one ``pool_overlap`` row and none of the pool's checks.

    Both populations' loadshapes use the treatment's ``data_settings``, so a
    finer pool aggregates to the treatment's model frequency and the loadshape
    lengths match. Only the ``data_settings`` fields a caller chooses are stored.

    Args:
        treatment: ``TreatmentGroup``.
        pool: ``ComparisonPool`` at the treatment's model frequency or finer.
        method: a ``ComparisonGroupMethod`` value.
        method_settings: the method's settings object; its defaults when omitted.
        loadshape_type: a ``LoadshapeType`` value; when omitted, ``error`` for
            CG clustering and ``modeled`` otherwise.
        data_settings: ``Data_Settings`` for loadshape construction;
            the default time period of the treatment's model frequency when
            omitted.
        baseline_window: ``(start, end)`` the coverage check judges against;
            naive bounds are read in the treatment timezone. When omitted, the
            latest baseline start to the earliest baseline end over the
            treatment meters whose loadshape ``Data`` keeps. Raises when their
            baselines do not overlap.
        min_baseline_coverage: coverage floor over the window, a fraction in
            [0, 1] applied to every treatment and pool meter.

    Returns:
        ``ComparisonGroupSelection`` whose ``ledger`` holds the selection stage
        only, not the populations' own ledgers.

    Raises:
        ValueError: The timezones differ, the pool is coarser than the
            treatment, the window starts after it ends, the checks exclude every
            treatment meter or every pool meter (after the coverage check, the
            message names the window and the highest coverage among the meters
            excluded for coverage), or stratified sampling has no features.
    """
    method = ComparisonGroupMethod(method)

    if treatment.tz != pool.tz:
        raise ValueError(
            f"treatment timezone {treatment.tz} does not match pool timezone {pool.tz}."
        )

    check_model_frequency_fineness(treatment, pool)

    if loadshape_type is None:
        loadshape_type = _DEFAULT_LOADSHAPE_TYPE[method]
    loadshape_type = _const.LoadshapeType(loadshape_type)

    if method_settings is None:
        method_settings = _DEFAULT_SETTINGS[method]()

    settings_dump = method_settings.model_dump(mode="json")

    if data_settings is None:
        data_settings = _default_data_settings(treatment.model_frequency)

    data_settings_dump = data_settings.model_dump(mode="json", include=CALLER_DATA_SETTINGS_FIELDS)

    if baseline_window is not None:
        window = coerce_window(baseline_window, treatment.tz)
        if window[0] > window[1]:
            raise ValueError(
                f"invalid baseline_window: start {window[0]} is after end {window[1]}."
            )

    treatment_missing_baseline_rows = treatment._data.missing_baseline_ledger(treatment.ids)
    treatment_with_baseline = kept_ids(treatment.ids, treatment_missing_baseline_rows)

    if not treatment_with_baseline:
        raise ValueError(
            "No treatment meters remain: no treatment meter has baseline data "
            f"({list(treatment_missing_baseline_rows['id'])})."
        )

    treatment_data = None
    treatment_data_ledger = empty_ledger()

    if baseline_window is None:
        # The loadshape build reads whole baselines, never the window, so the
        # meters it keeps can set the window.
        treatment_data = _loadshape_set(
            treatment,
            treatment_with_baseline,
            [],
            method,
            loadshape_type,
            data_settings,
            treatment.model_frequency,
        )
        treatment_data_ledger = treatment_data.ledger
        window = treatment._data.shared_baseline_span(treatment_data.ids)
        if window[0] > window[1]:
            raise ValueError(
                "the baselines of the treatment meters that pass the loadshape checks share "
                f"no common span (latest start {window[0]}, earliest end {window[1]}); pass "
                "baseline_window."
            )

    treatment_coverage, treatment_coverage_rows = treatment._data.baseline_coverage(
        treatment_with_baseline, window, min_baseline_coverage
    )

    treatment_remaining = kept_ids(
        treatment.ids,
        treatment_missing_baseline_rows,
        treatment_coverage_rows,
        treatment_data_ledger,
    )
    if not treatment_remaining:
        raise ValueError(
            "No treatment meters remain: every treatment meter has no baseline data, a "
            "loadshape that fails the loadshape checks, or baseline coverage below "
            f"min_baseline_coverage ({min_baseline_coverage}) over the baseline window "
            f"{window[0]} to {window[1]}; "
            f"{_coverage_exclusion_summary(treatment_coverage, treatment_coverage_rows)}."
        )

    pool_overlap = _pool_overlap_ledger(treatment, pool)
    pool_ids = kept_ids(pool.ids, pool_overlap)
    pool_missing_baseline_rows = pool._data.missing_baseline_ledger(pool_ids)
    pool_with_baseline = kept_ids(pool_ids, pool_missing_baseline_rows)
    pool_window = pool_coverage_window(window, treatment, pool)
    pool_coverage, pool_coverage_rows = pool._data.baseline_coverage(
        pool_with_baseline, pool_window, min_baseline_coverage
    )

    if not kept_ids(pool_with_baseline, pool_coverage_rows):
        raise ValueError(
            "No comparison pool meters remain: every pool meter is also in the treatment "
            "group, has no baseline data, or has baseline coverage below "
            f"min_baseline_coverage ({min_baseline_coverage}) over the baseline window "
            f"{pool_window[0]} to {pool_window[1]}; "
            f"{_coverage_exclusion_summary(pool_coverage, pool_coverage_rows)}."
        )

    treatment_removed = excluded_meter_ids(treatment_coverage_rows)

    try:
        if treatment_data is None:
            treatment_data = _loadshape_set(
                treatment,
                treatment_with_baseline,
                treatment_removed,
                method,
                loadshape_type,
                data_settings,
                treatment.model_frequency,
            )
        else:
            treatment_data = _without(treatment_data, treatment_removed, treatment.role)
    except NoMetersRemainError as error:
        raise _no_meters_in_window_error(
            "treatment",
            window,
            treatment_coverage,
            treatment_coverage_rows,
            min_baseline_coverage,
            error,
        ) from error

    try:
        pool_data = _loadshape_set(
            pool,
            pool_with_baseline,
            excluded_meter_ids(pool_coverage_rows),
            method,
            loadshape_type,
            data_settings,
            treatment.model_frequency,
        )
    except NoMetersRemainError as error:
        raise _no_meters_in_window_error(
            "comparison pool",
            pool_window,
            pool_coverage,
            pool_coverage_rows,
            min_baseline_coverage,
            error,
        ) from error

    algorithm = _ALGORITHM[method](method_settings)
    clusters, treatment_weights = algorithm.get_comparison_group(treatment_data, pool_data)

    if method == ComparisonGroupMethod.CG_CLUSTERING:
        # Clustering labels carry no weight column; each pool meter weighs 1.
        clusters = clusters.assign(weight=1.0)

    stage_ledger = extended(
        treatment_missing_baseline_rows,
        treatment_coverage_rows,
        pool_overlap,
        pool_missing_baseline_rows,
        pool_coverage_rows,
        _data_and_weight_ledger(treatment_data, pool_data, treatment_weights),
    )

    selection = ComparisonGroupSelection(
        clusters=clusters,
        treatment_weights=treatment_weights,
        method=method,
        loadshape_type=loadshape_type,
        method_settings=settings_dump,
        data_settings=data_settings_dump,
        baseline_window=window,
        ledger=stage_ledger,
        treatment_ids=treatment.ids,
        pool_ids=pool.ids,
        tz=treatment.tz,
    )

    return selection

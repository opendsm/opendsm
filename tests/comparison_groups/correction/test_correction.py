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

import copy
import json
import operator
import re

import numpy as np
import pandas as pd
import pytest

from opendsm.comparison_groups.common.ledger import (
    MeterCorrectionError,
    excluded_meter_ids,
)
from opendsm.comparison_groups.population import ComparisonPool, TreatmentGroup
from opendsm.comparison_groups.selection import (
    ComparisonGroupSelection,
    select_comparison_group,
)
from opendsm.comparison_groups.selection.random_sampling.settings import (
    Settings as RandomSamplingSettings,
)
from opendsm.comparison_groups.correction.correction import (
    CorrectionResult,
    _column_correlations,
    correct_reporting_model,
)
from opendsm.comparison_groups.savings.savings import compute_savings
from opendsm.comparison_groups.correction.settings import CGCorrectionSettings
from opendsm.eemeter.common.warnings import EEMeterWarning
from ..pinned_variants import (
    OBSERVED_UNC,
    PINNED_SETTINGS,
    VARIANT_NAMES,
    _DATA_CLASSES,
    _manual_clustering_selection,
    _one_cluster_selection,
    load_correction_savings_snapshot,
)



_CORRECTED_COLUMNS = [
    "id",
    "datetime",
    "observed",
    "modeled",
    "modeled_unc",
    "corrected",
    "corrected_unc",
    "observed_unc",
]

_LEDGER_COLUMNS = ["id", "stage", "origin", "reason", "detail", "severity", "excluded"]

# DST fall-back day in America/Chicago for the 2019 ComStock reporting year.
_DST_FALLBACK_DATE = pd.Timestamp("2019-11-03").date()

# The snapshot and the per-meter path are float64 throughout, so equivalence holds to
# 1e-9 relative: the pinned models pass through a JSON round trip and library summation
# and t-quantile kernels differ in the last digits.
_EQUIVALENCE_RTOL = 1e-9

_COVERAGE_DETAIL_PATTERN = re.compile(r"reporting span coverage (\d+\.\d+) <")


# ── builders ─────────────────────────────────────────────────────────────────


def _meters_from(population, models=None, drop_reporting=()):
    """A ``from_fit_models`` meters mapping over ``population``'s records: each
    record's model, unless ``models`` supplies one for its id, its baseline data,
    and its reporting data unless the id is in ``drop_reporting``."""
    if models is None:
        models = {}

    meters = {}

    for meter_id, rec in population._meters.items():
        entry = {
            "model": models.get(meter_id, rec.model),
            "baseline_data": population._data.baseline_data(meter_id),
        }
        if meter_id not in drop_reporting:
            entry["reporting_data"] = population._data.reporting_data(meter_id)
        meters[meter_id] = entry

    return meters


def _pool_with_nan_reporting(comstock, pool, nan_where):
    """``pool`` rebuilt with each meter in ``nan_where`` given reporting data whose
    raw ``observed`` is NaN where ``nan_where[id]``, a predicate on the raw
    ``datetime`` column, holds."""
    meters = _meters_from(pool)
    _, df_r = comstock.frames(pool.model_frequency)
    _, reporting_cls = _DATA_CLASSES[pool.model_frequency]

    for meter_id, where in nan_where.items():
        raw = df_r.xs(int(meter_id), level="id").reset_index()
        raw.loc[where(raw["datetime"]), "observed"] = np.nan
        meters[meter_id]["reporting_data"] = reporting_cls(raw, is_electricity_data=True)

    injected = ComparisonPool.from_fit_models(meters)

    return injected


def _disqualify(model):
    """Give ``model``, in place, a disqualification, so its prediction raises
    unless told to ignore it."""
    model.disqualification = [
        EEMeterWarning(
            qualified_name="eemeter.model_fit_metrics",
            description="constructed disqualification",
            data=None,
        )
    ]


def _rebuilt_with_disqualified_model(population, meter_id):
    """``population`` built again from its meters with ``meter_id``'s model copied,
    the copy disqualified once the population holds it, so its predictions
    raise."""
    model = copy.deepcopy(population.meter(meter_id).model)
    rebuilt = type(population).from_fit_models(_meters_from(population, models={meter_id: model}))
    _disqualify(model)

    return rebuilt


def _reload_with_reporting(population, reporting):
    """Rebuild ``population`` from its NDJSON with its baseline and ``reporting``
    attached."""
    baseline = {meter_id: population._data.baseline_data(meter_id) for meter_id in population.ids}
    reloaded = type(population).from_ndjson(
        population.to_ndjson(), baseline=baseline, reporting=reporting
    )

    return reloaded


def _largest_cluster_ids(membership):
    """The pool ids of the largest cluster in ``membership``, a comparison
    group's ``(id, cluster)`` pairs."""
    labels = np.array([label for _, label in membership])
    unique, counts = np.unique(labels, return_counts=True)
    big_label = unique[np.argmax(counts)]
    ids = [meter_id for meter_id, label in membership if label == big_label]

    return ids


# ── fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def daily_env(pinned_variant):
    """Real ComStock daily treatment (8) / pool (60) populations with a clustering
    selection. Reporting data is the full 2019 year."""
    return pinned_variant("daily_cg_clustering")


@pytest.fixture(scope="module")
def daily_results(daily_env):
    """``{treatment id: CorrectionResult}`` over ``daily_env``'s treatment meters."""
    results = {
        tid: correct_reporting_model(
            daily_env["selection"],
            daily_env["treatment"],
            daily_env["pool"],
            tid,
            settings=PINNED_SETTINGS,
        )
        for tid in daily_env["treatment"].ids
    }

    return results


@pytest.fixture(scope="module")
def billing_env(pinned_variant):
    """Real ComStock billing treatment (6) / pool (40) populations with a clustering
    selection."""
    return pinned_variant("billing_cg_clustering")


@pytest.fixture(scope="module")
def billing_results(billing_env):
    results = {
        tid: correct_reporting_model(
            billing_env["selection"],
            billing_env["treatment"],
            billing_env["pool"],
            tid,
            settings=PINNED_SETTINGS,
        )
        for tid in billing_env["treatment"].ids
    }

    return results


@pytest.fixture(scope="module")
def mixed_hourly_daily_env(pinned_variant):
    """A finer (hourly) comparison pool against a coarser (daily) treatment:
    the same underlying ComStock meters, disjoint ids, each fit at its own
    native model frequency."""
    env = pinned_variant("hourly_pool_daily_treatment")
    results = {
        tid: correct_reporting_model(env["selection"], env["treatment"], env["pool"], tid)
        for tid in env["treatment"].ids
    }
    bundle = dict(env, results=results)

    return bundle


@pytest.fixture(scope="module", params=[pytest.param("hourly", marks=pytest.mark.slow), "daily"])
def mixed_billing_results(request, comstock, serialized_models):
    """A finer (hourly or daily) comparison pool against a coarser (billing)
    treatment, corrected at the treatment's read periods: one
    result per treatment meter."""
    ids = comstock.ids("billing")

    treatment = TreatmentGroup.from_fit_models(
        comstock.meters(serialized_models, "billing", ids[:2])
    )
    pool = ComparisonPool.from_fit_models(
        comstock.meters(serialized_models, request.param, ids[2:8])
    )
    selection = _one_cluster_selection(treatment, pool)
    results = {
        tid: correct_reporting_model(selection, treatment, pool, tid) for tid in treatment.ids
    }

    return results


@pytest.fixture(scope="module")
def small_billing_env(comstock, serialized_models):
    """A small, cheap billing population pair plus a hand-built valid selection
    (all pool meters in one cluster)."""
    ids = comstock.ids("billing")
    treatment = TreatmentGroup.from_fit_models(
        comstock.meters(serialized_models, "billing", ids[:2])
    )
    pool = ComparisonPool.from_fit_models(comstock.meters(serialized_models, "billing", ids[2:10]))

    cluster_of = {p: 0 for p in pool.ids}
    weights = {t: {"pct_cluster_0": 1.0} for t in treatment.ids}
    selection = _manual_clustering_selection(
        treatment.ids, pool.ids, cluster_of, weights, treatment.tz
    )
    bundle = {
        "treatment": treatment,
        "pool": pool,
        "selection": selection,
        "cluster_of": cluster_of,
        "ids": ids,
    }

    return bundle


def _records_env(comstock, serialized_models, model_frequency):
    """A small real ComStock population pair (2 treatment, 6 pool) at
    ``model_frequency`` with a hand-built one-cluster selection, held as the
    pinned-model records, the raw reporting frame and its reporting-data class,
    so modified reporting can be swapped in without refitting."""
    _, df_r = comstock.frames(model_frequency)
    ids = comstock.ids(model_frequency)[:8]
    treatment_ids = [str(i) for i in ids[:2]]
    pool_ids = [str(i) for i in ids[2:8]]
    records = comstock.meters(serialized_models, model_frequency, ids)

    cluster_of = {p: 0 for p in pool_ids}
    weights = {t: {"pct_cluster_0": 1.0} for t in treatment_ids}
    selection = _manual_clustering_selection(
        treatment_ids, pool_ids, cluster_of, weights, "America/Chicago"
    )
    bundle = {
        "records": records,
        "df_r": df_r,
        "reporting_cls": _DATA_CLASSES[model_frequency][1],
        "treatment_ids": treatment_ids,
        "pool_ids": pool_ids,
        "selection": selection,
    }

    return bundle


@pytest.fixture(scope="module")
def daily_records_env(comstock, serialized_models):
    return _records_env(comstock, serialized_models, "daily")


@pytest.fixture(scope="module")
def billing_records_env(comstock, serialized_models):
    return _records_env(comstock, serialized_models, "billing")


@pytest.fixture(scope="module")
def hourly_records_env(comstock, serialized_models):
    return _records_env(comstock, serialized_models, "hourly")


def _meters_with_overrides(records, ids, overrides):
    """The pinned-model records for ``ids``, with reporting data replaced where
    ``overrides`` supplies a prebuilt object."""
    meters = {}

    for meter_id in ids:
        entry = dict(records[meter_id])
        if meter_id in overrides:
            entry["reporting_data"] = overrides[meter_id]
        meters[meter_id] = entry

    return meters


def _populations_with_reporting(records_env, treatment_overrides=None, pool_overrides=None):
    records = records_env["records"]
    treatment = TreatmentGroup.from_fit_models(
        _meters_with_overrides(records, records_env["treatment_ids"], treatment_overrides or {})
    )
    pool = ComparisonPool.from_fit_models(
        _meters_with_overrides(records, records_env["pool_ids"], pool_overrides or {})
    )

    return treatment, pool


def _reporting_override(records_env, meter_id, transform):
    raw = records_env["df_r"].xs(int(meter_id), level="id").reset_index()
    raw = transform(raw)
    reporting = records_env["reporting_cls"](raw, is_electricity_data=True)

    return reporting


def _reporting_at_hour(records_env, ids, hour):
    """``{id: reporting data}`` of ``ids`` with each row at local ``hour``; empty
    at hour 0, where daily and billing records already sit."""
    if hour == 0:
        return {}

    def at_hour(raw):
        wall = raw["datetime"].dt.tz_localize(None) + pd.Timedelta(hours=hour)

        return raw.assign(datetime=wall.dt.tz_localize(raw["datetime"].dt.tz))

    return {meter_id: _reporting_override(records_env, meter_id, at_hour) for meter_id in ids}


@pytest.fixture(scope="module")
def pool_at_hour(daily_records_env, billing_records_env, hourly_records_env):
    """Builds, once each, a model frequency's ``ComparisonPool`` with every
    reporting row moved later by a number of hours. Tests share the pools, so
    they must not modify them."""
    records_envs = {
        "daily": daily_records_env,
        "billing": billing_records_env,
        "hourly": hourly_records_env,
    }
    cache = {}

    def build(model_frequency, hour):
        key = (model_frequency, hour)

        if key not in cache:
            records_env = records_envs[model_frequency]
            ids = records_env["pool_ids"]
            cache[key] = ComparisonPool.from_fit_models(
                _meters_with_overrides(
                    records_env["records"], ids, _reporting_at_hour(records_env, ids, hour)
                )
            )

        return cache[key]

    return build


# ── daily end-to-end ─────────────────────────────────────────────────────────


@pytest.mark.slow
@pytest.mark.parametrize(
    "results_name, env_name, model_frequency, n_rows",
    [
        ("daily_results", "daily_env", "daily", 365),
        ("billing_results", "billing_env", "billing", 12),
    ],
)
def test_end_to_end_corrects_each_meter_over_its_reporting_year(
    request, results_name, env_name, model_frequency, n_rows
):
    """One call per treatment meter, one result per meter: each frame carries
    that meter's id only and a finite ``corrected`` at every row of its
    reporting year, and over fully finite comparison data every comparison
    meter is used at every timestep (``meters_used_fraction`` one)."""
    results = request.getfixturevalue(results_name)
    env = request.getfixturevalue(env_name)

    assert set(results) == set(env["treatment"].ids)

    for tid, result in results.items():
        corrected = result.corrected

        assert result.treatment_id == tid
        assert list(corrected.columns) == _CORRECTED_COLUMNS
        assert set(corrected["id"].unique()) == {tid}
        assert corrected["datetime"].dt.tz is not None
        assert result.tz == "America/Chicago"
        assert result.model_frequency == model_frequency
        assert len(corrected) == n_rows
        assert np.isfinite(corrected["corrected"].to_numpy()).all()
        assert result.covered_window == (
            pd.Timestamp("2019-01-01", tz="America/Chicago"),
            pd.Timestamp("2019-12-31", tz="America/Chicago"),
        )
        assert set(result.cg_meters_used["id"].unique()) == {tid}
        assert np.allclose(result.cg_meters_used["meters_used_fraction"].to_numpy(), 1.0)


def test_daily_cg_usage_fraction_drops_where_comparison_meters_are_nan(comstock, daily_env):
    """NaN-ing two of a treatment meter's comparison meters at three timesteps
    drops those timesteps' ``meters_used_fraction`` to ``(n_cg - 2) / n_cg`` while
    the rest stay at 1.0."""
    treatment = daily_env["treatment"]
    pool = daily_env["pool"]
    selection = daily_env["selection"]
    tid = treatment.ids[0]

    # pick two meters from the meter's largest contributing cluster so the
    # cluster keeps at least three finite meters (no degradation) after corruption
    membership, _ = selection._comparison_group(tid)
    n_cg = len(membership)
    big_ids = _largest_cluster_ids(membership)
    assert len(big_ids) >= 5
    corrupt_ids = big_ids[:2]

    first_corrupt = pool.prediction_frames("reporting", ids=corrupt_ids[:1])[corrupt_ids[0]]
    corrupt_dates = list(first_corrupt.index[10:13])
    injected_pool = _pool_with_nan_reporting(
        comstock, pool, {cid: lambda dt: dt.isin(corrupt_dates) for cid in corrupt_ids}
    )

    result = correct_reporting_model(selection, treatment, injected_pool, tid)

    usage = result.cg_meters_used.set_index("datetime")["meters_used_fraction"]
    expected = (n_cg - 2) / n_cg

    for date in corrupt_dates:
        assert usage.loc[date] == pytest.approx(expected)

    uncorrupted = [d for d in usage.index if d not in corrupt_dates]
    assert np.allclose(usage.loc[uncorrupted].to_numpy(), 1.0)


@pytest.fixture(scope="module")
def degraded_daily(comstock, daily_env):
    """One treatment meter corrected against a pool whose only contributing
    cluster is NaN-ed down to two finite meters on three days, so no cluster
    survives at those timesteps."""
    treatment = daily_env["treatment"]
    selection = daily_env["selection"]
    tid = treatment.ids[0]

    membership, _ = selection._comparison_group(tid)
    big_ids = _largest_cluster_ids(membership)
    assert len(big_ids) >= 5
    n_corrupt = len(big_ids) - 2
    corrupt_ids = big_ids[:n_corrupt]

    pool = daily_env["pool"]
    first_corrupt = pool.prediction_frames("reporting", ids=corrupt_ids[:1])[corrupt_ids[0]]
    corrupt_dates = list(first_corrupt.index[20:23])
    injected_pool = _pool_with_nan_reporting(
        comstock, pool, {cid: lambda dt: dt.isin(corrupt_dates) for cid in corrupt_ids}
    )

    result = correct_reporting_model(selection, treatment, injected_pool, tid)
    bundle = {"result": result, "corrupt_dates": corrupt_dates}

    return bundle


def test_daily_degraded_timestep_nans_corrected_and_zeroes_usage(degraded_daily):
    """At a timestep where a treatment meter's only contributing cluster has fewer
    than three finite comparison meters, ``corrected`` and ``corrected_unc`` are NaN
    and ``meters_used_fraction`` is 0."""
    result = degraded_daily["result"]
    corrupt_dates = degraded_daily["corrupt_dates"]

    rows = result.corrected.set_index("datetime")
    corrected_series = rows["corrected"]
    unc_series = rows["corrected_unc"]

    for date in corrupt_dates:
        assert np.isnan(corrected_series.loc[date])
        assert np.isnan(unc_series.loc[date])

    finite_dates = [d for d in corrected_series.index if d not in corrupt_dates]
    assert np.isfinite(corrected_series.loc[finite_dates].to_numpy()).all()

    usage = result.cg_meters_used.set_index("datetime")["meters_used_fraction"]
    for date in corrupt_dates:
        assert usage.loc[date] == 0.0

    uncorrupted = [d for d in usage.index if d not in corrupt_dates]
    assert np.allclose(usage.loc[uncorrupted].to_numpy(), 1.0)


@pytest.mark.slow
@pytest.mark.parametrize("results_name", ["daily_results", "billing_results"])
def test_json_roundtrip_preserves_frames_comparison_group_and_periods(request, results_name):
    """A ``CorrectionResult`` keeps its frames, ``cg_ids``, ``cg_meters_used`` (to 15
    significant digits) and ``correction_periods`` through ``to_json``/``from_json``."""
    results = request.getfixturevalue(results_name)
    result = results[next(iter(results))]

    rebuilt = CorrectionResult.from_json(result.to_json())

    pd.testing.assert_frame_equal(result.corrected, rebuilt.corrected)
    pd.testing.assert_frame_equal(result.cg_meters_used, rebuilt.cg_meters_used, rtol=1e-14)
    pd.testing.assert_frame_equal(result.ledger, rebuilt.ledger)
    assert rebuilt.treatment_id == result.treatment_id
    assert rebuilt.tz == result.tz
    assert rebuilt.model_frequency == result.model_frequency
    assert rebuilt.covered_window == result.covered_window
    assert rebuilt.cg_ids == result.cg_ids
    assert rebuilt.correction_periods == result.correction_periods


def test_correction_after_reload_without_baseline_matches_reload_with_it(daily_env):
    """Correction reads no baseline data: a meter corrected on populations
    reloaded with reporting only matches the same reload with baseline attached."""
    tid = daily_env["treatment"].ids[0]
    reloads = {"with": [], "without": []}
    for population in (daily_env["treatment"], daily_env["pool"]):
        reporting = {
            meter_id: population._data.reporting_data(meter_id) for meter_id in population.ids
        }
        reloads["with"].append(_reload_with_reporting(population, reporting))
        reloads["without"].append(
            type(population).from_ndjson(population.to_ndjson(), reporting=reporting)
        )

    results = {
        key: correct_reporting_model(
            daily_env["selection"], treatment, pool, tid, settings=PINNED_SETTINGS
        )
        for key, (treatment, pool) in reloads.items()
    }

    pd.testing.assert_frame_equal(results["without"].corrected, results["with"].corrected)
    pd.testing.assert_frame_equal(results["without"].cg_meters_used, results["with"].cg_meters_used)
    pd.testing.assert_frame_equal(results["without"].ledger, results["with"].ledger)


# ── billing end-to-end ───────────────────────────────────────────────────────


@pytest.mark.slow
def test_billing_end_to_end_rows_start_on_the_reads_month_start(billing_results):
    """The billing test meters read on the first of each month, so every
    corrected row, labelled by its read's start, falls on a month's first day."""
    for result in billing_results.values():
        assert (result.corrected["datetime"].dt.day == 1).all()


# ── mixed-frequency end-to-end ───────────────────────────────────────────────


@pytest.mark.slow
def test_hourly_pool_daily_treatment_cadence_matches_received(mixed_hourly_daily_env):
    """A daily treatment corrects at its received (daily) cadence regardless of
    the comparison pool's finer (hourly) model frequency."""
    for result in mixed_hourly_daily_env["results"].values():
        assert result.model_frequency == "daily"
        assert len(result.corrected) == 365
        assert np.isfinite(result.corrected["corrected"].to_numpy()).all()


def test_finer_pool_billing_treatment_cadence_matches_received(mixed_billing_results):
    """A billing treatment corrects at its own read periods regardless
    of the comparison pool's finer (hourly or daily) model frequency: one row
    per period, labelled by the period start."""
    for result in mixed_billing_results.values():
        assert result.model_frequency == "billing"
        assert list(result.corrected["datetime"]) == [
            start for start, _ in result.correction_periods
        ]


# ── output schema ────────────────────────────────────────────────────────────


def test_output_schema_and_tables(small_billing_env):
    tid = small_billing_env["treatment"].ids[0]

    result = correct_reporting_model(
        small_billing_env["selection"],
        small_billing_env["treatment"],
        small_billing_env["pool"],
        tid,
    )

    assert result.treatment_id == tid
    assert list(result.corrected.columns) == _CORRECTED_COLUMNS
    assert list(result.cg_meters_used.columns) == [
        "id",
        "datetime",
        "meters_used_fraction",
        "clusters_used",
    ]
    assert list(result.ledger.columns) == _LEDGER_COLUMNS
    assert set(result.tables) == {"corrected", "cg_meters_used", "ledger"}
    assert result.corrected["id"].map(type).eq(str).all()
    assert set(result.corrected["id"].unique()) == {tid}
    # every pool meter sits in the one cluster and predicts, in selection order
    assert result.cg_ids == small_billing_env["pool"].ids


# ── observed uncertainty ─────────────────────────────────────────────────────


def _with_observed_unc(population, observed_unc):
    """``population`` built again with ``observed_unc[meter_id]`` attached to each
    meter it names."""
    meters = _meters_from(population)
    for meter_id, unc in observed_unc.items():
        meters[meter_id]["observed_unc"] = unc

    rebuilt = type(population).from_fit_models(meters)

    return rebuilt


def _with_scalar_observed_unc(population):
    """``population`` built again with every meter carrying the scalar
    ``OBSERVED_UNC``."""
    return _with_observed_unc(population, {meter_id: OBSERVED_UNC for meter_id in population.ids})


@pytest.fixture(scope="module")
def observed_unc_billing_env(small_billing_env):
    """``small_billing_env`` with every treatment and pool meter carrying the
    scalar ``OBSERVED_UNC``."""
    env = dict(small_billing_env)
    env["treatment"] = _with_scalar_observed_unc(small_billing_env["treatment"])
    env["pool"] = _with_scalar_observed_unc(small_billing_env["pool"])

    return env


def _correct_small_billing(small_billing_env, treatment=None, pool=None):
    tid = small_billing_env["treatment"].ids[0]
    result = correct_reporting_model(
        small_billing_env["selection"],
        treatment or small_billing_env["treatment"],
        pool or small_billing_env["pool"],
        tid,
    )

    return result


def test_billing_treatment_scalar_observed_unc_applies_once_per_read(observed_unc_billing_env):
    """A billing treatment meter's scalar observed uncertainty is its value for
    each read, whatever the read's day count."""
    treatment = observed_unc_billing_env["treatment"]
    tid = treatment.ids[0]
    observed_unc = {meter_id: OBSERVED_UNC for meter_id in treatment.ids}
    observed_unc[tid] = 2.5
    treatment = _with_observed_unc(treatment, observed_unc)

    result = _correct_small_billing(observed_unc_billing_env, treatment=treatment)

    np.testing.assert_array_equal(
        result.corrected["observed_unc"].to_numpy(), np.full(len(result.corrected), 2.5)
    )


def test_billing_pool_scalar_observed_unc_applies_once_per_read(observed_unc_billing_env):
    """A billing pool meter's scalar observed uncertainty enters each treatment
    read once: the band equals that of a series carrying the scalar on one day
    of each read and 0 on the others."""
    pool = observed_unc_billing_env["pool"]
    scalar_result = _correct_small_billing(observed_unc_billing_env)

    frames = pool.prediction_frames("reporting")
    one_day_series = {}
    for meter_id in pool.ids:
        index = frames[meter_id].index
        series = pd.Series(0.0, index=index)
        for start, end in scalar_result.correction_periods:
            middle = index.get_indexer([start + (end - start) / 2], method="nearest")
            series.iloc[middle] = OBSERVED_UNC
        one_day_series[meter_id] = series

    series_result = _correct_small_billing(
        observed_unc_billing_env, pool=_with_observed_unc(pool, one_day_series)
    )

    np.testing.assert_allclose(
        scalar_result.corrected["corrected_unc"].to_numpy(),
        series_result.corrected["corrected_unc"].to_numpy(),
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    "treatment_env, pool_env, treatment_unc",
    [
        ("small_billing_env", "small_billing_env", 0.0),
        ("observed_unc_billing_env", "small_billing_env", OBSERVED_UNC),
        ("small_billing_env", "observed_unc_billing_env", 0.0),
    ],
    ids=["neither", "treatment_only", "pool_only"],
)
def test_observed_unc_on_either_side_or_neither_corrects(
    request, small_billing_env, treatment_env, pool_env, treatment_unc
):
    """A treatment and pool correct whichever of them carries observed
    uncertainty: the treatment reads its own value, 0 when it carries none, and
    every corrected row has a finite band."""
    treatment = request.getfixturevalue(treatment_env)["treatment"]
    pool = request.getfixturevalue(pool_env)["pool"]

    result = _correct_small_billing(small_billing_env, treatment=treatment, pool=pool)

    corrected = result.corrected
    np.testing.assert_array_equal(
        corrected["observed_unc"].to_numpy(), np.full(len(corrected), treatment_unc)
    )
    assert np.isfinite(corrected["corrected"]).any()
    assert np.isfinite(corrected.loc[np.isfinite(corrected["corrected"]), "corrected_unc"]).all()


def _populations_with_observed_unc(records_env, observed_unc, reporting):
    """``records_env``'s treatment and pool with ``observed_unc[meter_id]`` on each meter
    it names and reporting data replaced where ``reporting`` supplies it."""
    records = {
        meter_id: dict(record, observed_unc=observed_unc.get(meter_id))
        for meter_id, record in records_env["records"].items()
    }
    treatment = TreatmentGroup.from_fit_models(
        _meters_with_overrides(records, records_env["treatment_ids"], reporting)
    )
    pool = ComparisonPool.from_fit_models(
        _meters_with_overrides(records, records_env["pool_ids"], reporting)
    )

    return treatment, pool


def test_treatment_day_with_nan_observed_unc_is_blanked_out_of_savings(daily_records_env):
    """A treatment day its observed-uncertainty series holds NaN at is missing:
    its observed and observed_unc are NaN, so savings leave it out and the
    total's band stays finite."""
    tid = daily_records_env["treatment_ids"][0]
    index = daily_records_env["records"][tid]["reporting_data"].df.index
    unc = pd.Series(OBSERVED_UNC, index=index)
    unc.iloc[10] = np.nan
    treatment, pool = _populations_with_observed_unc(daily_records_env, {tid: unc}, {})

    result = correct_reporting_model(daily_records_env["selection"], treatment, pool, tid)

    row = result.corrected.set_index("datetime").loc[index[10]]
    assert np.isnan(row["observed"])
    assert np.isnan(row["observed_unc"])
    total = compute_savings(result, aggregation="total").savings.iloc[0]
    assert np.isfinite(total["savings_unc"])
    assert total["coverage"] < 1.0


def test_reload_on_new_reporting_corrects_as_fresh_populations_with_the_saved_observed_unc(
    daily_records_env,
):
    """Populations saved with observed-uncertainty series and reloaded on new
    reporting data correct, under a saved selection, exactly as populations
    built fresh on that data with the same series do."""
    ids = daily_records_env["treatment_ids"] + daily_records_env["pool_ids"]
    tid = daily_records_env["treatment_ids"][0]
    observed_unc = {}
    for meter_id in ids:
        unc = pd.Series(
            OBSERVED_UNC, index=daily_records_env["records"][meter_id]["reporting_data"].df.index
        )
        unc.iloc[::50] = np.nan
        observed_unc[meter_id] = unc
    saved = _populations_with_observed_unc(daily_records_env, observed_unc, {})
    new_reporting = {
        meter_id: _reporting_override(
            daily_records_env, meter_id, lambda raw: raw.iloc[: len(raw) // 2]
        )
        for meter_id in ids
    }
    selection = ComparisonGroupSelection.from_json(daily_records_env["selection"].to_json())
    reloaded = [_reload_with_reporting(population, new_reporting) for population in saved]
    fresh = _populations_with_observed_unc(daily_records_env, observed_unc, new_reporting)

    results = [
        correct_reporting_model(selection, treatment, pool, tid)
        for treatment, pool in (reloaded, fresh)
    ]

    pd.testing.assert_frame_equal(results[0].corrected, results[1].corrected)
    pd.testing.assert_frame_equal(results[0].ledger, results[1].ledger)


# ── comparison-group membership and weights ──────────────────────────────────


def test_cluster_weights_renormalize_when_a_selected_cluster_has_no_columns(small_billing_env):
    """A treatment meter's selected cluster with no usable comparison meter drops
    out and the remaining clusters' weights renormalize to sum 1: weights
    0.5 / 0.3 / 0.2 with cluster 1 unusable correct the meter exactly as
    weights 5/7 / 2/7 over clusters 0 and 2 alone."""
    treatment = small_billing_env["treatment"]
    pool_ids = small_billing_env["pool"].ids
    tid = treatment.ids[0]
    cluster_of = {p: 0 for p in pool_ids[:3]}
    cluster_of.update({p: 1 for p in pool_ids[3:5]})
    cluster_of.update({p: 2 for p in pool_ids[5:]})
    unusable_ids = pool_ids[3:5]
    pool = ComparisonPool.from_fit_models(
        _meters_from(small_billing_env["pool"], drop_reporting=unusable_ids)
    )
    kept_ids = [p for p in pool_ids if p not in unusable_ids]
    three_weights = {"pct_cluster_0": 0.5, "pct_cluster_1": 0.3, "pct_cluster_2": 0.2}
    two_weights = {"pct_cluster_0": 5 / 7, "pct_cluster_2": 2 / 7}
    selections = {
        "three_clusters": _manual_clustering_selection(
            treatment.ids,
            pool_ids,
            cluster_of,
            {t: three_weights for t in treatment.ids},
            treatment.tz,
        ),
        "two_clusters": _manual_clustering_selection(
            treatment.ids,
            kept_ids,
            cluster_of,
            {t: two_weights for t in treatment.ids},
            treatment.tz,
        ),
    }

    results = {
        name: correct_reporting_model(selection, treatment, pool, tid)
        for name, selection in selections.items()
    }

    pd.testing.assert_frame_equal(
        results["three_clusters"].corrected, results["two_clusters"].corrected, rtol=1e-12
    )


def test_column_correlations_over_a_subset_equal_the_full_pool_restriction(small_billing_env):
    """Correlations over a subset of pool columns equal the full-pool correlations
    restricted to those columns, since ``_column_correlations`` works per column over
    finite pairs."""
    pool = small_billing_env["pool"]
    _, p_ids, observed, modeled, *_ = pool.prediction_matrices("reporting")

    full = _column_correlations(
        np.asarray(observed, dtype=np.float64), np.asarray(modeled, dtype=np.float64)
    )

    subset = [1, 3, 4]
    _, _, s_obs, s_mod, *_ = pool.prediction_matrices("reporting", ids=[p_ids[c] for c in subset])
    restricted = _column_correlations(
        np.asarray(s_obs, dtype=np.float64), np.asarray(s_mod, dtype=np.float64)
    )

    np.testing.assert_array_equal(restricted, full[subset])


def test_clusters_used_reflects_per_cluster_drop(small_billing_env):
    """``clusters_used`` counts, per read period, the clusters with at least three
    finite meters, so it falls from 2 to 1 only at the period where one cluster
    loses a meter."""
    treatment = small_billing_env["treatment"]
    pool = small_billing_env["pool"]
    pool_ids = pool.ids
    tid = treatment.ids[0]

    # cluster 1 gets the first 3 pool meters (bare minimum to survive); cluster
    # 0 gets the remaining 5 (never drops below 3 under a single corruption)
    cluster_of = {p: 0 for p in pool_ids}
    for p in pool_ids[:3]:
        cluster_of[p] = 1
    weights = {
        tid: {"pct_cluster_0": 0.6, "pct_cluster_1": 0.4},
        treatment.ids[1]: {"pct_cluster_0": 1.0},
    }
    selection = _manual_clustering_selection(
        treatment.ids, pool_ids, cluster_of, weights, treatment.tz
    )

    injected_pool = ComparisonPool.from_fit_models(_meters_from(pool))
    pred = injected_pool.prediction_frames("reporting")
    # NaN one cluster-1 meter's whole March read, leaving cluster 1 with two finite meters there
    daily_index = pred[pool_ids[0]].index
    march = daily_index[daily_index.month == 3]
    pred[pool_ids[0]].loc[march, "observed"] = np.nan

    result = correct_reporting_model(selection, treatment, injected_pool, tid)

    usage = result.cg_meters_used.set_index("datetime")["clusters_used"]
    march_start = pd.Timestamp("2019-03-01", tz=treatment.tz)

    assert usage.loc[march_start] == 1
    other_dates = [d for d in usage.index if d != march_start]
    assert (usage.loc[other_dates] == 2).all()


@pytest.mark.parametrize(
    "window, starts, covered_end",
    [
        (("2019-04-01", "2019-06-30"), ["2019-04-01", "2019-05-01", "2019-06-01"], "2019-06-30"),
        (("2019-04-15", "2019-05-15"), ["2019-04-01", "2019-05-01"], "2019-05-31"),
    ],
    ids=["window_on_read_bounds", "window_inside_reads"],
)
def test_window_keeps_each_billing_read_it_overlaps_whole(
    small_billing_env, window, starts, covered_end
):
    """A billing read is kept whole when any of its days falls in ``window``,
    whether it starts before the window or ends after it, and the covered
    window runs from the first kept read's start through the last one's final
    day."""
    tz = "America/Chicago"
    start, end = (pd.Timestamp(bound, tz=tz) for bound in window)

    result = correct_reporting_model(
        small_billing_env["selection"],
        small_billing_env["treatment"],
        small_billing_env["pool"],
        small_billing_env["treatment"].ids[0],
        window=(start, end),
    )

    expected = pd.DatetimeIndex(starts).tz_localize(tz).as_unit("ns")
    pd.testing.assert_index_equal(
        pd.DatetimeIndex(result.corrected["datetime"]), expected, check_names=False
    )
    assert result.covered_window == (expected[0], pd.Timestamp(covered_end, tz=tz))


def test_window_bounds_inside_a_day_keep_that_days_daily_row(daily_records_env):
    """A daily row is its whole local day, so a ``window`` from 08:00 on one day
    to 08:00 on a later one emits every day from the first through the last."""
    treatment, pool = _populations_with_reporting(daily_records_env)
    tid = daily_records_env["treatment_ids"][0]
    days = pd.date_range("2019-04-01", "2019-04-03", freq="D", tz="America/Chicago")
    window = (days[0] + pd.Timedelta(hours=8), days[-1] + pd.Timedelta(hours=8))

    result = correct_reporting_model(
        daily_records_env["selection"], treatment, pool, tid, window=window
    )

    assert list(result.corrected["datetime"]) == list(days)


def test_window_keeps_the_hourly_rows_from_its_start_through_its_end(
    hourly_records_env, pool_at_hour
):
    """An hourly treatment's emitted rows are the hours from ``window``'s start
    through its end."""
    tid = hourly_records_env["treatment_ids"][0]
    treatment = TreatmentGroup.from_fit_models(
        _meters_with_overrides(hourly_records_env["records"], [tid], {})
    )
    hours = pd.date_range("2019-04-01 08:00", periods=6, freq="h", tz="America/Chicago")

    result = correct_reporting_model(
        hourly_records_env["selection"],
        treatment,
        pool_at_hour("hourly", 0),
        tid,
        window=(hours[0], hours[-1]),
    )

    assert list(result.corrected["datetime"]) == list(hours)


def test_window_correction_matches_full_correction_on_its_rows(daily_records_env):
    """A timestep's ``corrected`` and ``cg_meters_used`` are the same under any
    ``window``, even one over which a pool meter's outage alone would fail the
    coverage floor."""
    start = pd.Timestamp("2019-04-01", tz="America/Chicago")
    end = pd.Timestamp("2019-06-30", tz="America/Chicago")
    tid = daily_records_env["treatment_ids"][0]
    hole_id = daily_records_env["pool_ids"][0]

    def blank_half_may(raw):
        raw = raw.copy()
        in_hole = (raw["datetime"].dt.month == 5) & (raw["datetime"].dt.day <= 15)
        raw.loc[in_hole, "observed"] = np.nan

        return raw

    holed = _reporting_override(daily_records_env, hole_id, blank_half_may)
    treatment, pool = _populations_with_reporting(
        daily_records_env, pool_overrides={hole_id: holed}
    )
    args = (daily_records_env["selection"], treatment, pool)

    full = correct_reporting_model(*args, tid)
    sub = correct_reporting_model(*args, tid, window=(start, end))

    assert hole_id in full.cg_ids, f"{hole_id} excluded over the full span: {full.cg_ids}"
    assert sub.cg_ids == full.cg_ids

    for frame in ("corrected", "cg_meters_used"):
        full_frame = getattr(full, frame)
        in_period = full_frame["datetime"].between(start, end)
        expected = full_frame[in_period].reset_index(drop=True)
        pd.testing.assert_frame_equal(getattr(sub, frame), expected, check_exact=True)


# ── received-cadence reduction ───────────────────────────────────────────────


def test_billing_correction_bins_treatment_to_read_periods(small_billing_env):
    """A billing treatment corrects at its read periods: one row per period,
    labelled by the period start, whose ``observed`` is the sum of the period's
    daily ``observed``."""
    tid = small_billing_env["treatment"].ids[0]

    result = correct_reporting_model(
        small_billing_env["selection"],
        small_billing_env["treatment"],
        small_billing_env["pool"],
        tid,
    )

    periods = result.correction_periods
    assert periods

    own = small_billing_env["treatment"].prediction_frames("reporting", ids=[tid])[tid]
    rows = result.corrected.set_index("datetime")

    assert list(rows.index) == [start for start, _ in periods]

    start, end = periods[len(periods) // 2]
    span = own["observed"][(own.index >= start) & (own.index <= end)]
    expected = float(np.nansum(span.to_numpy()))

    assert rows.loc[start, "observed"] == pytest.approx(expected)


@pytest.mark.parametrize("missing_column", ["observed", "modeled_unc"])
def test_billing_read_with_a_missing_day_scales_observed_and_modeled_over_the_same_days(
    small_billing_env, missing_column
):
    """A day missing observed or modeled_unc inside a read leaves the read's
    observed, modeled and uncertainty totals, and each is the remaining days'
    total scaled by read days over present days, so the read compares like with
    like."""
    tid = small_billing_env["treatment"].ids[0]
    treatment = TreatmentGroup.from_fit_models(_meters_from(small_billing_env["treatment"]))
    clean = correct_reporting_model(
        small_billing_env["selection"], treatment, small_billing_env["pool"], tid
    )
    own = treatment.prediction_frames("reporting", ids=[tid])[tid]
    period_start, period_end = clean.correction_periods[3]
    in_period = (own.index >= period_start) & (own.index <= period_end)
    hole = own.index[in_period][5]
    own.loc[hole, missing_column] = np.nan

    holed = correct_reporting_model(
        small_billing_env["selection"], treatment, small_billing_env["pool"], tid
    )

    assert holed.correction_periods == clean.correction_periods
    kept = in_period & (own.index != hole)
    scale = in_period.sum() / kept.sum()
    row = holed.corrected.set_index("datetime").loc[period_start]
    assert row["observed"] == pytest.approx(own.loc[kept, "observed"].sum() * scale)
    assert row["modeled"] == pytest.approx(own.loc[kept, "modeled"].sum() * scale)
    assert row["modeled_unc"] == pytest.approx(
        np.sqrt((own.loc[kept, "modeled_unc"] ** 2).sum()) * scale
    )


def test_billing_missing_pool_period_degrades_to_nan_not_zero(small_billing_env):
    """A read period with no finite pool ``observed`` in the single cluster leaves
    ``corrected`` NaN at that period and finite elsewhere."""
    treatment = small_billing_env["treatment"]
    tid = treatment.ids[0]

    injected_pool = ComparisonPool.from_fit_models(_meters_from(small_billing_env["pool"]))
    pred = injected_pool.prediction_frames("reporting")
    for pid in injected_pool.ids:
        daily_index = pred[pid].index
        march = daily_index[daily_index.month == 3]
        pred[pid].loc[march, "observed"] = np.nan

    result = correct_reporting_model(small_billing_env["selection"], treatment, injected_pool, tid)

    rows = result.corrected.set_index("datetime")
    march_start = pd.Timestamp("2019-03-01", tz=treatment.tz)

    assert np.isnan(rows.loc[march_start, "corrected"])
    other = [d for d in rows.index if d != march_start]
    assert np.isfinite(rows.loc[other, "corrected"].to_numpy()).all()


@pytest.mark.parametrize("missing_column", ["observed", "modeled_unc"])
def test_too_few_cg_meters_guard_counts_meters_with_a_finite_period_total(
    small_billing_env, missing_column
):
    """A pool meter with no finite observed, or no finite modeled_unc, has every
    read voided and leaves the count with an excluding ledger row, so four of
    eight meters with a finite read total raise the too-few-cg-meters guard, its
    detail counting those four."""
    treatment = small_billing_env["treatment"]
    tid = treatment.ids[0]
    pool = ComparisonPool.from_fit_models(_meters_from(small_billing_env["pool"]))
    pred = pool.prediction_frames("reporting")
    for pid in pool.ids[:4]:
        pred[pid][missing_column] = np.nan

    with pytest.raises(MeterCorrectionError) as excinfo:
        correct_reporting_model(small_billing_env["selection"], treatment, pool, tid)

    ledger = excinfo.value.ledger
    guard = ledger[(ledger["id"] == tid) & (ledger["origin"] == "correction_guard")]
    assert list(guard["detail"]) == [
        "4 comparison-group meters with a finite period total and uncertainty"
    ]
    no_total = ledger[ledger["reason"] == "no period with finite observed and modeled totals"]
    assert sorted(no_total["id"]) == sorted(map(str, pool.ids[:4]))
    assert no_total["excluded"].all()


def test_too_few_cg_meters_guard_leaves_out_meters_without_a_finite_uncertainty(daily_records_env):
    """A pool meter whose modeled uncertainty is NaN at every row is one the
    kernel never reads, so it leaves the count with an excluding ledger row:
    two such meters of six leave four, below the default five."""
    treatment, pool = _populations_with_reporting(daily_records_env)
    tid = daily_records_env["treatment_ids"][0]
    no_unc_ids = daily_records_env["pool_ids"][:2]
    pred = pool.prediction_frames("reporting")
    for pid in no_unc_ids:
        pred[pid]["modeled_unc"] = np.nan

    with pytest.raises(MeterCorrectionError) as excinfo:
        correct_reporting_model(daily_records_env["selection"], treatment, pool, tid)

    ledger = excinfo.value.ledger
    guard = ledger[(ledger["id"] == tid) & (ledger["origin"] == "correction_guard")]
    assert guard["detail"].str.startswith("4 ").tolist() == [True]
    no_unc = ledger[ledger["reason"] == "no period with finite totals and uncertainties"]
    assert sorted(no_unc["id"]) == sorted(no_unc_ids)
    assert no_unc["excluded"].all()


@pytest.mark.parametrize(
    "records_env_name", ["daily_records_env", "billing_records_env", "hourly_records_env"]
)
def test_reporting_prediction_index_is_the_reporting_data_index(request, records_env_name):
    """A meter's reporting prediction sits on its reporting data's index, the
    rows reporting coverage counts."""
    records_env = request.getfixturevalue(records_env_name)
    treatment, _ = _populations_with_reporting(records_env)
    tid = records_env["treatment_ids"][0]

    prediction = treatment.prediction_frames("reporting", ids=[tid])[tid]

    assert prediction.index.equals(treatment._data.reporting_data(tid).df.index)


# ── meter-level guards ───────────────────────────────────────────────────────


def _absent_from_population_case(small_billing_env):
    """A treatment id the population never held."""
    selection = small_billing_env["selection"]
    treatment = small_billing_env["treatment"]
    pool = small_billing_env["pool"]
    tid = "not-a-real-meter"

    return selection, treatment, pool, tid


def _absent_from_selection_case(small_billing_env):
    """A valid selection that only mentions the first treatment meter."""
    treatment = small_billing_env["treatment"]
    pool = small_billing_env["pool"]
    tids = treatment.ids
    weights = {tids[0]: {"pct_cluster_0": 1.0}}
    selection = _manual_clustering_selection(
        [tids[0]], pool.ids, small_billing_env["cluster_of"], weights, treatment.tz
    )
    tid = tids[1]

    return selection, treatment, pool, tid


def _short_baseline_case(small_billing_env):
    """A real selection over a treatment meter with a single baseline month,
    which the ``MONTH`` loadshape check leaves out of ``treatment_weights``."""
    pool = small_billing_env["pool"]
    tid = small_billing_env["treatment"].ids[1]
    meters = {}

    for meter_id, rec in small_billing_env["treatment"]._meters.items():
        baseline_data = small_billing_env["treatment"]._data.baseline_data(meter_id)
        if meter_id == tid:
            baseline_data = copy.deepcopy(baseline_data)
            baseline_data._df = baseline_data._df.head(6)
        meters[meter_id] = {
            "model": rec.model,
            "baseline_data": baseline_data,
            "reporting_data": small_billing_env["treatment"]._data.reporting_data(meter_id),
        }

    treatment = TreatmentGroup.from_fit_models(meters)
    selection = select_comparison_group(
        treatment,
        pool,
        method="random_sampling",
        method_settings=RandomSamplingSettings(
            n_meters_total=6, n_meters_per_treatment=None, seed=0
        ),
    )

    return selection, treatment, pool, tid


def _nan_weights_case(small_billing_env):
    treatment = small_billing_env["treatment"]
    pool = small_billing_env["pool"]
    tids = treatment.ids
    weights = {t: {"pct_cluster_0": 1.0} for t in tids}
    weights[tids[0]] = {"pct_cluster_0": np.nan}
    selection = _manual_clustering_selection(
        tids, pool.ids, small_billing_env["cluster_of"], weights, treatment.tz
    )
    tid = tids[0]

    return selection, treatment, pool, tid


def _too_few_cg_meters_case(small_billing_env):
    """The meter draws only on a three-member cluster, below the default
    ``min_cg_meters`` of five."""
    treatment = small_billing_env["treatment"]
    pool = small_billing_env["pool"]
    tids = treatment.ids
    pool_ids = pool.ids
    cluster_of = {p: 0 for p in pool_ids}
    for p in pool_ids[:3]:
        cluster_of[p] = 1
    weights = {
        tids[0]: {"pct_cluster_0": 1.0, "pct_cluster_1": 0.0},
        tids[1]: {"pct_cluster_0": 0.0, "pct_cluster_1": 1.0},
    }
    selection = _manual_clustering_selection(tids, pool_ids, cluster_of, weights, treatment.tz)
    tid = tids[1]

    return selection, treatment, pool, tid


def _no_cg_meters_case(small_billing_env):
    """No pool meter carries reporting data, so every comparison-group member is
    dropped."""
    pool = small_billing_env["pool"]
    pool_without_reporting = ComparisonPool.from_fit_models(
        _meters_from(pool, drop_reporting=pool.ids)
    )
    treatment = small_billing_env["treatment"]

    return small_billing_env["selection"], treatment, pool_without_reporting, treatment.ids[0]


def _missing_reporting_case(small_billing_env):
    selection = small_billing_env["selection"]
    pool = small_billing_env["pool"]
    tids = small_billing_env["treatment"].ids
    tid = tids[0]
    treatment = TreatmentGroup.from_fit_models(
        _meters_from(small_billing_env["treatment"], drop_reporting=(tid,))
    )

    return selection, treatment, pool, tid


def _prediction_failure_case(small_billing_env):
    selection = small_billing_env["selection"]
    pool = small_billing_env["pool"]
    tids = small_billing_env["treatment"].ids
    tid = tids[0]
    treatment = _rebuilt_with_disqualified_model(small_billing_env["treatment"], tid)

    return selection, treatment, pool, tid


@pytest.mark.parametrize(
    "build_case, origin, reason",
    [
        (
            _absent_from_population_case,
            "correction_guard",
            "treatment meter absent from the treatment population",
        ),
        (
            _absent_from_selection_case,
            "correction_guard",
            "treatment meter absent from selection",
        ),
        (
            _short_baseline_case,
            "correction_guard",
            "treatment meter absent from selection",
        ),
        (_nan_weights_case, "correction_guard", "all-NaN cluster weights"),
        (
            _too_few_cg_meters_case,
            "correction_guard",
            "fewer than 5 comparison-group meters available",
        ),
        (
            _no_cg_meters_case,
            "correction_guard",
            "fewer than 5 comparison-group meters available",
        ),
        (_missing_reporting_case, "correction_guard", "missing reporting data"),
        (_prediction_failure_case, "model", "model prediction failed"),
    ],
    ids=[
        "meter_absent_from_population",
        "meter_absent_from_selection",
        "short_baseline_excluded_at_selection",
        "all_nan_cluster_weights",
        "fewer_than_five_cg_meters",
        "every_cg_member_dropped",
        "missing_reporting_data",
        "prediction_failure",
    ],
)
def test_meter_guard_raises_with_its_ledger_row(small_billing_env, build_case, origin, reason):
    """Every meter-level guard raises ``MeterCorrectionError`` carrying the ledger
    row that names what broke."""
    selection, treatment, pool, tid = build_case(small_billing_env)

    with pytest.raises(MeterCorrectionError) as excinfo:
        correct_reporting_model(selection, treatment, pool, tid)

    ledger = excinfo.value.ledger
    rows = ledger[ledger["id"] == tid]
    assert len(rows) == 1
    row = rows.iloc[0]
    assert row["stage"] == "correction"
    assert row["origin"] == origin
    assert row["reason"] == reason
    assert reason in str(excinfo.value)


def _daily_nan_weights(request):
    records_env = request.getfixturevalue("daily_records_env")
    treatment, pool = _populations_with_reporting(records_env)
    tids = records_env["treatment_ids"]
    pool_ids = records_env["pool_ids"]
    weights = {t: {"pct_cluster_0": 1.0} for t in tids}
    weights[tids[0]] = {"pct_cluster_0": np.nan}
    selection = _manual_clustering_selection(
        tids, pool_ids, {p: 0 for p in pool_ids}, weights, treatment.tz
    )

    return selection, treatment, pool, tids[0]


def _billing_case(build_case):
    def build(request):
        return build_case(request.getfixturevalue("small_billing_env"))

    return build


@pytest.mark.parametrize(
    "build_case",
    [
        _billing_case(_absent_from_selection_case),
        _billing_case(_nan_weights_case),
        _billing_case(_too_few_cg_meters_case),
        _daily_nan_weights,
    ],
    ids=[
        "billing_absent_from_selection",
        "billing_all_nan_cluster_weights",
        "billing_fewer_than_five_cg_meters",
        "daily_all_nan_cluster_weights",
    ],
)
def test_no_algorithm_corrects_without_a_comparison_group(request, build_case):
    """With no correction algorithm the comparison group is never read, so a
    meter absent from the selection, with all-NaN cluster weights or with a
    short group is returned with ``corrected`` equal to ``modeled``."""
    selection, treatment, pool, tid = build_case(request)

    result = correct_reporting_model(
        selection, treatment, pool, tid, settings=CGCorrectionSettings(algorithm=None)
    )

    corrected = result.corrected
    assert len(corrected) > 0
    np.testing.assert_array_equal(corrected["corrected"], corrected["modeled"])
    assert (result.cg_meters_used["meters_used_fraction"] == 0.0).all()


def test_guarded_meter_does_not_stop_its_neighbour(small_billing_env):
    """The guards are per meter: a treatment meter with all-NaN weights raises
    while the caller's next meter corrects normally off the same selection."""
    tids = small_billing_env["treatment"].ids
    selection, treatment, pool, nan_weights_id = _nan_weights_case(small_billing_env)
    neighbour_id = tids[1]

    with pytest.raises(MeterCorrectionError):
        correct_reporting_model(selection, treatment, pool, nan_weights_id)

    result = correct_reporting_model(selection, treatment, pool, neighbour_id)

    assert result.treatment_id == neighbour_id
    assert not result.corrected.empty


def test_billing_reads_of_identical_usage_are_corrected_one_period_per_read(billing_records_env):
    """A billing meter whose reporting reads all carry the same usage, so every
    day spreads to the same value, is corrected at one period per read, each
    opening on its read's day."""
    flat_id = billing_records_env["treatment_ids"][1]
    flat = _reporting_override(billing_records_env, flat_id, lambda raw: raw.assign(observed=123.0))
    treatment, pool = _populations_with_reporting(
        billing_records_env, treatment_overrides={flat_id: flat}
    )

    result = correct_reporting_model(billing_records_env["selection"], treatment, pool, flat_id)

    starts = [start for start, _ in result.correction_periods]
    assert len(starts) > 1
    assert starts == [day.normalize() for day in flat.read_starts if day.normalize() >= starts[0]]


def test_invalid_window_raises(small_billing_env):
    start = pd.Timestamp("2019-06-30", tz="America/Chicago")
    end = pd.Timestamp("2019-04-01", tz="America/Chicago")

    with pytest.raises(ValueError, match="invalid window"):
        correct_reporting_model(
            small_billing_env["selection"],
            small_billing_env["treatment"],
            small_billing_env["pool"],
            small_billing_env["treatment"].ids[0],
            window=(start, end),
        )


def test_billing_treatment_holding_no_read_raises_with_its_ledger_row(billing_records_env):
    """A billing treatment meter whose reporting data has no observed usage, so
    no read, cannot be corrected even where the coverage floor is 0."""
    tid = billing_records_env["treatment_ids"][0]
    no_read_reporting = _reporting_override(
        billing_records_env, tid, lambda raw: raw.assign(observed=np.nan)
    )
    treatment, pool = _populations_with_reporting(
        billing_records_env, treatment_overrides={tid: no_read_reporting}
    )

    with pytest.raises(MeterCorrectionError) as excinfo:
        correct_reporting_model(
            billing_records_env["selection"],
            treatment,
            pool,
            tid,
            settings=CGCorrectionSettings(min_reporting_coverage=0.0),
        )

    ledger = excinfo.value.ledger
    rows = ledger[(ledger["id"] == tid) & ledger["excluded"]]
    assert list(rows["reason"]) == ["reporting data holds no billing read"]
    assert list(rows["origin"]) == ["reporting_data"]


def test_comparison_group_of_an_all_nan_weights_meter_is_empty(small_billing_env):
    treatment = small_billing_env["treatment"]
    pool = small_billing_env["pool"]
    tid = treatment.ids[0]
    weights = {t: {"pct_cluster_0": 1.0} for t in treatment.ids}
    weights[tid] = {"pct_cluster_0": np.nan}
    selection = _manual_clustering_selection(
        treatment.ids, pool.ids, small_billing_env["cluster_of"], weights, treatment.tz
    )

    members, _ = selection._comparison_group(treatment.ids[1])

    assert selection._comparison_group(tid) == ([], {})
    assert [meter_id for meter_id, _ in members] == pool.ids


def test_timezone_mismatch_raises(small_billing_env):
    mismatched_pool = copy.copy(small_billing_env["pool"])
    mismatched_pool.tz = "America/New_York"

    with pytest.raises(ValueError, match="timezone"):
        correct_reporting_model(
            small_billing_env["selection"],
            small_billing_env["treatment"],
            mismatched_pool,
            small_billing_env["treatment"].ids[0],
        )


def test_selection_timezone_mismatch_raises(small_billing_env):
    mismatched_selection = copy.copy(small_billing_env["selection"])
    mismatched_selection.tz = "America/New_York"

    with pytest.raises(ValueError, match="selection timezone America/New_York"):
        correct_reporting_model(
            mismatched_selection,
            small_billing_env["treatment"],
            small_billing_env["pool"],
            small_billing_env["treatment"].ids[0],
        )


_GIVEN_WINDOW_BOUND = pd.Timestamp("2019-04-01", tz="America/Chicago")


@pytest.mark.parametrize(
    ("window", "on_open_side"),
    [
        ((_GIVEN_WINDOW_BOUND, None), operator.ge),
        ((None, _GIVEN_WINDOW_BOUND), operator.le),
    ],
    ids=["open_end", "open_start"],
)
def test_open_ended_window_keeps_every_row_on_its_open_side(
    small_billing_env, window, on_open_side
):
    """A ``None`` bound leaves that side of ``window`` unbounded: the rows emitted
    are the full correction's rows on the given bound's side."""
    args = (
        small_billing_env["selection"],
        small_billing_env["treatment"],
        small_billing_env["pool"],
        small_billing_env["treatment"].ids[0],
    )
    full = correct_reporting_model(*args).corrected

    result = correct_reporting_model(*args, window=window)
    expected = full[on_open_side(full["datetime"], _GIVEN_WINDOW_BOUND)]

    assert 0 < len(expected) < len(full)
    pd.testing.assert_frame_equal(result.corrected, expected.reset_index(drop=True))


def test_window_holding_no_reporting_row_emits_no_rows_and_no_covered_window(small_billing_env):
    tz = "America/Chicago"
    window = (pd.Timestamp("2030-01-01", tz=tz), pd.Timestamp("2030-12-31", tz=tz))

    result = correct_reporting_model(
        small_billing_env["selection"],
        small_billing_env["treatment"],
        small_billing_env["pool"],
        small_billing_env["treatment"].ids[0],
        window=window,
    )

    assert result.corrected.empty
    assert result.cg_meters_used.empty
    assert result.covered_window is None


def test_from_json_rejects_an_unsupported_schema_version(small_billing_env):
    result = correct_reporting_model(
        small_billing_env["selection"],
        small_billing_env["treatment"],
        small_billing_env["pool"],
        small_billing_env["treatment"].ids[0],
    )
    payload = json.loads(result.to_json())
    payload["header"]["schema_version"] = -1

    with pytest.raises(ValueError, match="Unsupported schema_version -1"):
        CorrectionResult.from_json(json.dumps(payload))


def test_coarser_pool_than_treatment_raises(daily_records_env, comstock, serialized_models):
    """The cross-population fineness rule at correction: a comparison pool
    coarser than the treatment (billing pool, daily treatment) is a validation
    error naming both model frequencies."""
    ids = comstock.ids("billing")
    treatment, _ = _populations_with_reporting(daily_records_env)
    pool = ComparisonPool.from_fit_models(comstock.meters(serialized_models, "billing", ids[:6]))

    with pytest.raises(ValueError, match="billing.*coarser.*daily"):
        correct_reporting_model(
            daily_records_env["selection"], treatment, pool, daily_records_env["treatment_ids"][0]
        )


# ── pool-side drops ──────────────────────────────────────────────────────────


_SPAN_COVERAGE_REASON = "reporting coverage below minimum over the treatment meter's reporting span"


def _ledger_row(result, meter_id):
    return result.ledger.set_index("id").loc[meter_id]


def _coverage_from_detail(row):
    """The coverage a ``reporting_coverage`` ledger row records in its detail."""
    match = _COVERAGE_DETAIL_PATTERN.search(row["detail"])
    assert match, f"no reporting span coverage in detail {row['detail']!r}"
    coverage = float(match.group(1))

    return coverage


@pytest.fixture(scope="module")
def pool_missing_reporting(small_billing_env):
    """One treatment meter corrected against a pool whose first two meters carry
    no reporting data at all."""
    missing_ids = small_billing_env["pool"].ids[:2]
    pool = ComparisonPool.from_fit_models(
        _meters_from(small_billing_env["pool"], drop_reporting=missing_ids)
    )
    tid = small_billing_env["treatment"].ids[0]
    result = correct_reporting_model(
        small_billing_env["selection"], small_billing_env["treatment"], pool, tid
    )
    bundle = {"result": result, "missing_ids": missing_ids, "tid": tid}

    return bundle


def test_pool_meters_missing_reporting_are_excluded(pool_missing_reporting):
    """Pool meters without reporting data drop out of the matrices and are
    recorded on this meter's ledger; the six remaining comparison meters keep the
    correction whole."""
    result = pool_missing_reporting["result"]

    recorded = result.ledger[result.ledger["reason"] == "missing reporting data"]
    assert set(recorded["id"]) == set(pool_missing_reporting["missing_ids"])
    assert (recorded["stage"] == "correction").all()
    assert (recorded["origin"] == "reporting_data").all()
    assert not result.corrected.empty


def test_cg_member_absent_from_pool_is_recorded(small_billing_env, comstock, serialized_models):
    """A comparison-group member the given pool lacks is recorded on this
    meter's ledger as absent from the pool population, and the seven members
    the pool holds keep the correction going."""
    ids = small_billing_env["ids"]
    absent = str(ids[2])
    pool = ComparisonPool.from_fit_models(comstock.meters(serialized_models, "billing", ids[3:10]))
    tid = small_billing_env["treatment"].ids[0]

    result = correct_reporting_model(
        small_billing_env["selection"], small_billing_env["treatment"], pool, tid
    )

    row = _ledger_row(result, absent)
    assert row["stage"] == "correction"
    assert row["origin"] == "pool_membership"
    assert row["reason"] == "comparison-group member absent from the pool population"
    assert sorted(result.cg_ids) == sorted(str(meter_id) for meter_id in ids[3:10]), (
        f"expected the seven pool-held members, got {result.cg_ids}"
    )
    assert not result.corrected.empty


def test_json_roundtrip_with_nan_uncertainty(pool_missing_reporting):
    """A NaN ``corrected_unc`` and a non-empty ledger's bool ``excluded`` and str
    ``severity`` come through the JSON roundtrip unchanged."""
    result = copy.deepcopy(pool_missing_reporting["result"])
    result.corrected.loc[0, "corrected_unc"] = np.nan

    rebuilt = CorrectionResult.from_json(result.to_json())

    assert np.isnan(rebuilt.corrected["corrected_unc"].iloc[0])
    pd.testing.assert_frame_equal(result.corrected, rebuilt.corrected)
    pd.testing.assert_frame_equal(result.ledger, rebuilt.ledger)
    assert not result.ledger.empty
    assert rebuilt.ledger["excluded"].dtype == bool
    assert rebuilt.ledger["severity"].map(type).eq(str).all()


def test_failed_pool_meter_is_ledgered_in_every_call_that_selects_it(small_billing_env):
    """``prediction_frames`` caches successes only, so a pool meter whose reporting
    prediction raises is predicted again, and ledgered again, in every call that
    selects it."""
    disqualified_id = small_billing_env["pool"].ids[0]
    tids = small_billing_env["treatment"].ids
    pool = _rebuilt_with_disqualified_model(small_billing_env["pool"], disqualified_id)

    results = [
        correct_reporting_model(
            small_billing_env["selection"], small_billing_env["treatment"], pool, tids[0]
        ),
        correct_reporting_model(
            small_billing_env["selection"], small_billing_env["treatment"], pool, tids[1]
        ),
        correct_reporting_model(
            small_billing_env["selection"], small_billing_env["treatment"], pool, tids[0]
        ),
    ]

    for result in results:
        row = _ledger_row(result, disqualified_id)
        assert row["stage"] == "correction"
        assert row["origin"] == "model"
        assert row["reason"] == "model prediction failed"
        # the remaining seven comparison meters keep the correction whole
        assert not result.corrected.empty


def test_pool_meter_whose_prediction_raises_value_error_is_ledgered(small_billing_env):
    """A pool meter whose reporting prediction raises ``ValueError``, as a model
    does for reporting data missing one of its features, is dropped and ledgered
    and the correction completes on the rest."""
    failing_id = small_billing_env["pool"].ids[0]
    model = copy.deepcopy(small_billing_env["pool"].meter(failing_id).model)
    pool = ComparisonPool.from_fit_models(
        _meters_from(small_billing_env["pool"], models={failing_id: model})
    )

    def predict(*args, **kwargs):
        raise ValueError("Reporting data is missing the following features: {'ghi'}")

    model.predict = predict
    tid = small_billing_env["treatment"].ids[0]

    result = correct_reporting_model(
        small_billing_env["selection"], small_billing_env["treatment"], pool, tid
    )

    row = _ledger_row(result, failing_id)
    assert row["origin"] == "model"
    assert row["reason"] == "model prediction failed"
    assert "missing the following features" in row["detail"]
    assert failing_id not in result.cg_ids
    assert not result.corrected.empty


def test_pool_meter_whose_observed_unc_series_misses_reporting_reads_zero(
    observed_unc_billing_env,
):
    """A pool meter whose observed-uncertainty series holds values only outside
    its reporting rows stays in the comparison group and corrects as a meter
    carrying 0."""
    pool = observed_unc_billing_env["pool"]
    outside_unc_id = pool.ids[0]
    baseline_index = pool._data.baseline_data(outside_unc_id).df.index
    outside = _with_observed_unc(pool, {outside_unc_id: pd.Series(1.0, index=baseline_index)})
    zero = _with_observed_unc(pool, {outside_unc_id: 0.0})

    result = _correct_small_billing(observed_unc_billing_env, pool=outside)

    expected = _correct_small_billing(observed_unc_billing_env, pool=zero)
    assert outside_unc_id in result.cg_ids
    pd.testing.assert_frame_equal(result.corrected, expected.corrected)
    pd.testing.assert_frame_equal(result.ledger, expected.ledger)


def test_pool_keeping_a_disqualified_meter_predicts_selects_and_corrects(small_billing_env):
    """With ``ignore_disqualification`` a pool holds a disqualified meter, predicts
    its baseline and reporting periods, and selection and correction complete."""
    disqualified_id = small_billing_env["pool"].ids[0]
    treatment = small_billing_env["treatment"]
    model = copy.deepcopy(small_billing_env["pool"].meter(disqualified_id).model)
    _disqualify(model)
    meters = _meters_from(small_billing_env["pool"], models={disqualified_id: model})
    with pytest.warns(UserWarning, match="disqualified"):
        pool = ComparisonPool.from_fit_models(meters, ignore_disqualification=True)

    baseline = pool.prediction_frames("baseline", [disqualified_id])[disqualified_id]
    reporting = pool.prediction_frames("reporting", [disqualified_id])[disqualified_id]
    selection = select_comparison_group(
        treatment,
        pool,
        method="random_sampling",
        method_settings=RandomSamplingSettings(
            n_meters_total=6, n_meters_per_treatment=None, seed=0
        ),
        loadshape_type="modeled",
    )
    result = correct_reporting_model(selection, treatment, pool, treatment.ids[0])

    assert disqualified_id in pool.ids
    clean = small_billing_env["pool"]
    pd.testing.assert_frame_equal(
        baseline, clean.prediction_frames("baseline", [disqualified_id])[disqualified_id]
    )
    pd.testing.assert_frame_equal(
        reporting, clean.prediction_frames("reporting", [disqualified_id])[disqualified_id]
    )
    assert not result.corrected.empty


# ── reporting coverage and observed DQ at correction ─────────────────────────


def test_reporting_gross_hole_pool_meter_is_ledgered_by_coverage(daily_records_env):
    """A pool meter whose reporting covers only part of the treatment meter's
    reporting span (a gross hole) fails coverage at correction: it is ledgered
    with its coverage in ``detail``, while the remaining five comparison meters
    keep the treatment meter corrected."""
    truncated_id = daily_records_env["pool_ids"][0]
    df_r = daily_records_env["df_r"]
    cutoff = df_r.xs(int(truncated_id), level="id").index.min() + pd.Timedelta(days=180)
    truncated = _reporting_override(
        daily_records_env, truncated_id, lambda raw: raw[raw["datetime"] < cutoff]
    )
    treatment, pool = _populations_with_reporting(
        daily_records_env, pool_overrides={truncated_id: truncated}
    )

    result = correct_reporting_model(
        daily_records_env["selection"], treatment, pool, daily_records_env["treatment_ids"][0]
    )

    row = _ledger_row(result, truncated_id)
    assert row["stage"] == "correction"
    assert row["origin"] == "reporting_coverage"
    assert row["reason"] == _SPAN_COVERAGE_REASON
    assert _coverage_from_detail(row) < 0.9
    assert not result.corrected.empty


@pytest.mark.parametrize("records_env_name", ["daily_records_env", "billing_records_env"])
@pytest.mark.parametrize("min_reporting_coverage, n_rows", [(0.9, 1), (0.0, 0)])
def test_pool_meter_without_observed_values_takes_no_part_in_the_correction(
    request, records_env_name, min_reporting_coverage, n_rows
):
    """A pool meter whose reporting data holds no observed value fails any
    coverage floor above 0, and under a floor of 0 counts as missing at every
    timestep, so the correction equals the one over the other pool meters."""
    records_env = request.getfixturevalue(records_env_name)
    empty_id = records_env["pool_ids"][0]
    unobserved = _reporting_override(records_env, empty_id, lambda raw: raw.assign(observed=np.nan))
    treatment, pool = _populations_with_reporting(
        records_env, pool_overrides={empty_id: unobserved}
    )
    _, pool_without = _populations_with_reporting(
        {**records_env, "pool_ids": records_env["pool_ids"][1:]}
    )
    settings = CGCorrectionSettings(min_reporting_coverage=min_reporting_coverage)

    result, expected = [
        correct_reporting_model(
            records_env["selection"],
            treatment,
            p,
            records_env["treatment_ids"][0],
            settings=settings,
        )
        for p in (pool, pool_without)
    ]

    rows = result.ledger[result.ledger["id"] == str(empty_id)]
    assert list(rows["origin"]).count("reporting_coverage") == n_rows
    assert np.isfinite(result.corrected["corrected"]).all()
    np.testing.assert_allclose(
        result.corrected["corrected"], expected.corrected["corrected"], rtol=1e-6
    )


def test_treatment_meter_without_observed_values_raises_below_coverage(daily_records_env):
    """A treatment meter whose reporting data holds no observed value cannot be
    corrected, and its ledger row says so."""
    empty_id = daily_records_env["treatment_ids"][0]
    unobserved = _reporting_override(
        daily_records_env, empty_id, lambda raw: raw.assign(observed=np.nan)
    )
    treatment, pool = _populations_with_reporting(
        daily_records_env, treatment_overrides={empty_id: unobserved}
    )

    with pytest.raises(MeterCorrectionError) as excinfo:
        correct_reporting_model(daily_records_env["selection"], treatment, pool, empty_id)

    assert "reporting_coverage" in set(excinfo.value.ledger["origin"])


@pytest.mark.parametrize(
    "treatment_frequency, pool_frequency, treatment_hour, pool_hour",
    [
        ("daily", "daily", 0, 6),
        ("daily", "daily", 8, 0),
        ("daily", "hourly", 8, 0),
        ("billing", "daily", 8, 0),
        ("billing", "billing", 8, 0),
        ("billing", "billing", 0, 8),
        ("billing", "hourly", 8, 0),
    ],
)
def test_rows_at_any_local_hour_correct_as_their_calendar_days(
    request, pool_at_hour, treatment_frequency, pool_frequency, treatment_hour, pool_hour
):
    """A correction whose daily or billing reporting rows sit at another local
    hour equals the one with every row at local midnight, and every pool meter
    clears a reporting coverage floor of 1."""
    treatment_env = request.getfixturevalue(f"{treatment_frequency}_records_env")
    tid = treatment_env["treatment_ids"][0]
    pool_ids = treatment_env["pool_ids"]
    settings = CGCorrectionSettings(min_reporting_coverage=1.0)

    def correct_at_hours(treatment_hour, pool_hour):
        treatment = TreatmentGroup.from_fit_models(
            _meters_with_overrides(
                treatment_env["records"],
                [tid],
                _reporting_at_hour(treatment_env, [tid], treatment_hour),
            )
        )

        return correct_reporting_model(
            treatment_env["selection"],
            treatment,
            pool_at_hour(pool_frequency, pool_hour),
            tid,
            settings=settings,
        )

    result = correct_at_hours(treatment_hour, pool_hour)
    expected = correct_at_hours(0, 0)

    assert result.cg_ids == pool_ids
    assert result.correction_periods == expected.correction_periods
    pd.testing.assert_frame_equal(result.corrected, expected.corrected, rtol=1e-9)


def test_reporting_hole_treatment_meter_raises_below_coverage(daily_records_env):
    """A treatment meter covering 340/365 of its own reporting span raises under a
    0.95 coverage floor, with its coverage in the ledger detail."""
    holed_id = daily_records_env["treatment_ids"][1]
    df_r = daily_records_env["df_r"]
    hole_start = df_r.xs(int(holed_id), level="id").index.min() + pd.Timedelta(days=150)
    hole_end = hole_start + pd.Timedelta(days=25)
    holed = _reporting_override(
        daily_records_env,
        holed_id,
        lambda raw: raw.assign(
            observed=raw["observed"].where(
                (raw["datetime"] < hole_start) | (raw["datetime"] >= hole_end)
            )
        ),
    )
    treatment, pool = _populations_with_reporting(
        daily_records_env, treatment_overrides={holed_id: holed}
    )
    settings = CGCorrectionSettings(min_reporting_coverage=0.95)

    with pytest.raises(MeterCorrectionError) as excinfo:
        correct_reporting_model(
            daily_records_env["selection"], treatment, pool, holed_id, settings=settings
        )

    row = excinfo.value.ledger.set_index("id").loc[holed_id]
    assert row["stage"] == "correction"
    assert row["origin"] == "reporting_coverage"
    assert row["reason"] == _SPAN_COVERAGE_REASON
    assert _coverage_from_detail(row) == pytest.approx(340 / 365, abs=1e-4)


@pytest.mark.parametrize("records_env_name", ["daily_records_env", "hourly_records_env"])
def test_reporting_flat_treatment_meter_disqualified_via_unique_values(request, records_env_name):
    """At daily and hourly model frequency, a treatment meter with identical
    non-zero reporting reads raises at correction, with its unique-values
    disqualification in the ledger detail."""
    records_env = request.getfixturevalue(records_env_name)
    flat_id = records_env["treatment_ids"][1]
    flat = _reporting_override(records_env, flat_id, lambda raw: raw.assign(observed=123.0))
    treatment, pool = _populations_with_reporting(records_env, treatment_overrides={flat_id: flat})

    with pytest.raises(MeterCorrectionError) as excinfo:
        correct_reporting_model(records_env["selection"], treatment, pool, flat_id)

    ledger = excinfo.value.ledger
    rows = ledger[(ledger["id"] == flat_id) & (ledger["origin"] == "reporting_data")]
    assert (rows["stage"] == "correction").all()
    assert (rows["reason"] == "reporting data disqualified").all()
    assert rows["detail"].str.contains("insufficient_unique_observed_values").any()


def test_reporting_joint_missing_treatment_meter_disqualified(daily_records_env):
    """A treatment meter whose observed and temperature go missing on DISJOINT
    day sets trips ONLY the eemeter joint valid-days check, which removes the
    meter at correction."""
    joint_gap_id = daily_records_env["treatment_ids"][1]

    def _disjoint_observed_and_temperature_gaps(raw):
        raw = raw.copy()
        # disjoint gaps: each column stays above 90% coverage, both together fall below it,
        # and the 15-day spacing keeps every month's temperature at 90% or more
        obs_rows = raw.index[5:30]
        temp_rows = raw.index[40:365:15]
        raw.loc[obs_rows, "observed"] = np.nan
        raw.loc[temp_rows, "temperature"] = np.nan

        return raw

    holed = _reporting_override(
        daily_records_env, joint_gap_id, _disjoint_observed_and_temperature_gaps
    )
    treatment, pool = _populations_with_reporting(
        daily_records_env, treatment_overrides={joint_gap_id: holed}
    )

    with pytest.raises(MeterCorrectionError) as excinfo:
        correct_reporting_model(daily_records_env["selection"], treatment, pool, joint_gap_id)

    ledger = excinfo.value.ledger
    rows = ledger[(ledger["id"] == joint_gap_id) & (ledger["origin"] == "reporting_data")]
    details = " ".join(rows["detail"])
    assert (rows["reason"] == "reporting data disqualified").all()
    assert "too_many_days_with_missing_joint_data" in details
    assert "too_many_days_with_missing_observed_data" not in details
    assert "too_many_days_with_missing_temperature_data" not in details


def _temperature_gap(raw):
    """``raw`` with 8 consecutive temperature-missing days: at least 4 fall in
    one month, so that month's temperature coverage is at most 27/31, while
    observed-and-temperature coverage of the reporting span stays above 0.9."""
    raw = raw.copy()
    raw.loc[raw.index[40:48], "temperature"] = np.nan

    return raw


def test_reporting_temperature_only_disqualification_removes_treatment_meter(daily_records_env):
    """A treatment meter whose reporting data carries only a temperature
    disqualification is refused at correction and listed as excluded."""
    temperature_gap_id = daily_records_env["treatment_ids"][1]
    holed = _reporting_override(daily_records_env, temperature_gap_id, _temperature_gap)
    treatment, pool = _populations_with_reporting(
        daily_records_env, treatment_overrides={temperature_gap_id: holed}
    )

    with pytest.raises(MeterCorrectionError) as excinfo:
        correct_reporting_model(daily_records_env["selection"], treatment, pool, temperature_gap_id)

    assert str(temperature_gap_id) in set(excluded_meter_ids(excinfo.value.ledger))


def test_ignore_disqualification_keeps_a_reporting_disqualified_treatment_meter(daily_records_env):
    """Under ``ignore_disqualification`` a treatment meter whose reporting data
    is disqualified is corrected and not listed as excluded."""
    temperature_gap_id = daily_records_env["treatment_ids"][1]
    holed = _reporting_override(daily_records_env, temperature_gap_id, _temperature_gap)
    meters = _meters_with_overrides(
        daily_records_env["records"],
        daily_records_env["treatment_ids"],
        {temperature_gap_id: holed},
    )
    treatment = TreatmentGroup.from_fit_models(meters, ignore_disqualification=True)
    _, pool = _populations_with_reporting(daily_records_env)

    result = correct_reporting_model(
        daily_records_env["selection"], treatment, pool, temperature_gap_id
    )

    assert str(temperature_gap_id) not in set(excluded_meter_ids(result.ledger))
    assert not result.corrected.empty


def test_reporting_large_savings_meter_is_not_disqualified(daily_records_env):
    """A treatment meter whose reporting consumption dropped sharply (large
    savings) still varies and fully covers the window, so no observed
    disqualification or coverage failure fires and the meter is corrected."""
    large_savings_id = daily_records_env["treatment_ids"][1]
    reduced = _reporting_override(
        daily_records_env, large_savings_id, lambda raw: raw.assign(observed=raw["observed"] * 0.3)
    )
    treatment, pool = _populations_with_reporting(
        daily_records_env, treatment_overrides={large_savings_id: reduced}
    )

    result = correct_reporting_model(
        daily_records_env["selection"], treatment, pool, large_savings_id
    )

    assert result.treatment_id == large_savings_id
    assert large_savings_id not in set(result.ledger["id"])


def test_interior_reporting_hole_clears_coverage_and_degrades_its_cluster(daily_records_env):
    """A pool meter's 25-day reporting hole that clears the default coverage floor
    writes no ``reporting_coverage`` row, and ``clusters_used`` falls from 2 to 1
    only over the hole while ``corrected`` stays finite."""
    treatment_ids = daily_records_env["treatment_ids"]
    pool_ids = daily_records_env["pool_ids"]
    holed_id = pool_ids[0]
    df_r = daily_records_env["df_r"]

    holed_index = df_r.xs(int(holed_id), level="id").index
    hole_start = holed_index.min() + pd.Timedelta(days=150)
    hole_end = hole_start + pd.Timedelta(days=25)
    hole_dates = holed_index[(holed_index >= hole_start) & (holed_index < hole_end)]
    holed = _reporting_override(
        daily_records_env,
        holed_id,
        lambda raw: raw.assign(
            observed=np.where(
                (raw["datetime"] >= hole_start) & (raw["datetime"] < hole_end),
                np.nan,
                raw["observed"],
            )
        ),
    )
    treatment, pool = _populations_with_reporting(
        daily_records_env, pool_overrides={holed_id: holed}
    )

    # cluster 1 is the holed meter and two others, so the hole leaves it two finite meters;
    # cluster 0 keeps three
    cluster_of = {p: 0 for p in pool_ids}
    for p in pool_ids[:3]:
        cluster_of[p] = 1
    weights = {tid: {"pct_cluster_0": 0.5, "pct_cluster_1": 0.5} for tid in treatment_ids}
    selection = _manual_clustering_selection(
        treatment_ids, pool_ids, cluster_of, weights, "America/Chicago"
    )

    tid = treatment_ids[0]
    result = correct_reporting_model(selection, treatment, pool, tid)

    assert result.ledger[result.ledger["origin"] == "reporting_coverage"].empty

    rows = result.corrected.set_index("datetime")
    usage = result.cg_meters_used.set_index("datetime")["clusters_used"]
    other_dates = [d for d in rows.index if d not in hole_dates]

    assert (usage.loc[hole_dates] == 1).all()
    assert (usage.loc[other_dates] == 2).all()
    assert np.isfinite(rows.loc[hole_dates, "corrected"].to_numpy()).all()


# ── heterogeneous reporting spans ────────────────────────────────────────────


@pytest.fixture(scope="module")
def heterogeneous_span_results(daily_records_env):
    """Two daily treatment meters over different reporting spans: the second
    carries only the first 300 days of its real ComStock reporting. Each is
    judged over its own span, so both clear the default coverage floor."""
    long_id, short_id = daily_records_env["treatment_ids"]
    truncated = _reporting_override(daily_records_env, short_id, lambda raw: raw.iloc[:300])
    treatment, pool = _populations_with_reporting(
        daily_records_env, treatment_overrides={short_id: truncated}
    )

    results = {
        tid: correct_reporting_model(daily_records_env["selection"], treatment, pool, tid)
        for tid in (long_id, short_id)
    }
    bundle = {"long_id": long_id, "short_id": short_id, "results": results}

    return bundle


def test_heterogeneous_spans_emit_each_meters_own_index(heterogeneous_span_results):
    """Each meter's frame spans its own prediction index: the truncated meter emits 300 rows."""
    long_result = heterogeneous_span_results["results"][heterogeneous_span_results["long_id"]]
    short_result = heterogeneous_span_results["results"][heterogeneous_span_results["short_id"]]

    assert len(long_result.corrected) == 365
    assert len(short_result.corrected) == 300
    assert np.isfinite(short_result.corrected["corrected"].to_numpy()).all()
    assert short_result.covered_window[1] < long_result.covered_window[1]


def _short_span_case(daily_records_env, n_days=300):
    """The second treatment meter and the first pool meter, both cut to the first
    ``n_days`` of their real ComStock reporting, so the two share one short span."""
    short_id = daily_records_env["treatment_ids"][1]
    short_pool_id = daily_records_env["pool_ids"][0]
    overrides = {
        meter_id: _reporting_override(daily_records_env, meter_id, lambda raw: raw.iloc[:n_days])
        for meter_id in (short_id, short_pool_id)
    }

    return short_id, short_pool_id, overrides


def test_coverage_ignores_other_treatment_meters_spans(daily_records_env):
    """Holding the selection fixed, a short-span treatment meter's coverage
    verdict, comparison group and corrected values are the same whether it is
    corrected alone or alongside a full-year treatment meter: the other meter's
    span never enters the coverage check."""
    records = daily_records_env["records"]
    short_id, short_pool_id, overrides = _short_span_case(daily_records_env)
    pool = ComparisonPool.from_fit_models(
        _meters_with_overrides(records, daily_records_env["pool_ids"], overrides)
    )
    alone = TreatmentGroup.from_fit_models(
        _meters_with_overrides(records, [short_id], overrides)
    )
    joined = TreatmentGroup.from_fit_models(
        _meters_with_overrides(records, daily_records_env["treatment_ids"], overrides)
    )

    results = {
        name: correct_reporting_model(daily_records_env["selection"], treatment, pool, short_id)
        for name, treatment in (("alone", alone), ("joined", joined))
    }

    for name, result in results.items():
        coverage_rows = result.ledger[result.ledger["origin"] == "reporting_coverage"]
        assert coverage_rows.empty, f"{name}: unexpected coverage rows {list(coverage_rows['id'])}"
        assert short_pool_id in result.cg_ids, f"{name}: short pool meter missing from the group"

    assert results["alone"].cg_ids == results["joined"].cg_ids
    pd.testing.assert_frame_equal(
        results["alone"].corrected, results["joined"].corrected, check_exact=True
    )


def test_pool_member_is_judged_over_the_treatment_meters_span(daily_records_env):
    """A pool member cut to 300 days covers a 300-day treatment meter fully and
    stays in its comparison group, but covers only 300/365 of a full-year
    treatment meter and is excluded from that meter's group."""
    long_id = daily_records_env["treatment_ids"][0]
    short_id, short_pool_id, overrides = _short_span_case(daily_records_env)
    treatment, pool = _populations_with_reporting(
        daily_records_env, treatment_overrides=overrides, pool_overrides=overrides
    )

    short_result = correct_reporting_model(
        daily_records_env["selection"], treatment, pool, short_id
    )
    long_result = correct_reporting_model(daily_records_env["selection"], treatment, pool, long_id)

    assert short_pool_id in short_result.cg_ids
    assert short_pool_id not in long_result.cg_ids
    row = _ledger_row(long_result, short_pool_id)
    assert row["origin"] == "reporting_coverage"
    assert row["reason"] == _SPAN_COVERAGE_REASON
    assert _coverage_from_detail(row) == pytest.approx(300 / 365, abs=1e-4)


def test_hourly_pool_member_is_judged_through_the_daily_treatments_last_day(
    daily_records_env, hourly_records_env
):
    """Under a daily treatment, an hourly pool member's coverage window holds every
    hour of the treatment meter's final reporting day, so a member with no rows on
    that day covers 24 hours fewer than the window."""
    tid = daily_records_env["treatment_ids"][0]
    treatment = TreatmentGroup.from_fit_models(
        _meters_with_overrides(daily_records_env["records"], [tid], {})
    )
    index = treatment._data.reporting_data(tid).df.index
    last_day = index.max()
    hourly_window = pd.date_range(
        index.min(), last_day + pd.DateOffset(days=1) - pd.Timedelta(hours=1), freq="h"
    )
    n_hours = len(hourly_window)
    cut_id = hourly_records_env["pool_ids"][0]
    cut = _reporting_override(
        hourly_records_env, cut_id, lambda raw: raw[raw["datetime"] < last_day]
    )
    pool = ComparisonPool.from_fit_models(
        _meters_with_overrides(
            hourly_records_env["records"], hourly_records_env["pool_ids"], {cut_id: cut}
        )
    )
    # between the cut member's coverage of the full last day and of only its first hour
    settings = CGCorrectionSettings(min_reporting_coverage=1 - 12 / n_hours)

    result = correct_reporting_model(
        daily_records_env["selection"], treatment, pool, tid, settings=settings
    )

    row = _ledger_row(result, cut_id)
    assert row["origin"] == "reporting_coverage"
    assert _coverage_from_detail(row) == pytest.approx((n_hours - 24) / n_hours, abs=1e-4)


def test_pool_reporting_past_the_treatment_span_leaves_corrected_unc_unchanged(daily_records_env):
    """The comparison-group correlation behind ``corrected_unc`` (read when pool
    meters carry observed uncertainty) spans the pool rows on the treatment meter's
    reporting index, so pool reporting past its last timestamp changes nothing."""
    tid = daily_records_env["treatment_ids"][1]
    pool_ids = daily_records_env["pool_ids"]
    records = {
        meter_id: dict(daily_records_env["records"][meter_id], observed_unc=OBSERVED_UNC)
        for meter_id in [tid, *pool_ids]
    }
    short = _reporting_override(daily_records_env, tid, lambda raw: raw.iloc[:300])
    treatment = TreatmentGroup.from_fit_models(_meters_with_overrides(records, [tid], {tid: short}))
    end = treatment._data.reporting_data(tid).df.index.max()

    cut = {
        meter_id: _reporting_override(
            daily_records_env, meter_id, lambda raw: raw[raw["datetime"] <= end]
        )
        for meter_id in pool_ids
    }
    pools = {
        "extended": ComparisonPool.from_fit_models(
            _meters_with_overrides(records, pool_ids, {})
        ),
        "truncated": ComparisonPool.from_fit_models(
            _meters_with_overrides(records, pool_ids, cut)
        ),
    }
    pool_ends = {
        name: max(pool._data.reporting_data(meter_id).df.index.max() for meter_id in pool_ids)
        for name, pool in pools.items()
    }
    assert pool_ends["extended"] > end, f"pool ends {pool_ends['extended']}, treatment {end}"
    assert pool_ends["truncated"] == end, f"pool ends {pool_ends['truncated']}, treatment {end}"

    results = {
        name: correct_reporting_model(daily_records_env["selection"], treatment, pool, tid)
        for name, pool in pools.items()
    }

    assert results["extended"].cg_ids == results["truncated"].cg_ids == pool_ids
    extended_unc = results["extended"].corrected["corrected_unc"].to_numpy()
    truncated_unc = results["truncated"].corrected["corrected_unc"].to_numpy()
    assert np.isfinite(truncated_unc).all(), "truncated-pool corrected_unc has non-finite rows"
    np.testing.assert_allclose(extended_unc, truncated_unc, rtol=1e-12, atol=0.0)


# ── individual meter matching ────────────────────────────────────────────────


@pytest.mark.slow
def test_imm_correction_uses_the_shared_cluster_union_not_the_matched_rows(pinned_variant):
    """An IMM correction draws on the union of every treatment meter's matches, each
    pool meter once, so NaN-ing a read period of a meter matched only to another
    treatment meter lowers that period's ``meters_used_fraction``."""
    env = pinned_variant("billing_imm")
    treatment = env["treatment"]
    tid = treatment.ids[0]

    # the pinned selection matches no pool meter twice, so give one of tid's
    # matches to a second treatment meter as well
    selection = copy.copy(env["selection"])
    own_rows = selection.clusters[selection.clusters["treatment"] == tid]
    shared_row = own_rows.iloc[[0]].assign(treatment=treatment.ids[1])
    selection.clusters = pd.concat([selection.clusters, shared_row])

    members = [meter_id for meter_id, _ in selection._comparison_group(tid)[0]]
    clusters = selection.clusters
    matched = sorted(set(clusters.index[clusters["treatment"] == tid].astype(str)))
    union = sorted(set(selection.clusters.index.astype(str)))

    assert set(matched) < set(members)

    unmatched_id = next(meter_id for meter_id in members if meter_id not in set(matched))
    injected_pool = ComparisonPool.from_fit_models(_meters_from(env["pool"]))
    pred = injected_pool.prediction_frames("reporting", ids=[unmatched_id])
    daily_index = pred[unmatched_id].index
    march = daily_index[daily_index.month == 3]
    pred[unmatched_id].loc[march, "observed"] = np.nan

    result = correct_reporting_model(selection, treatment, injected_pool, tid)

    assert sorted(result.cg_ids) == union

    usage = result.cg_meters_used.set_index("datetime")["meters_used_fraction"]
    march_start = pd.Timestamp("2019-03-01", tz=treatment.tz)

    assert usage.loc[march_start] == pytest.approx((len(members) - 1) / len(members))
    other = [d for d in usage.index if d != march_start]
    assert np.allclose(usage.loc[other].to_numpy(), 1.0)


# ── hourly DST fall-back ─────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def hourly_dst_result(comstock, serialized_models):
    """Hourly correction across the America/Chicago DST fall-back day, for a
    tiny (1 treatment, 6 pool) population under a hand-built one-cluster
    selection."""
    ids = comstock.ids("hourly")

    treatment = TreatmentGroup.from_fit_models(
        comstock.meters(serialized_models, "hourly", ids[:1])
    )
    pool = ComparisonPool.from_fit_models(comstock.meters(serialized_models, "hourly", ids[1:7]))
    cluster_of = {p: 0 for p in pool.ids}
    weights = {t: {"pct_cluster_0": 1.0} for t in treatment.ids}
    selection = _manual_clustering_selection(
        treatment.ids, pool.ids, cluster_of, weights, treatment.tz
    )
    result = correct_reporting_model(selection, treatment, pool, treatment.ids[0])

    return result


@pytest.mark.slow
def test_dst_fallback_day_has_no_duplicate_or_missing_hours(hourly_dst_result):
    corrected = hourly_dst_result.corrected

    assert not corrected.duplicated(["id", "datetime"]).any()

    day = corrected[corrected["datetime"].dt.date == _DST_FALLBACK_DATE]
    # the fall-back day has 25 local hours (the 01:00 hour occurs twice)
    assert len(day) == 25
    assert np.isfinite(day["corrected"].to_numpy()).all()


# ── correction and savings snapshot ────────────────────────────────────────────


@pytest.fixture(scope="module")
def correction_savings_snapshot():
    """The pinned correction and savings output the per-meter API is checked against."""
    return load_correction_savings_snapshot()


def test_correction_savings_snapshot_loads_every_variant_as_correction_tables(
    correction_savings_snapshot,
):
    """The snapshot loads every variant, each pinned meter's tables restored with
    the correction columns over datetimes in the variant's timezone."""
    variants = correction_savings_snapshot["variants"]

    assert set(variants) == set(VARIANT_NAMES)

    for name, variant in variants.items():
        assert variant["meters"], f"{name}: no per-meter payloads recorded"

        for meter_id, meter in variant["meters"].items():
            label = f"{name}/{meter_id}"

            assert list(meter["corrected"].columns) == _CORRECTED_COLUMNS, label
            assert list(meter["ledger"].columns) == _LEDGER_COLUMNS, label
            assert str(meter["corrected"]["datetime"].dt.tz) == variant["tz"], label


# ── correction equivalence with the pinned snapshot ──────────────────────────


def _assert_values_match(actual, expected, label):
    """Every numeric column, compared over the meter's own span with NaN
    positions required to line up."""
    for column in actual.columns:
        if column in ("id", "datetime"):
            continue

        np.testing.assert_allclose(
            actual[column].to_numpy(dtype=np.float64),
            expected[column].to_numpy(dtype=np.float64),
            rtol=_EQUIVALENCE_RTOL,
            atol=0.0,
            equal_nan=True,
            err_msg=f"{label}: {column}",
        )


@pytest.mark.regression
@pytest.mark.parametrize("variant_name", VARIANT_NAMES)
def test_per_meter_correction_reproduces_the_pinned_snapshot(
    variant_name, pinned_variant, correction_savings_snapshot
):
    """The per-meter correction reproduces the pinned output meter by meter to
    1e-9 relative."""
    env = pinned_variant(variant_name)
    pinned = correction_savings_snapshot["variants"][variant_name]

    for meter_id, expected in pinned["meters"].items():
        result = correct_reporting_model(
            env["selection"], env["treatment"], env["pool"], meter_id, settings=PINNED_SETTINGS
        )
        label = f"{variant_name}/{meter_id}"
        expected_datetimes = list(expected["corrected"]["datetime"])

        assert result.treatment_id == meter_id, label
        assert list(result.corrected["datetime"]) == expected_datetimes, label
        _assert_values_match(result.corrected, expected["corrected"], label)
        _assert_values_match(result.cg_meters_used, expected["cg_meters_used"], label)

        assert result.correction_periods == expected["correction_periods"], label
        pd.testing.assert_frame_equal(
            result.ledger.reset_index(drop=True),
            expected["ledger"].reset_index(drop=True),
            check_dtype=False,
            obj=label,
        )

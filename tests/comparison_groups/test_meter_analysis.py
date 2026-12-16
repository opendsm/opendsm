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

import numpy as np
import pandas as pd
import pytest

from opendsm.comparison_groups.common.ledger import (
    MeterCorrectionError,
    append,
    empty_ledger,
    excluded_meter_ids,
)
from opendsm.comparison_groups.meter_analysis import MeterAnalysis
from opendsm.comparison_groups.population import ComparisonPool, TreatmentGroup
from opendsm.comparison_groups.selection.random_sampling.settings import Settings as RS_Settings
from opendsm.comparison_groups.correction.settings import CGCorrectionSettings
from opendsm.comparison_groups.selection import (
    ComparisonGroupSelection,
    select_comparison_group,
)
from opendsm.eemeter.models import (
    DailyBaselineData,
    DailyReportingData,
)

from .pinned_variants import _manual_clustering_selection



# ── fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def billing_env(comstock, serialized_models):
    """Real ComStock billing treatment (2) / pool (8) populations on pinned
    models with a hand-built one-cluster selection."""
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
    env = {"treatment": treatment, "pool": pool, "selection": selection}

    return env


def _analysis(env, treatment=None, treatment_id=None, selection=None):
    """A MeterAnalysis over the env's first treatment meter unless told otherwise."""
    if treatment is None:
        treatment = env["treatment"]

    if selection is None:
        selection = env["selection"]

    if treatment_id is None:
        treatment_id = treatment.ids[0]

    built = MeterAnalysis(selection, treatment, env["pool"], treatment_id)

    return built


# ── coverage floors ──────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def coverage_env(comstock, serialized_models):
    """2 treatment and 8 pool ComStock daily meters: their pinned models and baseline data
    (``meters``), their ids, and the baseline and reporting frames to truncate."""
    df_b, df_r = comstock.frames("daily")
    ids = comstock.ids("daily")[:10]
    treatment_ids = [str(i) for i in ids[:2]]
    pool_ids = [str(i) for i in ids[2:10]]
    meters = comstock.meters(serialized_models, "daily", ids, with_reporting=False)
    env = {
        "meters": meters,
        "df_b": df_b,
        "df_r": df_r,
        "treatment_ids": treatment_ids,
        "pool_ids": pool_ids,
    }

    return env


def _daily_reporting_for(df_r, meter_id):
    raw = df_r.xs(int(meter_id), level="id").reset_index()
    data = DailyReportingData(raw, is_electricity_data=True)

    return data


def _truncated_baseline(df_b, meter_id, n_days):
    raw = df_b.xs(int(meter_id), level="id").reset_index().iloc[:n_days]
    data = DailyBaselineData(raw, is_electricity_data=True)

    return data


def _truncated_reporting(df_r, meter_id, n_days):
    raw = df_r.xs(int(meter_id), level="id").reset_index().iloc[:n_days]
    data = DailyReportingData(raw, is_electricity_data=True)

    return data


def _coverage_population(
    cls, meters, df_r, ids, baseline_overrides=None, reporting_overrides=None, **kwargs
):
    baseline_overrides = baseline_overrides or {}
    reporting_overrides = reporting_overrides or {}
    meter_inputs = {}

    for meter_id in ids:
        meter_inputs[meter_id] = {
            "model": meters[meter_id]["model"],
            "baseline_data": baseline_overrides.get(meter_id, meters[meter_id]["baseline_data"]),
            "reporting_data": reporting_overrides.get(
                meter_id, _daily_reporting_for(df_r, meter_id)
            ),
        }

    population = cls.from_fit_models(meter_inputs, **kwargs)

    return population


@pytest.fixture(scope="module")
def coverage_case(coverage_env):
    """Treatment/pool with one truncated-baseline and one truncated-reporting pool
    meter, each covering ~0.92 of its period."""
    meters = coverage_env["meters"]
    df_b, df_r = coverage_env["df_b"], coverage_env["df_r"]
    pool_ids = coverage_env["pool_ids"]
    truncated_baseline_id, truncated_reporting_id = pool_ids[0], pool_ids[1]

    treatment = _coverage_population(TreatmentGroup, meters, df_r, coverage_env["treatment_ids"])
    pool = _coverage_population(
        ComparisonPool,
        meters,
        df_r,
        pool_ids,
        baseline_overrides={
            truncated_baseline_id: _truncated_baseline(df_b, truncated_baseline_id, 336)
        },
        reporting_overrides={
            truncated_reporting_id: _truncated_reporting(df_r, truncated_reporting_id, 336)
        },
    )
    case = {
        "treatment": treatment,
        "pool": pool,
        "truncated_baseline_id": truncated_baseline_id,
        "truncated_reporting_id": truncated_reporting_id,
    }

    return case


def _coverage_selection(case, n_cg_meters, **floor):
    """A random-sampling selection drawing ``n_cg_meters`` pool meters; an
    ``n_cg_meters`` at or above the pool size draws every pool meter that clears
    the baseline floor."""
    method_settings = RS_Settings(n_meters_total=n_cg_meters, n_meters_per_treatment=None)
    selection = select_comparison_group(
        case["treatment"],
        case["pool"],
        method="random_sampling",
        method_settings=method_settings,
        loadshape_type="observed",
        **floor,
    )

    return selection


def _origin_rows(ledger, origin):
    rows = ledger[ledger["origin"] == origin]

    return rows


@pytest.fixture(scope="module")
def default_selection(coverage_case):
    selection = _coverage_selection(coverage_case, n_cg_meters=8)

    return selection


@pytest.fixture(scope="module")
def reporting_floor_analysis(coverage_case, default_selection):
    """The first treatment meter corrected with ``min_reporting_coverage=0.95``
    against the default-floor selection."""
    analysis = MeterAnalysis(
        default_selection,
        coverage_case["treatment"],
        coverage_case["pool"],
        coverage_case["treatment"].ids[0],
        correction_settings=CGCorrectionSettings(min_reporting_coverage=0.95),
    )
    analysis.correct()

    return analysis


@pytest.mark.slow
def test_partial_meters_survive_the_default_coverage_floors(coverage_case, default_selection):
    """At the default floors, a pool meter covering ~0.92 of the baseline window
    and one covering ~0.92 of the treatment meter's reporting span survive
    selection and correction."""
    assert coverage_case["truncated_baseline_id"] in default_selection.clusters.index
    assert _origin_rows(default_selection.ledger, "baseline_coverage").empty

    analysis = MeterAnalysis(
        default_selection,
        coverage_case["treatment"],
        coverage_case["pool"],
        coverage_case["treatment"].ids[0],
    )
    analysis.correct()

    assert _origin_rows(analysis.correction_result.ledger, "reporting_coverage").empty
    assert coverage_case["truncated_reporting_id"] in analysis.correction_result.cg_ids


@pytest.mark.slow
def test_baseline_floor_prunes_at_selection_only(coverage_case):
    """``min_baseline_coverage=0.95`` prunes the ~0.92-baseline pool meter at
    selection; correction at its default floor keeps the ~0.92-reporting one."""
    selection = _coverage_selection(coverage_case, n_cg_meters=7, min_baseline_coverage=0.95)
    selection_rows = _origin_rows(selection.ledger, "baseline_coverage")

    assert coverage_case["truncated_baseline_id"] not in selection.clusters.index
    assert list(selection_rows["id"]) == [coverage_case["truncated_baseline_id"]]

    analysis = MeterAnalysis(
        selection,
        coverage_case["treatment"],
        coverage_case["pool"],
        coverage_case["treatment"].ids[0],
    )
    analysis.correct()

    assert _origin_rows(analysis.correction_result.ledger, "reporting_coverage").empty
    assert coverage_case["truncated_reporting_id"] in analysis.correction_result.cg_ids


@pytest.mark.slow
def test_reporting_floor_prunes_at_correction_only(
    coverage_case, default_selection, reporting_floor_analysis
):
    """``min_reporting_coverage=0.95`` prunes the ~0.92-reporting pool meter at
    correction; the ~0.92-baseline one, selected at the default floor, stays in
    the comparison group."""
    correction = reporting_floor_analysis.correction_result
    correction_rows = _origin_rows(correction.ledger, "reporting_coverage")

    assert list(correction_rows["id"]) == [coverage_case["truncated_reporting_id"]]
    assert coverage_case["truncated_baseline_id"] in correction.cg_ids


@pytest.mark.slow
def test_pruned_cg_member_row_is_in_this_meters_ledger(coverage_case, reporting_floor_analysis):
    """A pool meter pruned at correction is a member of this meter's comparison
    group, so its reporting_coverage row appears in the meter's own ledger."""
    ledger = reporting_floor_analysis.ledger()
    pruned = _origin_rows(ledger, "reporting_coverage")

    assert list(pruned["id"]) == [coverage_case["truncated_reporting_id"]]


# ── stages ───────────────────────────────────────────────────────────────────


def test_stages_return_self_for_chaining(billing_env):
    analysis = _analysis(billing_env)

    assert analysis.correct() is analysis
    assert analysis.savings() is analysis
    assert analysis.correction_result is not None
    assert analysis.savings_result is not None


def test_analysis_corrects_only_its_own_meter(billing_env):
    """``correct()`` emits rows for its own treatment meter only."""
    treatment_id = billing_env["treatment"].ids[1]
    analysis = _analysis(billing_env, treatment_id=treatment_id).correct()

    assert set(analysis.correction_result.corrected["id"].unique()) == {treatment_id}


# ── treatment observed_unc through the corrected frame ───────────────────────


def _with_observed_unc(population, unc):
    """Rebuild ``population`` reusing its fitted models, tagging every meter with
    the scalar observed uncertainty ``unc``."""
    meters = {}

    for meter_id, rec in population._meters.items():
        meters[meter_id] = {
            "model": rec.model,
            "baseline_data": population._data.baseline_data(meter_id),
            "reporting_data": population._data.reporting_data(meter_id),
            "observed_unc": unc,
        }

    rebuilt = type(population).from_fit_models(meters)

    return rebuilt


@pytest.fixture(scope="module")
def observed_unc_billing_env(billing_env):
    """``billing_env`` with every treatment meter carrying an observed
    uncertainty of 4.0 and every pool meter one of 1.0."""
    env = dict(billing_env)
    env["treatment"] = _with_observed_unc(billing_env["treatment"], 4.0)
    env["pool"] = _with_observed_unc(billing_env["pool"], 1.0)

    return env


def test_population_observed_unc_reaches_savings_via_the_corrected_frame(observed_unc_billing_env):
    """A treatment meter's observed_unc fills the corrected frame's ``observed_unc`` column,
    and savings_unc is the quadrature sum of ``corrected_unc`` and that column."""
    analysis = _analysis(observed_unc_billing_env)
    analysis.correct().savings()

    corrected = analysis.correction_result.corrected

    assert "observed_unc" in corrected.columns
    assert (corrected["observed_unc"].to_numpy(dtype=float) > 0).any()

    expected = corrected[["id", "datetime", "corrected_unc", "observed_unc"]].copy()
    expected["expected_unc"] = np.sqrt(
        expected["corrected_unc"].to_numpy(dtype=float) ** 2
        + expected["observed_unc"].to_numpy(dtype=float) ** 2
    )

    savings_rows = analysis.savings_result.savings
    merged = savings_rows.merge(expected, left_on=["id", "period"], right_on=["id", "datetime"])

    assert len(merged) == len(savings_rows)
    assert np.isfinite(merged["expected_unc"].to_numpy()).any()
    np.testing.assert_allclose(
        merged["savings_unc"].to_numpy(dtype=float),
        merged["expected_unc"].to_numpy(dtype=float),
        equal_nan=True,
    )


# ── stage order ──────────────────────────────────────────────────────────────


def test_savings_before_correct_raises(billing_env):
    analysis = _analysis(billing_env)

    with pytest.raises(RuntimeError, match="run correct"):
        analysis.savings()


# ── ledger ───────────────────────────────────────────────────────────────


def _rewrap_meters(population):
    """A meters dict reusing a population's fitted models (no refits)."""
    meters = {}

    for meter_id, rec in population._meters.items():
        meters[meter_id] = {
            "model": rec.model,
            "baseline_data": population._data.baseline_data(meter_id),
            "reporting_data": population._data.reporting_data(meter_id),
        }

    return meters


def _nan_weight_clustering_selection(treatment, pool, nan_weight_id):
    """A single-cluster clustering selection over the pool with one treatment
    meter's weights all-NaN, carrying the matching selection-stage ledger row."""
    clusters = pd.DataFrame({"cluster": 0, "weight": 1.0}, index=pd.Index(pool.ids, name="id"))
    weights = {t: {"pct_cluster_0": 1.0} for t in treatment.ids}
    weights[nan_weight_id] = {"pct_cluster_0": np.nan}
    treatment_weights = pd.DataFrame(weights).T

    ledger = append(
        empty_ledger(),
        [nan_weight_id],
        "selection",
        "treatment_fit",
        "treatment loadshape invalid (all-NaN cluster weights)",
        severity="infeasible",
        excluded=True,
    )
    selection = ComparisonGroupSelection(
        clusters=clusters,
        treatment_weights=treatment_weights,
        method="cg_clustering",
        loadshape_type="error",
        method_settings={},
        data_settings=None,
        baseline_window=None,
        ledger=ledger,
        treatment_ids=treatment.ids,
        pool_ids=pool.ids,
        tz=treatment.tz,
    )

    return selection


def test_ledger_empty_case_returns_typed_empty_frame(billing_env):
    analysis = _analysis(billing_env)

    ledger = analysis.ledger()

    assert list(ledger.columns) == [
        "id", "stage", "origin", "reason", "detail", "severity", "excluded"
    ]
    assert ledger.empty


def test_ledger_leaves_out_the_row_of_the_treatment_meters_pool_copy(billing_env):
    """A treatment meter also given in the pool is corrected, so this meter's
    ledger does not list it as excluded for its pool copy."""
    treatment = billing_env["treatment"]
    meter_id = treatment.ids[0]
    pool = ComparisonPool.from_fit_models(
        {**_rewrap_meters(billing_env["pool"]), meter_id: _rewrap_meters(treatment)[meter_id]}
    )
    selection = select_comparison_group(
        treatment, pool, "random_sampling", method_settings=RS_Settings(seed=42)
    )
    assert excluded_meter_ids(selection.ledger) == [meter_id]

    ledger = MeterAnalysis(selection, treatment, pool, meter_id).ledger()

    assert meter_id not in excluded_meter_ids(ledger)


def test_ledger_carries_guard_rows_after_a_raising_correction(billing_env):
    """After correct() raises, the ledger still explains the failure: the selection
    row for the all-NaN-weights meter and the correction guard row it raised on,
    in stage order."""
    treatment = billing_env["treatment"]
    pool = billing_env["pool"]
    nan_id = treatment.ids[0]
    selection = _nan_weight_clustering_selection(treatment, pool, nan_id)
    analysis = MeterAnalysis(selection, treatment, pool, nan_id)

    with pytest.raises(MeterCorrectionError):
        analysis.correct()

    ledger = analysis.ledger()

    assert list(ledger["stage"]) == ["selection", "correction"]
    assert list(ledger["origin"]) == ["treatment_fit", "correction_guard"]
    assert set(ledger["id"]) == {nan_id}


def test_failed_correct_clears_the_previous_results(billing_env):
    """A correct() that raises leaves no stale result behind: the earlier run's
    correction and savings are cleared, so savings() cannot silently recompute
    from a superseded correction."""
    treatment = billing_env["treatment"]
    pool = billing_env["pool"]
    tid = treatment.ids[0]
    analysis = MeterAnalysis(billing_env["selection"], treatment, pool, tid).correct().savings()
    assert analysis.correction_result is not None
    assert analysis.savings_result is not None

    analysis.selection = _nan_weight_clustering_selection(treatment, pool, tid)

    with pytest.raises(MeterCorrectionError):
        analysis.correct()

    assert analysis.correction_result is None
    assert analysis.savings_result is None

    with pytest.raises(RuntimeError, match="run correct"):
        analysis.savings()


def test_failed_savings_clears_the_previous_savings(billing_env):
    """A savings() that raises leaves no stale savings_result behind and keeps
    the correction it reads."""
    analysis = _analysis(billing_env).correct().savings()
    correction = analysis.correction_result

    with pytest.raises(ValueError, match="not-an-aggregation"):
        analysis.savings(aggregation="not-an-aggregation")

    assert analysis.savings_result is None
    assert analysis.correction_result is correction


def test_ledger_excludes_pool_meters_outside_this_comparison_group(billing_env):
    """Population-stage rows for pool meters trimmed before selection belong to
    no comparison group, so they stay out of this meter's ledger though they
    are on the pool population's own ledger."""
    treatment = billing_env["treatment"]
    pool_meters = _rewrap_meters(billing_env["pool"])
    pool = ComparisonPool.from_fit_models(pool_meters, max_pool_size=len(pool_meters) - 2, seed=1)

    trimmed = pool.ledger

    assert len(trimmed) == 2
    assert (trimmed["origin"] == "pool_trim").all()

    selection = _nan_weight_clustering_selection(treatment, pool, treatment.ids[0])
    analysis = MeterAnalysis(selection, treatment, pool, treatment.ids[1])
    ledger = analysis.ledger()

    assert set(ledger["id"]).isdisjoint(set(trimmed["id"]))

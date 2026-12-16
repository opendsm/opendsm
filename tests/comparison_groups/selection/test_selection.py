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
import warnings

import numpy as np
import pandas as pd
import pytest

from opendsm.comparison_groups.common.ledger import (
    append,
    empty_ledger,
    excluded_meter_ids,
)
from opendsm.comparison_groups.common import Data_Settings
from opendsm.comparison_groups.common import const as _const
from opendsm.comparison_groups.population import (
    ComparisonPool,
    TreatmentGroup,
)
from opendsm.comparison_groups.selection.selection import (
    ComparisonGroupMethod,
    ComparisonGroupSelection,
    _ALGORITHM,
    _default_data_settings,
    select_comparison_group,
)
from opendsm.comparison_groups.selection.cg_clustering.settings import CG_Clustering_Settings
from opendsm.comparison_groups.selection.individual_meter_matching.settings import (
    Settings as IMM_Settings,
)
from opendsm.comparison_groups.selection.random_sampling.create_comparison_groups import (
    Random_Sampling,
)
from opendsm.comparison_groups.selection.random_sampling.settings import Settings as RS_Settings
from opendsm.comparison_groups.selection.stratified_sampling.create_comparison_groups import (
    Stratified_Sampling,
)
from opendsm.comparison_groups.selection.stratified_sampling.settings import (
    DistanceStratifiedSamplingSettings,
    DSS_StratificationColumnSettings,
    StratificationColumnSettings,
    StratifiedSamplingSettings,
)
from opendsm.eemeter.common.warnings import EEMeterWarning
from opendsm.eemeter.models import (
    DailyBaselineData,
    DailyModel,
)


# Eight matches for each of six treatment meters are 48, more than the 40 pool
# meters, so some pool meter id repeats in the clusters index.
_IMM_DUPLICATE_SETTINGS = dict(allow_duplicate_matches=True, n_matches_per_treatment=8)

# Fixed bins: the distance-binning search needs more treatment meters than the
# five of ``short_baseline_env``.
_STRATIFIED_SETTINGS = StratifiedSamplingSettings(
    seed=42,
    n_samples_approx=100,
    relax_n_samples_approx_constraint=True,
    min_n_sampled_to_n_treatment_ratio=0,
    stratification_column=[
        StratificationColumnSettings(
            column_name="summer_usage", n_bins=2, min_value_allowed=0, max_value_allowed=10000
        ),
    ],
)

_METHOD_SETTINGS = {
    "cg_clustering": CG_Clustering_Settings(),
    "individual_meter_matching": IMM_Settings(**_IMM_DUPLICATE_SETTINGS),
    "random_sampling": RS_Settings(seed=42),
    "stratified_sampling": _STRATIFIED_SETTINGS,
}


@pytest.fixture(scope="module")
def billing_meters(comstock, serialized_models):
    """Pinned BillingModels for real ComStock monthly meters: 6 treatment and 40
    pool, baseline only; the pinned fits keep the selections reproducible
    across machines."""
    ids = comstock.ids("billing")
    bundle = {
        "treatment": comstock.meters(serialized_models, "billing", ids[:6], with_reporting=False),
        "pool": comstock.meters(serialized_models, "billing", ids[6:46], with_reporting=False),
    }

    return bundle


@pytest.fixture(scope="module")
def treatment(billing_meters):
    return TreatmentGroup.from_fit_models(billing_meters["treatment"])


@pytest.fixture(scope="module")
def pool(billing_meters):
    return ComparisonPool.from_fit_models(billing_meters["pool"])


def _synthetic_features(ids):
    """Synthetic stratification features on real meter ids. No real dataset
    pairs loadshapes with stratification features, so the features are
    constructed; the loadshapes remain real."""
    features = pd.DataFrame(
        {
            "summer_usage": np.linspace(3000, 6000, len(ids)),
            "winter_usage": np.linspace(6000, 3000, len(ids)),
        },
        index=list(ids),
    )

    return features


def _pool_with_features(billing_meters):
    pool_meters = billing_meters["pool"]

    return ComparisonPool.from_fit_models(pool_meters, features=_synthetic_features(pool_meters))


@pytest.fixture(scope="module")
def populations_with_features(billing_meters):
    """The billing treatment and pool, each carrying synthetic stratification
    features, so every method can run on them."""
    treatment_meters = billing_meters["treatment"]
    populations = (
        TreatmentGroup.from_fit_models(
            treatment_meters, features=_synthetic_features(treatment_meters)
        ),
        _pool_with_features(billing_meters),
    )

    return populations


def _hand_built_selection(clusters, treatment_weights, method="random_sampling", **fields):
    """A selection over ``clusters`` and ``treatment_weights`` as given; ``fields``
    override the empty settings, window and ledger."""
    arguments = {
        "loadshape_type": "modeled",
        "method_settings": {},
        "data_settings": None,
        "baseline_window": None,
        "ledger": empty_ledger(),
        "treatment_ids": list(treatment_weights.index),
        "pool_ids": list(dict.fromkeys(clusters.index)),
        "tz": "UTC",
        **fields,
    }
    selection = ComparisonGroupSelection(
        clusters=clusters, treatment_weights=treatment_weights, method=method, **arguments
    )

    return selection


def _int_id_selection(**fields):
    """A one-cluster selection whose meter ids are ints."""
    clusters = pd.DataFrame(
        {"cluster": [0, 0], "weight": [1.0, 1.0]}, index=pd.Index([101, 102], name="id")
    )
    weights = pd.DataFrame({"pct_cluster_0": [1.0]}, index=pd.Index([7], name="id"))
    selection = _hand_built_selection(clusters, weights, **fields)

    return selection


# -- all four methods --------------------------------------------------------


def test_clustering_selection_has_expected_fields(treatment, pool):
    selection = select_comparison_group(treatment, pool, "cg_clustering")

    assert selection.method == ComparisonGroupMethod.CG_CLUSTERING
    assert selection.loadshape_type == "error"
    assert selection.tz == treatment.tz
    assert set(selection.treatment_ids) == set(treatment.ids)
    assert set(selection.pool_ids) == set(pool.ids)


def test_random_selection_default_loadshape_type_is_modeled(treatment, pool):
    selection = select_comparison_group(treatment, pool, "random_sampling")

    assert selection.method == ComparisonGroupMethod.RANDOM_SAMPLING
    assert selection.loadshape_type == "modeled"


# -- normalized clusters schema per method -----------------------------------


def test_clustering_clusters_schema(treatment, pool):
    selection = select_comparison_group(treatment, pool, "cg_clustering")
    clusters = selection.clusters

    assert list(clusters.columns) == ["cluster", "weight", "treatment"]
    assert clusters.index.name == "id"
    assert pd.api.types.is_string_dtype(clusters.index)
    assert clusters["cluster"].dtype == np.int64
    assert clusters["weight"].dtype == np.float64
    assert str(clusters["treatment"].dtype) == "string"
    assert (clusters["weight"] == 1.0).all()
    assert clusters["treatment"].isna().all()
    assert not clusters.index.duplicated().any()
    assert sorted(clusters.index) == sorted(str(x) for x in pool.ids)


def test_imm_clusters_schema_has_duplicate_index(treatment, pool):
    selection = select_comparison_group(
        treatment,
        pool,
        "individual_meter_matching",
        method_settings=IMM_Settings(**_IMM_DUPLICATE_SETTINGS),
    )
    clusters = selection.clusters

    assert list(clusters.columns) == ["cluster", "weight", "treatment", "distance", "duplicated"]
    assert clusters["cluster"].dtype == np.int64
    assert clusters["distance"].dtype == np.float64
    assert clusters["duplicated"].dtype == bool
    assert str(clusters["treatment"].dtype) == "string"
    assert clusters.index.duplicated().any()
    assert set(clusters["treatment"]) <= set(selection.treatment_ids)


def test_random_clusters_schema(treatment, pool):
    selection = select_comparison_group(
        treatment, pool, "random_sampling", method_settings=RS_Settings()
    )
    clusters = selection.clusters

    assert list(clusters.columns) == ["cluster", "weight", "treatment"]
    assert (clusters["cluster"] == 0).all()
    assert (clusters["weight"] == 1.0).all()
    assert clusters["treatment"].isna().all()


def test_stratified_clusters_schema(stratified_feature_loadshape_data):
    """The stratified DSS output maps to the cluster-0 / weight-1 normalized schema."""
    treatment_data, pool_data = stratified_feature_loadshape_data
    columns = [
        DSS_StratificationColumnSettings(
            column_name="summer_usage", min_value_allowed=0, max_value_allowed=10000
        ),
        DSS_StratificationColumnSettings(
            column_name="winter_usage", min_value_allowed=0, max_value_allowed=10000
        ),
    ]
    settings = DistanceStratifiedSamplingSettings(
        seed=42,
        n_samples_approx=100,
        relax_n_samples_approx_constraint=True,
        min_n_sampled_to_n_treatment_ratio=0,
        min_n_bins=1,
        max_n_bins=3,
        stratification_column=columns,
    )
    clusters_raw, weights_raw = Stratified_Sampling(settings).get_comparison_group(
        treatment_data, pool_data
    )

    clusters = _hand_built_selection(clusters_raw, weights_raw, "stratified_sampling").clusters

    assert list(clusters.columns) == ["cluster", "weight", "treatment"]
    assert (clusters["cluster"] == 0).all()
    assert (clusters["weight"] == 1.0).all()
    assert clusters["treatment"].isna().all()
    assert not clusters.empty


def test_clusters_lacking_a_method_column_raise():
    """An individual-meter-matching clusters frame without ``distance`` and
    ``duplicated`` is rejected, naming both."""
    clusters = pd.DataFrame({"cluster": [0], "weight": [1.0]}, index=pd.Index(["p0"], name="id"))
    weights = pd.DataFrame({"pct_cluster_0": [1.0]}, index=pd.Index(["t0"], name="id"))

    with pytest.raises(ValueError, match=r"\['distance', 'duplicated'\]"):
        _hand_built_selection(clusters, weights, "individual_meter_matching")


# -- pre-mutation settings capture + determinism -----------------------------


def test_clustering_settings_captured_before_mutation(treatment, pool):
    """The selection records the caller's settings as given, before
    CG_Clustering.get_labels rebuilds the n_cluster bounds on self.settings."""
    selection = select_comparison_group(
        treatment, pool, "cg_clustering", method_settings=CG_Clustering_Settings()
    )
    default_dump = CG_Clustering_Settings().model_dump(mode="json")
    default_bounds = default_dump["bisecting_kmeans"]["n_cluster"]

    assert selection.method_settings["bisecting_kmeans"]["n_cluster"] == default_bounds


def test_clustering_rerun_from_deserialized_settings_is_deterministic(treatment, pool):
    selection = select_comparison_group(treatment, pool, "cg_clustering")
    rebuilt_settings = CG_Clustering_Settings(**selection.method_settings)

    rerun = select_comparison_group(
        treatment, pool, "cg_clustering", method_settings=rebuilt_settings
    )

    pd.testing.assert_frame_equal(selection.clusters, rerun.clusters)
    pd.testing.assert_frame_equal(selection.treatment_weights, rerun.treatment_weights)


# -- stratified feature requirements -----------------------------------------


def test_stratified_without_features_raises(treatment, pool):
    with pytest.raises(ValueError, match="requires stratification features"):
        select_comparison_group(treatment, pool, "stratified_sampling")


def _stratified_selection(treatment_meters, pool, **kwargs):
    """Stratified sampling of ``pool`` for a treatment group of
    ``treatment_meters`` with synthetic features."""
    treatment = TreatmentGroup.from_fit_models(
        treatment_meters, features=_synthetic_features(treatment_meters)
    )
    selection = select_comparison_group(
        treatment, pool, "stratified_sampling", method_settings=_STRATIFIED_SETTINGS, **kwargs
    )

    return selection


def test_stratified_selection_never_draws_a_meter_the_loadshape_build_drops(
    billing_meters, patch_predicted
):
    """A pool meter the loadshape build drops (all-NaN modeled baseline) is on the
    selection ledger and stratified sampling does not draw it."""
    pool = _pool_with_features(billing_meters)
    nan_baseline_id = pool.ids[0]
    nan_model = pool.meter(nan_baseline_id).model
    patch_predicted(nan_model, lambda modeled: modeled * np.nan)

    selection = _stratified_selection(billing_meters["treatment"], pool)

    assert nan_baseline_id in set(selection.ledger["id"])
    assert nan_baseline_id not in set(selection.clusters.index)


def test_stratified_selection_never_draws_an_excluded_pool_meter(billing_meters):
    """A pool copy of a treatment meter is left out before the selection, so
    stratified sampling does not draw it from its features."""
    treatment_meters = billing_meters["treatment"]
    overlap_id = next(iter(treatment_meters))
    pool_meters = {**billing_meters["pool"], overlap_id: treatment_meters[overlap_id]}
    pool = ComparisonPool.from_fit_models(pool_meters, features=_synthetic_features(pool_meters))

    selection = _stratified_selection(treatment_meters, pool)

    assert list(selection.ledger["id"]) == [str(overlap_id)]
    assert str(overlap_id) not in set(selection.clusters.index)


def test_stratified_selection_never_draws_a_features_row_without_a_meter(billing_meters):
    """A features row whose id the pool does not hold is never drawn."""
    pool_meters = billing_meters["pool"]
    features = _synthetic_features([*pool_meters, "absent"])
    pool = ComparisonPool.from_fit_models(pool_meters, features=features)

    selection = _stratified_selection(billing_meters["treatment"], pool)

    assert set(selection.clusters.index) <= set(pool.ids)


def test_stratified_selection_excludes_a_treatment_meter_without_features(billing_meters):
    """A treatment meter the features frame lacks cannot be binned, so it is
    ledgered as excluded and gets no cluster weight."""
    treatment_meters = billing_meters["treatment"]
    unfeatured, *featured = [str(meter_id) for meter_id in treatment_meters]
    treatment = TreatmentGroup.from_fit_models(
        treatment_meters, features=_synthetic_features(featured)
    )

    selection = select_comparison_group(
        treatment,
        _pool_with_features(billing_meters),
        "stratified_sampling",
        method_settings=_STRATIFIED_SETTINGS,
    )

    assert excluded_meter_ids(selection.ledger) == [unfeatured]
    assert set(selection.treatment_weights.index) == set(featured)


def test_stratified_selection_with_features_of_no_pool_meter_raises_naming_the_pool(
    billing_meters,
):
    """A pool whose features cover none of its meters raises, naming the pool."""
    pool = ComparisonPool.from_fit_models(
        billing_meters["pool"], features=_synthetic_features(["absent-1", "absent-2"])
    )

    with pytest.raises(ValueError, match="No comparison pool meters remain"):
        _stratified_selection(billing_meters["treatment"], pool)


# -- serialization roundtrip -------------------------------------------------


@pytest.mark.parametrize("method", list(_METHOD_SETTINGS))
def test_json_roundtrip_is_exact(populations_with_features, method):
    selection = select_comparison_group(
        *populations_with_features, method, method_settings=_METHOD_SETTINGS[method]
    )

    rebuilt = ComparisonGroupSelection.from_json(selection.to_json())

    pd.testing.assert_frame_equal(selection.clusters, rebuilt.clusters)
    pd.testing.assert_frame_equal(selection.treatment_weights, rebuilt.treatment_weights)
    pd.testing.assert_frame_equal(selection.ledger, rebuilt.ledger)
    assert rebuilt.method == selection.method
    assert rebuilt.loadshape_type == selection.loadshape_type
    assert rebuilt.tz == selection.tz
    assert rebuilt.treatment_ids == selection.treatment_ids
    assert rebuilt.pool_ids == selection.pool_ids
    assert rebuilt.method_settings == selection.method_settings
    assert rebuilt.data_settings == selection.data_settings


def test_int_id_selection_roundtrips_with_str_ids():
    """A selection built with int meter ids holds them as strings and rebuilds
    from its own JSON with equal tables."""
    selection = _int_id_selection()

    rebuilt = ComparisonGroupSelection.from_json(selection.to_json())

    assert list(selection.clusters.index) == ["101", "102"]
    assert list(selection.treatment_weights.index) == ["7"]
    pd.testing.assert_frame_equal(selection.clusters, rebuilt.clusters)
    pd.testing.assert_frame_equal(selection.treatment_weights, rebuilt.treatment_weights)


def test_json_roundtrip_keeps_ledger_excluded_bool_and_severity_str():
    """A selection's ledger, holding rows that exclude their meter and a row
    that keeps it, survives the JSON round trip with ``excluded`` bool and
    ``severity`` str."""
    ledger = append(
        empty_ledger(),
        ["101"],
        "selection",
        "pool_overlap",
        "pool copy excluded: meter is in the treatment group",
        severity="",
        excluded=True,
    )
    ledger = append(
        ledger,
        ["7"],
        "selection",
        "data_validation",
        "filled",
        severity="advisory",
        excluded=False,
    )
    selection = _int_id_selection(ledger=ledger)

    rebuilt = ComparisonGroupSelection.from_json(selection.to_json())

    pd.testing.assert_frame_equal(rebuilt.ledger, ledger)
    assert list(rebuilt.ledger["excluded"]) == [True, False]


def test_from_json_rejects_an_unsupported_schema_version():
    payload = json.loads(_int_id_selection().to_json())
    payload["schema_version"] = -1

    with pytest.raises(ValueError, match="Unsupported schema_version -1"):
        ComparisonGroupSelection.from_json(json.dumps(payload))


def test_unknown_method_name_raises(treatment, pool):
    with pytest.raises(ValueError, match="'k_means' is not a valid ComparisonGroupMethod"):
        select_comparison_group(treatment, pool, "k_means")


# -- timezone guard ----------------------------------------------------------


def test_timezone_mismatch_raises(treatment, pool):
    mismatched = copy.copy(pool)
    mismatched.tz = "America/New_York"

    with pytest.raises(ValueError, match="timezone"):
        select_comparison_group(treatment, mismatched, "cg_clustering")


# -- baseline guard ----------------------------------------------------------


def _reloaded_without_baseline(population, meters, missing):
    """``population`` reloaded with the baseline data of every meter but the
    ``missing`` ids."""
    baseline = {
        meter_id: entry["baseline_data"]
        for meter_id, entry in meters.items()
        if meter_id not in missing
    }
    reloaded = type(population).from_ndjson(population.to_ndjson(), baseline=baseline)

    return reloaded


def test_meters_without_baseline_are_ledgered_and_left_out(treatment, pool, billing_meters):
    """A treatment or pool meter without baseline data gets one selection-stage
    ``baseline_data`` row and takes no part in the selection."""
    missing_treatment = treatment.ids[:1]
    missing_pool = pool.ids[:2]
    reloaded_treatment = _reloaded_without_baseline(
        treatment, billing_meters["treatment"], missing_treatment
    )
    reloaded_pool = _reloaded_without_baseline(pool, billing_meters["pool"], missing_pool)

    selection = select_comparison_group(reloaded_treatment, reloaded_pool, "random_sampling")

    ledger = selection.ledger
    rows = ledger[ledger["origin"] == "baseline_data"]
    assert sorted(rows["id"]) == sorted(missing_treatment + missing_pool)
    assert set(rows["stage"]) == {"selection"}
    assert not set(missing_treatment) & set(selection.treatment_weights.index)
    assert not set(missing_pool) & set(selection.clusters.index)


def test_selection_without_any_treatment_baseline_raises(treatment, pool, billing_meters):
    reloaded_treatment = TreatmentGroup.from_ndjson(treatment.to_ndjson())

    with pytest.raises(ValueError, match="no treatment meter has baseline data"):
        select_comparison_group(reloaded_treatment, pool, "random_sampling")


# -- cross-population model frequency fineness -----------------------------------


@pytest.fixture(scope="module")
def daily_and_billing_meters(comstock, serialized_models):
    """Two real ComStock daily meters and two billing meters (same underlying
    dataset, same timezone, disjoint ids so selection's pool-overlap exclusion
    does not apply) on pinned models, for exercising the selection-stage model
    frequency fineness rule."""
    daily = comstock.meters(
        serialized_models, "daily", comstock.ids("daily")[2:4], with_reporting=False
    )
    billing = comstock.meters(
        serialized_models, "billing", comstock.ids("billing")[:2], with_reporting=False
    )

    return {"daily": daily, "billing": billing}


def test_coarser_pool_raises_fineness_error(daily_and_billing_meters):
    """A daily (finer) treatment against a billing (coarser) pool violates
    fineness(pool) >= fineness(treatment) and raises, naming both model
    frequencies."""
    treatment = TreatmentGroup.from_fit_models(daily_and_billing_meters["daily"])
    pool = ComparisonPool.from_fit_models(daily_and_billing_meters["billing"])

    with pytest.raises(ValueError, match="daily.*billing|billing.*daily"):
        select_comparison_group(treatment, pool, method="random_sampling")


def test_finer_pool_selects_at_the_treatment_time_period(daily_and_billing_meters):
    """A billing (coarser) treatment against a daily (finer) pool builds both
    loadshapes at the treatment's MONTH time period, so individual meter matching
    matches every treatment meter and the selection's ``data_settings`` are the
    defaults at ``MONTH``."""
    treatment = TreatmentGroup.from_fit_models(daily_and_billing_meters["billing"])
    pool = ComparisonPool.from_fit_models(daily_and_billing_meters["daily"])
    caller_fields = {
        "agg_type",
        "time_period",
        "interpolate_missing",
        "min_data_pct_required",
        "season",
        "weekday_weekend",
    }
    expected_settings = Data_Settings(time_period=_const.TimePeriod.MONTH).model_dump(
        mode="json", include=caller_fields
    )

    selection = select_comparison_group(
        treatment,
        pool,
        method="individual_meter_matching",
        method_settings=IMM_Settings(n_matches_per_treatment=1),
        loadshape_type="modeled",
    )

    assert selection.data_settings == expected_settings
    assert sorted(selection.clusters["treatment"]) == sorted(treatment.ids)


def _with_baselines_before(meters, end):
    """Copies of ``meters`` whose baseline data keeps only the rows before ``end``."""
    clipped = {}

    for meter_id, entry in meters.items():
        baseline_data = copy.deepcopy(entry["baseline_data"])
        index = baseline_data._df.index
        baseline_data._df = baseline_data._df[index < pd.Timestamp(end, tz=index.tz)]
        clipped[meter_id] = {**entry, "baseline_data": baseline_data}

    return clipped


@pytest.fixture(scope="module")
def daily_treatment_and_pool_meters(comstock, serialized_models):
    """Two real ComStock daily treatment meters and six pool meters at hourly and
    at daily frequency (the daily data is the hourly data summed per local day),
    on pinned models, baseline only. The pool baselines end before December 31,
    whose last hour the hourly data fills by interpolation, so the hourly pool
    has every hour present and none interpolated."""
    treatment_ids = comstock.ids("daily")[:2]
    pool_ids = comstock.ids("hourly")[2:8]
    hourly = comstock.meters(serialized_models, "hourly", pool_ids, with_reporting=False)
    daily = comstock.meters(serialized_models, "daily", pool_ids, with_reporting=False)
    meters = {
        "treatment": comstock.meters(
            serialized_models, "daily", treatment_ids, with_reporting=False
        ),
        "hourly": _with_baselines_before(hourly, "2018-12-31"),
        "daily": _with_baselines_before(daily, "2018-12-31"),
    }

    return meters


def test_hourly_pool_selects_as_its_meters_at_daily_frequency(daily_treatment_and_pool_meters):
    """With observed loadshapes under a daily treatment, an hourly pool with every
    hour usable gives the selection its meters give at daily frequency."""
    meters = daily_treatment_and_pool_meters
    treatment = TreatmentGroup.from_fit_models(meters["treatment"])
    selections = {
        model_frequency: select_comparison_group(
            treatment,
            ComparisonPool.from_fit_models(meters[model_frequency]),
            method="individual_meter_matching",
            method_settings=IMM_Settings(n_matches_per_treatment=2),
            loadshape_type="observed",
        )
        for model_frequency in ("hourly", "daily")
    }

    pd.testing.assert_frame_equal(selections["hourly"].clusters, selections["daily"].clusters)
    pd.testing.assert_frame_equal(
        selections["hourly"].treatment_weights, selections["daily"].treatment_weights
    )


def test_hourly_pool_coverage_counts_every_hour_of_the_final_baseline_day(
    daily_treatment_and_pool_meters,
):
    """Under a daily treatment whose baseline ends on December 31, an hourly pool
    meter's coverage window runs through that day's last hour, so pool meters
    ending on December 30 miss its 24 hours: 8736/8760 = 0.9973."""
    meters = daily_treatment_and_pool_meters

    with pytest.raises(ValueError, match="No comparison pool meters remain") as raised:
        _random_selection(
            TreatmentGroup.from_fit_models(meters["treatment"]),
            ComparisonPool.from_fit_models(meters["hourly"]),
            n_meters_total=1,
            min_baseline_coverage=0.999,
        )

    text = str(raised.value)
    assert "2018-12-31 23:00:00-06:00" in text
    assert "0.9973" in text


# -- selection ledger ---------------------------------------------------


@pytest.fixture(scope="module")
def trimmed_pool_run(billing_meters, treatment):
    """A random selection on a pool trimmed to 35 meters, one of whose survivors
    has an all-NaN modeled baseline, so its monthly loadshape is entirely
    missing and ``Data`` drops it during validation."""
    pool = ComparisonPool.from_fit_models(billing_meters["pool"], max_pool_size=35, seed=0)
    nan_baseline_id = pool.ids[0]
    pool.prediction_frames("baseline")[nan_baseline_id].loc[:, "modeled"] = np.nan

    selection = select_comparison_group(
        treatment, pool, "random_sampling", method_settings=RS_Settings()
    )

    return {"pool": pool, "nan_baseline_id": nan_baseline_id, "selection": selection}


def test_data_validation_exclusion_recorded_with_the_data_reason(trimmed_pool_run):
    """A meter that ``Data`` drops during validation has one selection-stage
    row per ``Data`` finding, each with its verbatim reason, and is absent from
    the clusters."""
    selection = trimmed_pool_run["selection"]
    nan_baseline_id = trimmed_pool_run["nan_baseline_id"]

    rows = selection.ledger[selection.ledger["id"] == nan_baseline_id]

    assert rows[["stage", "origin", "reason"]].to_dict("records") == [
        {"stage": "selection", "origin": "data_validation", "reason": reason}
        for reason in [
            "fewer than 12 months in the time series",
            "only null readings in a loadshape time",
            "fewer loadshape times present than min_data_pct_required",
            "missing loadshape times with interpolate_missing off",
        ]
    ]
    assert nan_baseline_id not in set(selection.clusters.index)


def test_pool_trim_rows_stay_on_the_pool_ledger(trimmed_pool_run):
    """Pool-trim rows live on the pool population's ledger and never reach the
    selection ledger."""
    trimmed_ids = set(trimmed_pool_run["pool"].ledger["id"])
    ledger = trimmed_pool_run["selection"].ledger

    assert len(trimmed_ids) == 5
    assert set(ledger["id"]).isdisjoint(trimmed_ids)


def test_treatment_with_all_nan_cluster_weights_recorded_as_treatment_fit(
    treatment, pool, monkeypatch
):
    """A treatment meter whose loadshape gives all-NaN cluster weights gets one
    ``treatment_fit`` row on the selection ledger."""
    nan_id = treatment.ids[-1]

    class _NaNWeightSampling(Random_Sampling):
        def get_comparison_group(self, treatment_data, comparison_pool_data):
            clusters, weights = super().get_comparison_group(treatment_data, comparison_pool_data)
            weights.loc[weights.index.astype(str) == nan_id] = np.nan

            return clusters, weights

    monkeypatch.setitem(_ALGORITHM, ComparisonGroupMethod.RANDOM_SAMPLING, _NaNWeightSampling)

    selection = select_comparison_group(
        treatment, pool, "random_sampling", method_settings=RS_Settings(seed=0)
    )

    rows = selection.ledger[["id", "stage", "origin", "reason"]].to_dict("records")
    assert rows == [
        {
            "id": nan_id,
            "stage": "selection",
            "origin": "treatment_fit",
            "reason": "treatment loadshape invalid (all-NaN cluster weights)",
        }
    ]


@pytest.mark.parametrize("role", ["pool", "treatment"])
def test_incomplete_meter_recorded_once_per_finding(billing_meters, patch_predicted, role):
    """With interpolation off, a meter in either population whose first modeled
    baseline month is all NaN is dropped by ``Data`` and recorded once per
    ``Data`` finding on the selection ledger."""
    treatment = TreatmentGroup.from_fit_models(billing_meters["treatment"])
    pool = ComparisonPool.from_fit_models(billing_meters["pool"])
    population = {"pool": pool, "treatment": treatment}[role]
    incomplete_id = population.ids[0]
    patch_predicted(
        population.meter(incomplete_id).model,
        lambda modeled: modeled.where(np.arange(len(modeled)) >= 31),
    )
    settings = Data_Settings(time_period=_const.TimePeriod.MONTH, interpolate_missing=False)

    selection = select_comparison_group(
        treatment,
        pool,
        "random_sampling",
        method_settings=RS_Settings(seed=0),
        loadshape_type="modeled",
        data_settings=settings,
    )

    rows = selection.ledger[["id", "stage", "origin", "reason"]].to_dict("records")
    assert rows == [
        {"id": incomplete_id, "stage": "selection", "origin": "data_validation", "reason": reason}
        for reason in [
            "fewer than 12 months in the time series",
            "only null readings in a loadshape time",
            "missing loadshape times with interpolate_missing off",
        ]
    ]


# -- short-baseline exclusion (MONTH loadshapes) -----------------------------


def _with_short_baselines(meters, short_ids):
    """``meters`` with the baselines of ``short_ids`` cut to their first six
    daily rows, so each spans a single month."""
    shortened = {}

    for meter_id, entry in meters.items():
        entry = dict(entry)
        if meter_id in short_ids:
            baseline_data = copy.deepcopy(entry["baseline_data"])
            baseline_data._df = baseline_data._df.head(6)
            entry["baseline_data"] = baseline_data
        shortened[meter_id] = entry

    return shortened


@pytest.fixture
def short_baseline_env(billing_meters):
    """Billing populations, both carrying stratification features, in which one
    treatment meter and one pool meter have a single baseline month."""
    short_treatment = list(billing_meters["treatment"])[1]
    short_pool = list(billing_meters["pool"])[3]
    treatment_meters = _with_short_baselines(billing_meters["treatment"], {short_treatment})
    pool_meters = _with_short_baselines(billing_meters["pool"], {short_pool})
    env = {
        "treatment": TreatmentGroup.from_fit_models(
            treatment_meters, features=_synthetic_features(treatment_meters)
        ),
        "pool": ComparisonPool.from_fit_models(
            pool_meters, features=_synthetic_features(pool_meters)
        ),
        "short_treatment": short_treatment,
        "short_pool": short_pool,
    }

    return env


@pytest.mark.parametrize(
    "method, method_settings",
    [("random_sampling", RS_Settings()), ("stratified_sampling", _STRATIFIED_SETTINGS)],
    ids=["random_sampling", "stratified_sampling"],
)
def test_short_baseline_exclusion_leaves_populations_unchanged(
    short_baseline_env, method, method_settings
):
    """Excluding short-baseline meters at selection never mutates either
    population: ids, ledgers and features are as they were."""
    populations = (short_baseline_env["treatment"], short_baseline_env["pool"])
    before = [(p.ids, p.ledger.copy(), p.features.copy()) for p in populations]

    select_comparison_group(*populations, method, method_settings=method_settings)

    for population, (ids, ledger, features) in zip(populations, before):
        assert population.ids == ids
        pd.testing.assert_frame_equal(population.ledger, ledger)
        pd.testing.assert_frame_equal(population.features, features)


def test_short_baseline_treatment_meter_fails_the_month_check(short_baseline_env):
    """A treatment meter with one baseline month has a ledger row with the
    fewer-than-12-months reason, and both short-baseline meters are excluded and
    absent from the selection's tables."""
    short_treatment = str(short_baseline_env["short_treatment"])
    short_pool = str(short_baseline_env["short_pool"])

    selection = select_comparison_group(
        short_baseline_env["treatment"],
        short_baseline_env["pool"],
        "random_sampling",
        method_settings=RS_Settings(),
    )

    ledger = selection.ledger
    reasons = ledger.loc[ledger["id"] == short_treatment, "reason"]
    assert "fewer than 12 months in the time series" in set(reasons)
    assert {short_treatment, short_pool} <= set(excluded_meter_ids(ledger))
    assert short_treatment not in set(selection.treatment_weights.index)
    assert short_pool not in set(selection.clusters.index)


def test_stratified_sampling_never_draws_short_baseline_pool_meter(short_baseline_env):
    """With features on every pool meter, stratified sampling draws from the
    pool minus the short-baseline meter, never the meter itself."""
    pool = short_baseline_env["pool"]
    short_pool = str(short_baseline_env["short_pool"])

    selection = select_comparison_group(
        short_baseline_env["treatment"],
        pool,
        "stratified_sampling",
        method_settings=_STRATIFIED_SETTINGS,
    )

    drawn = set(selection.clusters.index)
    assert drawn, "stratified sampling drew no pool meters"
    assert short_pool not in drawn


def test_day_of_week_loadshape_skips_the_baseline_month_check(short_baseline_env):
    """Under a ``DAY_OF_WEEK`` loadshape, which needs no 12 baseline months, no
    ledger row has the fewer-than-12-months reason."""
    settings = Data_Settings(time_period=_const.TimePeriod.DAY_OF_WEEK)

    selection = select_comparison_group(
        short_baseline_env["treatment"],
        short_baseline_env["pool"],
        "random_sampling",
        method_settings=RS_Settings(),
        data_settings=settings,
    )

    assert "fewer than 12 months in the time series" not in set(selection.ledger["reason"])


def test_select_comparison_group_raises_when_every_treatment_meter_is_short_of_12_months(
    billing_meters, pool
):
    """Selection rejects a treatment population in which every meter has fewer
    than 12 baseline months, giving that reason, and leaves the population
    unchanged."""
    treatment_meters = billing_meters["treatment"]
    group = TreatmentGroup.from_fit_models(
        _with_short_baselines(treatment_meters, set(treatment_meters))
    )

    with pytest.raises(ValueError, match="fewer than 12 months in the time series"):
        select_comparison_group(group, pool, method="random_sampling")

    assert group.ids == list(treatment_meters)
    assert group.ledger.empty


# -- treatment/pool overlap --------------------------------------------------


@pytest.fixture(scope="module")
def overlap_env(billing_meters):
    """Billing populations with features in which the first two treatment
    meters also sit at the end of the pool; the pool copy of the second has a
    single baseline month. ``plain_pool`` is the same pool without them."""
    treatment_meters = billing_meters["treatment"]
    plain_meters = billing_meters["pool"]
    overlap = list(treatment_meters)[:2]
    overlap_meters = _with_short_baselines(
        {meter_id: treatment_meters[meter_id] for meter_id in overlap}, {overlap[1]}
    )
    plain_features = _synthetic_features(plain_meters)
    overlap_features = pd.concat([plain_features, _synthetic_features(overlap_meters)])
    env = {
        "treatment": TreatmentGroup.from_fit_models(
            treatment_meters, features=_synthetic_features(treatment_meters)
        ),
        "pool": ComparisonPool.from_fit_models(
            {**plain_meters, **overlap_meters}, features=overlap_features
        ),
        "plain_pool": ComparisonPool.from_fit_models(plain_meters, features=plain_features),
        "overlap": [str(meter_id) for meter_id in overlap],
    }

    return env


@pytest.fixture(scope="module", params=list(_METHOD_SETTINGS))
def overlap_runs(request, overlap_env):
    """Per method: the selection on the overlapping pool, the selection on the
    plain pool, and each population's (ids, ledger, features) before and after
    the overlapping run."""
    method = request.param
    settings = _METHOD_SETTINGS[method]
    populations = (overlap_env["treatment"], overlap_env["pool"])

    def state():
        return [(p.ids, p.ledger.copy(), p.features.copy()) for p in populations]

    before = state()
    overlapping = select_comparison_group(*populations, method, method_settings=settings)
    after = state()
    plain = select_comparison_group(
        overlap_env["treatment"], overlap_env["plain_pool"], method, method_settings=settings
    )
    runs = {"overlapping": overlapping, "plain": plain, "before": before, "after": after}

    return runs


def test_pool_fully_excluded_by_overlap_raises_naming_the_pool(overlap_env):
    """A pool whose every meter is also in the treatment group fails with an
    error naming the pool and its baseline window, with no coverage to report."""
    treatment = overlap_env["treatment"]
    # Every treatment meter's billing baseline holds the daily rows of 2018.
    window_start = pd.Timestamp("2018-01-01", tz="America/Chicago")
    window_end = pd.Timestamp("2018-12-31", tz="America/Chicago")

    with pytest.raises(ValueError, match="No comparison pool meters remain") as raised:
        select_comparison_group(
            treatment, treatment, "random_sampling", method_settings=RS_Settings()
        )

    text = str(raised.value)
    assert str(window_start) in text
    assert str(window_end) in text
    assert "no meter was excluded for coverage" in text


def test_overlapping_ids_never_selected_into_clusters(overlap_env, overlap_runs):
    """A meter in both populations is never drawn as its own comparison."""
    drawn = set(overlap_runs["overlapping"].clusters.index)

    assert drawn.isdisjoint(overlap_env["overlap"]), drawn & set(overlap_env["overlap"])


def test_overlapping_ids_ledgered_once_as_pool_overlap(overlap_env, overlap_runs):
    """Each overlapping id whose treatment copy passes every check has exactly
    one selection-stage row, origin ``pool_overlap``, and no row of the pool's
    data checks, even when its pool copy is short of 12 baseline months."""
    ledger = overlap_runs["overlapping"].ledger
    rows = ledger[ledger["id"].isin(overlap_env["overlap"])]

    assert rows[["id", "stage", "origin", "reason"]].to_dict("records") == [
        {
            "id": meter_id,
            "stage": "selection",
            "origin": "pool_overlap",
            "reason": "pool copy excluded: meter is in the treatment group",
        }
        for meter_id in overlap_env["overlap"]
    ]


def test_overlapping_id_short_in_both_copies_keeps_its_treatment_rows(billing_meters):
    """A meter in both populations whose copies each span fewer than 12 baseline
    months keeps its treatment copy's rows (the loadshape check and coverage)
    beside one ``pool_overlap`` row for its pool copy."""
    treatment_meters = billing_meters["treatment"]
    meter_id = list(treatment_meters)[0]
    shortened = _with_short_baselines(treatment_meters, {meter_id})
    treatment = TreatmentGroup.from_fit_models(shortened)
    pool = ComparisonPool.from_fit_models({**billing_meters["pool"], meter_id: shortened[meter_id]})

    selection = select_comparison_group(
        treatment, pool, "random_sampling", method_settings=RS_Settings(seed=42)
    )

    ledger = selection.ledger
    origins = sorted(set(ledger.loc[ledger["id"] == str(meter_id), "origin"]))
    assert origins == ["baseline_coverage", "data_validation", "pool_overlap"]
    assert list(ledger["origin"]).count("pool_overlap") == 1


def test_overlapping_ids_keep_their_treatment_copy(overlap_env, overlap_runs):
    """The treatment copy of an overlapping meter stays in selection."""
    weighted = set(overlap_runs["overlapping"].treatment_weights.index)

    assert set(overlap_env["overlap"]) <= weighted, set(overlap_env["overlap"]) - weighted


def test_overlap_selection_equals_selection_on_pool_without_overlap(overlap_runs):
    """Excluding the pool copies yields the selection a pool built without them
    gives: same clusters and treatment weights."""
    overlapping = overlap_runs["overlapping"]
    plain = overlap_runs["plain"]

    pd.testing.assert_frame_equal(overlapping.clusters, plain.clusters)
    pd.testing.assert_frame_equal(overlapping.treatment_weights, plain.treatment_weights)


def test_overlap_selection_leaves_populations_unchanged(overlap_runs):
    """Excluding overlapping pool copies mutates neither population: ids,
    ledgers and features are as they were."""
    for (ids, ledger, features), (ids_after, ledger_after, features_after) in zip(
        overlap_runs["before"], overlap_runs["after"]
    ):
        assert ids_after == ids
        pd.testing.assert_frame_equal(ledger_after, ledger)
        pd.testing.assert_frame_equal(features_after, features)


# -- snapshot ----------------------------------------------------------------


def test_selection_tables_summary_snapshot(treatment, pool, snapshot):
    """Permutation-invariant summary of the clustering and IMM selections on
    real ComStock meters, pinned across runs."""
    clustering = select_comparison_group(treatment, pool, "cg_clustering")
    imm = select_comparison_group(
        treatment,
        pool,
        "individual_meter_matching",
        method_settings=IMM_Settings(**_IMM_DUPLICATE_SETTINGS),
    )

    cl = clustering.clusters
    sizes = cl[cl["cluster"] >= 0]["cluster"].value_counts().sort_values()
    imm_clusters = imm.clusters

    summary = {
        "clustering": {
            "n_clusters": int(cl.loc[cl["cluster"] >= 0, "cluster"].nunique()),
            "sorted_cluster_sizes": sorted(sizes.tolist()),
            "dominant_weight_per_treatment": sorted(
                np.round(clustering.treatment_weights.to_numpy().max(axis=1), 4).tolist()
            ),
            "n_ledger_rows": int(len(clustering.ledger)),
        },
        "imm": {
            "n_rows": int(len(imm_clusters)),
            "n_unique_pool_meters": int(imm_clusters.index.nunique()),
            "n_duplicated_rows": int(imm_clusters["duplicated"].sum()),
            "sorted_distances": sorted(np.round(imm_clusters["distance"].to_numpy(), 4).tolist()),
        },
    }

    assert summary == snapshot


# -- baseline coverage exclusion (selection stage) ---------------------------


_COVERAGE_TZ = "America/New_York"


def _daily_baseline(seed=0, hole=None, span=365, start="2020-01-01", nan_where=None):
    """A constructed DailyBaselineData with a smooth weather-driven load. ``hole``
    is a ``(start, stop)`` positional slice of observed rows set to NaN, and
    ``nan_where`` a predicate on the index selecting further NaN days; ``span``
    and ``start`` shift the meter's coverage relative to a group window."""
    index = pd.date_range(start, periods=span, freq="D", tz=_COVERAGE_TZ)
    rng = np.random.default_rng(seed)
    temperature = 50 + 25 * np.sin(np.arange(span) / 365 * 2 * np.pi) + rng.normal(0, 2, span)
    observed = 20 + 0.8 * np.abs(temperature - 62) + rng.normal(0, 1, span)
    frame = pd.DataFrame({"observed": observed, "temperature": temperature}, index=index)

    if hole is not None:
        lo, hi = hole
        frame.iloc[lo:hi, frame.columns.get_loc("observed")] = np.nan

    if nan_where is not None:
        frame.loc[nan_where(index), "observed"] = np.nan

    baseline = DailyBaselineData(
        frame.reset_index().rename(columns={"index": "datetime"}),
        is_electricity_data=True,
    )

    return baseline


def _daily_population(cls, baselines, model, **kwargs):
    """Build a daily population from ``{id: baseline_data}``, every meter sharing
    one fitted model (the baseline coverage exclusion reads only baseline data).
    A long hole in observed disqualifies baseline data, so the population keeps
    such meters with ``ignore_disqualification`` and its warning is suppressed here."""
    meters = {
        meter_id: {"model": model, "baseline_data": baseline_data}
        for meter_id, baseline_data in baselines.items()
    }

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Population includes disqualified")
        population = cls.from_fit_models(
            meters, model_frequency="daily", ignore_disqualification=True, **kwargs
        )

    return population


@pytest.fixture(scope="module")
def daily_model():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = DailyModel().fit(_daily_baseline(seed=0), ignore_disqualification=True)

    return model


def _random_selection(treatment, pool, n_meters_total, **kwargs):
    settings = RS_Settings(n_meters_total=n_meters_total, n_meters_per_treatment=None)
    selection = select_comparison_group(
        treatment,
        pool,
        method="random_sampling",
        method_settings=settings,
        loadshape_type="observed",
        **kwargs,
    )

    return selection


@pytest.mark.parametrize(
    "interpolate_missing, expected_validation_rows",
    [
        (True, [("p-gap", "missing loadshape times filled")]),
        (
            False,
            [
                ("p-gap", "only null readings in a loadshape time"),
                ("p-gap", "missing loadshape times with interpolate_missing off"),
            ],
        ),
    ],
    ids=["interpolate_on", "interpolate_off"],
)
def test_selection_data_settings_interpolate_missing_reaches_data(
    daily_model, interpolate_missing, expected_validation_rows
):
    """A pool meter missing every summer Monday lacks one loadshape time: it is filled,
    with an advisory row, with interpolation on and excluded at data validation with it
    off, so the caller's flag reaches ``Data``."""
    pool_baselines = {
        "p1": _daily_baseline(seed=1),
        "p2": _daily_baseline(seed=2),
        # 18 summer Mondays missing, 347/365 days clears baseline coverage
        "p-gap": _daily_baseline(
            seed=3,
            nan_where=lambda index: (index.day_of_week == 0) & index.month.isin([6, 7, 8, 9]),
        ),
    }
    treatment_baselines = {"t0": _daily_baseline(seed=100), "t1": _daily_baseline(seed=101)}
    treatment = _daily_population(TreatmentGroup, treatment_baselines, daily_model)
    pool = _daily_population(ComparisonPool, pool_baselines, daily_model)
    data_settings = Data_Settings(
        time_period=_const.TimePeriod.SEASONAL_DAY_OF_WEEK,
        interpolate_missing=interpolate_missing,
    )

    selection = select_comparison_group(
        treatment,
        pool,
        method="random_sampling",
        method_settings=RS_Settings(n_meters_total=2, n_meters_per_treatment=None, seed=0),
        loadshape_type="observed",
        data_settings=data_settings,
    )

    validation = selection.ledger[selection.ledger["origin"] == "data_validation"]
    assert list(zip(validation["id"], validation["reason"])) == expected_validation_rows
    assert len(selection.clusters.index.unique()) == 2
    assert selection.data_settings["interpolate_missing"] is interpolate_missing


@pytest.fixture(scope="module")
def midyear_hole_env(daily_model):
    """Two treatment meters and a pool of three meters spanning the 365 days from
    2020-01-01, plus ``p-hole``, whose 100-day observed hole leaves 265/365 = 0.7260
    coverage."""
    pool_baselines = {
        "p1": _daily_baseline(seed=1),
        "p2": _daily_baseline(seed=2),
        "p3": _daily_baseline(seed=3),
        "p-hole": _daily_baseline(seed=9, hole=(100, 200)),
    }
    treatment_baselines = {"t0": _daily_baseline(seed=100), "t1": _daily_baseline(seed=101)}
    treatment = _daily_population(TreatmentGroup, treatment_baselines, daily_model)
    pool = _daily_population(ComparisonPool, pool_baselines, daily_model)

    return treatment, pool


def test_pool_meter_below_coverage_ledgered_with_its_coverage(midyear_hole_env):
    selection = _random_selection(*midyear_hole_env, n_meters_total=3)

    coverage_rows = selection.ledger[selection.ledger["origin"] == "baseline_coverage"]
    assert list(coverage_rows["id"]) == ["p-hole"]
    row = coverage_rows.iloc[0]
    assert row["stage"] == "selection"
    assert row["reason"] == "baseline coverage below minimum over the group window"
    assert row["detail"] == "baseline coverage 0.7260 < min_baseline_coverage 0.9"


def test_random_sampling_draws_n_meters_total_from_meters_clearing_coverage(midyear_hole_env):
    """Coverage failures leave the pool before sampling, so random sampling draws
    exactly ``n_meters_total`` meters, none of them below the floor."""
    selection = _random_selection(*midyear_hole_env, n_meters_total=3)

    assert sorted(selection.clusters.index) == ["p1", "p2", "p3"]


def test_imm_treatment_meter_keeps_a_full_match_set_around_a_coverage_failure(midyear_hole_env):
    """Coverage failures leave the pool before matching, so every treatment meter
    keeps ``n_matches_per_treatment`` matches, none of them below the floor."""
    settings = IMM_Settings(allow_duplicate_matches=True, n_matches_per_treatment=3)

    selection = select_comparison_group(
        *midyear_hole_env,
        "individual_meter_matching",
        method_settings=settings,
        loadshape_type="observed",
    )

    matches = selection.clusters.groupby("treatment").size().to_dict()
    assert matches == {"t0": 3, "t1": 3}
    assert "p-hole" not in selection.clusters.index


_FULL_YEAR_WINDOW = (
    pd.Timestamp("2020-01-01", tz=_COVERAGE_TZ),
    pd.Timestamp("2020-12-30", tz=_COVERAGE_TZ),
)
_FULL_TREATMENT_BASELINE_KWARGS = {"t0": {"seed": 100}, "t1": {"seed": 101}}
_FULL_POOL_BASELINE_KWARGS = {"p1": {"seed": 1}, "p2": {"seed": 2}}
# Two 365-day treatment baselines missing their first 60 and 70 days cover 305
# and 295 days of their shared 365-day window.
_HOLED_TREATMENT_BASELINE_KWARGS = {
    "t0": {"seed": 100, "hole": (0, 60)},
    "t1": {"seed": 101, "hole": (0, 70)},
}


def _daily_baselines(kwargs_by_id):
    """``{id: _daily_baseline(**kwargs)}`` for ``{id: kwargs}``."""
    baselines = {meter_id: _daily_baseline(**kwargs) for meter_id, kwargs in kwargs_by_id.items()}

    return baselines


@pytest.mark.parametrize(
    "treatment_baseline_kwargs, pool_baseline_kwargs, message, highest_coverage",
    [
        pytest.param(
            _HOLED_TREATMENT_BASELINE_KWARGS,
            _FULL_POOL_BASELINE_KWARGS,
            "No treatment meters remain",
            f"{305 / 365:.4f}",
            id="treatment",
        ),
        # The same, beside a 100-day treatment baseline that fails the loadshape
        # check and so sets neither the window nor the error.
        pytest.param(
            {
                **_HOLED_TREATMENT_BASELINE_KWARGS,
                "t-short": {"seed": 102, "span": 100, "start": "2019-12-01"},
            },
            _FULL_POOL_BASELINE_KWARGS,
            "No treatment meters remain",
            f"{305 / 365:.4f}",
            id="treatment_and_short",
        ),
        # Pool baselines starting 2020-03-01 and 2020-04-01 cover 305 and 274 days of
        # the 365-day treatment window.
        pytest.param(
            _FULL_TREATMENT_BASELINE_KWARGS,
            {
                "p1": {"seed": 1, "start": "2020-03-01"},
                "p2": {"seed": 2, "start": "2020-04-01"},
            },
            "No comparison pool meters remain",
            f"{305 / 365:.4f}",
            id="pool",
        ),
    ],
)
def test_coverage_excluding_every_meter_of_a_population_raises_with_window_and_coverage(
    daily_model, treatment_baseline_kwargs, pool_baseline_kwargs, message, highest_coverage
):
    """The no-meters-remain error carries the baseline window's bounds and the
    highest coverage among the meters excluded for coverage, also when the other
    treatment meters fail the loadshape check."""
    treatment = _daily_population(
        TreatmentGroup, _daily_baselines(treatment_baseline_kwargs), daily_model
    )
    pool = _daily_population(ComparisonPool, _daily_baselines(pool_baseline_kwargs), daily_model)

    with pytest.raises(ValueError, match=message) as raised:
        _random_selection(treatment, pool, n_meters_total=1)

    text = str(raised.value)
    assert str(_FULL_YEAR_WINDOW[0]) in text
    assert str(_FULL_YEAR_WINDOW[1]) in text
    assert highest_coverage in text


def test_pool_emptied_by_coverage_and_the_loadshape_checks_raises_with_window_and_coverage(
    daily_model,
):
    """A pool whose one meter passing coverage fails the loadshape checks
    raises with the baseline window and the highest coverage among the meters
    excluded for coverage."""
    treatment = _daily_population(
        TreatmentGroup,
        {"t0": _daily_baseline(seed=100), "t1": _daily_baseline(seed=101)},
        daily_model,
    )
    pool = _daily_population(
        ComparisonPool,
        {
            # Covers 305 of the window's 365 days.
            "p1": _daily_baseline(seed=1, start="2020-03-01"),
            # Misses February: 336 of 365 days clear the coverage floor, but the
            # monthly loadshape, uninterpolated, misses a month.
            "p2": _daily_baseline(seed=2, hole=(31, 60)),
        },
        daily_model,
    )
    settings = Data_Settings(time_period=_const.TimePeriod.MONTH, interpolate_missing=False)

    with pytest.raises(ValueError, match="No comparison pool meters remain") as raised:
        _random_selection(treatment, pool, n_meters_total=1, data_settings=settings)

    text = str(raised.value)
    assert str(_FULL_YEAR_WINDOW[0]) in text
    assert str(_FULL_YEAR_WINDOW[1]) in text
    assert f"{305 / 365:.4f}" in text
    assert "fails the loadshape checks" in text


def test_treatment_emptied_by_the_loadshape_checks_raises_with_the_given_window(daily_model):
    """Under a given ``baseline_window``, a treatment group whose every meter
    fails the loadshape checks raises, naming the treatment and the window."""
    # Missing February leaves 336 of 365 days, above the coverage floor, and a
    # monthly loadshape without one of its months.
    treatment = _daily_population(
        TreatmentGroup,
        {
            "t0": _daily_baseline(seed=100, hole=(31, 60)),
            "t1": _daily_baseline(seed=101, hole=(31, 60)),
        },
        daily_model,
    )
    pool = _daily_population(ComparisonPool, {"p1": _daily_baseline(seed=1)}, daily_model)
    settings = Data_Settings(time_period=_const.TimePeriod.MONTH, interpolate_missing=False)

    with pytest.raises(ValueError, match="No treatment meters remain") as raised:
        _random_selection(
            treatment,
            pool,
            n_meters_total=1,
            data_settings=settings,
            baseline_window=_FULL_YEAR_WINDOW,
        )

    text = str(raised.value)
    assert str(_FULL_YEAR_WINDOW[0]) in text
    assert str(_FULL_YEAR_WINDOW[1]) in text
    assert "fails the loadshape checks" in text


def _with_baseline_holes(meters, hole_ids):
    """``meters`` with the observed baselines of ``hole_ids`` NaN after their
    first 30 days, far below the default coverage floor."""
    holed = {}

    for meter_id, entry in meters.items():
        entry = dict(entry)
        if meter_id in hole_ids:
            baseline_data = copy.deepcopy(entry["baseline_data"])
            baseline_data._df.iloc[30:, baseline_data._df.columns.get_loc("observed")] = np.nan
            entry["baseline_data"] = baseline_data
        holed[meter_id] = entry

    return holed


@pytest.fixture(scope="module")
def coverage_hole_clustering(billing_meters, treatment):
    """CG clustering on the billing pool with its last meter's observed baseline
    holed, kept with ``ignore_disqualification``, and on the same pool without
    that meter."""
    pool_meters = billing_meters["pool"]
    holed_id = list(pool_meters)[-1]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Population includes disqualified")
        holed_pool = ComparisonPool.from_fit_models(
            _with_baseline_holes(pool_meters, {holed_id}), ignore_disqualification=True
        )

    plain_pool = ComparisonPool.from_fit_models(
        {meter_id: entry for meter_id, entry in pool_meters.items() if meter_id != holed_id}
    )
    runs = {
        "holed_id": str(holed_id),
        "holed": select_comparison_group(treatment, holed_pool, "cg_clustering"),
        "plain": select_comparison_group(treatment, plain_pool, "cg_clustering"),
    }

    return runs


def test_selection_over_a_pool_built_with_a_disqualified_model_predicts_without_raising(
    billing_meters, treatment
):
    """A pool built without ``ignore_disqualification`` holds no disqualified
    meter, so a selection on modeled loadshapes predicts every meter it holds."""
    pool_meters = billing_meters["pool"]
    disqualified_id = list(pool_meters)[0]
    model = copy.deepcopy(pool_meters[disqualified_id]["model"])
    model.disqualification = [
        EEMeterWarning(
            qualified_name="eemeter.model_fit_metrics", description="flagged", data=None
        )
    ]
    pool = ComparisonPool.from_fit_models(
        {**pool_meters, disqualified_id: {**pool_meters[disqualified_id], "model": model}}
    )

    selection = select_comparison_group(
        treatment,
        pool,
        method="random_sampling",
        method_settings=RS_Settings(n_meters_total=10, n_meters_per_treatment=None, seed=0),
        loadshape_type="modeled",
    )

    assert str(disqualified_id) not in pool.ids
    assert len(selection.clusters) == 10


def test_pool_meter_failing_coverage_never_reaches_the_clustering(coverage_hole_clustering):
    """A pool meter below the coverage floor is left out before clustering: the
    clusters and treatment weights equal those of the pool without it."""
    holed = coverage_hole_clustering["holed"]
    plain = coverage_hole_clustering["plain"]

    coverage_rows = holed.ledger[holed.ledger["origin"] == "baseline_coverage"]
    assert list(coverage_rows["id"]) == [coverage_hole_clustering["holed_id"]]
    pd.testing.assert_frame_equal(holed.clusters, plain.clusters)
    pd.testing.assert_frame_equal(holed.treatment_weights, plain.treatment_weights)


def test_baseline_coverage_excludes_treatment_meter(daily_model):
    treatment_baselines = {
        "t-ok": _daily_baseline(seed=1),
        "t-hole": _daily_baseline(seed=9, hole=(100, 200)),
    }
    pool_baselines = {f"p{i}": _daily_baseline(seed=20 + i) for i in range(4)}
    treatment = _daily_population(TreatmentGroup, treatment_baselines, daily_model)
    pool = _daily_population(ComparisonPool, pool_baselines, daily_model)

    selection = _random_selection(treatment, pool, n_meters_total=4)

    assert list(selection.treatment_weights.index) == ["t-ok"]

    coverage_rows = selection.ledger[selection.ledger["origin"] == "baseline_coverage"]
    assert list(coverage_rows["id"]) == ["t-hole"]
    assert "baseline coverage 0.7260 < min_baseline_coverage 0.9" in coverage_rows.iloc[0]["detail"]


def test_offset_meter_within_coverage_survives(daily_model):
    pool_baselines = {
        "p-offset": _daily_baseline(seed=5, start="2020-01-21"),  # 345/365 = 0.945
        "p1": _daily_baseline(seed=1),
        "p2": _daily_baseline(seed=2),
    }
    treatment_baselines = {"t0": _daily_baseline(seed=100), "t1": _daily_baseline(seed=101)}
    treatment = _daily_population(TreatmentGroup, treatment_baselines, daily_model)
    pool = _daily_population(ComparisonPool, pool_baselines, daily_model)

    selection = _random_selection(treatment, pool, n_meters_total=3)

    assert "p-offset" in selection.clusters.index
    assert selection.ledger[selection.ledger["origin"] == "baseline_coverage"].empty


@pytest.mark.parametrize(
    "window",
    [
        None,
        (
            pd.Timestamp("2020-01-01 08:00", tz=_COVERAGE_TZ),
            pd.Timestamp("2020-12-30 08:00", tz=_COVERAGE_TZ),
        ),
    ],
    ids=["default_window", "window_at_08:00"],
)
def test_daily_baselines_at_any_local_hour_cover_the_window_by_calendar_day(daily_model, window):
    """Daily baselines whose rows sit at different local hours each cover a
    window over the same calendar days in full, whatever hour its bounds name."""
    treatment = _daily_population(
        TreatmentGroup,
        {
            "t0": _daily_baseline(seed=100),
            "t1": _daily_baseline(seed=101, start="2020-01-01 08:00"),
        },
        daily_model,
    )
    pool = _daily_population(
        ComparisonPool,
        {"p1": _daily_baseline(seed=1, start="2020-01-01 06:00"), "p2": _daily_baseline(seed=2)},
        daily_model,
    )

    selection = _random_selection(
        treatment, pool, n_meters_total=2, baseline_window=window, min_baseline_coverage=1.0
    )

    assert set(selection.clusters.index) == {"p1", "p2"}
    assert selection.ledger[selection.ledger["origin"] == "baseline_coverage"].empty


_NARROW_WINDOW = (
    pd.Timestamp("2020-01-01", tz=_COVERAGE_TZ),
    pd.Timestamp("2020-08-01", tz=_COVERAGE_TZ),
)


@pytest.fixture(scope="module")
def autumn_hole_env(daily_model):
    """Two treatment meters spanning the 365 days from 2020-01-01 and a pool whose
    ``p-autumn-hole`` meter has an 80-day data hole from September (285/365 = 0.7808
    coverage over that window)."""
    pool_baselines = {
        "p-autumn-hole": _daily_baseline(seed=7, hole=(250, 330)),
        "p1": _daily_baseline(seed=1),
        "p2": _daily_baseline(seed=2),
    }
    treatment_baselines = {"t0": _daily_baseline(seed=100), "t1": _daily_baseline(seed=101)}
    treatment = _daily_population(TreatmentGroup, treatment_baselines, daily_model)
    pool = _daily_population(ComparisonPool, pool_baselines, daily_model)

    return treatment, pool


def test_default_baseline_window_is_treatment_shared_baseline_span(autumn_hole_env):
    """Without ``baseline_window`` the coverage check judges the treatment
    meters' shared baseline span, which ``p-autumn-hole`` fails."""
    treatment, pool = autumn_hole_env
    expected = (
        pd.Timestamp("2020-01-01", tz=_COVERAGE_TZ),
        pd.Timestamp("2020-12-30", tz=_COVERAGE_TZ),
    )

    selection = _random_selection(treatment, pool, n_meters_total=2)

    assert "p-autumn-hole" not in selection.clusters.index
    assert selection.baseline_window == expected


@pytest.mark.parametrize(
    "window",
    [_NARROW_WINDOW, (pd.Timestamp("2020-01-01"), pd.Timestamp("2020-08-01"))],
    ids=["tz_aware", "naive"],
)
def test_explicit_baseline_window_changes_coverage_verdict(autumn_hole_env, window):
    """A window ending before the pool meter's hole lets it survive, and the
    window is recorded on the selection in the treatment timezone whether its
    bounds arrive naive or tz-aware."""
    treatment, pool = autumn_hole_env

    selection = _random_selection(treatment, pool, n_meters_total=3, baseline_window=window)

    assert "p-autumn-hole" in selection.clusters.index
    assert selection.ledger[selection.ledger["origin"] == "baseline_coverage"].empty
    assert selection.baseline_window == _NARROW_WINDOW
    assert all(str(bound.tz) == _COVERAGE_TZ for bound in selection.baseline_window)


@pytest.mark.parametrize(
    "end", ["2020-03-08 02:30", "2020-11-01 01:30"], ids=["nonexistent", "ambiguous"]
)
def test_naive_baseline_window_bound_that_dst_skips_or_repeats_raises(autumn_hole_env, end):
    """A naive ``baseline_window`` bound that DST skips or repeats in the
    meters' zone raises a ValueError naming the bound."""
    treatment, pool = autumn_hole_env
    window = (pd.Timestamp("2020-01-01"), pd.Timestamp(end))

    with pytest.raises(ValueError, match=end):
        _random_selection(treatment, pool, n_meters_total=3, baseline_window=window)


def test_reversed_baseline_window_raises(autumn_hole_env):
    """A ``baseline_window`` whose start is after its end is rejected."""
    treatment, pool = autumn_hole_env
    window = (_NARROW_WINDOW[1], _NARROW_WINDOW[0])

    with pytest.raises(ValueError, match="invalid baseline_window: start .* is after end"):
        _random_selection(treatment, pool, n_meters_total=3, baseline_window=window)


def test_treatment_baselines_with_no_shared_span_raise_without_a_window(daily_model):
    """With no ``baseline_window`` given, treatment meters that pass the
    loadshape checks but whose baselines share no common span are rejected."""
    treatment = _daily_population(
        TreatmentGroup,
        {
            "t0": _daily_baseline(seed=100),
            "t1": _daily_baseline(seed=101, start="2021-01-01"),
        },
        daily_model,
    )
    pool = _daily_population(ComparisonPool, {"p1": _daily_baseline(seed=1)}, daily_model)

    with pytest.raises(ValueError, match="share no common span"):
        _random_selection(treatment, pool, n_meters_total=1)


def test_json_roundtrip_restores_baseline_window(autumn_hole_env):
    """A selection JSON round trip restores the recorded window as tz-aware
    bounds."""
    treatment, pool = autumn_hole_env
    selection = _random_selection(
        treatment, pool, n_meters_total=3, baseline_window=_NARROW_WINDOW
    )

    rebuilt = ComparisonGroupSelection.from_json(selection.to_json())

    assert rebuilt.baseline_window == _NARROW_WINDOW
    assert all(str(bound.tz) == _COVERAGE_TZ for bound in rebuilt.baseline_window)


def test_default_baseline_window_spans_only_treatment_meters_passing_the_loadshape_checks(
    daily_model,
):
    """A treatment meter with a short, earlier baseline fails the loadshape
    checks and does not narrow the default window, which is the span the
    full-year treatment meters share; it has one row per failed check, coverage
    over that window among them."""
    treatment_baselines = {
        "t0": _daily_baseline(seed=100),
        "t1": _daily_baseline(seed=101),
        "t-short": _daily_baseline(seed=102, span=100, start="2019-12-01"),
    }
    pool_baselines = {f"p{i}": _daily_baseline(seed=20 + i) for i in range(3)}
    treatment = _daily_population(TreatmentGroup, treatment_baselines, daily_model)
    pool = _daily_population(ComparisonPool, pool_baselines, daily_model)
    expected = (
        pd.Timestamp("2020-01-01", tz=_COVERAGE_TZ),
        pd.Timestamp("2020-12-30", tz=_COVERAGE_TZ),
    )

    selection = _random_selection(treatment, pool, n_meters_total=3)

    rows = selection.ledger[["id", "stage", "origin", "reason"]].to_dict("records")
    assert selection.baseline_window == expected
    assert rows == [
        {
            "id": "t-short",
            "stage": "selection",
            "origin": "baseline_coverage",
            "reason": "baseline coverage below minimum over the group window",
        },
        {
            "id": "t-short",
            "stage": "selection",
            "origin": "data_validation",
            "reason": "fewer loadshape times present than min_data_pct_required",
        },
        {
            "id": "t-short",
            "stage": "selection",
            "origin": "data_validation",
            "reason": "missing loadshape times with interpolate_missing off",
        },
    ]
    assert sorted(selection.treatment_weights.index) == ["t0", "t1"]
    assert sorted(selection.clusters.index) == ["p0", "p1", "p2"]


def test_meter_with_only_rows_that_keep_it_stays_in_the_selection(daily_model):
    """A pool meter whose loadshape is filled has an advisory row with excluded
    false, is not among the excluded ids and is drawn."""
    pool_baselines = {
        "p1": _daily_baseline(seed=1),
        "p2": _daily_baseline(seed=2),
        "p-gap": _daily_baseline(
            seed=3,
            nan_where=lambda index: (index.day_of_week == 0) & index.month.isin([6, 7, 8, 9]),
        ),
    }
    treatment_baselines = {"t0": _daily_baseline(seed=100), "t1": _daily_baseline(seed=101)}
    treatment = _daily_population(TreatmentGroup, treatment_baselines, daily_model)
    pool = _daily_population(ComparisonPool, pool_baselines, daily_model)
    data_settings = Data_Settings(
        time_period=_const.TimePeriod.SEASONAL_DAY_OF_WEEK, interpolate_missing=True
    )

    selection = _random_selection(treatment, pool, n_meters_total=3, data_settings=data_settings)

    rows = selection.ledger[selection.ledger["id"] == "p-gap"]
    assert list(rows["excluded"]) == [False]
    assert "p-gap" not in excluded_meter_ids(selection.ledger)
    assert "p-gap" in set(selection.clusters.index)


def test_pool_meter_failing_coverage_is_not_predicted(midyear_hole_env, monkeypatch):
    """With modeled loadshapes, the pool meter the coverage check excludes is
    never predicted."""
    treatment, pool = midyear_hole_env
    predicted = []
    prediction_frames = pool.prediction_frames

    def spy(period, ids=None):
        predicted.extend(ids)

        return prediction_frames(period, ids)

    monkeypatch.setattr(pool, "prediction_frames", spy)

    select_comparison_group(
        treatment,
        pool,
        method="random_sampling",
        method_settings=RS_Settings(n_meters_total=3, n_meters_per_treatment=None, seed=0),
        loadshape_type="modeled",
    )

    assert sorted(predicted) == ["p1", "p2", "p3"]


def test_default_data_settings_leave_interpolation_off():
    """The default loadshape settings take ``Data_Settings``'s own defaults
    beyond the time period, so a meter missing a time is not filled."""
    settings = _default_data_settings("daily")

    assert settings.interpolate_missing is False
    assert settings.model_dump() == Data_Settings(
        time_period=_const.TimePeriod.SEASONAL_DAY_OF_WEEK
    ).model_dump()


def test_default_data_settings_unknown_model_frequency_raises():
    with pytest.raises(ValueError, match="model_frequency must be one of"):
        _default_data_settings("weekly")

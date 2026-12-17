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

import types

import numpy as np
import pandas as pd
import pytest

from opendsm.common.clustering import ClusteringError
from opendsm.comparison_groups.cg_clustering import create_comparison_groups as module
from opendsm.comparison_groups.cg_clustering.create_comparison_groups import CG_Clustering
from opendsm.comparison_groups.cg_clustering.settings import CG_Clustering_Settings
from syrupy_extensions import TolerantJSONSnapshotExtension

# sorted weights differ by up to about 5e-5 across platforms and BLAS builds
_WEIGHTS_EXTENSION = TolerantJSONSnapshotExtension.with_tolerance(
    atol=1e-4, rtol=0, atol_keys=frozenset({"sorted_weights"}), leaf_atol={}
)


def test_get_labels_assigns_every_pool_meter(cg_clustering_data):
    _, comparison_pool_data = cg_clustering_data
    clustering = CG_Clustering(CG_Clustering_Settings())

    clusters = clustering.get_labels(comparison_pool_data)

    assert sorted(clusters.index) == sorted(comparison_pool_data.ids)
    assert clusters["cluster"].notna().all()
    # at least one real (non-outlier) cluster is found
    assert (clusters["cluster"] >= 0).any()


@pytest.mark.parametrize("n_meters", [1, 2, 3, 29, 30])
def test_get_labels_refuses_a_pool_too_small_for_two_minimum_size_clusters(cg_pool_of, n_meters):
    """A pool that cannot hold two clusters of min_cluster_size meters is refused, the one-
    and two-meter pools included."""
    pool = cg_pool_of(n_meters)

    with pytest.raises(ClusteringError, match=f"Comparison pool of {n_meters} meters"):
        CG_Clustering(CG_Clustering_Settings()).get_labels(pool)


@pytest.mark.parametrize("seed", [42, 7, 123])
def test_every_cluster_holds_min_cluster_size(cg_clustering_data, seed):
    """No cluster in the output is smaller than min_cluster_size, including after the
    post-selection outlier removal takes meters out of a cluster."""
    _, comparison_pool_data = cg_clustering_data
    settings = CG_Clustering_Settings(seed=seed)

    clusters = CG_Clustering(settings).get_labels(comparison_pool_data)

    sizes = clusters.loc[clusters["cluster"] >= 0, "cluster"].value_counts()
    assert (sizes >= settings.min_cluster_size).all(), (
        f"cluster sizes {sorted(sizes.tolist())}, minimum {settings.min_cluster_size}"
    )


def test_match_treatment_to_clusters_rows_are_simplex(cg_clustering_data):
    treatment_data, comparison_pool_data = cg_clustering_data
    clustering = CG_Clustering(CG_Clustering_Settings())
    clustering.get_labels(comparison_pool_data)

    coeffs = clustering.match_treatment_to_clusters(treatment_data)

    assert coeffs.shape[0] == len(treatment_data.ids)
    assert (coeffs.to_numpy() >= 0).all()
    np.testing.assert_allclose(coeffs.sum(axis=1).to_numpy(), 1.0, atol=1e-6)


def test_match_before_labels_raises(cg_clustering_data):
    treatment_data, _ = cg_clustering_data
    clustering = CG_Clustering(CG_Clustering_Settings())

    with pytest.raises(ValueError):
        clustering.match_treatment_to_clusters(treatment_data)


def test_get_comparison_group_is_deterministic(cg_clustering_data):
    treatment_data, comparison_pool_data = cg_clustering_data

    labels_1, coeffs_1 = CG_Clustering(CG_Clustering_Settings()).get_comparison_group(
        treatment_data, comparison_pool_data
    )
    labels_2, coeffs_2 = CG_Clustering(CG_Clustering_Settings()).get_comparison_group(
        treatment_data, comparison_pool_data
    )

    assert list(labels_1["cluster"]) == list(labels_2["cluster"])
    np.testing.assert_allclose(coeffs_1.to_numpy(), coeffs_2.to_numpy())


@pytest.mark.parametrize("seed", [42, 7, 123])
def test_clustering_output_snapshot(cg_clustering_data, seed, snapshot):
    """Pin the cluster count and the sorted cluster sizes exactly, and each treatment's
    weights sorted in descending order, rows in treatment-id order, within
    `_WEIGHTS_EXTENSION`'s tolerance."""
    treatment_data, comparison_pool_data = cg_clustering_data
    labels, coeffs = CG_Clustering(CG_Clustering_Settings(seed=seed)).get_comparison_group(
        treatment_data, comparison_pool_data
    )

    clustered = labels[labels["cluster"] >= 0]["cluster"]
    summary = {
        "n_clusters": int(clustered.nunique()),
        "sorted_cluster_sizes": sorted(clustered.value_counts().tolist()),
        "sorted_weights": [
            sorted(row.tolist(), reverse=True) for row in coeffs.sort_index().to_numpy(dtype=float)
        ],
    }

    assert summary == snapshot.use_extension(_WEIGHTS_EXTENSION)


def test_get_labels_leaves_the_configured_settings_unchanged(cg_clustering_data):
    """get_labels bounds the cluster count for the pool it is given without writing the
    bounds back into the instance's settings (opendsm#666)."""
    _, comparison_pool_data = cg_clustering_data
    clustering = CG_Clustering(CG_Clustering_Settings())
    algo = clustering.settings.algorithm_selection.value
    configured = getattr(clustering.settings, algo).n_cluster.model_dump()

    for _ in range(2):
        clustering.get_labels(comparison_pool_data)

        assert getattr(clustering.settings, algo).n_cluster.model_dump() == configured


def test_repeated_calls_search_the_same_cluster_count_range(monkeypatch):
    """A second call on the same instance and pool hands the clustering the same bounds on
    the cluster count as the first, not bounds narrowed by the first (opendsm#666).

    The pool is large enough that the bounds computed for it differ from the configured
    ones on every call. The clustering itself is replaced so that only the bounds it is
    given are checked."""
    n_meters = 1500
    pool = types.SimpleNamespace(
        ids=np.arange(n_meters),
        loadshape=pd.DataFrame(np.zeros((n_meters, 24)), index=np.arange(n_meters)),
    )
    clustering = CG_Clustering(CG_Clustering_Settings())
    algo = clustering.settings.algorithm_selection.value
    bounds_seen = []

    def fake_cluster(loadshape, settings):
        bounds_seen.append(getattr(settings, algo).n_cluster.model_dump())
        return np.zeros(len(loadshape), dtype=int)

    monkeypatch.setattr(module, "_cluster", fake_cluster)

    for _ in range(3):
        clustering.get_labels(pool)

    assert bounds_seen[0] != getattr(clustering.settings, algo).n_cluster.model_dump()
    assert bounds_seen[1:] == bounds_seen[:1] * 2

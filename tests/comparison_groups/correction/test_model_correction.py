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

import importlib

import numpy as np
import pytest

from opendsm.common.stats.basic import (
    fast_std,
    unc_factor,
)
from opendsm.comparison_groups.correction.model_correction import (
    model_correction,
    model_correction_matrix,
    _cluster_correction,
    _model_magnitude_weights,
    _water_fill_weights,
)
from opendsm.comparison_groups.correction.settings import (
    CGCorrectionSettings,
    CorrectionAlgorithm,
    WeightClusterAggChoice,
)



# One hour: one treatment meter and six comparison-group meters in two clusters.
OTR = 100.0
MTR = 110.0
OCGR = np.array([95.0, 98.0, 102.0, 90.0, 105.0, 100.0])
MCGR = np.array([100.0, 100.0, 100.0, 95.0, 110.0, 100.0])
T_WEIGHT = np.array([0.5, 0.5])


def _settings(**overrides):
    base = {
        "algorithm": CorrectionAlgorithm.ABSPCTDID,
        "correction_cap": {"enabled": False},
    }
    base.update(overrides)
    settings = CGCorrectionSettings(**base)

    return settings


def test_model_magnitude_weights_zero_sum_returns_none():
    """All-zero model magnitudes return None, which means uniform weights; any other
    magnitudes give weights that sum to 1."""
    assert _model_magnitude_weights(np.zeros(4), weight_cap=0.5, min_magnitude=0.0) is None

    weights = _model_magnitude_weights(np.array([1.0, 1.0, 2.0]), weight_cap=0.5, min_magnitude=0.0)
    np.testing.assert_allclose(weights.sum(), 1.0)


# ── Water-filling weight cap ─────────────────────────────────────────────────

@pytest.mark.parametrize(
    "magnitudes, expected",
    [
        ([0.8, 0.1, 0.1], [0.5, 0.25, 0.25]),
        ([0.9, 0.1], [0.5, 0.5]),
    ],
)
def test_model_magnitude_weights_water_fills_excess_over_cap(magnitudes, expected):
    """Weight above `weight_cap` is clipped to the cap and its excess is
    redistributed over the uncapped meters in proportion to their weight."""
    weights = _model_magnitude_weights(np.array(magnitudes), weight_cap=0.5, min_magnitude=0.0)

    np.testing.assert_allclose(weights, expected)


def test_model_magnitude_weights_zero_magnitudes_never_receive_weight():
    """A meter with zero model magnitude never receives the cap's excess; when no other
    meter can receive it, the dominant meter keeps its full weight."""
    weights = _model_magnitude_weights(np.array([1.0, 0.0, 0.0]), weight_cap=0.5, min_magnitude=0.0)

    np.testing.assert_allclose(weights, [1.0, 0.0, 0.0])


@pytest.mark.parametrize(
    "magnitudes, min_magnitude, expected",
    [
        # both small meters at or below the floor: nothing can receive, the cap is not enforced
        ([1.0, 0.05, 0.01], 0.05, [1.0 / 1.06, 0.05 / 1.06, 0.01 / 1.06]),
        # only the meter above the floor receives the excess; the other keeps its own weight
        ([1.0, 0.5, 0.04], 0.05, [0.5, 0.5 - 0.04 / 1.54, 0.04 / 1.54]),
        # a floor of 0 lifts every meter with nonzero magnitude, split by magnitude
        ([1.0, 0.05, 0.01], 0.0, [0.5, 0.5 * 0.05 / 0.06, 0.5 * 0.01 / 0.06]),
    ],
)
def test_model_magnitude_weights_lift_only_meters_above_min_magnitude(
    magnitudes, min_magnitude, expected
):
    """Excess above `weight_cap` goes only to meters whose model magnitude
    exceeds `min_magnitude`; meters at or below it keep their own weight, and
    when no meter can receive, the capped meter keeps its weight."""
    weights = _model_magnitude_weights(
        np.array(magnitudes), weight_cap=0.5, min_magnitude=min_magnitude
    )

    np.testing.assert_allclose(weights, expected)
    assert weights.sum() == pytest.approx(1.0, abs=1e-15)


def test_model_magnitude_weights_ignore_min_magnitude_when_no_meter_exceeds_it():
    """When every meter in a cluster is at or below the floor there is nothing
    to protect, so the floor does not apply and the cap redistributes as usual."""
    weights = _model_magnitude_weights(
        np.array([0.04, 0.005, 0.005]), weight_cap=0.5, min_magnitude=0.05
    )

    np.testing.assert_allclose(weights, [0.5, 0.25, 0.25])


@pytest.mark.parametrize("n_meters", [2, 3, 5, 10])
def test_model_magnitude_weights_default_cap_keeps_kish_ess_at_least_two(n_meters):
    """A weight_cap of 0.5 caps any single meter's share at half the cluster's
    weight, which keeps Kish's effective sample size at or above 2 for any
    cluster of 2 or more meters that may receive weight (no magnitude floor
    here), however skewed the magnitudes."""
    rng = np.random.default_rng(0)
    magnitudes = rng.exponential(scale=1.0, size=n_meters)
    magnitudes[0] *= 1000.0  # force one meter to dominate

    weights = _model_magnitude_weights(magnitudes, weight_cap=0.5, min_magnitude=0.0)
    ess = 1.0 / np.sum(weights**2)

    assert ess >= 2.0 - 1e-9


def test_model_magnitude_weights_infeasible_cap_falls_back_to_uniform():
    """A cap below 1/M cannot hold M weights that sum to 1, so every meter takes the
    uniform weight 1/M."""
    weights = _model_magnitude_weights(np.array([5.0, 3.0, 2.0]), weight_cap=0.3, min_magnitude=0.0)

    np.testing.assert_allclose(weights, [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    assert weights.sum() == pytest.approx(1.0, abs=1e-15)


def test_water_fill_infeasible_cap_uniform_only_over_valid_meters():
    """The infeasible-cap uniform fallback spreads over the valid meters only:
    with one invalid meter of three, cap 0.3 is infeasible for the two valid
    meters (2*0.3 < 1) so they take 0.5 each and the invalid meter stays 0."""
    weights = np.array([[0.5, 0.5, 0.0]])
    valid = np.array([[True, True, False]])

    filled = _water_fill_weights(weights, valid, cap=0.3)

    np.testing.assert_allclose(filled, [[0.5, 0.5, 0.0]])
    assert filled.sum() == pytest.approx(1.0, abs=1e-15)


def test_water_fill_infeasible_cap_shares_weight_over_eligible_meters_only():
    """When the cap cannot be met over the recipients and the capped meters
    (cap times their number is below their combined weight), those meters
    share that weight uniformly while a non-recipient keeps its own weight:
    cap 0.3 over two eligible meters holding 0.9 gives 0.45 each."""
    weights = np.array([[0.6, 0.3, 0.1]])
    valid = np.ones_like(weights, dtype=bool)
    recipient = np.array([[True, True, False]])

    filled = _water_fill_weights(weights, valid, cap=0.3, recipient=recipient)

    np.testing.assert_allclose(filled, [[0.45, 0.45, 0.1]])
    assert filled.sum() == pytest.approx(1.0, abs=1e-15)


def test_model_correction_contiguous_labels_runs():
    """A single-hour correction with contiguous integer labels is finite and returns a
    boolean mask over the comparison meters."""
    cg_label = np.array([0, 0, 0, 1, 1, 1])

    mTrc, mTrc_unc, mask = model_correction(
        OTR, MTR, OCGR, MCGR,
        None, None, None, None, None,
        cg_label, T_WEIGHT, _settings(),
    )

    assert np.isfinite(mTrc)
    assert mask.shape == OCGR.shape
    assert mask.dtype == bool


@pytest.mark.parametrize(
    "cg_label",
    [
        np.array([0, 0, 0, 2, 2, 2]),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
    ],
    ids=["noncontiguous_int", "float_labels"],
)
def test_model_correction_label_indexed_by_position(cg_label):
    """Cluster outputs and T_weight are indexed by enumeration position, not label
    value, so non-contiguous integer labels and float-valued labels both index correctly."""
    mTrc, _, _ = model_correction(
        OTR, MTR, OCGR, MCGR,
        None, None, None, None, None,
        cg_label, T_WEIGHT, _settings(),
    )

    assert np.isfinite(mTrc)


def test_model_correction_algorithm_none_returns_vector_mask():
    """With algorithm None the treatment model is returned unchanged and the mask is all
    False, with one entry per comparison meter."""
    cg_label = np.array([0, 0, 0, 1, 1, 1])

    mTrc, mTrc_unc, mask = model_correction(
        OTR, MTR, OCGR, MCGR,
        None, None, None, None, None,
        cg_label, T_WEIGHT, _settings(algorithm=None),
    )

    assert mTrc == MTR
    assert mask.shape == OCGR.shape
    assert mask.dtype == bool
    assert not mask.any()


def test_model_correction_uncertainty_finite_when_model_equals_observed():
    """The corrected uncertainty stays finite when every comparison meter's model equals
    its observed value (CG_diff == 0)."""
    cg_label = np.array([0, 0, 0, 1, 1, 1])
    mCGr = OCGR.copy()  # CG_diff == 0 for every comparison meter
    mCGr_unc = np.full(OCGR.shape, 2.0)

    mTrc, mTrc_unc, _ = model_correction(
        OTR, MTR, OCGR, mCGr,
        None, 5.0, None, mCGr_unc, None,
        cg_label, T_WEIGHT, _settings(),
    )

    assert np.isfinite(mTrc)
    assert np.isfinite(mTrc_unc)


@pytest.mark.parametrize(
    "algorithm",
    [CorrectionAlgorithm.ODID, CorrectionAlgorithm.PCTDID, CorrectionAlgorithm.ABSPCTDID],
)
def test_uncertainty_finite_for_each_algorithm(algorithm):
    """Each scale_var branch (ODID constant, PCT/ABSPCT ratio) stays finite."""
    cg_label = np.array([0, 0, 0, 1, 1, 1])
    mCGr_unc = np.full(OCGR.shape, 2.0)

    _, mTrc_unc, _ = model_correction(
        OTR, MTR, OCGR, MCGR,
        None, 5.0, None, mCGr_unc, None,
        cg_label, T_WEIGHT, _settings(algorithm=algorithm),
    )

    assert np.isfinite(mTrc_unc)


@pytest.mark.parametrize("algorithm", [CorrectionAlgorithm.PCTDID, CorrectionAlgorithm.ABSPCTDID])
def test_zero_cg_model_magnitude_stays_finite(algorithm):
    """A comparison meter with zero model magnitude has an undefined percent
    scale mTr/mCGr; the guard makes it contribute no correction, so the
    correction and its uncertainty stay finite. Outlier rejection is disabled
    so the guard, not the rejection, is what is exercised."""
    cg_label = np.array([0, 0, 0, 1, 1, 1])
    mCGr = np.array([0.0, 100.0, 100.0, 95.0, 110.0, 100.0])
    mCGr_unc = np.full(6, 2.0)

    mTrc, mTrc_unc, _ = model_correction(
        OTR, MTR, OCGR, mCGr,
        None, 5.0, None, mCGr_unc, None,
        cg_label, T_WEIGHT,
        _settings(algorithm=algorithm, outlier_rejection={"enabled": False}),
    )

    assert np.isfinite(mTrc)
    assert np.isfinite(mTrc_unc)


def test_rejects_non_finite_mtr():
    cg_label = np.array([0, 0, 0, 1, 1, 1])
    with pytest.raises(ValueError):
        model_correction(
            OTR, np.nan, OCGR, MCGR, None, None, None, None, None,
            cg_label, T_WEIGHT, _settings(),
        )


def test_rejects_comparison_group_shorter_than_five():
    short = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        model_correction(
            OTR, MTR, short, short, None, None, None, None, None,
            np.array([0, 0, 0]), np.array([1.0]), _settings(),
        )


def test_rejects_mismatched_cg_lengths():
    cg_label = np.array([0, 0, 0, 1, 1, 1])
    with pytest.raises(ValueError):
        model_correction(
            OTR, MTR, OCGR, MCGR[:5], None, None, None, None, None,
            cg_label, T_WEIGHT, _settings(),
        )


def test_rejects_t_weight_length_mismatch():
    cg_label = np.array([0, 0, 0, 1, 1, 1])
    with pytest.raises(ValueError):
        model_correction(
            OTR, MTR, OCGR, MCGR, None, None, None, None, None,
            cg_label, np.array([1.0]), _settings(),
        )


def test_uncertainty_with_observed_uncertainty_and_correlation():
    """The corrected uncertainty stays finite when comparison meters carry observed
    uncertainty correlated with their model."""
    cg_label = np.array([0, 0, 0, 1, 1, 1])
    oCGr_unc = np.full(OCGR.shape, 1.5)
    mCGr_unc = np.full(OCGR.shape, 2.0)
    CGr_corr = np.full(OCGR.shape, 0.5)

    mTrc, mTrc_unc, _ = model_correction(
        OTR, MTR, OCGR, MCGR,
        None, 5.0, oCGr_unc, mCGr_unc, CGr_corr,
        cg_label, T_WEIGHT, _settings(),
    )

    assert np.isfinite(mTrc)
    assert np.isfinite(mTrc_unc)


def test_outlier_rejection_path_runs():
    """With outlier rejection enabled, a cluster holding an outlier comparison meter
    gives a finite correction."""
    cg_label = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    oCGr = np.array([95.0, 98.0, 102.0, 90.0, 500.0, 105.0, 100.0, 103.0, 99.0, 101.0])
    mCGr = np.full(10, 100.0)
    t_weight = np.array([0.5, 0.5])

    mTrc, _, _ = model_correction(
        OTR, MTR, oCGr, mCGr,
        None, None, None, None, None,
        cg_label, t_weight, _settings(outlier_rejection={"enabled": True}),
    )

    assert np.isfinite(mTrc)


def test_global_cap_bounds_correction():
    """A tight global cap bounds the correction to |mTr| * value."""
    cg_label = np.array([0, 0, 0, 1, 1, 1])
    cap_value = 0.01
    settings = _settings(
        correction_cap={
            "enabled": True, "type": "global", "value": cap_value, "solar_threshold": None,
        }
    )

    mTrc, _, _ = model_correction(
        OTR, MTR, OCGR, MCGR,
        None, None, None, None, None,
        cg_label, T_WEIGHT, settings,
    )

    assert abs(mTrc - MTR) <= abs(MTR) * cap_value + 1e-9


def test_solar_cap_bounds_low_model_meters():
    """Solar cap clips corrections for sub-threshold (low-model) meters."""
    cg_label = np.array([0, 0, 0, 1, 1, 1])
    oCGr = np.full(6, 0.05)
    mCGr = np.full(6, 0.1)  # below the default solar threshold of 1/3
    cap_value = 0.01
    settings = _settings(
        correction_cap={"enabled": True, "type": "solar", "value": cap_value}
    )

    mTrc, _, _ = model_correction(
        OTR, MTR, oCGr, mCGr,
        None, None, None, None, None,
        cg_label, T_WEIGHT, settings,
    )

    assert abs(mTrc - MTR) <= abs(MTR) * cap_value + 1e-9


def test_model_correction_zero_model_cluster_weights_finite():
    """Under MODEL weighting a cluster whose model magnitudes are all zero takes a
    uniform mean, so the correction stays finite; ODID keeps the scale at 1."""
    cg_label = np.array([0, 0, 0, 1, 1, 1])
    mCGr = np.array([0.0, 0.0, 0.0, 95.0, 110.0, 100.0])

    mTrc, _, _ = model_correction(
        OTR, MTR, OCGR, mCGr,
        None, None, None, None, None,
        cg_label, T_WEIGHT,
        _settings(
            algorithm=CorrectionAlgorithm.ODID,
            weight_cluster_aggregation=WeightClusterAggChoice.MODEL,
        ),
    )

    assert np.isfinite(mTrc)


# ── Effective-sample-size uncertainty fallback ───────────────────────────────

def test_cluster_unc_falls_back_to_uniform_weights_below_ess_two():
    """Below a Kish effective sample size of 2 the cluster's correction stays weighted
    and its uncertainty uses uniform weights over the finite meters; weight_cap=1.0
    lets the weights concentrate that far."""
    mCGr = np.array([1000.0, 10.0, 10.0, 10.0])  # one meter carries ~97% of magnitude
    oCGr = np.array([990.0, 8.0, 12.0, 9.0])
    mCGr_unc = np.array([4.0, 3.0, 2.0, 1.0])
    zeros = np.zeros_like(mCGr)
    alpha = 0.10

    settings = CGCorrectionSettings(
        algorithm=CorrectionAlgorithm.ODID,
        correction_cap={"enabled": False},
        outlier_rejection={"enabled": False},
        weight_cluster_aggregation=WeightClusterAggChoice.MODEL,
        weight_cap=1.0,
        alpha=alpha,
    )

    cluster_mean, cluster_unc, _ = _cluster_correction(
        100.0, 110.0, oCGr, mCGr, None, 5.0, zeros, mCGr_unc, zeros, True, settings,
    )

    # ODID scale is 1, so each meter's correction is mCGr - oCGr and its model
    # uncertainty is mCGr_unc; the point correction is the magnitude-weighted mean.
    correct = mCGr - oCGr
    weights = _model_magnitude_weights(
        mCGr, weight_cap=1.0, min_magnitude=settings.weight_cap_min_magnitude
    )
    weighted_mean = np.average(correct, weights=weights)
    # uniform-weight fallback: population std about the weighted mean, unc_factor
    # on the finite meter count, unweighted mean of the per-meter model variance.
    std = fast_std(correct, mean=weighted_mean, weights=None)
    agg_unc = std * unc_factor(len(correct), interval="CI", alpha=alpha)
    model_var = np.mean(mCGr_unc**2)
    expected_unc = np.sqrt(agg_unc**2 + model_var)

    assert cluster_mean == pytest.approx(weighted_mean, rel=1e-12)
    assert np.isfinite(cluster_unc) and cluster_unc > 0
    assert cluster_unc == pytest.approx(expected_unc, rel=1e-12)
    assert cluster_unc == pytest.approx(10.099162001366, rel=1e-9)


def test_cluster_correction_near_zero_meters_cannot_flip_the_correction():
    """Two near-zero comparison meters beside one real meter must not be handed
    half the cluster by the weight cap: their percent corrections are noise
    (-150% and +100% against the real meter's +10%). With the default floor the
    cluster keeps the magnitude-weighted correction and a finite uncertainty;
    with the floor disabled the cap lifts them and the sign flips."""
    mCGr = np.array([1.5, 0.02, 0.01])
    oCGr = np.array([1.35, 0.05, 0.0])
    mCGr_unc = 0.4 * mCGr
    zeros = np.zeros_like(mCGr)
    per_meter = 1.0 / mCGr * (mCGr - oCGr)  # ABSPCTDID with mTr = 1: [0.1, -1.5, 1.0]
    magnitude_weighted = np.average(per_meter, weights=mCGr)

    def correct(min_magnitude):
        settings = CGCorrectionSettings(
            algorithm=CorrectionAlgorithm.ABSPCTDID,
            correction_cap={"enabled": False},
            outlier_rejection={"enabled": False},
            weight_cluster_aggregation=WeightClusterAggChoice.MODEL,
            weight_cap_min_magnitude=min_magnitude,
        )
        cluster_mean, cluster_unc, _ = _cluster_correction(
            1.0, 1.0, oCGr, mCGr, None, 0.05, zeros, mCGr_unc, zeros, True, settings,
        )

        return cluster_mean, cluster_unc

    floored_mean, floored_unc = correct(0.05)
    lifted_mean, lifted_unc = correct(0.0)

    assert floored_mean == pytest.approx(magnitude_weighted, rel=1e-12)
    assert np.isfinite(floored_unc) and floored_unc > 0
    assert lifted_mean < 0 < floored_mean
    assert np.isfinite(lifted_unc)


def test_model_correction_near_zero_meters_keep_uncertainty_finite():
    """Near-zero comparison meters stay in their cluster under model-magnitude
    weighting (they are only barred from receiving redistributed weight), so
    the corrected uncertainty is finite and no comparison meter is masked out."""
    cg_label = np.array([0, 0, 0, 1, 1, 1])
    T_weight = np.array([0.5, 0.5])
    oCGr = np.array([1.35, 0.05, 0.0, 1.1, 0.9, 1.2])
    mCGr = np.array([1.5, 0.02, 0.01, 1.0, 1.0, 1.0])
    mCGr_unc = 0.4 * mCGr
    settings = CGCorrectionSettings(
        algorithm=CorrectionAlgorithm.ABSPCTDID,
        correction_cap={"enabled": False},
        weight_cluster_aggregation=WeightClusterAggChoice.MODEL,
    )

    mTrc, mTrc_unc, mask = model_correction(
        1.0, 1.0, oCGr, mCGr, None, 0.05, None, mCGr_unc, None, cg_label, T_weight, settings,
    )

    assert np.isfinite(mTrc)
    assert np.isfinite(mTrc_unc) and mTrc_unc > 0
    assert mask.all()


def test_cluster_unc_is_nan_with_single_finite_meter():
    """A cluster with only one finite meter has nothing to estimate spread from,
    so its uncertainty stays NaN even under the effective-sample-size fallback."""
    settings = CGCorrectionSettings(
        algorithm=CorrectionAlgorithm.ODID,
        correction_cap={"enabled": False},
        outlier_rejection={"enabled": False},
        weight_cluster_aggregation=WeightClusterAggChoice.MODEL,
    )

    _, cluster_unc, _ = _cluster_correction(
        100.0, 110.0,
        np.array([990.0]), np.array([1000.0]),
        None, 5.0, np.zeros(1), np.array([4.0]), np.zeros(1), True, settings,
    )

    assert np.isnan(cluster_unc)


# ── ComStock snapshots across model frequencies x correction algorithms ──────────


# Pinned (mTrc, mTrc_unc) from model_correction on the committed ComStock fixtures. If the
# upstream models change, rerun generate_correction_fixtures.py and update these.
_EXPECTED = {
    ("hourly", CorrectionAlgorithm.ODID): (725413.0, 701720.3),
    ("hourly", CorrectionAlgorithm.PCTDID): (775788.8, 95833.3),
    ("daily", CorrectionAlgorithm.ODID): (723842.4, 700256.7),
    ("daily", CorrectionAlgorithm.PCTDID): (774513.8, 98120.7),
    ("billing", CorrectionAlgorithm.ODID): (723322.1, 702686.8),
    ("billing", CorrectionAlgorithm.PCTDID): (774280.6, 108783.8),
}


def _run_correction(data, algorithm, weight_cluster_aggregation=None, weight_cap=0.5):
    settings = CGCorrectionSettings(
        algorithm=algorithm,
        correction_cap={"enabled": False},
        weight_cluster_aggregation=weight_cluster_aggregation,
        weight_cap=weight_cap,
    )
    mTrc, mTrc_unc, mask = model_correction(
        float(data["oTr"]), float(data["mTr"]), data["oCGr"], data["mCGr"],
        None, float(data["mTr_unc"]), None, data["mCGr_unc"], None,
        data["CG_label"], data["T_weight"], settings,
    )

    return mTrc, mTrc_unc, mask


@pytest.mark.regression
class TestModelCorrectionRealData:
    """Snapshot model_correction on ComStock-derived inputs."""

    MODEL_FREQUENCIES = ["hourly", "daily", "billing"]

    @pytest.mark.parametrize("model_frequency", MODEL_FREQUENCIES)
    @pytest.mark.parametrize("algorithm", [CorrectionAlgorithm.ODID, CorrectionAlgorithm.PCTDID])
    def test_corrected_value_matches_snapshot(
        self, model_frequency, algorithm, model_correction_inputs
    ):
        """Corrected usage and uncertainty match the pinned snapshot."""
        data = model_correction_inputs[model_frequency]
        mTrc, mTrc_unc, _ = _run_correction(data, algorithm)

        expected_mTrc, expected_unc = _EXPECTED[(model_frequency, algorithm)]
        assert mTrc == pytest.approx(expected_mTrc, rel=1e-4)
        assert mTrc_unc == pytest.approx(expected_unc, rel=1e-4)

    @pytest.mark.parametrize("model_frequency", MODEL_FREQUENCIES)
    def test_correction_pulls_inflated_estimate_toward_observed(
        self, model_frequency, model_correction_inputs
    ):
        """The DID correction moves the (over-predicting) model estimate toward
        observed: oTr < mTrc < mTr when the comparison group shares the gap."""
        data = model_correction_inputs[model_frequency]
        oTr, mTr = float(data["oTr"]), float(data["mTr"])
        mTrc, _, _ = _run_correction(data, CorrectionAlgorithm.PCTDID)

        assert mTr > mTrc > oTr

    @pytest.mark.parametrize("model_frequency", MODEL_FREQUENCIES)
    def test_abspct_equals_pct_for_positive_magnitudes(
        self, model_frequency, model_correction_inputs
    ):
        """With positive model magnitudes the absolute-percent scale equals the
        percent scale (the |.| is a no-op)."""
        data = model_correction_inputs[model_frequency]
        pct, pct_unc, _ = _run_correction(data, CorrectionAlgorithm.PCTDID)
        abspct, abspct_unc, _ = _run_correction(data, CorrectionAlgorithm.ABSPCTDID)

        assert abspct == pytest.approx(pct, rel=1e-9)
        assert abspct_unc == pytest.approx(pct_unc, rel=1e-9)


# Pinned (mTrc, mTrc_unc) on the same fixtures with MODEL weighting and weight_cap=1.0.
_EXPECTED_MODEL_WEIGHTED = {
    ("hourly", CorrectionAlgorithm.ODID): (-454686.4, 1275358.6),
    ("hourly", CorrectionAlgorithm.PCTDID): (771013.3, 110099.4),
    ("daily", CorrectionAlgorithm.ODID): (-452123.3, 1271456.5),
    ("daily", CorrectionAlgorithm.PCTDID): (770111.2, 111793.7),
    ("billing", CorrectionAlgorithm.ODID): (-451915.0, 1272270.6),
    ("billing", CorrectionAlgorithm.PCTDID): (769590.4, 121178.9),
}


@pytest.mark.regression
class TestModelCorrectionRealDataModelWeightedUncapped:
    """Snapshot model_correction on ComStock-derived inputs with MODEL-weighted
    aggregation and the cap disabled (weight_cap=1.0)."""

    MODEL_FREQUENCIES = ["hourly", "daily", "billing"]

    @pytest.mark.parametrize("model_frequency", MODEL_FREQUENCIES)
    @pytest.mark.parametrize("algorithm", [CorrectionAlgorithm.ODID, CorrectionAlgorithm.PCTDID])
    def test_corrected_value_matches_snapshot(
        self, model_frequency, algorithm, model_correction_inputs
    ):
        """Corrected usage and uncertainty match the pinned snapshot when one cluster's
        effective sample size is below 2 and its uncertainty uses uniform weights."""
        data = model_correction_inputs[model_frequency]
        mTrc, mTrc_unc, _ = _run_correction(
            data,
            algorithm,
            weight_cluster_aggregation=WeightClusterAggChoice.MODEL,
            weight_cap=1.0,
        )

        expected_mTrc, expected_unc = _EXPECTED_MODEL_WEIGHTED[(model_frequency, algorithm)]
        assert mTrc == pytest.approx(expected_mTrc, rel=1e-4)
        assert mTrc_unc == pytest.approx(expected_unc, rel=1e-4)
        assert np.isfinite(mTrc_unc) and mTrc_unc > 0


# Pinned (mTrc, mTrc_unc) on the same fixtures with MODEL weighting at the default
# weight_cap of 0.5.
_EXPECTED_MODEL_WEIGHTED_DEFAULT_CAP = {
    ("hourly", CorrectionAlgorithm.ODID): (79685.4, 1861504.0),
    ("hourly", CorrectionAlgorithm.PCTDID): (780930.1, 131401.2),
    ("daily", CorrectionAlgorithm.ODID): (80079.3, 1855869.4),
    ("daily", CorrectionAlgorithm.PCTDID): (779806.8, 132522.8),
    ("billing", CorrectionAlgorithm.ODID): (80135.7, 1856947.9),
    ("billing", CorrectionAlgorithm.PCTDID): (779402.1, 140519.2),
}


@pytest.mark.regression
class TestModelCorrectionRealDataModelWeighted:
    """Snapshot model_correction on ComStock-derived inputs with MODEL-weighted
    aggregation at the default weight_cap of 0.5."""

    MODEL_FREQUENCIES = ["hourly", "daily", "billing"]

    @pytest.mark.parametrize("model_frequency", MODEL_FREQUENCIES)
    @pytest.mark.parametrize("algorithm", [CorrectionAlgorithm.ODID, CorrectionAlgorithm.PCTDID])
    def test_corrected_value_matches_snapshot(
        self, model_frequency, algorithm, model_correction_inputs
    ):
        """Corrected usage and uncertainty match the pinned snapshot when the weight cap
        keeps every cluster's effective sample size at or above 2, so both stay weighted."""
        data = model_correction_inputs[model_frequency]
        mTrc, mTrc_unc, _ = _run_correction(
            data, algorithm, weight_cluster_aggregation=WeightClusterAggChoice.MODEL
        )

        expected_mTrc, expected_unc = _EXPECTED_MODEL_WEIGHTED_DEFAULT_CAP[
            (model_frequency, algorithm)
        ]
        assert mTrc == pytest.approx(expected_mTrc, rel=1e-4)
        assert mTrc_unc == pytest.approx(expected_unc, rel=1e-4)
        assert np.isfinite(mTrc_unc) and mTrc_unc > 0


# ── Matrix kernel ─────────────────────────────────────────────────────────────

_MODEL_CORRECTION_MODULE = importlib.import_module(
    "opendsm.comparison_groups.correction.model_correction"
)


def _tile_fixture(data, n_timesteps, perturb=0.0, seed=0):
    """Build a (T, M) stack from a single-timestep (M,) fixture.

    Row 0 is the untouched fixture (so scalar-vs-matrix equivalence includes the
    committed values exactly); the remaining rows are multiplicatively perturbed
    with seeded noise so cluster aggregation sees non-identical timesteps.
    """
    rng = np.random.default_rng(seed)

    M = data["oCGr"].shape[0]

    oTr = np.full(n_timesteps, float(data["oTr"]))
    mTr = np.full(n_timesteps, float(data["mTr"]))
    mTr_unc = np.full(n_timesteps, float(data["mTr_unc"]))
    oCGr = np.tile(data["oCGr"], (n_timesteps, 1))
    mCGr = np.tile(data["mCGr"], (n_timesteps, 1))
    mCGr_unc = np.tile(data["mCGr_unc"], (n_timesteps, 1))

    if perturb > 0.0:
        mTr[1:] *= 1.0 + perturb * rng.standard_normal(n_timesteps - 1)
        mTr_unc[1:] *= 1.0 + perturb * rng.standard_normal(n_timesteps - 1)
        oCGr[1:] *= 1.0 + perturb * rng.standard_normal((n_timesteps - 1, M))
        mCGr[1:] *= 1.0 + perturb * rng.standard_normal((n_timesteps - 1, M))
        mCGr_unc[1:] *= 1.0 + perturb * rng.standard_normal((n_timesteps - 1, M))

    stack = {
        "oTr": oTr,
        "mTr": mTr,
        "mTr_unc": mTr_unc,
        "oCGr": oCGr,
        "mCGr": mCGr,
        "mCGr_unc": mCGr_unc,
        "CG_label": data["CG_label"],
        "T_weight": data["T_weight"],
    }

    return stack


def _scalar_oracle(stack, settings, with_unc):
    """Run the scalar kernel per timestep as the equivalence oracle.

    Returns (mTrc[T], mTrc_unc[T], mask[T, M]) with NaN rows where the scalar
    kernel raises because a cluster has too few finite comparison meters; those
    rows are the matrix kernel's documented degradation and are excluded from
    equivalence checks. Any other scalar error propagates.
    """
    T = stack["mTr"].shape[0]
    M = stack["oCGr"].shape[1]

    mTrc = np.full(T, np.nan)
    mTrc_unc = np.full(T, np.nan)
    mask = np.zeros((T, M), dtype=bool)
    for t in range(T):
        mTr_unc_t = None
        mCGr_unc_t = None
        oCGr_unc_t = None
        CGr_corr = None
        if with_unc:
            mTr_unc_t = float(stack["mTr_unc"][t])
            mCGr_unc_t = stack["mCGr_unc"][t]

            if stack.get("oCGr_unc") is not None:
                oCGr_unc_t = stack["oCGr_unc"][t]

            CGr_corr = stack.get("CGr_corr")

        try:
            _mTrc, _unc, _mask = model_correction(
                float(stack["oTr"][t]), float(stack["mTr"][t]),
                stack["oCGr"][t], stack["mCGr"][t],
                None, mTr_unc_t, oCGr_unc_t, mCGr_unc_t, CGr_corr,
                stack["CG_label"], stack["T_weight"], settings,
            )
        except ValueError as e:
            if "insufficient length" not in str(e):
                raise

            continue

        mTrc[t] = _mTrc
        mTrc_unc[t] = _unc
        mask[t] = _mask

    return mTrc, mTrc_unc, mask


def _run_matrix_kernel(stack, settings, with_unc):
    mTr_unc = None
    mCGr_unc = None
    oCGr_unc = None
    CGr_corr = None
    if with_unc:
        mTr_unc = stack["mTr_unc"]
        mCGr_unc = stack["mCGr_unc"]
        oCGr_unc = stack.get("oCGr_unc")
        CGr_corr = stack.get("CGr_corr")

    result = model_correction_matrix(
        stack["mTr"], stack["oCGr"], stack["mCGr"],
        mTr_unc, oCGr_unc, mCGr_unc, CGr_corr,
        stack["CG_label"], stack["T_weight"], settings,
    )

    return result


def _assert_matches_oracle(stack, settings, with_unc, atol=1e-9):
    """Assert the matrix kernel reproduces the scalar oracle on every row the
    oracle populates: point, uncertainty finiteness and value, and usage mask.
    Returns the matrix and oracle results."""
    matrix_result = _run_matrix_kernel(stack, settings, with_unc)
    oracle = _scalar_oracle(stack, settings, with_unc)
    matrix_mTrc, matrix_unc, matrix_mask = matrix_result
    scalar_mTrc, scalar_unc, scalar_mask = oracle

    populated = np.isfinite(scalar_mTrc)
    assert populated.any(), "the stack produced no timestep the scalar kernel accepts"

    np.testing.assert_allclose(
        matrix_mTrc[populated], scalar_mTrc[populated], rtol=1e-9, atol=atol,
        err_msg="matrix point correction diverged from the scalar oracle",
    )

    for t in np.flatnonzero(populated):
        assert np.isnan(scalar_unc[t]) == np.isnan(matrix_unc[t]), (
            f"unc finiteness mismatch at t={t}: scalar={scalar_unc[t]} matrix={matrix_unc[t]}"
        )
        assert (matrix_mask[t] == scalar_mask[t]).all(), (
            f"mask mismatch at t={t}: scalar={scalar_mask[t]} matrix={matrix_mask[t]}"
        )

    unc_finite = populated & np.isfinite(scalar_unc)
    np.testing.assert_allclose(
        matrix_unc[unc_finite], scalar_unc[unc_finite], rtol=1e-9, atol=atol,
        err_msg="matrix uncertainty diverged from the scalar oracle",
    )

    return matrix_result, oracle


# ── scalar-vs-matrix equivalence ──

@pytest.mark.parametrize("model_frequency", ["hourly", "daily", "billing"])
@pytest.mark.parametrize(
    "algorithm",
    [CorrectionAlgorithm.ODID, CorrectionAlgorithm.PCTDID, CorrectionAlgorithm.ABSPCTDID],
)
@pytest.mark.parametrize(
    "weight_cluster_aggregation",
    [None, WeightClusterAggChoice.MODEL],
    ids=["unweighted", "model"],
)
@pytest.mark.parametrize("with_unc", [False, True], ids=["nounc", "unc"])
@pytest.mark.parametrize(
    "correction_cap",
    [
        {"enabled": False},
        {"enabled": True, "type": "global", "value": 3.0, "solar_threshold": None},
    ],
    ids=["nocap", "cap"],
)
def test_matrix_matches_scalar_on_populated_timesteps(
    model_frequency,
    algorithm,
    weight_cluster_aggregation,
    with_unc,
    correction_cap,
    model_correction_inputs,
):
    """On timesteps where every nonzero-weight cluster has at least 3 finite
    meters, the matrix kernel reproduces the scalar kernel to within 1e-6 for
    every algorithm and weighting, with and without uncertainty, and with the
    global cap off or on."""
    settings = _settings(
        algorithm=algorithm,
        weight_cluster_aggregation=weight_cluster_aggregation,
        correction_cap=correction_cap,
    )

    stack = _tile_fixture(
        model_correction_inputs[model_frequency], n_timesteps=6, perturb=0.15, seed=1
    )

    _assert_matches_oracle(stack, settings, with_unc, atol=1e-6)


def test_matrix_matches_scalar_on_three_equal_weight_clusters():
    """On fully populated timesteps the matrix kernel reproduces the scalar
    oracle, point and uncertainty, for three clusters whose weights sum to 1."""
    settings = _settings(
        algorithm=CorrectionAlgorithm.ABSPCTDID,
        weight_cluster_aggregation=WeightClusterAggChoice.MODEL,
    )
    stack = _constructed_stack(n_timesteps=4, seed=22)
    stack["CG_label"] = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    stack["T_weight"] = np.full(3, 1.0 / 3.0)
    rng = np.random.default_rng(23)
    stack["mCGr"] = 100.0 + 5.0 * rng.standard_normal((4, 9))
    stack["oCGr"] = stack["mCGr"] + 3.0 * rng.standard_normal((4, 9))
    stack["mCGr_unc"] = np.full((4, 9), 2.0)

    (_, matrix_unc, _), _ = _assert_matches_oracle(stack, settings, with_unc=True)

    assert np.isfinite(matrix_unc).any(), "no finite uncertainty to compare"


def test_weighted_std_branch_matches_scalar():
    """When non-uniform model-magnitude weights keep the effective sample size at or
    above 2, the matrix kernel's weighted-std uncertainty matches the scalar kernel."""
    settings = _settings(
        algorithm=CorrectionAlgorithm.ODID,
        weight_cluster_aggregation=WeightClusterAggChoice.MODEL,
    )
    stack = _constructed_stack(n_timesteps=5, seed=1)

    (_, matrix_unc, _), _ = _assert_matches_oracle(stack, settings, with_unc=True)

    assert np.isfinite(matrix_unc).all(), f"weighted-std path left a non-finite band: {matrix_unc}"


@pytest.mark.parametrize(
    "corr_sign, expected_var",
    [(1.0, 30.505), (-1.0, 44.905)],
    ids=["positive_corr", "negative_corr"],
)
def test_matrix_matches_scalar_with_observed_uncertainty_covariance(corr_sign, expected_var):
    """The matrix kernel reproduces the scalar oracle's uncertainty, and a hand-computed
    one, when comparison-group observed uncertainty correlates with the model, for
    either sign of the correlation."""
    settings = _settings(
        algorithm=CorrectionAlgorithm.ABSPCTDID,
        weight_cluster_aggregation=None,
    )
    stack = _constructed_stack(n_timesteps=5, seed=20)
    M = stack["oCGr"].shape[1]
    stack["oCGr_unc"] = np.tile(np.linspace(1.0, 3.0, M), (5, 1))
    stack["CGr_corr"] = np.full(M, corr_sign * 0.6)

    # t=0: identical meters, so the spread is 0 and each cluster has one meter's variance
    stack["mTr"][0] = 100.0
    stack["mCGr"][0] = 100.0
    stack["oCGr"][0] = 90.0
    stack["mCGr_unc"][0] = 4.0
    stack["oCGr_unc"][0] = 3.0

    (_, matrix_unc, _), _ = _assert_matches_oracle(stack, settings, with_unc=True)

    # scale variance 25/100^2 + 100^2*16/100^4 = 0.0041; meter variance
    # 16 + 9 -+ 2*0.6*4*3 + 10^2*0.0041; total 5^2 + (0.5^2 + 0.5^2) * meter variance
    assert matrix_unc[0] == pytest.approx(np.sqrt(expected_var), rel=1e-12)


# ── constructed scenarios ──

# Two clusters of four meters each, constructed so each test can place NaNs and
# magnitudes in a chosen cluster and timestep.
_CG_LABEL = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])


def _constructed_stack(n_timesteps=4, seed=0):
    rng = np.random.default_rng(seed)

    M = _CG_LABEL.shape[0]

    oTr = 100.0 + rng.standard_normal(n_timesteps)
    mTr = 110.0 + rng.standard_normal(n_timesteps)
    mTr_unc = np.full(n_timesteps, 5.0)
    mCGr = 100.0 + 5.0 * rng.standard_normal((n_timesteps, M))
    oCGr = mCGr + 3.0 * rng.standard_normal((n_timesteps, M))
    mCGr_unc = np.full((n_timesteps, M), 2.0)

    stack = {
        "oTr": oTr, "mTr": mTr, "mTr_unc": mTr_unc,
        "oCGr": oCGr, "mCGr": mCGr, "mCGr_unc": mCGr_unc,
        "CG_label": _CG_LABEL, "T_weight": T_WEIGHT,
    }

    return stack


# ── degradation semantics ──

def test_sparse_cluster_drops_and_survivor_renormalizes():
    """A cluster with <3 finite meters drops from that timestep and the
    surviving cluster is averaged with its weight renormalized to 1: the point
    is mTr minus the survivor's mean correction. With two identical clusters
    that point equals the fully populated one, and the correction variance
    carries weight 1 for the lone survivor, doubling the two-cluster
    (0.5^2 + 0.5^2) value."""
    settings = _settings(algorithm=CorrectionAlgorithm.ODID)  # unweighted mean
    stack = _constructed_stack(n_timesteps=3, seed=3)
    # make the two clusters identical so the survivor equals the full-run point
    stack["oCGr"][:, 4:8] = stack["oCGr"][:, 0:4]
    stack["mCGr"][:, 4:8] = stack["mCGr"][:, 0:4]
    stack["mCGr_unc"][:, 4:8] = stack["mCGr_unc"][:, 0:4]

    mTrc_full, unc_full, _ = _run_matrix_kernel(stack, settings, with_unc=True)

    # drop cluster 0 to 2 finite meters at t=1; cluster 1 (identical) survives
    stack["oCGr"][1, 0] = np.nan
    stack["mCGr"][1, 1] = np.nan
    mTrc_sparse, unc_sparse, _ = _run_matrix_kernel(stack, settings, with_unc=True)

    survivor_diff = stack["mCGr"][1, 4:8] - stack["oCGr"][1, 4:8]
    assert mTrc_sparse[1] == pytest.approx(stack["mTr"][1] - survivor_diff.mean())
    assert mTrc_sparse[1] == pytest.approx(mTrc_full[1], rel=1e-12)
    assert np.isfinite(unc_sparse[1])

    mTr_var = float(stack["mTr_unc"][1]) ** 2
    assert (unc_sparse[1] ** 2 - mTr_var) == pytest.approx(
        2.0 * (unc_full[1] ** 2 - mTr_var), rel=1e-9
    )

    assert mTrc_sparse[0] == pytest.approx(mTrc_full[0], rel=1e-12)
    assert mTrc_sparse[2] == pytest.approx(mTrc_full[2], rel=1e-12)


def test_degraded_cluster_meters_are_masked_out():
    """A cluster that drops below three finite meters at a timestep has every column
    masked out there, its finite members included, while the surviving cluster keeps
    its finite columns."""
    settings = _settings(algorithm=CorrectionAlgorithm.ODID)
    stack = _constructed_stack(n_timesteps=1, seed=7)
    # cluster 0 (columns 0-3) falls to 2 finite meters; cluster 1 survives
    stack["oCGr"][0, 0:2] = np.nan

    matrix_mTrc, _, mask = _run_matrix_kernel(stack, settings, with_unc=True)

    assert np.isfinite(matrix_mTrc[0])
    assert not mask[0, 0:4].any(), f"dropped cluster still marked used: {mask[0, 0:4]}"
    assert mask[0, 4:8].all(), f"surviving cluster not marked used: {mask[0, 4:8]}"


def test_row_with_no_surviving_cluster_is_nan_and_uses_no_meters():
    """A timestep where every cluster drops below three finite meters is NaN in
    point and uncertainty and marks no comparison meter as used; other
    timesteps stay finite."""
    settings = _settings(algorithm=CorrectionAlgorithm.ODID)
    stack = _constructed_stack(n_timesteps=2, seed=7)
    # t=0: both clusters fall to 2 finite meters
    stack["oCGr"][0, 0:2] = np.nan
    stack["oCGr"][0, 4:6] = np.nan

    matrix_mTrc, matrix_unc, mask = _run_matrix_kernel(stack, settings, with_unc=True)

    assert np.isnan(matrix_mTrc[0]) and np.isnan(matrix_unc[0])
    assert not mask[0].any(), f"no-survivor row marks meters used: {mask[0]}"
    assert np.isfinite(matrix_mTrc[1]) and np.isfinite(matrix_unc[1])


def test_fully_finite_row_uses_every_meter():
    """With every meter finite and every cluster weighted, the usage mask marks
    every comparison meter."""
    settings = _settings(algorithm=CorrectionAlgorithm.ODID)
    stack = _constructed_stack(n_timesteps=2, seed=7)

    _, _, mask = _run_matrix_kernel(stack, settings, with_unc=True)

    assert mask.all(), f"fully finite stack left meters unused: {mask}"


def test_ess_fallback_finite_unc_matches_scalar():
    """Model-magnitude weighting that concentrates one cluster onto a single
    meter drives its effective sample size below 2. The point correction stays
    weighted while the cluster's uncertainty falls back to a uniform-weight
    estimate over its finite meters, so the row uncertainty stays finite and the
    matrix kernel must reproduce the scalar oracle exactly."""
    settings = _settings(
        algorithm=CorrectionAlgorithm.ODID,
        weight_cluster_aggregation=WeightClusterAggChoice.MODEL,
        weight_cap=1.0,
    )
    stack = _constructed_stack(n_timesteps=3, seed=4)

    # t=1: one meter holds over 99.9% of cluster 1's model magnitude, and weight_cap=1.0
    # leaves it that weight
    stack["mCGr"][1, 4] = 1.0e6

    # the concentration must actually drive the uncapped Kish ESS below 2, or the
    # weighted path is taken and this test exercises nothing
    cluster1_mag = np.abs(stack["mCGr"][1, 4:8])
    cluster1_w = cluster1_mag / cluster1_mag.sum()
    assert 1.0 / np.sum(cluster1_w**2) < 2.0

    (matrix_mTrc, matrix_unc, _), _ = _assert_matches_oracle(stack, settings, with_unc=True)

    assert np.isfinite(matrix_mTrc[1])
    assert np.isfinite(matrix_unc[1]) and matrix_unc[1] > 0, (
        f"fallback band at t=1: {matrix_unc[1]}"
    )


def test_infeasible_weight_cap_uniform_fallback_matches_scalar():
    """An infeasible weight cap (`cap * M < 1`, here cap=0.2 over 4-meter
    clusters) cannot hold every model-magnitude weight at or below the cap while
    summing to 1, so both kernels fall back to uniform weights over the cluster's
    meters. The matrix kernel must reproduce the scalar oracle exactly for both
    the point and the uncertainty on this shared fallback."""
    settings = _settings(
        algorithm=CorrectionAlgorithm.ABSPCTDID,
        weight_cluster_aggregation=WeightClusterAggChoice.MODEL,
        weight_cap=0.2,
    )
    stack = _constructed_stack(n_timesteps=5, seed=24)

    (_, matrix_unc, _), _ = _assert_matches_oracle(stack, settings, with_unc=True)

    assert np.isfinite(matrix_unc).any(), "no finite uncertainty to compare"


def test_weight_cap_magnitude_floor_matches_scalar():
    """A dominant meter beside meters at or below `weight_cap_min_magnitude` has
    no recipient for the cap's excess, so it keeps its weight. The matrix kernel
    must apply the same floor as the scalar oracle for both the point and the
    uncertainty."""
    settings = _settings(
        algorithm=CorrectionAlgorithm.ODID,
        weight_cluster_aggregation=WeightClusterAggChoice.MODEL,
    )
    stack = _constructed_stack(n_timesteps=3, seed=6)

    # t=1: cluster 1 (meters 4-7) is one real meter beside three near-zero ones
    stack["mCGr"][1, 4:8] = [150.0, 0.02, 0.01, 0.03]
    stack["oCGr"][1, 4:8] = [140.0, 0.05, 0.0, 0.01]

    (matrix_mTrc, _, _), _ = _assert_matches_oracle(stack, settings, with_unc=True)

    # the floor must bind here, or this test exercises nothing: without it the
    # cap hands the near-zero meters half the cluster and the point moves
    no_floor = _settings(
        algorithm=CorrectionAlgorithm.ODID,
        weight_cluster_aggregation=WeightClusterAggChoice.MODEL,
        weight_cap_min_magnitude=0.0,
    )
    mTrc_no_floor, _, _ = _run_matrix_kernel(stack, no_floor, with_unc=True)

    assert mTrc_no_floor[1] != pytest.approx(matrix_mTrc[1], rel=1e-3)


def test_cluster_with_nonfinite_unc_omitted_from_quadrature():
    """A cluster with a valid point but a non-finite uncertainty stays in the
    point and is dropped from the uncertainty quadrature, so the row stays finite
    while its band is understated. With two identical clusters, omitting one
    cluster's uncertainty halves the correction variance and leaves the point
    unchanged."""
    settings = _settings(algorithm=CorrectionAlgorithm.ODID)  # unweighted mean
    stack = _constructed_stack(n_timesteps=2, seed=21)
    # identical clusters: equal per-cluster point and uncertainty
    stack["oCGr"][:, 4:8] = stack["oCGr"][:, 0:4]
    stack["mCGr"][:, 4:8] = stack["mCGr"][:, 0:4]
    stack["mCGr_unc"][:, 4:8] = stack["mCGr_unc"][:, 0:4]
    M = stack["oCGr"].shape[1]
    stack["oCGr_unc"] = np.full((2, M), 1.0)
    stack["CGr_corr"] = np.zeros(M)

    mTrc_full, unc_full, _ = _run_matrix_kernel(stack, settings, with_unc=True)

    # force cluster 0's per-meter correction variance negative (a correlation
    # above 1 is unphysical but the cleanest trigger), making its cluster
    # uncertainty non-finite while leaving its point untouched
    stack["CGr_corr"] = stack["CGr_corr"].copy()
    stack["CGr_corr"][0:4] = 2.0

    mTrc_omit, unc_omit, _ = _run_matrix_kernel(stack, settings, with_unc=True)

    assert np.isfinite(mTrc_omit).all()
    assert np.isfinite(unc_omit).all()
    np.testing.assert_allclose(mTrc_omit, mTrc_full, rtol=1e-12)

    mTr_var = stack["mTr_unc"] ** 2
    np.testing.assert_allclose(unc_omit ** 2 - mTr_var, 0.5 * (unc_full ** 2 - mTr_var), rtol=1e-9)


# ── edge cases ──

def test_zero_weight_cluster_excluded_and_masked_out():
    """A zero-weight cluster contributes nothing to the correction and its meters
    are False in the returned mask; the result equals the scalar kernel."""
    settings = _settings(algorithm=CorrectionAlgorithm.ODID)

    label = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    t_weight = np.array([0.0, 0.5, 0.5])

    stack = _constructed_stack(n_timesteps=3, seed=6)
    stack["CG_label"] = label
    stack["T_weight"] = t_weight
    # widen the constructed arrays to 9 meters
    rng = np.random.default_rng(7)
    stack["mCGr"] = 100.0 + 5.0 * rng.standard_normal((3, 9))
    stack["oCGr"] = stack["mCGr"] + 3.0 * rng.standard_normal((3, 9))
    stack["mCGr_unc"] = np.full((3, 9), 2.0)

    (_, _, matrix_mask), _ = _assert_matches_oracle(stack, settings, with_unc=True)

    assert not matrix_mask[:, label == 0.0].any(), "zero-weight cluster meters must be masked out"


@pytest.mark.parametrize(
    "outlier_rejection_enabled", [False, True], ids=["vectorized", "fallback"]
)
def test_outlier_labelled_meter_is_masked_out(outlier_rejection_enabled):
    """A meter with a negative label (here -2) belongs to no cluster, so it is
    False in the returned mask at every timestep, on the vectorized and
    fallback paths."""
    settings = _settings(
        algorithm=CorrectionAlgorithm.ODID,
        outlier_rejection={"enabled": outlier_rejection_enabled},
    )

    stack = _constructed_stack(n_timesteps=3, seed=9)
    stack["CG_label"] = np.append(_CG_LABEL, -2.0)
    for key in ("oCGr", "mCGr", "mCGr_unc"):
        stack[key] = np.hstack([stack[key], stack[key][:, :1]])

    _, _, mask = _run_matrix_kernel(stack, settings, with_unc=True)

    assert not mask[:, -1].any()
    assert mask[:, :-1].any()


def test_noncontiguous_labels_indexed_by_position():
    """Non-contiguous integer labels (0 and 2, skipping 1) are indexed by
    enumeration position against T_weight, matching the scalar kernel."""
    settings = _settings(algorithm=CorrectionAlgorithm.ODID)

    stack = _constructed_stack(n_timesteps=3, seed=8)
    stack["CG_label"] = np.array([0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0])

    _assert_matches_oracle(stack, settings, with_unc=False)


def test_zero_model_magnitude_meter_stays_finite():
    """A comparison meter with zero model magnitude has an undefined percent
    scale; the guard makes it contribute no correction, so the row stays finite
    and matches the scalar kernel."""
    settings = _settings(algorithm=CorrectionAlgorithm.PCTDID)

    stack = _constructed_stack(n_timesteps=3, seed=9)
    stack["mCGr"][0, 0] = 0.0

    (matrix_mTrc, _, _), _ = _assert_matches_oracle(stack, settings, with_unc=True)

    assert np.isfinite(matrix_mTrc[0])


@pytest.mark.parametrize(
    "algorithm, cap_type, solar_threshold, mTr, oCGr, mCGr, expected",
    [
        # t=0: a cap of 1 on the 0.1 meters leaves [1, 10, 10] and [-1, -1, 10]: 100 - (21 + 8)/6
        # t=1: the cap is 2 and leaves [2, 10, 10] and [-2, -2, 10]: 200 - (22 + 6)/6
        (
            CorrectionAlgorithm.ODID, "solar", 1.0 / 3.0, 100.0,
            [-9.9, 90.0, 90.0, 10.1, 10.1, 90.0], [0.1, 100.0, 100.0, 0.1, 0.1, 100.0],
            [100.0 - 29.0 / 6.0, 200.0 - 28.0 / 6.0],
        ),
        # t=0: a cap of 1.1 leaves [1.1, 1.1, -1.1] and [1.1, 1.1, 0]: 110 - (1.1 + 2.2)/6
        # t=1: the scale and the cap both double: 220 - (2.2 + 4.4)/6
        (
            CorrectionAlgorithm.ABSPCTDID, "global", None, MTR, OCGR, MCGR, [109.45, 218.9],
        ),
    ],
    ids=["solar", "global"],
)
def test_correction_cap_clips_meter_corrections(
    algorithm, cap_type, solar_threshold, mTr, oCGr, mCGr, expected
):
    """The correction cap clips each meter it covers to a fraction of that timestep's
    treatment model, in either direction, in the matrix and scalar kernels alike."""
    settings = _settings(
        algorithm=algorithm,
        correction_cap={
            "enabled": True, "type": cap_type, "value": 0.01, "solar_threshold": solar_threshold,
        },
    )
    stack = {
        "oTr": np.full(2, OTR),
        "mTr": np.array([mTr, 2.0 * mTr]),
        "oCGr": np.tile(oCGr, (2, 1)),
        "mCGr": np.tile(mCGr, (2, 1)),
        "CG_label": np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
        "T_weight": T_WEIGHT,
    }

    (matrix_mTrc, _, _), _ = _assert_matches_oracle(stack, settings, with_unc=False)

    np.testing.assert_allclose(matrix_mTrc, expected, rtol=1e-12)


def test_algorithm_none_returns_passthrough():
    """With algorithm=None no correction is applied: mTrc == mTr per timestep,
    mTrc_unc == mTr_unc, and the mask is all False."""
    settings = _settings(algorithm=None)
    stack = _constructed_stack(n_timesteps=4, seed=11)

    matrix_mTrc, matrix_unc, matrix_mask = _run_matrix_kernel(stack, settings, with_unc=True)

    np.testing.assert_array_equal(matrix_mTrc, stack["mTr"])
    np.testing.assert_array_equal(matrix_unc, stack["mTr_unc"])
    assert matrix_mask.shape == stack["oCGr"].shape
    assert matrix_mask.dtype == bool
    assert not matrix_mask.any()


def test_algorithm_none_uncertainty_nan_without_input():
    """Algorithm=None with no treatment model uncertainty yields NaN unc."""
    settings = _settings(algorithm=None)
    stack = _constructed_stack(n_timesteps=3, seed=12)

    _, matrix_unc, _ = _run_matrix_kernel(stack, settings, with_unc=False)

    assert np.isnan(matrix_unc).all()


def test_outlier_rejection_fallback_matches_scalar(model_correction_inputs):
    """With outlier rejection enabled the per-timestep fallback path reproduces
    the scalar kernel on well-populated timesteps."""
    settings = _settings(
        algorithm=CorrectionAlgorithm.ODID,
        outlier_rejection={"enabled": True},
    )
    stack = _tile_fixture(model_correction_inputs["daily"], n_timesteps=5, perturb=0.15, seed=13)

    _assert_matches_oracle(stack, settings, with_unc=True, atol=1e-6)


def test_outlier_rejection_fallback_drops_sparse_cluster():
    """The fallback path drops a cluster that falls below 3 finite meters, clears
    its meters from the usage mask, and lets the surviving cluster carry the
    timestep with a finite point and band."""
    settings = _settings(
        algorithm=CorrectionAlgorithm.ODID,
        outlier_rejection={"enabled": True},
    )
    stack = _constructed_stack(n_timesteps=1, seed=14)
    # cluster 0 falls to 2 finite meters; cluster 1 survives
    stack["oCGr"][0, 0] = np.nan
    stack["mCGr"][0, 1] = np.nan

    matrix_mTrc, matrix_unc, mask = _run_matrix_kernel(stack, settings, with_unc=True)

    assert np.isfinite(matrix_mTrc[0]) and np.isfinite(matrix_unc[0])
    assert not mask[0, 0:4].any(), f"dropped cluster still marked used: {mask[0, 0:4]}"
    assert mask[0, 4:8].sum() >= 3, f"survivor marks too few meters: {mask[0, 4:8]}"


def test_outlier_rejection_fallback_drops_cluster_rejection_leaves_sparse(monkeypatch):
    """A cluster with 4 finite meters that outlier rejection cuts to 2 is dropped
    from the timestep and cleared from the usage mask; the surviving cluster alone
    carries the row, matching the row where that cluster is sparse before rejection."""

    def reject_large(x, weights=None, sigma_threshold=3, quantile=0.25, transform=None):
        keep = np.abs(x) <= 1e3

        return x[keep], np.flatnonzero(keep)

    monkeypatch.setattr(_MODEL_CORRECTION_MODULE, "remove_outliers", reject_large)
    settings = _settings(
        algorithm=CorrectionAlgorithm.ODID,
        outlier_rejection={"enabled": True},
    )
    stack = _constructed_stack(n_timesteps=1, seed=14)
    reference = _constructed_stack(n_timesteps=1, seed=14)
    stack["oCGr"][0, 0:2] += 1e6
    reference["oCGr"][0, 0:2] = np.nan

    matrix_mTrc, matrix_unc, mask = _run_matrix_kernel(stack, settings, with_unc=True)
    reference_mTrc, reference_unc, _ = _run_matrix_kernel(reference, settings, with_unc=True)

    assert not mask[0, 0:4].any(), f"rejected cluster still marked used: {mask[0, 0:4]}"
    assert mask[0, 4:8].all(), f"survivor meters not all marked used: {mask[0, 4:8]}"
    np.testing.assert_allclose(
        [matrix_mTrc[0], matrix_unc[0]], [reference_mTrc[0], reference_unc[0]], rtol=1e-12
    )


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # the percent scale overflows by design
def test_outlier_rejection_fallback_nonfinite_point_has_nan_band(monkeypatch):
    """On the fallback path a timestep whose corrected point is non-finite (a
    surviving cluster's percent scale overflows) has a NaN band, even though the
    other cluster's correction uncertainty is finite."""

    def keep_all(x, weights=None, sigma_threshold=3, quantile=0.25, transform=None):
        idx = np.arange(len(x))

        return x, idx

    monkeypatch.setattr(_MODEL_CORRECTION_MODULE, "remove_outliers", keep_all)
    settings = _settings(outlier_rejection={"enabled": True})
    stack = _constructed_stack(n_timesteps=1, seed=14)
    # mTr / mCGr overflows to inf for one cluster-0 meter
    stack["mCGr"][0, 0] = 1e-310

    matrix_mTrc, matrix_unc, _ = _run_matrix_kernel(stack, settings, with_unc=True)

    assert not np.isfinite(matrix_mTrc[0])
    assert np.isnan(matrix_unc[0])


def test_outlier_rejection_fallback_row_with_no_survivor_is_nan():
    """On the fallback path a timestep where every cluster falls below 3 finite
    meters is NaN in point and band and marks no comparison meter as used."""
    settings = _settings(
        algorithm=CorrectionAlgorithm.ODID,
        outlier_rejection={"enabled": True},
    )
    stack = _constructed_stack(n_timesteps=1, seed=14)
    stack["oCGr"][0, 0:2] = np.nan
    stack["oCGr"][0, 4:6] = np.nan

    matrix_mTrc, matrix_unc, mask = _run_matrix_kernel(stack, settings, with_unc=True)

    assert np.isnan(matrix_mTrc[0]) and np.isnan(matrix_unc[0])
    assert not mask[0].any(), f"no-survivor row marks meters used: {mask[0]}"


def test_outlier_rejection_fallback_nan_treatment_row_uses_no_meters():
    """On the per-timestep fallback path a non-finite treatment model leaves the
    row NaN and marks no comparison meter as used."""
    settings = _settings(
        algorithm=CorrectionAlgorithm.ODID,
        outlier_rejection={"enabled": True},
    )
    stack = _constructed_stack(n_timesteps=2, seed=21)
    stack["mTr"][1] = np.nan

    matrix_mTrc, _, mask = _run_matrix_kernel(stack, settings, with_unc=True)

    assert np.isfinite(matrix_mTrc[0])
    assert np.isnan(matrix_mTrc[1])
    assert not mask[1].any()


# ── float32 input ──

def test_float32_input_promoted_to_float64_math(model_correction_inputs):
    """float32 inputs are cast to float64 for the math; the result matches the
    float64-input result within the float32 input-rounding tolerance, and the
    outputs are float64."""
    settings = _settings(
        algorithm=CorrectionAlgorithm.PCTDID,
        weight_cluster_aggregation=WeightClusterAggChoice.MODEL,
    )
    stack = _tile_fixture(model_correction_inputs["daily"], n_timesteps=6, perturb=0.15, seed=15)

    mTrc_64, unc_64, _ = model_correction_matrix(
        stack["mTr"], stack["oCGr"], stack["mCGr"],
        stack["mTr_unc"], None, stack["mCGr_unc"], None,
        stack["CG_label"], stack["T_weight"], settings,
    )
    mTrc_32, unc_32, _ = model_correction_matrix(
        stack["mTr"].astype(np.float32),
        stack["oCGr"].astype(np.float32), stack["mCGr"].astype(np.float32),
        stack["mTr_unc"].astype(np.float32), None,
        stack["mCGr_unc"].astype(np.float32), None,
        stack["CG_label"], stack["T_weight"], settings,
    )

    assert mTrc_64.dtype == np.float64
    assert mTrc_32.dtype == np.float64

    populated = np.isfinite(mTrc_64)
    np.testing.assert_allclose(mTrc_32[populated], mTrc_64[populated], rtol=1e-5, atol=1e-2)


# ── validation ──

@pytest.mark.parametrize("min_cg_meters", [4, 6])
def test_fewer_than_min_cg_meters_is_hard_error(min_cg_meters):
    """Fewer than `settings.min_cg_meters` comparison meters is a hard error even
    in the degrade-friendly matrix kernel."""
    settings = _settings(algorithm=CorrectionAlgorithm.ODID, min_cg_meters=min_cg_meters)
    M = min_cg_meters - 1
    oCGr = np.ones((3, M))
    with pytest.raises(ValueError, match=f"fewer than {min_cg_meters}"):
        model_correction_matrix(
            np.ones(3), oCGr, oCGr,
            None, None, None, None,
            np.zeros(M), np.array([1.0]), settings,
        )


@pytest.mark.parametrize("min_cg_meters", [3, 5])
def test_min_cg_meters_is_accepted(min_cg_meters):
    """Exactly `settings.min_cg_meters` comparison meters in one cluster form a
    finite correction."""
    settings = _settings(algorithm=CorrectionAlgorithm.ODID, min_cg_meters=min_cg_meters)
    M = min_cg_meters
    oCGr = np.ones((3, M))

    mTrc, _, _ = model_correction_matrix(
        np.full(3, 2.0), oCGr, oCGr + 0.5,
        None, None, None, None,
        np.zeros(M), np.array([1.0]), settings,
    )

    np.testing.assert_allclose(mTrc, np.full(3, 1.5), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "argument", ["mCGr", "CG_label", "mTr_unc", "mCGr_unc", "oCGr_unc", "CGr_corr"]
)
def test_wrong_shape_array_is_error(argument):
    """An array one entry short on its last axis raises an error naming that argument."""
    settings = _settings(algorithm=CorrectionAlgorithm.ODID)
    stack = _constructed_stack(n_timesteps=3, seed=18)
    arrays = {
        "mTr": stack["mTr"],
        "oCGr": stack["oCGr"],
        "mCGr": stack["mCGr"],
        "mTr_unc": stack["mTr_unc"],
        "oCGr_unc": np.ones_like(stack["oCGr"]),
        "mCGr_unc": stack["mCGr_unc"],
        "CGr_corr": np.zeros(stack["oCGr"].shape[1]),
        "CG_label": stack["CG_label"],
        "T_weight": stack["T_weight"],
    }
    arrays[argument] = arrays[argument][..., :-1]

    with pytest.raises(ValueError, match=f"`{argument}` must (both )?have shape"):
        model_correction_matrix(**arrays, settings=settings)


def test_t_weight_length_must_match_cluster_count():
    settings = _settings(algorithm=CorrectionAlgorithm.ODID)
    stack = _constructed_stack(n_timesteps=3, seed=16)
    with pytest.raises(ValueError, match="T_weight"):
        model_correction_matrix(
            stack["mTr"], stack["oCGr"], stack["mCGr"],
            None, None, None, None,
            stack["CG_label"], np.array([1.0]), settings,
        )


@pytest.mark.parametrize(
    "outlier_rejection_enabled", [False, True], ids=["vectorized", "fallback"]
)
def test_all_zero_weight_clusters_is_error(outlier_rejection_enabled):
    """Every cluster at zero weight raises on either path."""
    settings = _settings(
        algorithm=CorrectionAlgorithm.ODID,
        outlier_rejection={"enabled": outlier_rejection_enabled},
    )
    stack = _constructed_stack(n_timesteps=3, seed=17)
    with pytest.raises(ValueError, match="zero weight"):
        model_correction_matrix(
            stack["mTr"], stack["oCGr"], stack["mCGr"],
            None, None, None, None,
            stack["CG_label"], np.array([0.0, 0.0]), settings,
        )

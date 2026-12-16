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

import pytest

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from opendsm.comparison_groups.selection.stratified_sampling.sampling import StratifiedSampler
from opendsm.comparison_groups.selection.stratified_sampling.diagnostics import t_and_ks_test



@pytest.fixture
def diagnostics_obj_2d():
    """Two-column diagnostics so scatter (which needs column pairs) is exercised."""
    rng = np.random.default_rng(0)
    df_treatment = pd.DataFrame(
        {"id": [f"t{i}" for i in range(60)], "c1": rng.uniform(0, 100, 60), "c2": rng.uniform(0, 100, 60)}
    )
    df_pool = pd.DataFrame(
        {"id": [f"p{i}" for i in range(600)], "c1": rng.uniform(0, 100, 600), "c2": rng.uniform(0, 100, 600)}
    )
    model = StratifiedSampler()
    model.add_column("c1", n_bins=3)
    model.add_column("c2", n_bins=3)
    model.fit_and_sample(
        df_treatment, df_pool, n_samples_approx=100, random_seed=1,
        min_n_sampled_to_n_treatment_ratio=0, relax_n_samples_approx_constraint=True,
    )
    diagnostics = model.diagnostics()

    return diagnostics


@pytest.fixture
def diagnostics_obj(df_treatment, df_pool, col_name):
    stratified_sampling_obj = StratifiedSampler()
    stratified_sampling_obj.add_column(col_name, n_bins=4)
    stratified_sampling_obj.fit_and_sample(
        df_treatment, df_pool, n_samples_approx=len(df_treatment), random_seed=1
    )
    diagnostics = stratified_sampling_obj.diagnostics()

    return diagnostics


def test_equivalence(diagnostics_obj):
    equivalence = diagnostics_obj.equivalence()
    assert equivalence["ks_ok"].all() == True and equivalence["t_ok"].all() == True


def test_count_bins_has_one_row_per_bin_with_the_sample_total(diagnostics_obj):
    counts = diagnostics_obj.count_bins()

    assert len(counts) == 4
    assert (counts["n_sampled"] > 0).all()
    assert counts["n_sampled"].sum() == len(diagnostics_obj.data_sample.df)


def test_equivalence_passed_summarizes_the_equivalence_table(diagnostics_obj):
    equivalence = diagnostics_obj.equivalence()

    passed = diagnostics_obj.equivalence_passed()

    assert passed == (equivalence["ks_ok"].all() and equivalence["t_ok"].all())


def test_histogram_builds_matplotlib_figure_per_column(diagnostics_obj):
    plots = diagnostics_obj.histogram()

    assert len(plots) >= 1
    assert all(isinstance(plot, Figure) for plot in plots)


def test_scatter_builds_matplotlib_figure_per_column_pair(diagnostics_obj_2d):
    plots = diagnostics_obj_2d.scatter()

    assert len(plots) == 1  # a single (c1, c2) pair
    assert isinstance(plots[0], Figure)


def test_quantile_equivalence_builds_matplotlib_figure(diagnostics_obj):
    figure = diagnostics_obj.quantile_equivalence()

    assert isinstance(figure, Figure)


def test_n_sampled_to_n_treatment_ratio_is_the_smallest_per_bin_ratio(diagnostics_obj):
    """The ratio is the smallest per-bin sampled-to-treatment count ratio and
    stays a float, so fractional thresholds compare against it correctly."""
    counts = diagnostics_obj.count_bins()
    expected = (counts["n_sampled"] / counts["n_treatment"]).min()

    ratio = diagnostics_obj.n_sampled_to_n_treatment_ratio()

    assert ratio == expected
    assert isinstance(ratio, (float, np.floating))


class TestTAndKsTest:
    """Direct tests for the t-test + KS equivalence check (only reached via
    plotting elsewhere)."""

    def test_equal_distributions_pass(self):
        """Two samples from the same distribution pass both tests (p >> thresh)."""
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, 500)
        y = rng.normal(0, 1, 500)

        result = t_and_ks_test(x, y)

        assert result["t_ok"]
        assert result["ks_ok"]
        assert 0.0 <= result["t_value"] <= 1.0
        assert 0.0 <= result["ks_value"] <= 1.0

    def test_mean_shifted_distributions_fail(self):
        """A clear mean shift fails both the t-test and the KS test."""
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, 500)
        y = rng.normal(1.0, 1, 500)

        result = t_and_ks_test(x, y)

        assert not result["t_ok"]
        assert not result["ks_ok"]

    def test_threshold_controls_verdict(self):
        """Raising the threshold can flip a borderline equal case to failing."""
        rng = np.random.default_rng(1)
        x = rng.normal(0, 1, 80)
        y = rng.normal(0.25, 1, 80)

        p_value = t_and_ks_test(x, y)["t_value"]
        lenient = t_and_ks_test(x, y, thresh=p_value / 2)["t_ok"]
        strict = t_and_ks_test(x, y, thresh=min(p_value * 2, 1.0))["t_ok"]

        assert lenient
        assert not strict


class TestEquivalenceNegative:
    """A pool disjoint from the treatment cannot be matched: equivalence fails."""

    @pytest.mark.filterwarnings("ignore:One or more sample arguments is too small")
    def test_disjoint_pool_fails_equivalence(self, col_name):
        """Sampling from a far-shifted pool yields a CG that fails equivalence.

        The pool cannot supply the treatment's bins, so the matched CG is
        under-populated and the t/KS equivalence checks reject (the expected
        small-sample warning is suppressed).
        """
        df_treatment = pd.DataFrame(
            [{"id": f"t_{x}", col_name: x} for x in np.arange(0, 10, 0.1)]
        )
        df_pool = pd.DataFrame(
            [{"id": f"p_{x}", col_name: x} for x in np.arange(100, 120, 0.05)]
        )
        model = StratifiedSampler()
        model.add_column(col_name, n_bins=4)
        model.fit_and_sample(
            df_treatment, df_pool, n_samples_approx=len(df_treatment), random_seed=1,
            min_n_sampled_to_n_treatment_ratio=0, relax_n_samples_approx_constraint=True,
        )

        assert model.diagnostics().equivalence_passed() is False

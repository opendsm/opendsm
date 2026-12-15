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

"""Ledger invariants across a selection and its corrections: every exclusion
has a row, the populations' ledgers never change, no check runs twice, and
each finding carries its severity."""

import copy
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from opendsm.comparison_groups.common import Data, Data_Settings
from opendsm.comparison_groups.common import const as _const
from opendsm.comparison_groups.common.ledger import (
    MeterCorrectionError,
    excluded_meter_ids,
    merge,
)
from opendsm.comparison_groups.population.population_data import PopulationData
from opendsm.comparison_groups.population import ComparisonPool, TreatmentGroup
from opendsm.comparison_groups.selection.random_sampling.create_comparison_groups import (
    Random_Sampling,
)
from opendsm.comparison_groups.selection.random_sampling.settings import Settings as RS_Settings
from opendsm.comparison_groups.correction.correction import correct_reporting_model
from opendsm.comparison_groups.correction.settings import CGCorrectionSettings
from opendsm.comparison_groups.selection.selection import (
    _ALGORITHM,
    ComparisonGroupMethod,
    select_comparison_group,
)
from opendsm.eemeter.common.warnings import EEMeterWarning



# Treatment: a meter corrected in full, one without reporting data, and one
# whose six baseline days fail the selection checks.
_T_OK, _T_NO_REPORTING, _T_SHORT_BASELINE = "t_ok", "t_no_reporting", "t_short_baseline"

# Pool meters, each carrying one finding; the rest are clean.
_P_SHORT_BASELINE = "p_short_baseline"
_P_NO_BASELINE = "p_no_baseline"
_P_DISQUALIFIED_MODEL = "p_disqualified_model"
_P_NO_REPORTING = "p_no_reporting"
_P_SHORT_REPORTING = "p_short_reporting"
_P_VOIDED_READ = "p_voided_read"
_P_FAILED_PREDICTION = "p_failed_prediction"
_P_SUMMER_MONDAYS_MISSING = "p_summer_mondays_missing"
_N_CLEAN_POOL = 7

# Pool meters left for the algorithm: the clean ones, the four whose findings
# arise at correction, and the one whose gap only a seasonal loadshape sees.
_N_DRAWN = _N_CLEAN_POOL + 5

_PATHS = [
    pytest.param("observed", False, id="observed-no_window"),
    pytest.param("observed", True, id="observed-window"),
    pytest.param("modeled", False, id="modeled-no_window"),
    pytest.param("modeled", True, id="modeled-window"),
]

# The severity and ``excluded`` of each finding the pipeline below triggers
# outside ``Data``, keyed by reason; test_data pins ``Data``'s own findings.
_SEVERITY_AND_EXCLUDED = {
    "no baseline data attached": ("infeasible", True),
    "baseline coverage below minimum over the group window": ("disqualified", True),
    "fitted model disqualified": ("disqualified", True),
    "outside the max_pool_size lowest seeded id hashes": ("", True),
    "pool copy excluded: meter is in the treatment group": ("", True),
    "missing reporting data": ("infeasible", True),
    "reporting coverage below minimum over the treatment meter's reporting span": (
        "disqualified",
        True,
    ),
    "model prediction failed": ("infeasible", True),
    "period totals voided below min_interval_coverage": ("advisory", False),
    "comparison-group member absent from the pool population": ("", True),
    "treatment meter absent from the treatment population": ("", True),
    "treatment meter absent from selection": ("", True),
    "fewer than 100 comparison-group meters available": ("", True),
}

_RANDOM = ComparisonGroupMethod.RANDOM_SAMPLING


def _disqualify(model):
    """Give ``model``, in place, a fitted-model disqualification."""
    model.disqualification = [
        EEMeterWarning(
            qualified_name="eemeter.model_fit_metrics",
            description="constructed disqualification",
            data=None,
        )
    ]


def _with_frame(data, edit):
    """A copy of eemeter data object ``data`` whose ``_df`` is ``edit(_df)``."""
    data = copy.deepcopy(data)
    data._df = edit(data._df)

    return data


def _with_summer_mondays_missing(frame):
    frame = frame.copy()
    index = frame.index
    frame.loc[(index.day_of_week == 0) & index.month.isin([6, 7, 8, 9]), "observed"] = np.nan

    return frame


def _with_last_read_missing(frame):
    frame = frame.copy()
    frame.loc[frame.index >= frame.index[-1] - pd.Timedelta(days=20), "observed"] = np.nan

    return frame


def _meters(comstock, serialized_models):
    """``(treatment_meters, pool_meters)``: real ComStock billing meters with their pinned
    models, each meter named for a finding altered to trigger it, except
    ``_P_FAILED_PREDICTION``, which ``_run`` disqualifies later."""
    ids = [str(meter_id) for meter_id in comstock.ids("billing")]
    names = [_T_OK, _T_NO_REPORTING, _T_SHORT_BASELINE] + [
        _P_SHORT_BASELINE,
        _P_NO_BASELINE,
        _P_DISQUALIFIED_MODEL,
        _P_NO_REPORTING,
        _P_SHORT_REPORTING,
        _P_VOIDED_READ,
        _P_FAILED_PREDICTION,
        _P_SUMMER_MONDAYS_MISSING,
    ] + [f"p_clean_{i}" for i in range(_N_CLEAN_POOL)]
    real = comstock.meters(serialized_models, "billing", ids[: len(names)])
    meters = dict(zip(names, real.values()))

    meters[_T_NO_REPORTING].pop("reporting_data")
    meters[_P_NO_REPORTING].pop("reporting_data")
    meters[_P_NO_BASELINE].pop("baseline_data")
    _disqualify(meters[_P_DISQUALIFIED_MODEL]["model"])

    for meter_id in (_T_SHORT_BASELINE, _P_SHORT_BASELINE):
        meters[meter_id]["baseline_data"] = _with_frame(
            meters[meter_id]["baseline_data"], lambda frame: frame.head(6)
        )

    meters[_P_SUMMER_MONDAYS_MISSING]["baseline_data"] = _with_frame(
        meters[_P_SUMMER_MONDAYS_MISSING]["baseline_data"], _with_summer_mondays_missing
    )
    meters[_P_SHORT_REPORTING]["reporting_data"] = _with_frame(
        meters[_P_SHORT_REPORTING]["reporting_data"], lambda frame: frame.head(40)
    )
    meters[_P_VOIDED_READ]["reporting_data"] = _with_frame(
        meters[_P_VOIDED_READ]["reporting_data"], _with_last_read_missing
    )

    treatment_meters = {meter_id: meters[meter_id] for meter_id in names[:3]}
    # _T_OK is in the pool too, so the selection has a pool copy to exclude.
    pool_meters = {meter_id: meters[meter_id] for meter_id in names[3:] + [_T_OK]}

    return treatment_meters, pool_meters


def _ids_of_first(argument):
    if isinstance(argument, pd.DataFrame) and "id" in argument.columns:
        return [str(meter_id) for meter_id in pd.unique(argument["id"])]

    if isinstance(argument, pd.DataFrame):
        return [str(meter_id) for meter_id in argument.index]

    if isinstance(argument, str):
        return [argument]

    return [str(meter_id) for meter_id in argument]


_CHECKS = {
    PopulationData: [
        "missing_baseline_ledger",
        "baseline_coverage",
        "reporting_ledger",
        "period_totals",
        "matched_period_totals",
    ],
    Data: ["_convert_timeseries_to_loadshape", "_check_loadshape", "_fill"],
}


def _spy_on_checks(monkeypatch):
    """Patch each check of ``PopulationData`` and ``Data`` to count the meters its
    first argument names; returns the ``Counter`` of ``(check, id)``."""
    seen = Counter()

    for owner, names in _CHECKS.items():
        for name in names:
            original = getattr(owner, name)

            def spy(self, first, *args, _name=name, _original=original, **kwargs):
                seen.update((_name, meter_id) for meter_id in _ids_of_first(first))

                return _original(self, first, *args, **kwargs)

            monkeypatch.setattr(owner, name, spy)

    return seen


def _capture_algorithm_input(monkeypatch):
    """Patch random sampling to record the ids of the loadshape sets it
    receives; returns ``{"treatment": ids, "pool": ids}``."""
    received = {}

    class _Recording(Random_Sampling):
        def get_comparison_group(self, treatment_data, pool_data):
            received["treatment"] = [str(meter_id) for meter_id in treatment_data.ids]
            received["pool"] = [str(meter_id) for meter_id in pool_data.ids]

            return super().get_comparison_group(treatment_data, pool_data)

    monkeypatch.setitem(_ALGORITHM, _RANDOM, _Recording)

    return received


def _guard_ledger(*args, **kwargs):
    """The ledger of a correction the guards refuse."""
    with pytest.raises(MeterCorrectionError) as raised:
        correct_reporting_model(*args, **kwargs)

    return raised.value.ledger


def _run(comstock, serialized_models, loadshape_type, explicit_window):
    """One selection and its corrections on fresh populations; the check spies cover the
    selection and the first correction."""
    treatment_meters, pool_meters = _meters(comstock, serialized_models)
    treatment = TreatmentGroup.from_fit_models(treatment_meters)
    pool = ComparisonPool.from_fit_models(pool_meters, is_electricity_data=True)
    constructed_ledgers = {"treatment": treatment.ledger.copy(), "pool": pool.ledger.copy()}

    window = None
    if explicit_window:
        indexes = [
            treatment_meters[meter_id]["baseline_data"].df.index
            for meter_id in (_T_OK, _T_NO_REPORTING)
        ]
        window = (max(index.min() for index in indexes), min(index.max() for index in indexes))

    with pytest.MonkeyPatch.context() as monkeypatch:
        selection_checks = _spy_on_checks(monkeypatch)
        received = _capture_algorithm_input(monkeypatch)
        selection = select_comparison_group(
            treatment,
            pool,
            _RANDOM,
            method_settings=RS_Settings(
                n_meters_total=_N_DRAWN, n_meters_per_treatment=None, seed=0
            ),
            loadshape_type=loadshape_type,
            baseline_window=window,
        )

    # Disqualified once the selection has predicted its baseline, so only its
    # reporting prediction fails.
    _disqualify(pool.meter(_P_FAILED_PREDICTION).model)

    with pytest.MonkeyPatch.context() as monkeypatch:
        correction_checks = _spy_on_checks(monkeypatch)
        correction_result = correct_reporting_model(selection, treatment, pool, _T_OK)

    smaller_pool = ComparisonPool.from_fit_models(
        {meter_id: entry for meter_id, entry in pool_meters.items() if meter_id != "p_clean_0"},
        is_electricity_data=True,
    )
    short_of_meters = CGCorrectionSettings(min_cg_meters=100)
    correction_ledgers = [
        correction_result.ledger,
        correct_reporting_model(selection, treatment, smaller_pool, _T_OK).ledger,
        _guard_ledger(selection, treatment, pool, _T_NO_REPORTING),
        _guard_ledger(selection, treatment, pool, _T_SHORT_BASELINE),
        _guard_ledger(selection, treatment, pool, "absent"),
        _guard_ledger(selection, treatment, pool, _T_OK, settings=short_of_meters),
    ]

    run = {
        "treatment": treatment,
        "pool": pool,
        "constructed_ledgers": constructed_ledgers,
        "selection": selection,
        "received": received,
        "selection_checks": selection_checks,
        "correction_result": correction_result,
        "correction_checks": correction_checks,
        "correction_ledgers": correction_ledgers,
    }

    return run


@pytest.fixture(scope="module")
def pipeline_run(comstock, serialized_models):
    """Factory: ``_run`` of a ``(loadshape_type, explicit_window)`` path, built once per
    module."""
    cache = {}

    def build(loadshape_type, explicit_window):
        key = (loadshape_type, explicit_window)
        if key not in cache:
            cache[key] = _run(comstock, serialized_models, loadshape_type, explicit_window)

        return cache[key]

    return build


@pytest.fixture(scope="module")
def findings_ledger(pipeline_run, comstock, serialized_models):
    """Every row of the observed path's populations, selection and corrections,
    with a seasonal selection that fills a loadshape gap and a trimmed pool's
    rows."""
    run = pipeline_run("observed", False)
    seasonal = select_comparison_group(
        run["treatment"],
        run["pool"],
        _RANDOM,
        method_settings=RS_Settings(n_meters_total=_N_DRAWN, n_meters_per_treatment=None, seed=0),
        loadshape_type="observed",
        data_settings=Data_Settings(
            time_period=_const.TimePeriod.SEASONAL_DAY_OF_WEEK, interpolate_missing=True
        ),
    )
    _, pool_meters = _meters(comstock, serialized_models)
    clean = {
        meter_id: entry for meter_id, entry in pool_meters.items() if meter_id.startswith("p_clean")
    }
    trimmed = ComparisonPool.from_fit_models(clean, max_pool_size=_N_CLEAN_POOL - 2, seed=0)

    ledger = merge(
        run["treatment"].ledger,
        run["pool"].ledger,
        run["selection"].ledger,
        seasonal.ledger,
        trimmed.ledger,
        *run["correction_ledgers"],
    )

    return ledger


@pytest.mark.parametrize("loadshape_type, explicit_window", _PATHS)
def test_every_meter_a_selection_leaves_out_has_an_excluding_selection_row(
    pipeline_run, loadshape_type, explicit_window
):
    """The meters of either population the selection's algorithm never receives
    are exactly the meters an excluding row of the selection ledger names."""
    run = pipeline_run(loadshape_type, explicit_window)
    left_out = (set(run["treatment"].ids) - set(run["received"]["treatment"])) | (
        set(run["pool"].ids) - set(run["received"]["pool"])
    )
    ledger = run["selection"].ledger

    assert sorted(excluded_meter_ids(ledger)) == sorted(left_out)
    assert set(ledger["stage"]) == {"selection"}


@pytest.mark.parametrize("loadshape_type, explicit_window", _PATHS)
def test_every_comparison_meter_a_correction_leaves_out_has_an_excluding_row(
    pipeline_run, loadshape_type, explicit_window
):
    """The comparison-group members a correction leaves out are exactly the
    meters an excluding correction row names."""
    run = pipeline_run(loadshape_type, explicit_window)
    correction_result = run["correction_result"]
    members = set(run["selection"].clusters.index)
    left_out = members - set(correction_result.cg_ids)

    assert sorted(excluded_meter_ids(correction_result.ledger)) == sorted(left_out)
    assert set(correction_result.ledger["stage"]) == {"correction"}


@pytest.mark.parametrize("loadshape_type, explicit_window", _PATHS)
def test_population_ledgers_stay_as_constructed_through_selection_and_corrections(
    pipeline_run, loadshape_type, explicit_window
):
    """A population's ledger after a selection and several corrections, refused
    ones included, equals its ledger at construction."""
    run = pipeline_run(loadshape_type, explicit_window)

    assert not run["constructed_ledgers"]["pool"].empty
    pd.testing.assert_frame_equal(
        run["treatment"].ledger, run["constructed_ledgers"]["treatment"]
    )
    pd.testing.assert_frame_equal(run["pool"].ledger, run["constructed_ledgers"]["pool"])


@pytest.mark.parametrize("loadshape_type, explicit_window", _PATHS)
def test_no_meter_has_two_rows_of_one_finding(pipeline_run, loadshape_type, explicit_window):
    """Across the populations, one selection and one correction, no meter has
    two rows sharing stage, origin, reason and detail."""
    run = pipeline_run(loadshape_type, explicit_window)
    ledger = merge(
        run["treatment"].ledger,
        run["pool"].ledger,
        run["selection"].ledger,
        run["correction_result"].ledger,
    )
    key = ["id", "stage", "origin", "reason", "detail"]

    assert ledger[ledger.duplicated(key, keep=False)].to_dict("records") == []


@pytest.mark.parametrize("stage_checks", ["selection_checks", "correction_checks"])
@pytest.mark.parametrize("loadshape_type, explicit_window", _PATHS)
def test_each_check_sees_each_meter_at_most_once_per_stage(
    pipeline_run, loadshape_type, explicit_window, stage_checks
):
    """Within one selection or one correction, each check of ``PopulationData`` and
    ``Data`` is called on each meter at most once."""
    seen = pipeline_run(loadshape_type, explicit_window)[stage_checks]

    assert seen, "no check ran"
    assert {key: count for key, count in seen.items() if count > 1} == {}


def test_each_finding_carries_its_severity(findings_ledger):
    """Every row ``Data`` did not write carries the severity and ``excluded`` its
    finding maps to, and the pipeline triggers every finding of the map."""
    pipeline_rows = findings_ledger[findings_ledger["origin"] != "data_validation"]
    marks = {
        reason: sorted(set(zip(rows["severity"], rows["excluded"])))
        for reason, rows in pipeline_rows.groupby("reason")
    }

    assert marks == {reason: [mark] for reason, mark in _SEVERITY_AND_EXCLUDED.items()}

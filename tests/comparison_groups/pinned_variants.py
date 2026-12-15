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

"""The pinned variants behind the correction and savings snapshot.

A variant is a treatment group, a comparison pool and a selection. The suite's
real-data populations are built from pinned fitted models
(``fixtures/pinned_models.json.gz``, written by ``write_models_fixture``)
with the ComStock data re-attached; the suite never fits those models. Model
fitting converges to different optima on different machines, so the correction
and savings values pinned in ``fixtures/correction_savings_snapshot.json.gz``
are only reproducible against pinned models, while prediction from a
deserialized model is deterministic.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import subprocess

import pandas as pd

from opendsm.common.test_data import load_test_data
from opendsm.comparison_groups.common.ledger import empty_ledger
from opendsm.comparison_groups.population import ComparisonPool, TreatmentGroup
from opendsm.comparison_groups.correction.correction import (
    _correction_periods_from_json,
    _correction_periods_to_json,
    _read_table,
    correct_reporting_model,
)
from opendsm.comparison_groups.savings.savings import _frame_from_payload as _read_savings_table
from opendsm.comparison_groups.savings.savings import compute_savings
from opendsm.comparison_groups.correction.settings import (
    CGCorrectionSettings,
    WeightClusterAggChoice,
)
from opendsm.comparison_groups.selection import (
    ComparisonGroupSelection,
    select_comparison_group,
)
from opendsm.eemeter.models import (
    BillingBaselineData,
    BillingModel,
    BillingReportingData,
    DailyBaselineData,
    DailyModel,
    DailyReportingData,
    HourlyBaselineData,
    HourlyModel,
    HourlyReportingData,
)



SNAPSHOT_PATH = pathlib.Path(__file__).parent / "fixtures" / "correction_savings_snapshot.json.gz"

SNAPSHOT_SCHEMA_VERSION = 2

MODELS_PATH = pathlib.Path(__file__).parent / "fixtures" / "pinned_models.json.gz"

MODELS_SCHEMA_VERSION = 2


VARIANT_NAMES = (
    "daily_cg_clustering",
    "billing_cg_clustering",
    "hourly_pool_daily_treatment",
    "daily_pool_observed_unc",
    "billing_pool_observed_unc",
    "billing_imm",
)

# Non-zero, since the correction's comparison-group correlation path runs only
# when the pool carries observed uncertainty.
OBSERVED_UNC = 1.0

PINNED_SETTINGS = CGCorrectionSettings(weight_cluster_aggregation=WeightClusterAggChoice.MODEL)

SNAPSHOT_AGGREGATIONS = ("native", "monthly")


# ── ComStock data and the pinned models ──────────────────────────────────────

# How many meters of each model frequency are pinned, the first by sorted id: enough for
# every real-data population the suite builds.
PINNED_METER_COUNTS = {"daily": 68, "billing": 46, "hourly": 8}

_MODEL_CLASSES = {"daily": DailyModel, "billing": BillingModel, "hourly": HourlyModel}

_DATA_CLASSES = {
    "daily": (DailyBaselineData, DailyReportingData),
    "billing": (BillingBaselineData, BillingReportingData),
    "hourly": (HourlyBaselineData, HourlyReportingData),
}


class ComStockData:
    """The ComStock ``(baseline, reporting)`` frame pairs per model frequency, with a
    cache of the data objects built from them, so every population shares one
    baseline and one reporting object per meter."""

    def __init__(self, daily, monthly, hourly):
        self._frames = {"daily": daily, "billing": monthly, "hourly": hourly}
        self._cache = {}

    def frames(self, model_frequency):
        return self._frames[model_frequency]

    def ids(self, model_frequency):
        df_b, _ = self._frames[model_frequency]
        ids = sorted(df_b.index.get_level_values("id").unique())

        return ids

    def _data(self, period, model_frequency, meter_id):
        key = (period, model_frequency, str(meter_id))

        if key not in self._cache:
            df_b, df_r = self._frames[model_frequency]
            baseline_cls, reporting_cls = _DATA_CLASSES[model_frequency]

            if period == "baseline":
                raw = df_b.xs(int(meter_id), level="id").reset_index()
                self._cache[key] = baseline_cls(raw, is_electricity_data=True)
            elif period == "reporting":
                raw = df_r.xs(int(meter_id), level="id").reset_index()
                self._cache[key] = reporting_cls(raw, is_electricity_data=True)
            else:
                raise ValueError(f"Unknown data period {period!r}.")

        return self._cache[key]

    def baseline(self, model_frequency, meter_id):
        return self._data("baseline", model_frequency, meter_id)

    def reporting(self, model_frequency, meter_id):
        return self._data("reporting", model_frequency, meter_id)

    def meters(
        self, serialized_models, model_frequency, ids, observed_unc=None, with_reporting=True
    ):
        """A ``from_fit_models`` meters mapping over ``ids``: the pinned models
        from ``serialized_models`` with the cached baseline data and, unless
        ``with_reporting`` is False, the cached reporting data."""
        model_cls = _MODEL_CLASSES[model_frequency]
        meters = {}

        for meter_id in ids:
            key = str(meter_id)
            entry = {
                "model": model_cls.from_json(serialized_models[model_frequency][key]),
                "baseline_data": self.baseline(model_frequency, key),
                "observed_unc": observed_unc,
            }
            if with_reporting:
                entry["reporting_data"] = self.reporting(model_frequency, key)
            meters[key] = entry

        return meters


def fit_serialized_models(comstock):
    """Fit the first ``PINNED_METER_COUNTS`` meters of each model frequency and return
    their JSON payloads by model frequency and meter id."""
    serialized_models = {}

    for model_frequency, size in PINNED_METER_COUNTS.items():
        model_cls = _MODEL_CLASSES[model_frequency]
        models = {}

        for meter_id in comstock.ids(model_frequency)[:size]:
            model = model_cls().fit(comstock.baseline(model_frequency, meter_id))
            models[str(meter_id)] = model.to_json()

        serialized_models[model_frequency] = models

    return serialized_models


def load_models_fixture():
    """The pinned models fixture: model payloads under
    ``["models"][model_frequency][meter_id]`` and each variant's selection
    payload under ``["selections"][name]``."""
    payload = json.loads(gzip.decompress(MODELS_PATH.read_bytes()))

    if payload["schema_version"] != MODELS_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported pinned models schema_version {payload['schema_version']}; "
            f"expected {MODELS_SCHEMA_VERSION}."
        )

    return payload


def _manual_clustering_selection(treatment_ids, pool_ids, cluster_of, weights, tz):
    """A hand-built clustering selection, so a test's comparison group does not
    depend on the clustering algorithm's data-driven output."""
    clusters = pd.DataFrame(
        {
            "cluster": [cluster_of[str(p)] for p in pool_ids],
            "weight": 1.0,
            "treatment": pd.NA,
        },
        index=[str(p) for p in pool_ids],
    )

    selection = ComparisonGroupSelection(
        clusters=clusters,
        treatment_weights=pd.DataFrame(weights).T,
        method="cg_clustering",
        loadshape_type="error",
        method_settings={},
        data_settings=None,
        baseline_window=None,
        ledger=empty_ledger(),
        treatment_ids=[str(t) for t in treatment_ids],
        pool_ids=[str(p) for p in pool_ids],
        tz=tz,
    )

    return selection


def _one_cluster_selection(treatment, pool):
    """A hand-built selection of one cluster holding all pool meters at equal weight."""
    cluster_of = {p: 0 for p in pool.ids}
    weights = {t: {"pct_cluster_0": 1.0} for t in treatment.ids}

    return _manual_clustering_selection(treatment.ids, pool.ids, cluster_of, weights, treatment.tz)


# ── variants ─────────────────────────────────────────────────────────────────

# Per variant: treatment and pool as (model frequency, start, stop, observed_unc) over the
# sorted meter ids, then the selection method ("one_cluster" is ``_one_cluster_selection``).
_VARIANT_SPECS = {
    "daily_cg_clustering": (("daily", 0, 8, None), ("daily", 8, 68, None), "cg_clustering"),
    "billing_cg_clustering": (
        ("billing", 0, 6, None),
        ("billing", 6, 46, None),
        "cg_clustering",
    ),
    "hourly_pool_daily_treatment": (("daily", 0, 2, None), ("hourly", 2, 8, None), "one_cluster"),
    "daily_pool_observed_unc": (
        ("daily", 0, 8, OBSERVED_UNC),
        ("daily", 8, 68, OBSERVED_UNC),
        "cg_clustering",
    ),
    "billing_pool_observed_unc": (
        ("billing", 0, 6, OBSERVED_UNC),
        ("billing", 6, 46, OBSERVED_UNC),
        "cg_clustering",
    ),
    "billing_imm": (
        ("billing", 0, 6, None),
        ("billing", 6, 46, None),
        "individual_meter_matching",
    ),
}


def variant_populations(name, comstock, serialized_models, cache):
    """The treatment and pool populations of a variant, built from the pinned models in
    ``serialized_models``. Populations with the same specification are shared through
    ``cache`` across variants, so each is predicted once."""
    treatment_spec, pool_spec, _ = _VARIANT_SPECS[name]
    treatment_key = ("treatment",) + treatment_spec
    pool_key = ("pool",) + pool_spec

    if treatment_key not in cache:
        model_frequency, start, stop, observed_unc = treatment_spec
        ids = comstock.ids(model_frequency)[start:stop]
        cache[treatment_key] = TreatmentGroup.from_fit_models(
            comstock.meters(serialized_models, model_frequency, ids, observed_unc=observed_unc)
        )

    if pool_key not in cache:
        model_frequency, start, stop, observed_unc = pool_spec
        ids = comstock.ids(model_frequency)[start:stop]
        cache[pool_key] = ComparisonPool.from_fit_models(
            comstock.meters(serialized_models, model_frequency, ids, observed_unc=observed_unc)
        )

    return cache[treatment_key], cache[pool_key]


def select_variant(name, comstock, serialized_models, cache):
    """A variant with its selection computed live, for ``write_models_fixture``."""
    treatment, pool = variant_populations(name, comstock, serialized_models, cache)
    method = _VARIANT_SPECS[name][2]

    if method == "one_cluster":
        selection = _one_cluster_selection(treatment, pool)
    else:
        selection = select_comparison_group(treatment, pool, method=method)

    variant = {"treatment": treatment, "pool": pool, "selection": selection}

    return variant


def build_variant(name, comstock, models, cache):
    """A variant from the pinned models fixture: its populations from the pinned models
    with the real ComStock data attached, and its pinned selection."""
    treatment, pool = variant_populations(name, comstock, models["models"], cache)
    selection = ComparisonGroupSelection.from_json(models["selections"][name])
    variant = {"treatment": treatment, "pool": pool, "selection": selection}

    return variant


def _git_sha():
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    return sha


def write_models_fixture(daily, monthly, hourly):
    """Fit the pinned models, select each variant's comparison group and write the pinned
    models fixture. Run as ``python tests/comparison_groups/pinned_variants.py models``;
    regenerate the correction and savings snapshot alongside whenever the fits change."""
    comstock = ComStockData(daily, monthly, hourly)
    serialized_models = fit_serialized_models(comstock)
    selections = {}
    cache = {}

    for name in VARIANT_NAMES:
        variant = select_variant(name, comstock, serialized_models, cache)
        selections[name] = variant["selection"].to_json()

    payload = {
        "schema_version": MODELS_SCHEMA_VERSION,
        "git_sha": _git_sha(),
        "models": serialized_models,
        "selections": selections,
    }
    blob = json.dumps(payload, allow_nan=False).encode("utf-8")
    MODELS_PATH.write_bytes(gzip.compress(blob, compresslevel=9, mtime=0))


# ── snapshot artifact ────────────────────────────────────────────────────────

# How a variant's values were pinned where a plain per-meter run at the
# snapshot's ``git_sha`` does not say it all.
_DAILY_FLOAT64_SOURCE = (
    "per-meter correct_reporting_model and compute_savings regenerated at git_sha, every column "
    "float64, so savings carries no float32 rounding of observed"
)
_BILLING_READ_VARIANCE_SOURCE = (
    "per-meter correct_reporting_model and compute_savings regenerated at git_sha; a month "
    "holding k of a billing read's n days takes (k / n) ** 2 of the read's savings variance"
)
_SCALAR_OBSERVED_UNC_SOURCE = (
    "per-meter correct_reporting_model and compute_savings with every treatment and pool meter "
    "carrying a scalar observed uncertainty of 1.0, for the observed_unc and savings_unc columns"
)
PINNED_FROM = {
    "daily_cg_clustering": _DAILY_FLOAT64_SOURCE,
    "billing_cg_clustering": _BILLING_READ_VARIANCE_SOURCE,
    "daily_pool_observed_unc": f"{_SCALAR_OBSERVED_UNC_SOURCE}; {_DAILY_FLOAT64_SOURCE}",
    "billing_pool_observed_unc": (
        "per-meter correct_reporting_model, a billing pool meter's scalar observed uncertainty "
        f"applied once per read; observed_unc and savings_unc from {_SCALAR_OBSERVED_UNC_SOURCE}"
    ),
    "billing_imm": _BILLING_READ_VARIANCE_SOURCE,
}


def _meter_payload(variant, meter_id):
    correction = correct_reporting_model(
        variant["selection"],
        variant["treatment"],
        variant["pool"],
        meter_id,
        settings=PINNED_SETTINGS,
    )
    savings = {
        aggregation: compute_savings(correction, aggregation=aggregation).savings.to_json(
            orient="table", double_precision=15
        )
        for aggregation in SNAPSHOT_AGGREGATIONS
    }
    payload = {
        "corrected": correction.corrected.to_json(orient="table", double_precision=15),
        "cg_meters_used": correction.cg_meters_used.to_json(orient="table", double_precision=15),
        "ledger": correction.ledger.to_json(orient="table"),
        "correction_periods": _correction_periods_to_json(correction.correction_periods),
        "savings": savings,
    }

    return payload


def correction_savings_snapshot_payload(comstock, models):
    """The snapshot payload: per variant built from the pinned ``models``, every
    treatment meter's ``correct_reporting_model`` tables under ``PINNED_SETTINGS`` and
    its ``compute_savings`` table per ``SNAPSHOT_AGGREGATIONS`` entry, each table
    as pandas ``orient="table"`` JSON. Records ``git rev-parse HEAD`` of the
    working directory as ``git_sha``."""
    cache = {}
    variants = {}

    for name in VARIANT_NAMES:
        variant = build_variant(name, comstock, models, cache)
        selection = variant["selection"]
        variant_payload = {
            "method": selection.method,
            "model_frequency": variant["treatment"].model_frequency,
            "tz": selection.tz,
            "treatment_ids": selection.treatment_ids,
            "pool_ids": selection.pool_ids,
            "meters": {
                meter_id: _meter_payload(variant, meter_id) for meter_id in selection.treatment_ids
            },
        }
        if name in PINNED_FROM:
            variant_payload["pinned_from"] = PINNED_FROM[name]
        variants[name] = variant_payload

    payload = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "git_sha": _git_sha(),
        "variant_names": list(VARIANT_NAMES),
        "variants": variants,
    }

    return payload


def write_correction_savings_snapshot(daily, monthly, hourly):
    """Run ``correct_reporting_model`` and ``compute_savings`` from the working tree
    over the pinned models fixture and write the correction and savings snapshot; no
    model is fit. Run as ``python tests/comparison_groups/pinned_variants.py snapshot``
    from the repository root."""
    models = load_models_fixture()
    payload = correction_savings_snapshot_payload(ComStockData(daily, monthly, hourly), models)
    blob = json.dumps(payload, allow_nan=False).encode("utf-8")
    SNAPSHOT_PATH.write_bytes(gzip.compress(blob, compresslevel=9, mtime=0))



def load_correction_savings_snapshot():
    """The pinned correction and savings output, per variant and treatment meter,
    with every table restored as a DataFrame (NaN preserved) and every read
    period as a ``(start, end)`` Timestamp pair; ``git_sha`` is the commit the
    snapshot was written from."""
    payload = json.loads(gzip.decompress(SNAPSHOT_PATH.read_bytes()))

    if payload["schema_version"] != SNAPSHOT_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported correction and savings snapshot schema_version "
            f"{payload['schema_version']}; expected {SNAPSHOT_SCHEMA_VERSION}."
        )

    variants = {}

    for name, variant_payload in payload["variants"].items():
        tz = variant_payload["tz"]
        meters = {}

        for meter_id, meter in variant_payload["meters"].items():
            savings = {
                aggregation: _read_savings_table(table, tz, aggregation)
                for aggregation, table in meter["savings"].items()
            }
            meters[meter_id] = {
                "corrected": _read_table(meter["corrected"], tz),
                "cg_meters_used": _read_table(meter["cg_meters_used"], tz),
                "ledger": _read_table(meter["ledger"], tz),
                "correction_periods": _correction_periods_from_json(
                    meter["correction_periods"], tz
                ),
                "savings": savings,
            }

        variants[name] = {
            "method": variant_payload["method"],
            "model_frequency": variant_payload["model_frequency"],
            "tz": tz,
            "treatment_ids": variant_payload["treatment_ids"],
            "pool_ids": variant_payload["pool_ids"],
            "meters": meters,
        }

    snapshot = {"git_sha": payload["git_sha"], "variants": variants}

    return snapshot


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", choices=("models", "snapshot"))
    writers = {"models": write_models_fixture, "snapshot": write_correction_savings_snapshot}
    writers[parser.parse_args().fixture](
        load_test_data("daily_treatment_data"),
        load_test_data("monthly_treatment_data"),
        load_test_data("hourly_treatment_data"),
    )

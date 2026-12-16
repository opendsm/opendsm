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

"""Ledger rows for the disqualification warnings eemeter puts on a meter's
baseline data and fitted model."""

from __future__ import annotations

from opendsm.comparison_groups.common.ledger import (
    append,
    distinct_details,
    empty_ledger,
    extended,
)
from opendsm.comparison_groups.population.population_data import BASELINE_TYPES



# The names eemeter's models file their own fit findings under. After an
# in-process fit, a model's disqualification list is its baseline data's list,
# so these names, and only these, mark a warning as the model's.
MODEL_WARNING_NAMES = frozenset({"eemeter.model_fit_metrics", "eemeter.model_fit"})


def model_warnings(warnings):
    return [warning for warning in warnings if warning.qualified_name in MODEL_WARNING_NAMES]


def _disqualification_ledger(warnings_by_id, origin, reason, ignore_disqualification):
    ledger = empty_ledger()

    for meter_id, warnings in warnings_by_id.items():
        for detail in distinct_details(warnings):
            ledger = append(
                ledger,
                [meter_id],
                "population",
                origin,
                reason,
                severity="disqualified",
                excluded=not ignore_disqualification,
                detail=detail,
            )

    return ledger


def baseline_disqualification_ledger(disqualification, ignore_disqualification):
    """One ``baseline_data`` row per distinct warning outside
    ``MODEL_WARNING_NAMES``, in meter order, with ids as strings.

    Args:
        disqualification: ``{id: eemeter warnings}``, each the baseline data's
            disqualification list, or the model's when no baseline data is
            attached.
        ignore_disqualification: The rows keep their meters (``excluded``
            false) rather than remove them.
    """
    warnings_by_id = {
        str(meter_id): [w for w in warnings if w.qualified_name not in MODEL_WARNING_NAMES]
        for meter_id, warnings in disqualification.items()
    }
    ledger = _disqualification_ledger(
        warnings_by_id, "baseline_data", "baseline data disqualified", ignore_disqualification
    )

    return ledger


def model_disqualification_ledger(disqualification, ignore_disqualification):
    """One ``model`` row per distinct warning in ``MODEL_WARNING_NAMES``, in
    meter order, with ids as strings.

    Args:
        disqualification: ``{id: eemeter warnings}``, each a fitted model's
            disqualification list.
        ignore_disqualification: As ``baseline_disqualification_ledger``.
    """
    warnings_by_id = {
        str(meter_id): model_warnings(warnings) for meter_id, warnings in disqualification.items()
    }
    ledger = _disqualification_ledger(
        warnings_by_id, "model", "fitted model disqualified", ignore_disqualification
    )

    return ledger


def disqualification_rows(baseline, facts, ignore_disqualification):
    """The disqualification rows a population writes at construction: the
    ``baseline_disqualification_ledger`` rows of each meter's baseline data, then the
    ``model_disqualification_ledger`` rows of each model. A meter without baseline data
    of its model's frequency uses its model's list, which holds the baseline
    data's warnings after an in-process fit.

    Args:
        baseline: ``{id: BaselineData or None}``, holding every id of ``facts``.
        facts: ``{id: ModelFacts}``.
        ignore_disqualification: As ``baseline_disqualification_ledger``.
    """
    baseline_lists = {}
    for meter_id, fact in facts.items():
        data = baseline[meter_id]
        if isinstance(data, BASELINE_TYPES.get(fact.model_frequency, ())):
            baseline_lists[meter_id] = data.disqualification
        else:
            baseline_lists[meter_id] = fact.disqualification

    model_lists = {meter_id: fact.disqualification for meter_id, fact in facts.items()}
    rows = extended(
        baseline_disqualification_ledger(baseline_lists, ignore_disqualification),
        model_disqualification_ledger(model_lists, ignore_disqualification),
    )

    return rows

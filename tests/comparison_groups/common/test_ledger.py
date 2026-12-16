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

import pandas as pd
import pytest

from opendsm.comparison_groups import MeterCorrectionError
from opendsm.comparison_groups.common.ledger import (
    append,
    empty_ledger,
    excluded_meter_ids,
    format_warning,
    merge,
    ledger_from_json,
)
from opendsm.eemeter.common.exceptions import EEMeterError
from opendsm.eemeter.common.warnings import EEMeterWarning


_EXCLUDING_FIELDS = {"severity": "disqualified", "excluded": True}


def test_empty_ledger_has_shared_columns_and_no_rows():
    ledger = empty_ledger()

    assert list(ledger.columns) == [
        "id",
        "stage",
        "origin",
        "reason",
        "detail",
        "severity",
        "excluded",
    ]
    assert len(ledger) == 0


def test_append_adds_one_row_per_id_with_str_ids_and_empty_detail_default():
    ledger = append(
        empty_ledger(),
        [101, "m2"],
        "population",
        "pool_trim",
        "trimmed",
        severity="",
        excluded=True,
    )

    assert list(ledger["id"]) == ["101", "m2"]
    assert (ledger["stage"] == "population").all()
    assert (ledger["origin"] == "pool_trim").all()
    assert (ledger["reason"] == "trimmed").all()
    assert (ledger["detail"] == "").all()


def test_append_with_no_ids_returns_ledger_unchanged():
    ledger = append(
        empty_ledger(), ["m1"], "selection", "data_validation", "r", **_EXCLUDING_FIELDS
    )

    unchanged = append(ledger, [], "selection", "data_validation", "r", **_EXCLUDING_FIELDS)

    pd.testing.assert_frame_equal(unchanged, ledger)


def test_append_to_a_non_empty_ledger_keeps_its_rows_first():
    ledger = append(
        empty_ledger(), ["m1"], "population", "pool_trim", "trimmed", **_EXCLUDING_FIELDS
    )

    extended = append(
        ledger, ["m2", "m3"], "selection", "data_validation", "r", **_EXCLUDING_FIELDS
    )

    assert list(extended["id"]) == ["m1", "m2", "m3"]
    assert list(extended["stage"]) == ["population", "selection", "selection"]
    assert list(extended.index) == [0, 1, 2]


def test_append_rejects_unknown_stage():
    with pytest.raises(ValueError, match="stage must be one of"):
        append(empty_ledger(), ["m1"], "cleaning", "model", "r", **_EXCLUDING_FIELDS)


def test_append_rejects_unknown_severity():
    with pytest.raises(ValueError, match="severity must be one of"):
        append(
            empty_ledger(), ["m1"], "selection", "model", "r", severity="fatal", excluded=True
        )


def test_excluded_meter_ids_returns_each_excluded_id_once_in_row_order():
    """Each id on a row with ``excluded`` true is returned once, in row order; an id with no
    such row is not."""
    ledger = append(empty_ledger(), ["b", "a"], "correction", "model", "r", **_EXCLUDING_FIELDS)
    ledger = append(
        ledger, ["k"], "loadshape", "data_validation", "filled", severity="advisory", excluded=False
    )
    ledger = append(ledger, ["b"], "correction", "reporting_data", "r2", **_EXCLUDING_FIELDS)

    assert excluded_meter_ids(ledger) == ["b", "a"]


def test_excluded_meter_ids_of_an_empty_ledger_is_empty():
    assert excluded_meter_ids(empty_ledger()) == []


def test_merge_orders_stages_population_selection_correction_then_id():
    correction = append(
        empty_ledger(), ["b", "a"], "correction", "correction_guard", "r-corr", **_EXCLUDING_FIELDS
    )
    population = append(
        empty_ledger(), ["z"], "population", "pool_trim", "r-pop", **_EXCLUDING_FIELDS
    )
    selection = append(
        empty_ledger(), ["m"], "selection", "treatment_fit", "r-sel", **_EXCLUDING_FIELDS
    )

    merged = merge(correction, population, selection)

    assert list(merged["stage"]) == ["population", "selection", "correction", "correction"]
    assert list(merged["id"]) == ["z", "m", "a", "b"]


def test_merge_is_stable_for_rows_sharing_stage_and_id():
    first = append(
        empty_ledger(), ["m1"], "correction", "reporting_data", "first", **_EXCLUDING_FIELDS
    )
    second = append(empty_ledger(), ["m1"], "correction", "model", "second", **_EXCLUDING_FIELDS)

    merged = merge(first, second)

    assert list(merged["reason"]) == ["first", "second"]


def test_merge_of_empty_ledgers_returns_empty_frame_with_ledger_columns():
    merged = merge(empty_ledger(), empty_ledger())

    assert list(merged.columns) == [
        "id",
        "stage",
        "origin",
        "reason",
        "detail",
        "severity",
        "excluded",
    ]
    assert merged.empty


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        pytest.param(
            "Baseline is too short.",
            "eemeter.sufficiency_criteria.too_few_days: Baseline is too short.",
            id="with_description",
        ),
        pytest.param("", "eemeter.sufficiency_criteria.too_few_days", id="without_description"),
    ],
)
def test_format_warning_gives_the_qualified_name_with_any_description(description, expected):
    warning = EEMeterWarning(
        qualified_name="eemeter.sufficiency_criteria.too_few_days",
        description=description,
        data=None,
    )

    assert format_warning(warning) == expected


@pytest.mark.parametrize(
    "ledger",
    [
        pytest.param(
            append(
                empty_ledger(),
                ["0042"],
                "selection",
                "data_validation",
                "r",
                detail="d",
                **_EXCLUDING_FIELDS,
            ),
            id="numeric_looking_id",
        ),
        pytest.param(
            append(
                empty_ledger(),
                ["m1"],
                "loadshape",
                "data_validation",
                "filled",
                severity="advisory",
                excluded=False,
            ),
            id="kept_meter_row",
        ),
        pytest.param(empty_ledger(), id="empty"),
    ],
)
def test_table_json_roundtrip_restores_the_ledger(ledger):
    """A ledger, empty, with numeric-looking ids or with a row that keeps its
    meter, survives a table-JSON round trip unchanged: ``excluded`` stays bool
    and ``severity`` str."""
    rebuilt = ledger_from_json(ledger.to_json(orient="table"))

    pd.testing.assert_frame_equal(rebuilt, ledger)


def test_meter_correction_error_is_catchable_as_an_eemeter_error():
    ledger = append(
        empty_ledger(),
        ["m1"],
        "correction",
        "correction_guard",
        "all-NaN cluster weights",
        **_EXCLUDING_FIELDS,
    )

    with pytest.raises(EEMeterError, match="cannot be corrected"):
        raise MeterCorrectionError("treatment meter m1 cannot be corrected", ledger)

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
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from opendsm.comparison_groups.common.ledger import (
    append,
    empty_ledger,
)
from opendsm.comparison_groups.common import (
    Data,
    Data_Settings,
)
from opendsm.comparison_groups.common import const as _const
from opendsm.comparison_groups.population.population import (
    ComparisonPool,
    TreatmentGroup,
    _MeterInput,
)
from opendsm.comparison_groups.selection.selection import _default_data_settings
from opendsm.eemeter.common.exceptions import DataSufficiencyError, EEMeterError
from opendsm.eemeter.common.warnings import EEMeterWarning
from opendsm.eemeter.models import (
    DailyBaselineData,
    DailyModel,
    DailyReportingData,
    HourlyReportingData,
)



def _subset(meters, n):
    keys = list(meters)[:n]
    sub = {k: meters[k] for k in keys}

    return sub


def _baseline_map(meters):
    return {meter_id: entry["baseline_data"] for meter_id, entry in meters.items()}


def _with_int_twin(meters):
    """``meters`` plus its first entry again under the int of its id, so two
    ids are equal as strings."""
    meter_id = next(iter(meters))

    return {**meters, int(meter_id): meters[meter_id]}


def _reporting_map(meters):
    return {meter_id: entry["reporting_data"] for meter_id, entry in meters.items()}


@pytest.fixture(scope="module")
def daily_meters(comstock, serialized_models):
    """Four real ComStock daily meters on pinned models, each with baseline and
    reporting data."""
    return comstock.meters(serialized_models, "daily", comstock.ids("daily")[:4])


@pytest.fixture(scope="module")
def billing_meters(comstock, serialized_models):
    """Two real ComStock billing meters on pinned models, baseline only."""
    ids = comstock.ids("billing")[:2]

    return comstock.meters(serialized_models, "billing", ids, with_reporting=False)


@pytest.fixture(scope="module")
def hourly_models_and_data(comstock, serialized_models):
    """Two real ComStock hourly meters on pinned models: baseline data and full
    plus first-half reporting data."""
    _, df_r = comstock.frames("hourly")
    ids = comstock.ids("hourly")[:2]
    meters = comstock.meters(serialized_models, "hourly", ids)
    models = {}
    baseline = {}
    full_reporting = {}
    half_reporting = {}

    for meter_id in ids:
        key = str(meter_id)
        models[key] = meters[key]["model"]
        baseline[key] = meters[key]["baseline_data"]
        full_reporting[key] = meters[key]["reporting_data"]
        raw = df_r.xs(meter_id, level="id")
        cutoff = raw.index.min() + pd.Timedelta(days=180)
        half = raw[raw.index < cutoff]
        half_reporting[key] = HourlyReportingData(half.reset_index(), is_electricity_data=True)

    bundle = {
        "models": models,
        "baseline": baseline,
        "full_reporting": full_reporting,
        "half_reporting": half_reporting,
    }

    return bundle


# -- model frequency dispatch ----------------------------------------------------


def test_model_frequency_dispatch_daily_not_billing(daily_meters):
    group = TreatmentGroup.from_fit_models(_subset(daily_meters, 2))

    assert group.model_frequency == "daily"


def test_model_frequency_dispatch_billing_not_daily(billing_meters):
    """A BillingModel, though a DailyModel subclass, resolves to billing."""
    group = TreatmentGroup.from_fit_models(billing_meters)

    assert group.model_frequency == "billing"


def _payload_meters(daily_meters, serialize):
    """One pinned daily meter whose model is a ``to_dict``/``to_json`` payload."""
    meter_id = list(daily_meters)[0]
    meters = {
        meter_id: {
            "model": getattr(daily_meters[meter_id]["model"], serialize)(),
            "baseline_data": daily_meters[meter_id]["baseline_data"],
        }
    }

    return meters


@pytest.mark.parametrize("serialize", ["to_dict", "to_json"])
def test_from_fit_models_requires_model_frequency_for_payloads(daily_meters, serialize):
    payload = _payload_meters(daily_meters, serialize)

    with pytest.raises(ValueError, match="model_frequency is required"):
        TreatmentGroup.from_fit_models(payload)


def test_from_fit_models_rejects_an_unknown_model_frequency_for_payloads(daily_meters):
    payload = _payload_meters(daily_meters, "to_dict")

    with pytest.raises(ValueError, match="model_frequency must be one of"):
        TreatmentGroup.from_fit_models(payload, model_frequency="weekly")


@pytest.mark.parametrize("serialize", ["to_dict", "to_json"])
def test_from_fit_models_builds_payloads_at_the_given_model_frequency(daily_meters, serialize):
    """A population built from model payloads at a given model frequency
    predicts what one built from the models themselves does."""
    payload = _payload_meters(daily_meters, serialize)
    source = TreatmentGroup.from_fit_models(_subset(daily_meters, 1))

    reloaded = TreatmentGroup.from_fit_models(payload, model_frequency="daily")

    assert reloaded.model_frequency == "daily"
    _assert_matrices_equal(
        reloaded.prediction_matrices("baseline"), source.prediction_matrices("baseline")
    )


@pytest.mark.parametrize(
    "model_frequency, exception, match",
    [
        ("daily", TypeError, "does not match population model frequency"),
        ("weekly", ValueError, "model_frequency must be one of"),
    ],
)
def test_from_fit_models_rejects_a_declared_model_frequency_its_models_lack(
    billing_meters, model_frequency, exception, match
):
    """Billing models declared at another known frequency raise TypeError; at an
    unknown frequency, ValueError."""
    with pytest.raises(exception, match=match):
        TreatmentGroup.from_fit_models(billing_meters, model_frequency=model_frequency)


def _with_entry(meters, **fields):
    """``meters`` with the first meter's entry updated by ``fields``."""
    meter_id = next(iter(meters))

    return {**meters, meter_id: {**meters[meter_id], **fields}}


@pytest.mark.parametrize(
    ("build", "exception", "match"),
    [
        (lambda m: TreatmentGroup.from_fit_models({}, model_frequency="daily"),
         ValueError, "at least one meter"),
        (lambda m: TreatmentGroup.from_fit_models({}),
         ValueError, "Could not resolve model_frequency"),
        (lambda m: TreatmentGroup.from_fit_models(_with_entry(m, model=object())),
         TypeError, "Unsupported model type object"),
        (lambda m: TreatmentGroup.from_fit_models(m, features={"summer_usage": 1.0}),
         TypeError, "features must be a pandas DataFrame"),
        (lambda m: TreatmentGroup.from_fit_models(
            _with_entry(m, reporting_data=next(iter(m.values()))["baseline_data"])),
         TypeError, "reporting_data must be DailyReportingData"),
        (lambda m: TreatmentGroup.from_data(_baseline_map(m), "billing"),
         TypeError, "baseline data must be BillingBaselineData"),
        (lambda m: TreatmentGroup.from_data(_baseline_map(m), "weekly"),
         ValueError, "model_frequency must be one of"),
        (lambda m: TreatmentGroup.from_fit_models(_with_int_twin(_subset(m, 2))),
         ValueError, "equal as strings"),
        (lambda m: TreatmentGroup.from_data(_baseline_map(_with_int_twin(_subset(m, 2))), "daily"),
         ValueError, "equal as strings"),
        (lambda m: ComparisonPool.from_data(_baseline_map(_with_int_twin(_subset(m, 2))), "daily"),
         ValueError, "equal as strings"),
    ],
    ids=[
        "no_meters",
        "no_meters_no_frequency",
        "unsupported_model",
        "features_not_a_frame",
        "wrong_reporting_class",
        "wrong_baseline_class",
        "data_unknown_frequency",
        "fit_models_ids_equal_as_strings",
        "treatment_data_ids_equal_as_strings",
        "pool_data_ids_equal_as_strings",
    ],
)
def test_invalid_population_input_raises(daily_meters, build, exception, match):
    with pytest.raises(exception, match=match):
        build(daily_meters)


def test_prediction_frames_rejects_an_unknown_period(daily_meters):
    group = TreatmentGroup.from_fit_models(_subset(daily_meters, 1))

    with pytest.raises(ValueError, match="period must be 'baseline' or 'reporting'"):
        group.prediction_frames("forecast")


def test_from_ndjson_rejects_an_unsupported_schema_version(daily_meters):
    lines = TreatmentGroup.from_fit_models(_subset(daily_meters, 1)).to_ndjson().splitlines()
    header = json.loads(lines[0])
    header["header"]["schema_version"] = -1
    text = "\n".join([json.dumps(header), *lines[1:]])

    with pytest.raises(ValueError, match="Unsupported schema_version -1"):
        TreatmentGroup.from_ndjson(text, baseline=_baseline_map(daily_meters))


# -- population validation ---------------------------------------------------


def test_uniform_is_electricity_data_validation_error(daily_meters):
    ids = list(daily_meters)[:2]
    flipped = copy.deepcopy(daily_meters[ids[0]]["baseline_data"])
    flipped.is_electricity_data = False
    meters = {
        ids[0]: {"model": daily_meters[ids[0]]["model"], "baseline_data": flipped},
        ids[1]: {
            "model": daily_meters[ids[1]]["model"],
            "baseline_data": daily_meters[ids[1]]["baseline_data"],
        },
    }

    with pytest.raises(ValueError, match="is_electricity_data"):
        TreatmentGroup.from_fit_models(meters, model_frequency="daily")


def _new_york_meter(comstock, daily_meters, meter_id):
    """A pinned daily meter whose baseline data is converted to New York time."""
    df_b, _ = comstock.frames("daily")
    raw = df_b.xs(int(meter_id), level="id")
    raw.index = raw.index.tz_convert("America/New_York")
    data = DailyBaselineData(raw.reset_index(), is_electricity_data=True)
    meter = {"model": daily_meters[meter_id]["model"], "baseline_data": data}

    return meter


def test_uniform_timezone_validation_error(comstock, daily_meters):
    """Meters whose fits and data sit in two timezones cannot form one population."""
    ids = list(daily_meters)[:2]
    new_york = _new_york_meter(comstock, daily_meters, ids[1])
    new_york["model"] = copy.deepcopy(new_york["model"])
    new_york["model"].baseline_timezone = new_york["baseline_data"].tz
    meters = {ids[0]: daily_meters[ids[0]], ids[1]: new_york}

    with pytest.raises(ValueError, match="share one timezone"):
        TreatmentGroup.from_fit_models(meters, model_frequency="daily")


def test_comparison_pool_trims_before_validating(comstock, daily_meters):
    """A meter the ``max_pool_size`` trim leaves out is ledgered as
    ``pool_trim`` and never validated, so its other timezone cannot fail the
    pool."""
    kept, trimmed = sorted(
        list(daily_meters)[:2],
        key=lambda meter_id: hashlib.sha256(f"0:{meter_id}".encode()).digest(),
    )
    new_york = _new_york_meter(comstock, daily_meters, trimmed)
    new_york["model"] = copy.deepcopy(new_york["model"])
    new_york["model"].baseline_timezone = new_york["baseline_data"].tz
    meters = {kept: daily_meters[kept], trimmed: new_york}

    pool = ComparisonPool.from_fit_models(meters, max_pool_size=1, seed=0)

    assert pool.ids == [kept]
    assert list(pool.ledger["id"]) == [trimmed]
    assert list(pool.ledger["origin"]) == ["pool_trim"]


def test_model_and_baseline_data_timezone_mismatch_raises(comstock, daily_meters):
    """A model fit in one timezone paired with baseline data in another raises an error naming
    the meter and both zones."""
    meter_id = list(daily_meters)[0]
    meters = {meter_id: _new_york_meter(comstock, daily_meters, meter_id)}

    with pytest.raises(ValueError, match=f"Meter {meter_id}: model timezone America/Chicago"):
        TreatmentGroup.from_fit_models(meters, model_frequency="daily")


_BASELINE_WARNING = EEMeterWarning(
    qualified_name="eemeter.sufficiency_criteria.test", description="too short", data=None
)
_MODEL_WARNING = EEMeterWarning(
    qualified_name="eemeter.model_fit_metrics", description="poor fit", data=None
)
_WARNINGS = {"model": _MODEL_WARNING, "baseline_data": _BASELINE_WARNING}


def _disqualified(meters, meter_id, *origins):
    """``meters`` with ``meter_id``'s ``origins`` (``"model"``, ``"baseline_data"``)
    replaced by copies, each disqualified by its origin's warning in
    ``_WARNINGS``. A model carries it in its serialized parameters, so it
    survives a save and reload."""
    entry = dict(meters[meter_id])

    for origin in origins:
        disqualified = copy.deepcopy(meters[meter_id][origin])

        if origin == "model":
            payload = disqualified.to_dict()
            payload["info"]["disqualification"] = [_MODEL_WARNING.json()]
            disqualified = type(disqualified).from_dict(payload)
        else:
            disqualified.disqualification = [_BASELINE_WARNING]

        entry[origin] = disqualified

    disqualified_meters = {**meters, meter_id: entry}

    return disqualified_meters


def _direct(cls, meters):
    records = {meter_id: _MeterInput(id=meter_id, **entry) for meter_id, entry in meters.items()}

    return cls(records, "daily", ignore_disqualification=True)


def _from_fit_models(cls, meters):
    return cls.from_fit_models(meters, model_frequency="daily", ignore_disqualification=True)


@pytest.mark.parametrize("cls", [TreatmentGroup, ComparisonPool])
@pytest.mark.parametrize("build", [_direct, _from_fit_models], ids=["direct", "from_fit_models"])
def test_disqualified_meter_warning_points_at_the_callers_line(daily_meters, cls, build):
    """The warning naming kept disqualified meters points at the caller's line,
    whether the population is built directly or through a classmethod."""
    meters = _disqualified(_subset(daily_meters, 2), list(daily_meters)[0], "baseline_data")

    with pytest.warns(UserWarning, match="disqualified") as record:
        build(cls, meters)

    assert record[0].filename == __file__


def _disqualification_row(meter_id, origin, excluded):
    reasons = {"model": "fitted model disqualified", "baseline_data": "baseline data disqualified"}
    warning = _WARNINGS[origin]
    row = {
        "id": meter_id,
        "stage": "population",
        "origin": origin,
        "reason": reasons[origin],
        "detail": f"{warning.qualified_name}: {warning.description}",
        "severity": "disqualified",
        "excluded": excluded,
    }

    return row


@pytest.mark.parametrize("origin", ["model", "baseline_data"])
@pytest.mark.parametrize("cls", [TreatmentGroup, ComparisonPool], ids=["treatment", "pool"])
def test_disqualified_meter_is_left_out_with_one_ledger_row(daily_meters, cls, origin):
    """Without ``ignore_disqualification`` a meter whose model or baseline data is disqualified
    is not held, and has one population-stage row whose ``origin`` says which of the two it is
    and whose ``detail`` carries the warning."""
    meter_id = list(daily_meters)[1]

    population = cls.from_fit_models(_disqualified(daily_meters, meter_id, origin))

    assert population.ids == [other for other in daily_meters if other != meter_id]
    assert population.ledger.to_dict("records") == [_disqualification_row(meter_id, origin, True)]


def test_kept_disqualified_meter_has_its_baseline_and_model_rows_not_excluded(daily_meters):
    """Under ``ignore_disqualification`` a meter whose baseline data and model
    are both disqualified is held, with one row per warning, ``excluded``
    false."""
    meter_id = list(daily_meters)[1]
    meters = _disqualified(daily_meters, meter_id, "baseline_data", "model")

    with pytest.warns(UserWarning, match="disqualified"):
        group = TreatmentGroup.from_fit_models(meters, ignore_disqualification=True)

    assert group.ids == list(daily_meters)
    assert group.ledger.to_dict("records") == [
        _disqualification_row(meter_id, "baseline_data", False),
        _disqualification_row(meter_id, "model", False),
    ]


@pytest.mark.parametrize("cls", [TreatmentGroup, ComparisonPool], ids=["treatment", "pool"])
def test_round_trips_keep_the_ledger_and_the_kept_disqualified_meters(daily_meters, cls):
    """A population holding a meter kept under ``ignore_disqualification`` has
    the same meters and ledger after any number of ``to_ndjson`` /
    ``from_ndjson`` round trips, and each reload warns of the kept meter."""
    meters = _disqualified(daily_meters, list(daily_meters)[1], "baseline_data", "model")
    with pytest.warns(UserWarning, match="disqualified"):
        population = cls.from_fit_models(meters, ignore_disqualification=True)

    baseline = _baseline_map(meters)
    with pytest.warns(UserWarning, match="disqualified"):
        once = cls.from_ndjson(population.to_ndjson(), baseline=baseline)
    with pytest.warns(UserWarning, match="disqualified"):
        reloaded = cls.from_ndjson(once.to_ndjson(), baseline=baseline)

    assert reloaded.ids == population.ids == list(daily_meters)
    assert reloaded.ignore_disqualification is True
    pd.testing.assert_frame_equal(reloaded.ledger, population.ledger)


def test_population_of_only_disqualified_meters_raises(daily_meters):
    meter_id = list(daily_meters)[0]
    meters = _disqualified(_subset(daily_meters, 1), meter_id, "model")

    with pytest.raises(ValueError, match=f"No meter remains.*{meter_id}"):
        TreatmentGroup.from_fit_models(meters)


def _without_ghi(model):
    """A copy of a pinned hourly model that does not use ghi, standing in for one
    fit with ``train_features`` omitting it. Its settings omit ghi too, so a
    JSON reload keeps it non-solar."""
    non_solar = copy.deepcopy(model)
    non_solar._ts_features = [name for name in non_solar._ts_features if name != "ghi"]
    train_features = [name for name in non_solar.settings.train_features if name != "ghi"]
    non_solar.settings = non_solar.settings.model_copy(update={"train_features": train_features})

    return non_solar


def _hourly_meters(models_and_data, reporting=None, model_of=lambda model: model):
    """The pinned hourly meters with baseline data, plus ``reporting`` (a mapping
    of id to reporting data) when given; ``model_of`` maps each model."""
    meters = {}

    for meter_id, model in models_and_data["models"].items():
        meters[meter_id] = {
            "model": model_of(model),
            "baseline_data": models_and_data["baseline"][meter_id],
        }
        if reporting is not None:
            meters[meter_id]["reporting_data"] = reporting[meter_id]

    return meters


@pytest.fixture(scope="module")
def hourly_meters(hourly_models_and_data):
    """The pinned hourly meters with baseline data only."""
    return _hourly_meters(hourly_models_and_data)


def test_solar_mix_raises_for_a_model_ignoring_its_ghi_data(hourly_models_and_data):
    """Solar is whether a model uses ghi: a model that ignores the ghi column its
    baseline data carries does not pool with models that use ghi."""
    meters = _hourly_meters(hourly_models_and_data)
    meter_id = next(iter(meters))
    meters[meter_id]["model"] = _without_ghi(meters[meter_id]["model"])

    assert "ghi" in meters[meter_id]["baseline_data"].df.columns

    with pytest.raises(ValueError, match="mixes solar"):
        TreatmentGroup.from_fit_models(meters, model_frequency="hourly")


def test_partial_reload_of_models_not_using_ghi_is_not_a_solar_mix(hourly_models_and_data):
    """Hourly meters whose models omit ghi reload as one non-solar population
    whether or not their ghi-carrying baseline data is re-attached."""
    meters = _hourly_meters(hourly_models_and_data, model_of=_without_ghi)
    payload = TreatmentGroup.from_fit_models(meters, model_frequency="hourly").to_ndjson()
    meter_id = next(iter(meters))

    reloaded = TreatmentGroup.from_ndjson(
        payload, baseline={meter_id: meters[meter_id]["baseline_data"]}
    )

    assert reloaded.ids == list(meters)


# -- predictions -------------------------------------------------------------


def _assert_matrices_equal(actual, expected):
    """Two ``prediction_matrices`` results hold the same index, ids and arrays."""
    index, ids, *arrays = actual
    expected_index, expected_ids, *expected_arrays = expected

    pd.testing.assert_index_equal(index, expected_index)
    assert ids == expected_ids
    for name, array, expected_array in zip(
        ["observed", "modeled", "modeled_unc", "observed_unc"], arrays, expected_arrays
    ):
        np.testing.assert_array_equal(array, expected_array, err_msg=name)


def test_prediction_frames_schema(daily_meters):
    """Every meter has a frame of ``observed``, ``modeled`` and ``modeled_unc``
    on a tz-aware ``datetime`` index."""
    group = TreatmentGroup.from_fit_models(daily_meters)

    frames = group.prediction_frames("baseline")

    assert list(frames) == group.ids
    for meter_id, frame in frames.items():
        assert list(frame.columns) == ["observed", "modeled", "modeled_unc"], meter_id
        assert frame.index.name == "datetime"
        assert str(frame.index.tz) == group.tz


def _reporting_observed_unc(group):
    """``{id: observed_unc at the meter's reporting rows}`` from
    ``prediction_matrices``."""
    index, ids, _, _, _, observed_unc = group.prediction_matrices("reporting")
    frames = group.prediction_frames("reporting")
    values = {
        meter_id: observed_unc[index.get_indexer(frames[meter_id].index), col]
        for col, meter_id in enumerate(ids)
    }

    return values


def test_observed_unc_reads_zero_when_no_meter_carries_it(daily_meters):
    """With no meter carrying an observed uncertainty, every meter reads 0 at
    its reporting rows: the observed values are taken as exact."""
    group = TreatmentGroup.from_fit_models(daily_meters, model_frequency="daily")

    values = _reporting_observed_unc(group)

    assert list(values) == list(daily_meters)
    for meter_id, unc in values.items():
        np.testing.assert_array_equal(unc, np.zeros(len(unc)), err_msg=meter_id)


_OBSERVED_UNC_WITHOUT_REPORTING_VALUE = {
    "none": lambda entry: None,
    "nan": lambda entry: np.nan,
    "nan_series": lambda entry: pd.Series(np.nan, index=entry["reporting_data"].df.index),
    "empty_series": lambda entry: pd.Series([], dtype=float),
    "series_outside_reporting": lambda entry: pd.Series(
        1.0, index=entry["baseline_data"].df.index
    ),
}


@pytest.mark.parametrize(
    "build_observed_unc",
    _OBSERVED_UNC_WITHOUT_REPORTING_VALUE.values(),
    ids=_OBSERVED_UNC_WITHOUT_REPORTING_VALUE,
)
def test_meter_without_a_reporting_observed_unc_beside_one_carrying_it_reads_zero(
    daily_meters, build_observed_unc
):
    """A meter whose observed uncertainty has no value at any reporting row is kept with no
    ledger row and reads 0 at each, beside a meter reading its own."""
    (with_unc, with_entry), (without_unc, without_entry) = _subset(daily_meters, 2).items()
    meters = {
        with_unc: {**with_entry, "observed_unc": 3.0},
        without_unc: {**without_entry, "observed_unc": build_observed_unc(without_entry)},
    }

    group = TreatmentGroup.from_fit_models(meters, model_frequency="daily")

    values = _reporting_observed_unc(group)
    assert group.ids == [with_unc, without_unc]
    assert group.ledger.empty
    np.testing.assert_array_equal(values[with_unc], np.full(len(values[with_unc]), 3.0))
    np.testing.assert_array_equal(values[without_unc], np.zeros(len(values[without_unc])))


def test_prediction_matrices_match_prediction_frames(daily_meters):
    group = TreatmentGroup.from_fit_models(daily_meters)
    frames = group.prediction_frames("baseline")

    index, ids, observed, modeled, modeled_unc, observed_unc = group.prediction_matrices("baseline")

    assert observed.dtype == np.float32
    assert modeled.dtype == np.float32
    assert modeled_unc.dtype == np.float32
    assert observed_unc.dtype == np.float32

    for col, meter_id in enumerate(ids):
        frame = frames[meter_id]
        rows = index.get_indexer(frame.index)
        np.testing.assert_allclose(
            observed[rows, col], frame["observed"].to_numpy(dtype=np.float32), rtol=1e-5
        )
        np.testing.assert_allclose(
            modeled[rows, col], frame["modeled"].to_numpy(dtype=np.float32), rtol=1e-5
        )
        np.testing.assert_allclose(
            modeled_unc[rows, col], frame["modeled_unc"].to_numpy(dtype=np.float32), rtol=1e-5
        )
        np.testing.assert_array_equal(observed_unc[rows, col], np.zeros(len(rows)))


def test_prediction_matrices_compare_ids_as_strings(daily_meters):
    """A meter's integer id selects the same column as its string id."""
    meters = {
        meter_id: {**entry, "observed_unc": 3.0}
        for meter_id, entry in _subset(daily_meters, 2).items()
    }
    group = TreatmentGroup.from_fit_models(meters, model_frequency="daily")

    actual = group.prediction_matrices("baseline", ids=[int(meter_id) for meter_id in group.ids])

    _assert_matrices_equal(actual, group.prediction_matrices("baseline", ids=group.ids))


def test_prediction_matrices_observed_unc_is_nan_where_a_meter_has_no_row(
    comstock, daily_meters
):
    """The observed uncertainty matrix holds each meter's values at its rows and
    is NaN at the timestamps where a meter has no row."""
    (full_id, full_entry), (short_id, short_entry) = _subset(daily_meters, 2).items()
    _, df_r = comstock.frames("daily")
    short_raw = df_r.xs(int(short_id), level="id").iloc[:300].reset_index()
    short_reporting = DailyReportingData(short_raw, is_electricity_data=True)
    group = TreatmentGroup.from_fit_models(
        {
            full_id: {**full_entry, "observed_unc": 3.0},
            short_id: {**short_entry, "reporting_data": short_reporting, "observed_unc": 3.0},
        },
        model_frequency="daily",
    )
    frames = group.prediction_frames("reporting")

    index, ids, _, _, _, observed_unc = group.prediction_matrices("reporting")

    full_rows = index.get_indexer(frames[full_id].index)
    short_rows = index.get_indexer(frames[short_id].index)
    no_rows = np.setdiff1d(np.arange(len(index)), short_rows)
    assert ids == [full_id, short_id]
    assert observed_unc.dtype == np.float32
    assert len(no_rows) > 0
    np.testing.assert_array_equal(observed_unc[full_rows, 0], np.full(len(full_rows), 3.0))
    np.testing.assert_array_equal(observed_unc[short_rows, 1], np.full(len(short_rows), 3.0))
    assert np.isnan(observed_unc[no_rows, 1]).all()


# -- reporting attach --------------------------------------------------------


@pytest.mark.slow
def test_reload_with_other_reporting_predicts_as_a_fresh_population(hourly_models_and_data):
    """A population reloaded with different reporting data predicts exactly what
    one built fresh on that data does."""
    data = hourly_models_and_data
    half = TreatmentGroup.from_fit_models(
        _hourly_meters(data, data["half_reporting"]), model_frequency="hourly"
    )
    half_index = half.prediction_matrices("reporting")[0]

    reloaded = TreatmentGroup.from_ndjson(
        half.to_ndjson(), baseline=data["baseline"], reporting=data["full_reporting"]
    )
    reloaded_predictions = reloaded.prediction_matrices("reporting")

    fresh = TreatmentGroup.from_fit_models(
        _hourly_meters(data, data["full_reporting"]), model_frequency="hourly"
    )
    fresh_predictions = fresh.prediction_matrices("reporting")

    assert len(half_index) < len(reloaded_predictions[0])
    _assert_matrices_equal(reloaded_predictions, fresh_predictions)


def _new_york_reporting(comstock, meter_id):
    """A daily meter's reporting data converted to New York time."""
    _, df_r = comstock.frames("daily")
    raw = df_r.xs(int(meter_id), level="id")
    raw.index = raw.index.tz_convert("America/New_York")
    data = DailyReportingData(raw.reset_index(), is_electricity_data=True)

    return data


def test_from_fit_models_reporting_timezone_mismatch_raises(comstock, daily_meters):
    """Reporting data in a zone other than the meter's baseline is rejected at
    construction, naming the meter and both zones."""
    meter_id = list(daily_meters)[0]
    reporting_data = _new_york_reporting(comstock, meter_id)
    meters = {meter_id: {**daily_meters[meter_id], "reporting_data": reporting_data}}

    with pytest.raises(
        ValueError, match=f"Meter {meter_id}: reporting data timezone America/New_York"
    ):
        TreatmentGroup.from_fit_models(meters, model_frequency="daily")


def test_from_ndjson_reporting_timezone_mismatch_raises(comstock, daily_meters):
    """A reload validates re-attached reporting data like any construction."""
    meters = _subset(daily_meters, 2)
    meter_id = list(meters)[0]
    reporting = {**_reporting_map(meters), meter_id: _new_york_reporting(comstock, meter_id)}
    payload = TreatmentGroup.from_fit_models(meters).to_ndjson()

    with pytest.raises(
        ValueError, match=f"Meter {meter_id}: reporting data timezone America/New_York"
    ):
        TreatmentGroup.from_ndjson(payload, baseline=_baseline_map(meters), reporting=reporting)


# -- loadshape data ----------------------------------------------------------


def _loadshape_set(group, loadshape_type, settings=None, treatment_model_frequency=None):
    """``group``'s loadshape set over every meter, from its baseline
    predictions for the modeled and error loadshape types."""
    if settings is None:
        settings = _default_data_settings(group.model_frequency)

    if treatment_model_frequency is None:
        treatment_model_frequency = group.model_frequency

    predictions = None
    if loadshape_type != "observed":
        predictions = group.prediction_frames("baseline")

    data = group._data.loadshape_set(
        group.ids, loadshape_type, settings, treatment_model_frequency, predictions
    )

    return data



def test_loadshape_set_carries_caller_data_settings(daily_meters):
    """The caller's aggregation type, interpolation, minimum data fraction, season
    and weekday/weekend reach ``Data``; the loadshape type is the one requested."""
    group = TreatmentGroup.from_fit_models(daily_meters)
    caller = Data_Settings(
        agg_type=_const.AggType.MEDIAN,
        time_period=_const.TimePeriod.SEASONAL_DAY_OF_WEEK,
        interpolate_missing=True,
        min_data_pct_required=0.6,
        season={"june": "shoulder", "september": "shoulder"},
        weekday_weekend={"friday": "weekend"},
    )

    settings = _loadshape_set(group, "modeled", caller).settings

    assert settings.agg_type == _const.AggType.MEDIAN
    assert settings.interpolate_missing is True
    assert settings.min_data_pct_required == 0.6
    assert settings.season.model_dump() == caller.season.model_dump()
    assert settings.weekday_weekend.model_dump() == caller.weekday_weekend.model_dump()
    assert settings.loadshape_type == _const.LoadshapeType.MODELED


def test_error_loadshape_guards_zero_modeled(daily_meters, patch_predicted):
    """In an error loadshape a time whose modeled value is zero is missing in both
    columns."""
    group = TreatmentGroup.from_fit_models(daily_meters)
    first = group.ids[0]
    patch_predicted(
        group.meter(first).model,
        lambda modeled: modeled.where(np.arange(len(modeled)) != 0, 0.0),
    )
    frames = []

    for meter_id, prediction in group.prediction_frames("baseline").items():
        values = prediction[["observed", "modeled"]].copy()
        if meter_id == first:
            values.iloc[0] = np.nan

        values.index = values.index.tz_localize(None)
        frames.append(values.rename_axis("datetime").reset_index().assign(id=meter_id))

    actual = _loadshape_set(group, "error")
    expected = Data.from_time_series(pd.concat(frames, ignore_index=True), settings=actual.settings)

    pd.testing.assert_frame_equal(actual.loadshape, expected.loadshape)


def test_daily_loadshape_under_billing_settings_is_on_the_billing_scale(
    daily_meters, billing_meters
):
    """A daily population's modeled loadshape under a billing treatment's settings
    is on the scale of the same meters' billing models (daily means per month)."""
    daily_group = TreatmentGroup.from_fit_models(_subset(daily_meters, 2))
    billing_group = TreatmentGroup.from_fit_models(billing_meters)

    daily = _loadshape_set(
        daily_group,
        "modeled",
        _default_data_settings("billing"),
        treatment_model_frequency="billing",
    )
    billing = _loadshape_set(billing_group, "modeled")
    ratio = (daily.loadshape / billing.loadshape).to_numpy()

    assert list(daily.loadshape.index) == list(billing.loadshape.index)
    assert np.nanmedian(ratio) == pytest.approx(1, rel=0.1)


# -- hourly loadshapes on the daily scale --------------------------------------

_LOADSHAPE_TYPES = ["observed", "modeled", "error"]

_COARSER_TREATMENT_MODEL_FREQUENCIES = ["daily", "billing"]

# The baseline year's daylight-saving days in America/Chicago.
_DAYLIGHT_SAVING_DAY_HOURS = {pd.Timestamp("2018-03-11"): 23, pd.Timestamp("2018-11-04"): 25}


@pytest.fixture(scope="module")
def hourly_predictions(hourly_meters):
    """Baseline prediction frames of the pinned hourly meters; callers copy
    before modifying."""
    return TreatmentGroup.from_fit_models(hourly_meters).prediction_frames("baseline")


def _hours(index, month, first, last):
    """Hours ``first`` to ``last`` (inclusive) of every day of ``month``."""
    return (index.month == month) & (index.hour >= first) & (index.hour <= last)


def _no_hours(index):
    return np.zeros(len(index), dtype=bool)


def _march_mornings(index):
    return _hours(index, 3, 0, 9)


def _july_afternoons(index):
    return _hours(index, 7, 12, 17)


def _may_first_days(index):
    return (index.month == 5) & (index.day <= 3)


def _group_with_predictions(hourly_meters, baseline_frames, predictions):
    """A treatment group of the pinned hourly models over ``baseline_frames`` (id
    to baseline data frame), its baseline predictions seeded with ``predictions``."""
    meters = {}

    for meter_id, entry in hourly_meters.items():
        baseline_data = copy.deepcopy(entry["baseline_data"])
        baseline_data._df = baseline_frames[meter_id]
        meters[meter_id] = {"model": entry["model"], "baseline_data": baseline_data}

    group = TreatmentGroup.from_fit_models(meters)
    group._baseline_pred.update(predictions)

    return group


def _group_with_unusable_hours(hourly_meters, hourly_predictions):
    """The pinned hourly meters' real baseline and predictions with observed
    missing in March's hours 0-5, modeled missing in November's hours 6-9 and
    July's hours 12-17 flagged as interpolated temperature; returns the group,
    its baseline frames and its predictions."""
    baseline_frames = {}
    predictions = {}

    for meter_id, entry in hourly_meters.items():
        baseline = entry["baseline_data"].df
        baseline.loc[_hours(baseline.index, 3, 0, 5), "observed"] = np.nan
        baseline.loc[_hours(baseline.index, 7, 12, 17), "interpolated_temperature"] = True
        prediction = hourly_predictions[meter_id].copy()
        prediction.loc[_hours(prediction.index, 3, 0, 5), "observed"] = np.nan
        prediction.loc[_hours(prediction.index, 11, 6, 9), "modeled"] = np.nan
        baseline_frames[meter_id] = baseline
        predictions[meter_id] = prediction

    group = _group_with_predictions(hourly_meters, baseline_frames, predictions)

    return group, baseline_frames, predictions


def _constant_load_group(hourly_meters, missing=_no_hours, flagged=_no_hours):
    """The pinned hourly models over a constant load (observed 3.0, modeled 2.0) with no
    interpolated hour, except where ``missing`` and ``flagged``, functions from an index to a
    mask of it, are true. A missing hour is NaN in both columns. A flagged hour reads 1000.0 in
    both and is flagged as interpolated temperature."""
    baseline_frames = {}
    predictions = {}

    for meter_id, entry in hourly_meters.items():
        baseline = entry["baseline_data"].df
        flag_columns = [column for column in baseline.columns if column.startswith("interpolated_")]
        baseline[flag_columns] = False
        baseline["observed"] = 3.0
        missing_hours = missing(baseline.index)
        flagged_hours = flagged(baseline.index)
        baseline.loc[missing_hours, "observed"] = np.nan
        baseline.loc[flagged_hours, "observed"] = 1000.0
        baseline.loc[flagged_hours, "interpolated_temperature"] = True
        prediction = pd.DataFrame(
            {"observed": baseline["observed"], "modeled": 2.0, "modeled_unc": 0.0}
        )
        prediction.loc[missing_hours, "modeled"] = np.nan
        prediction.loc[flagged_hours, "modeled"] = 1000.0
        baseline_frames[meter_id] = baseline
        predictions[meter_id] = prediction

    group = _group_with_predictions(hourly_meters, baseline_frames, predictions)

    return group


def _daily_scale_loadshape(group, loadshape_type, treatment_model_frequency):
    data = _loadshape_set(
        group,
        loadshape_type,
        _default_data_settings(treatment_model_frequency),
        treatment_model_frequency=treatment_model_frequency,
    )

    return data.loadshape


def _daily_by_hand(values, baseline):
    """Each local calendar day of hourly ``values``: the mean over the hours where
    every column is present and no interpolated flag of ``baseline`` is set,
    times the day's hour count."""
    flagged = baseline.filter(like="interpolated_").astype(bool).any(axis=1)
    usable = values.notna().all(axis=1) & ~flagged.reindex(values.index)
    local_day = values.index.tz_localize(None).normalize()
    means = values[usable].groupby(local_day[usable]).mean().reindex(local_day.unique())
    hours = [_DAYLIGHT_SAVING_DAY_HOURS.get(day, 24) for day in means.index]
    daily = means.mul(hours, axis=0)

    return daily


@pytest.mark.parametrize("treatment_model_frequency", _COARSER_TREATMENT_MODEL_FREQUENCIES)
@pytest.mark.parametrize(
    "loadshape_type, columns, source",
    [
        ("observed", ["observed"], "baseline"),
        ("modeled", ["modeled"], "predictions"),
        ("error", ["observed", "modeled"], "predictions"),
    ],
)
def test_hourly_loadshape_is_built_from_daily_values(
    hourly_meters, hourly_predictions, loadshape_type, columns, source, treatment_model_frequency
):
    """Under a daily or billing treatment, an hourly population's loadshape is the
    ``Data`` loadshape of its local days, each the mean of the day's usable hours
    times its hour count (23 and 25 on the daylight-saving days); an error
    loadshape's two columns use the same hours."""
    group, baseline_frames, predictions = _group_with_unusable_hours(
        hourly_meters, hourly_predictions
    )
    sources = {"baseline": baseline_frames, "predictions": predictions}
    frames = []

    for meter_id, baseline in baseline_frames.items():
        daily = _daily_by_hand(sources[source][meter_id][columns], baseline)
        frames.append(daily.rename_axis("datetime").reset_index().assign(id=meter_id))

    actual = _loadshape_set(
        group,
        loadshape_type,
        _default_data_settings(treatment_model_frequency),
        treatment_model_frequency=treatment_model_frequency,
    )
    expected = Data.from_time_series(pd.concat(frames, ignore_index=True), settings=actual.settings)

    pd.testing.assert_frame_equal(actual.loadshape, expected.loadshape)


@pytest.mark.parametrize("treatment_model_frequency", _COARSER_TREATMENT_MODEL_FREQUENCIES)
@pytest.mark.parametrize("loadshape_type", _LOADSHAPE_TYPES)
def test_missing_hours_leave_a_constant_load_loadshape_unchanged(
    hourly_meters, loadshape_type, treatment_model_frequency
):
    """Removing hours from days of constant load, the 23-hour day among them,
    leaves the loadshape of every type unchanged."""
    with_missing_hours = _constant_load_group(hourly_meters, missing=_march_mornings)
    whole = _constant_load_group(hourly_meters)

    pd.testing.assert_frame_equal(
        _daily_scale_loadshape(with_missing_hours, loadshape_type, treatment_model_frequency),
        _daily_scale_loadshape(whole, loadshape_type, treatment_model_frequency),
    )


@pytest.mark.parametrize("treatment_model_frequency", _COARSER_TREATMENT_MODEL_FREQUENCIES)
@pytest.mark.parametrize("loadshape_type", _LOADSHAPE_TYPES)
def test_interpolated_hour_counts_as_missing(
    hourly_meters, loadshape_type, treatment_model_frequency
):
    flagged = _constant_load_group(hourly_meters, flagged=_july_afternoons)
    missing = _constant_load_group(hourly_meters, missing=_july_afternoons)

    pd.testing.assert_frame_equal(
        _daily_scale_loadshape(flagged, loadshape_type, treatment_model_frequency),
        _daily_scale_loadshape(missing, loadshape_type, treatment_model_frequency),
    )


@pytest.mark.parametrize("treatment_model_frequency", _COARSER_TREATMENT_MODEL_FREQUENCIES)
@pytest.mark.parametrize("loadshape_type", _LOADSHAPE_TYPES)
def test_day_without_usable_hour_leaves_the_loadshape_unchanged(
    hourly_meters, loadshape_type, treatment_model_frequency
):
    """A day whose every hour is flagged as interpolated contributes nothing to
    the loadshape."""
    flagged = _constant_load_group(hourly_meters, flagged=_may_first_days)
    whole = _constant_load_group(hourly_meters)

    pd.testing.assert_frame_equal(
        _daily_scale_loadshape(flagged, loadshape_type, treatment_model_frequency),
        _daily_scale_loadshape(whole, loadshape_type, treatment_model_frequency),
    )


# -- serialization -----------------------------------------------------------


def test_ndjson_header_carries_no_window_fields(daily_meters):
    """A population with baseline and reporting attached serializes no coverage
    window: windows belong to selection and correction, never to the population."""
    group = TreatmentGroup.from_fit_models(daily_meters)

    header = json.loads(group.to_ndjson().splitlines()[0])["header"]

    window_keys = [key for key in header if "window" in key]
    assert window_keys == [], f"header carries window fields {window_keys}"


def test_ndjson_roundtrip_reattaches_data_and_preserves_tz(daily_meters):
    """The payload holds one line per meter after the header, and a reload keeps
    the frequency, timezone, ids and observed uncertainty and predicts both
    periods exactly as the saved population does."""
    meters = {}
    for meter_id, entry in daily_meters.items():
        meters[meter_id] = {**entry, "observed_unc": 1.5}
    group = TreatmentGroup.from_fit_models(meters, model_frequency="daily")

    text = group.to_ndjson()
    reloaded = TreatmentGroup.from_ndjson(
        text,
        baseline=_baseline_map(daily_meters),
        reporting=_reporting_map(daily_meters),
    )

    assert len(text.splitlines()) == len(group.ids) + 1
    assert reloaded.model_frequency == "daily"
    assert reloaded.tz == group.tz
    assert reloaded.ids == group.ids
    reloaded_predictions = reloaded.prediction_matrices("reporting")
    _, _, _, modeled, _, observed_unc = reloaded_predictions
    assert (observed_unc[np.isfinite(modeled)] == 1.5).all()
    _assert_matrices_equal(reloaded_predictions, group.prediction_matrices("reporting"))
    _assert_matrices_equal(
        reloaded.prediction_matrices("baseline"), group.prediction_matrices("baseline")
    )


def test_observed_unc_series_roundtrip_preserves_index_tz(daily_meters):
    meter_id = list(daily_meters)[0]
    baseline_data = daily_meters[meter_id]["baseline_data"]
    index = baseline_data.df.index
    # values with more than 10 significant decimal places
    unc = pd.Series(np.arange(1, len(index) + 1) * 1.234567890123e-05, index=index)
    group = TreatmentGroup.from_fit_models(
        {
            meter_id: {
                "model": daily_meters[meter_id]["model"],
                "baseline_data": baseline_data,
                "observed_unc": unc,
            }
        },
        model_frequency="daily",
    )

    reloaded = TreatmentGroup.from_ndjson(group.to_ndjson(), baseline={meter_id: baseline_data})
    restored = reloaded._data.observed_unc[meter_id]

    assert isinstance(restored, pd.Series)
    assert str(restored.index.tz) == group.tz
    np.testing.assert_allclose(restored.reindex(index).to_numpy(), unc.to_numpy(), rtol=1e-9)


def test_all_nan_observed_unc_series_is_written_as_none(daily_meters):
    """An all-NaN observed uncertainty Series, even on an index unlike the
    baseline's, is written as none."""
    meter_id, entry = next(iter(_subset(daily_meters, 1).items()))
    unc = pd.Series(np.nan, index=range(3))
    group = TreatmentGroup.from_fit_models({meter_id: {**entry, "observed_unc": unc}})

    record = json.loads(group.to_ndjson().splitlines()[1])

    assert record["observed_unc"] is None


def test_from_ndjson_rejects_role_mismatch(daily_meters):
    pool_payload = ComparisonPool.from_fit_models(daily_meters).to_ndjson()

    with pytest.raises(ValueError, match="role"):
        TreatmentGroup.from_ndjson(pool_payload, baseline=_baseline_map(daily_meters))


# -- reload without baseline -------------------------------------------------


def test_reload_without_baseline_predicts_reporting_as_with_it(daily_meters):
    """A reload with reporting data only keeps the payload's timezone and
    ``is_electricity_data`` and predicts the reporting period exactly as the
    full population does."""
    group = TreatmentGroup.from_fit_models(daily_meters)

    reloaded = TreatmentGroup.from_ndjson(
        group.to_ndjson(), reporting=_reporting_map(daily_meters)
    )

    assert (reloaded.tz, reloaded.is_electricity_data) == (group.tz, group.is_electricity_data)
    _assert_matrices_equal(
        reloaded.prediction_matrices("reporting"), group.prediction_matrices("reporting")
    )


def test_reload_without_baseline_refuses_baseline_predictions(daily_meters):
    """Baseline predictions need the baseline data a reload may omit, and say
    so rather than failing on a missing frame."""
    group = TreatmentGroup.from_fit_models(daily_meters)
    reloaded = TreatmentGroup.from_ndjson(group.to_ndjson())

    with pytest.raises(ValueError, match="no baseline data attached"):
        reloaded.prediction_frames("baseline")


def test_from_fit_models_requires_baseline(daily_meters):
    """Only a reload may omit baseline data."""
    meter_id = next(iter(daily_meters))
    meters = {meter_id: {"model": daily_meters[meter_id]["model"]}}

    with pytest.raises(ValueError, match=f"Meter {meter_id}: baseline_data is required"):
        TreatmentGroup.from_fit_models(meters)


def test_reserialize_after_reload_without_baseline_is_lossless(daily_meters):
    """Models, header, ledger and observed uncertainty survive a reload without
    baseline data unchanged, and the features given to the reload are kept."""
    meters = {}
    for meter_id, entry in daily_meters.items():
        index = entry["baseline_data"].df.index
        unc = pd.Series(np.arange(len(index), dtype=float), index=index)
        meters[meter_id] = {**entry, "observed_unc": unc}
    features = pd.DataFrame({"area": np.arange(len(meters), dtype=float)}, index=list(meters))
    pool = ComparisonPool.from_fit_models(meters, features=features, max_pool_size=3, seed=42)
    payload = pool.to_ndjson()

    reloaded = ComparisonPool.from_ndjson(payload, features=pool.features)

    assert reloaded.to_ndjson() == payload
    pd.testing.assert_frame_equal(reloaded.features, pool.features)


# -- comparison pool trim ----------------------------------------------------


def test_comparison_pool_trim_records_excluded(daily_meters):
    pool = ComparisonPool.from_fit_models(daily_meters, max_pool_size=2, seed=42)

    assert len(pool) == 2
    assert len(pool.ledger) == len(daily_meters) - 2
    assert set(pool.ledger["id"]).isdisjoint(pool.ids)
    assert (pool.ledger["stage"] == "population").all()
    assert (pool.ledger["origin"] == "pool_trim").all()
    assert (
        pool.ledger["reason"] == "outside the max_pool_size lowest seeded id hashes"
    ).all()


def test_comparison_pool_trim_keeps_the_lowest_seeded_sha256_ids(daily_meters):
    """For seed 42 the pool keeps the two ids with the smallest SHA-256 of
    ``"42:<id>"``, a ranking that is the same in every process."""
    ranked = sorted(
        daily_meters, key=lambda meter_id: hashlib.sha256(f"42:{meter_id}".encode()).digest()
    )

    pool = ComparisonPool.from_fit_models(daily_meters, max_pool_size=2, seed=42)

    assert set(pool.ids) == set(ranked[:2])
    assert set(pool.ledger["id"]) == set(ranked[2:])


def test_comparison_pool_trim_ignores_input_order(daily_meters):
    """The kept meters depend on the seed, not the input order, and ``ids``
    keeps the input order."""
    forward = ComparisonPool.from_fit_models(daily_meters, max_pool_size=2, seed=7)
    reversed_meters = dict(reversed(list(daily_meters.items())))

    backward = ComparisonPool.from_fit_models(reversed_meters, max_pool_size=2, seed=7)

    assert backward.ids == list(reversed(forward.ids))


def test_comparison_pool_omitted_cap_keeps_every_meter(daily_meters):
    pool = ComparisonPool.from_fit_models(daily_meters)

    assert pool.ids == list(daily_meters)


def test_meter_takes_an_int_id_and_gives_none_for_an_unknown_one(daily_meters):
    group = TreatmentGroup.from_fit_models(daily_meters)
    meter_id = next(iter(daily_meters))

    assert group.meter(int(meter_id)).model is daily_meters[meter_id]["model"]
    assert group.meter("not-a-meter") is None


def test_from_fit_models_rejects_baseline_data_of_another_frequency(billing_meters, daily_meters):
    meter_id = next(iter(billing_meters))
    daily_baseline = next(iter(daily_meters.values()))["baseline_data"]
    model = billing_meters[meter_id]["model"]
    meters = {meter_id: {"model": model, "baseline_data": daily_baseline}}

    with pytest.raises(TypeError, match=f"Meter {meter_id}: baseline_data must be"):
        TreatmentGroup.from_fit_models(meters)


def test_comparison_pool_cap_none_keeps_every_meter(daily_meters):
    pool = ComparisonPool.from_fit_models(daily_meters, max_pool_size=None)

    assert pool.ids == list(daily_meters)
    assert pool.ledger.empty
    assert pool.max_pool_size is None


def test_reload_restores_the_saved_meters_ledger_cap_and_seed(daily_meters):
    """A reload of a trimmed pool keeps every saved meter, the recorded trim
    rows, the cap and the seed."""
    pool = ComparisonPool.from_fit_models(daily_meters, max_pool_size=3, seed=5)
    payload = pool.to_ndjson()

    reloaded = ComparisonPool.from_ndjson(payload)

    assert reloaded.ids == pool.ids
    assert not reloaded.ledger.empty
    pd.testing.assert_frame_equal(reloaded.ledger, pool.ledger)
    assert (reloaded.max_pool_size, reloaded.seed) == (3, 5)


@pytest.mark.parametrize(
    "seed, saved_seed", [(np.int64(5), 5), (None, None), ("a", "a"), (("a", 5), "('a', 5)")]
)
def test_reload_seed_ranks_the_pool_as_the_given_seed_did(daily_meters, seed, saved_seed):
    """A pool trimmed with any seed and a numpy integer cap is written, and the
    cap and seed it reloads with keep the same meters."""
    pool = ComparisonPool.from_fit_models(daily_meters, max_pool_size=np.int64(3), seed=seed)

    reloaded = ComparisonPool.from_ndjson(pool.to_ndjson())
    again = ComparisonPool.from_fit_models(
        daily_meters, max_pool_size=reloaded.max_pool_size, seed=reloaded.seed
    )

    assert (reloaded.max_pool_size, reloaded.seed) == (3, saved_seed)
    assert again.ids == pool.ids


def test_constructor_ledger_precedes_the_trim_rows(daily_meters):
    """A ledger given to the constructor is kept, with the pool's trim rows
    appended after it."""
    prior = append(
        empty_ledger(),
        ["m0"],
        "population",
        "baseline_data",
        "too short",
        severity="infeasible",
        excluded=True,
    )

    pool = ComparisonPool.from_fit_models(daily_meters, ledger=prior, max_pool_size=2, seed=0)

    assert list(pool.ledger["origin"]) == ["baseline_data", "pool_trim", "pool_trim"]
    assert pool.ledger["id"].iloc[0] == "m0"


# -- from_data serial fit ----------------------------------------------------


def test_from_data_leaves_a_disqualified_baseline_out_unfitted(comstock, daily_meters, monkeypatch):
    """A meter whose baseline is too short to pass sufficiency is not fitted,
    has ``baseline_data`` rows carrying the verbatim eemeter qualified names,
    and its reporting is dropped with it, while the other meters fit and carry
    the reporting passed to ``from_data``."""
    df_b, _ = comstock.frames("daily")
    short_id = str(comstock.ids("daily")[4])
    short = df_b.xs(int(short_id), level="id").iloc[:60].reset_index()
    meters = {
        **_subset(daily_meters, 2),
        short_id: {
            "baseline_data": DailyBaselineData(short, is_electricity_data=True),
            "reporting_data": comstock.reporting("daily", short_id),
        },
    }
    baseline = _baseline_map(meters)
    reporting = _reporting_map(meters)
    fitted = _pinned_fit(monkeypatch, meters)

    group = TreatmentGroup.from_data(baseline, "daily", reporting=reporting)

    assert fitted == group.ids == list(daily_meters)[:2]
    rows = group.ledger[group.ledger["id"] == short_id]
    assert set(rows["origin"]) == {"baseline_data"}
    assert set(rows["reason"]) == {"baseline data disqualified"}
    assert rows["detail"].str.startswith("eemeter.sufficiency_criteria").all()

    for meter_id in group.ids:
        assert group._data.reporting_data(meter_id) is reporting[meter_id]
    assert list(group.prediction_frames("reporting")) == group.ids


def _fit_sharing_disqualification(monkeypatch, meters, fit_warnings):
    """Replace ``DailyModel.fit`` as eemeter's fit treats warning lists, without
    fitting: refuse disqualified baseline data unless ``ignore_disqualification``,
    copy the meter's pinned model, take the baseline data's disqualification
    list as the model's own, and append the meter's ``fit_warnings`` to it."""
    by_baseline = {id(entry["baseline_data"]): meter_id for meter_id, entry in meters.items()}

    def fit(self, baseline_data, ignore_disqualification=False):
        if baseline_data.disqualification and not ignore_disqualification:
            raise DataSufficiencyError("Can't fit model on disqualified baseline data")

        meter_id = by_baseline[id(baseline_data)]
        vars(self).update(vars(meters[meter_id]["model"]))
        self.disqualification = baseline_data.disqualification
        self.disqualification.extend(fit_warnings.get(meter_id, []))

        return self

    monkeypatch.setattr(DailyModel, "fit", fit)


def _with_own_baselines(meters):
    """``meters`` with each baseline data replaced by a copy, so a fit can
    append to its disqualification list."""
    copied = {
        meter_id: {**entry, "baseline_data": copy.deepcopy(entry["baseline_data"])}
        for meter_id, entry in meters.items()
    }

    return copied


def test_from_data_on_baselines_fitted_before_writes_the_rows_of_fresh_ones(
    daily_meters, monkeypatch
):
    """Baseline data holding an earlier fit's warnings gives ``from_data`` the
    same ledger as fresh baseline data."""
    meters = _with_own_baselines(_subset(daily_meters, 2))
    meter_id = next(iter(meters))
    _fit_sharing_disqualification(monkeypatch, meters, {meter_id: [_MODEL_WARNING]})

    fresh = TreatmentGroup.from_data(_baseline_map(meters), "daily")
    refit = TreatmentGroup.from_data(_baseline_map(meters), "daily")

    assert list(fresh.ledger["origin"]) == ["model"]
    pd.testing.assert_frame_equal(refit.ledger, fresh.ledger)


def test_disqualified_baseline_writes_the_same_rows_on_every_path(daily_meters, monkeypatch):
    """A meter kept by ``ignore_disqualification`` whose fit adds a model warning
    to its disqualified baseline has one ledger row per warning, origin by
    namespace, alike from ``from_data`` and from ``from_fit_models`` on the
    in-process model (sharing the baseline data's list) or on a copy of it, as
    a reloaded model holds."""
    meters = _with_own_baselines(_subset(daily_meters, 2))
    meter_id = next(iter(meters))
    meters[meter_id]["baseline_data"].disqualification = [_BASELINE_WARNING]
    _fit_sharing_disqualification(monkeypatch, meters, {meter_id: [_MODEL_WARNING]})

    with pytest.warns(UserWarning, match="disqualified"):
        from_data = TreatmentGroup.from_data(
            _baseline_map(meters), "daily", ignore_disqualification=True
        )
    in_process = {
        other: {"model": from_data.meter(other).model, "baseline_data": entry["baseline_data"]}
        for other, entry in meters.items()
    }
    copied = {
        other: {**entry, "model": copy.deepcopy(entry["model"])}
        for other, entry in in_process.items()
    }
    with pytest.warns(UserWarning, match="disqualified"):
        from_in_process = TreatmentGroup.from_fit_models(in_process, ignore_disqualification=True)
    with pytest.warns(UserWarning, match="disqualified"):
        from_copies = TreatmentGroup.from_fit_models(copied, ignore_disqualification=True)

    assert list(from_data.ledger["origin"]) == ["baseline_data", "model"]
    pd.testing.assert_frame_equal(from_in_process.ledger, from_data.ledger)
    pd.testing.assert_frame_equal(from_copies.ledger, from_data.ledger)


def _pinned_fit(monkeypatch, meters, fail=(), passthrough=()):
    """Replace ``DailyModel.fit`` with a copy of each meter's pinned model,
    disqualification included, so ``from_data`` runs without fitting. Meters
    in ``fail`` raise ``DataSufficiencyError`` and meters in ``passthrough``
    take the real fit. Returns the list of ids ``fit`` is called on, failing
    ones included, which grows in call order."""
    by_baseline = {id(entry["baseline_data"]): meter_id for meter_id, entry in meters.items()}
    real_fit = DailyModel.fit
    fitted = []

    def fit(self, baseline_data, ignore_disqualification=False):
        meter_id = by_baseline[id(baseline_data)]
        fitted.append(meter_id)
        if meter_id in passthrough:
            return real_fit(self, baseline_data, ignore_disqualification=ignore_disqualification)

        if meter_id in fail:
            raise DataSufficiencyError("baseline too short")

        vars(self).update(vars(meters[meter_id]["model"]))

        return self

    monkeypatch.setattr(DailyModel, "fit", fit)

    return fitted


def test_from_data_raises_when_every_meter_fails_to_fit(daily_meters, monkeypatch):
    _pinned_fit(monkeypatch, daily_meters, fail=set(daily_meters))

    with pytest.raises(ValueError, match="All meters failed to fit"):
        TreatmentGroup.from_data(_baseline_map(daily_meters), "daily")


@pytest.mark.parametrize("exception", [ValueError, np.linalg.LinAlgError, EEMeterError])
def test_from_data_excludes_a_meter_whose_fit_raises_and_keeps_the_rest(
    daily_meters, monkeypatch, exception
):
    """A fit that raises an eemeter error or a ``ValueError`` excludes its meter with one
    ``model`` row carrying the message, and the other meters are fitted."""
    failing_id, *kept_ids = daily_meters
    _pinned_fit(monkeypatch, daily_meters)
    pinned_fit = DailyModel.fit

    def fit(self, baseline_data, **kwargs):
        if baseline_data is daily_meters[failing_id]["baseline_data"]:
            raise exception("no solution")

        return pinned_fit(self, baseline_data, **kwargs)

    monkeypatch.setattr(DailyModel, "fit", fit)

    group = TreatmentGroup.from_data(_baseline_map(daily_meters), "daily")

    assert group.ids == kept_ids
    assert group.ledger.to_dict("records") == [
        {
            "id": failing_id,
            "stage": "population",
            "origin": "model",
            "reason": "model fit failed",
            "detail": "no solution",
            "severity": "infeasible",
            "excluded": True,
        }
    ]


@pytest.mark.parametrize("cls", [TreatmentGroup, ComparisonPool])
def test_from_data_without_meters_raises(cls):
    with pytest.raises(ValueError, match="must contain at least one meter"):
        cls.from_data({}, "daily")


@pytest.mark.parametrize("cls", [TreatmentGroup, ComparisonPool])
def test_from_data_unknown_reporting_id_raises_before_fitting(daily_meters, monkeypatch, cls):
    fitted = _pinned_fit(monkeypatch, daily_meters)
    stray = next(iter(daily_meters.values()))["reporting_data"]

    with pytest.raises(KeyError, match="not in baseline: \\['does-not-exist'\\]"):
        cls.from_data(_baseline_map(daily_meters), "daily", reporting={"does-not-exist": stray})

    assert fitted == []


def test_from_data_reporting_timezone_mismatch_raises(comstock, daily_meters, monkeypatch):
    _pinned_fit(monkeypatch, daily_meters)
    meter_id = list(daily_meters)[0]
    reporting = {meter_id: _new_york_reporting(comstock, meter_id)}

    with pytest.raises(
        ValueError, match=f"Meter {meter_id}: reporting data timezone America/New_York"
    ):
        TreatmentGroup.from_data(_baseline_map(daily_meters), "daily", reporting=reporting)


@pytest.mark.slow
def test_from_data_leaves_out_a_poorly_fit_meter(comstock, daily_meters, monkeypatch):
    """A meter whose fit is disqualified for poor fit is not held, and has one
    population-stage ``model`` row carrying the fit warning."""
    df_b, _ = comstock.frames("daily")
    clean_id, noisy_id = list(daily_meters)[:2]
    noisy = df_b.xs(int(noisy_id), level="id").reset_index()
    # lognormal load of log-scale 2 puts CVRMSE far above the threshold at any optimum
    noisy["observed"] = np.random.default_rng(0).lognormal(0.0, 2.0, len(noisy))
    meters = {
        clean_id: daily_meters[clean_id],
        # built here, because the real fit appends its warning to the data's own list
        noisy_id: {"baseline_data": DailyBaselineData(noisy, is_electricity_data=True)},
    }
    _pinned_fit(monkeypatch, meters, passthrough={noisy_id})

    group = TreatmentGroup.from_data(_baseline_map(meters), "daily")

    assert group.ids == [clean_id]
    assert len(group.ledger) == 1
    row = group.ledger.iloc[0]
    assert (row["id"], row["stage"], row["origin"], row["reason"]) == (
        noisy_id,
        "population",
        "model",
        "fitted model disqualified",
    )
    assert "eemeter.model_fit_metrics" in row["detail"]


@pytest.mark.parametrize("max_pool_size, n_fit", [(2, 2), (4, 4), (10, 4)])
def test_pool_from_data_fits_only_the_kept_meters(daily_meters, monkeypatch, max_pool_size, n_fit):
    """``from_data`` fits ``min(max_pool_size, len(baseline))`` meters, the ones
    the pool keeps, and ledgers the rest as ``pool_trim`` without fitting them."""
    fitted = _pinned_fit(monkeypatch, daily_meters)

    pool = ComparisonPool.from_data(
        _baseline_map(daily_meters), "daily", max_pool_size=max_pool_size, seed=0
    )

    assert len(fitted) == n_fit, f"fit {fitted}, expected {n_fit} fits"
    assert fitted == pool.ids
    assert sorted(pool.ledger["id"]) == sorted(set(daily_meters) - set(fitted))
    assert (pool.ledger["origin"] == "pool_trim").all()


def test_pool_from_data_keeps_the_ids_from_fit_models_keeps(daily_meters, monkeypatch):
    _pinned_fit(monkeypatch, daily_meters)
    reference = ComparisonPool.from_fit_models(daily_meters, max_pool_size=2, seed=3)

    pool = ComparisonPool.from_data(
        _baseline_map(daily_meters), "daily", max_pool_size=2, seed=3
    )

    assert pool.ids == reference.ids
    pd.testing.assert_frame_equal(pool.ledger, reference.ledger)


def test_pool_from_data_does_not_replace_a_kept_meter_failing_to_fit(daily_meters, monkeypatch):
    """A kept meter that fails to fit is ledgered and not replaced by a trimmed
    one, so the pool ends below the cap."""
    kept = ComparisonPool.from_fit_models(daily_meters, max_pool_size=2, seed=0).ids
    fitted = _pinned_fit(monkeypatch, daily_meters, fail={kept[0]})

    pool = ComparisonPool.from_data(_baseline_map(daily_meters), "daily", max_pool_size=2, seed=0)

    assert fitted == kept
    assert pool.ids == kept[1:]
    origins = pool.ledger.set_index("id")["origin"]
    assert origins[kept[0]] == "baseline_data"
    assert sorted(origins[origins == "pool_trim"].index) == sorted(set(daily_meters) - set(kept))


def test_pool_leaves_out_a_kept_disqualified_meter_alike_by_both_builders(
    daily_meters, monkeypatch
):
    """The trim ranks every given meter, and a kept meter that is disqualified
    is left out and not replaced, by ``from_data`` and ``from_fit_models``
    alike."""
    kept = ComparisonPool.from_fit_models(daily_meters, max_pool_size=2, seed=0).ids
    meters = _disqualified(daily_meters, kept[0], "model")
    _pinned_fit(monkeypatch, meters)

    from_data = ComparisonPool.from_data(_baseline_map(meters), "daily", max_pool_size=2, seed=0)
    from_fit_models = ComparisonPool.from_fit_models(meters, max_pool_size=2, seed=0)

    assert from_data.ids == from_fit_models.ids == kept[1:]
    pd.testing.assert_frame_equal(from_data.ledger, from_fit_models.ledger)


def test_pool_from_data_omitted_cap_fits_every_meter(daily_meters, monkeypatch):
    fitted = _pinned_fit(monkeypatch, daily_meters)

    ComparisonPool.from_data(_baseline_map(daily_meters), "daily")

    assert fitted == list(daily_meters)


def test_pool_from_data_drops_reporting_of_trimmed_meters(daily_meters, monkeypatch):
    """Reporting for a trimmed meter is dropped with it rather than raising as
    an id outside ``baseline``."""
    _pinned_fit(monkeypatch, daily_meters)

    pool = ComparisonPool.from_data(
        _baseline_map(daily_meters),
        "daily",
        max_pool_size=2,
        seed=0,
        reporting=_reporting_map(daily_meters),
    )

    for meter_id in pool.ids:
        assert pool._data.reporting_data(meter_id) is daily_meters[meter_id]["reporting_data"]


def test_from_data_of_only_disqualified_baselines_raises(_comstock_daily_all):
    df_b, _ = _comstock_daily_all
    meter_id = sorted(df_b.index.get_level_values("id").unique())[0]
    short = df_b.xs(meter_id, level="id").iloc[:60]
    baseline = {str(meter_id): DailyBaselineData(short.reset_index(), is_electricity_data=True)}

    with pytest.raises(ValueError, match=f"No meter remains.*{meter_id}"):
        TreatmentGroup.from_data(baseline, "daily")

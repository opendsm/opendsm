#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import hashlib
import json
import os
import sys
import warnings
from io import StringIO

import numpy as np
import pandas as pd

from opendsm.comparison_groups.common.ledger import (
    append,
    distinct_details,
    empty_ledger,
    extended,
    kept_ids,
    ledger_from_json,
)
from opendsm.comparison_groups.population.disqualification import (
    baseline_disqualification_ledger,
    disqualification_rows,
    model_disqualification_ledger,
    model_warnings,
)
from opendsm.comparison_groups.population.population_data import (
    BASELINE_TYPES,
    PopulationData,
    ModelFacts,
)
from opendsm.eemeter.common.exceptions import DataSufficiencyError, EEMeterError
from opendsm.eemeter.models import (
    BillingModel,
    DailyModel,
    HourlyModel,
)



SCHEMA_VERSION = 1

_DEFAULT_MAX_POOL_SIZE = 10000

_MODEL_CLASSES = {
    model_cls.model_frequency.value: model_cls
    for model_cls in (HourlyModel, DailyModel, BillingModel)
}

# comparison_groups/, so a caller in any of its folders is skipped
_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep


def _user_stacklevel():
    frame = sys._getframe(1)
    level = 1

    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(_PACKAGE_DIR):
        frame = frame.f_back
        level += 1

    return level


def _model_frequency_of_model(model) -> str:
    # Exact type match, because BillingModel subclasses DailyModel.
    for frequency, model_cls in _MODEL_CLASSES.items():
        if type(model) is model_cls:
            return frequency

    raise TypeError(
        f"Unsupported model type {type(model).__name__}; "
        f"expected one of {[cls.__name__ for cls in _MODEL_CLASSES.values()]}"
    )


def _model_facts(model):
    facts = ModelFacts(
        model_frequency=_model_frequency_of_model(model),
        tz=str(model.baseline_timezone),
        disqualification=model.disqualification,
        # The model's features decide solar, because an hourly model fit without
        # ghi ignores a ghi column in its data.
        uses_ghi=isinstance(model, HourlyModel) and "ghi" in model._ts_features,
    )

    return facts


def _model_from_payload(model_cls, payload):
    if isinstance(payload, str):
        return model_cls.from_json(payload)

    return model_cls.from_dict(payload)


FINENESS = {"billing": 0, "daily": 1, "hourly": 2}


def check_model_frequency_fineness(treatment, pool):
    """Raise ``ValueError`` when ``pool`` has a coarser model frequency than
    ``treatment``. A pool must be at the treatment's frequency or finer, so its
    values can be summed up to the treatment's grid."""
    if FINENESS[pool.model_frequency] < FINENESS[treatment.model_frequency]:
        raise ValueError(
            f"pool model frequency {pool.model_frequency!r} is coarser than treatment model "
            f"frequency {treatment.model_frequency!r}; the comparison pool must be "
            "same-or-finer."
        )


def _by_string_id(meters):
    keyed = {}
    shared = set()

    for meter_id, value in (meters or {}).items():
        key = str(meter_id)
        if key in keyed:
            shared.add(key)

        keyed[key] = value

    if shared:
        raise ValueError(f"Meter ids that are equal as strings: {sorted(shared)}.")

    return keyed


def _check_reporting_ids(baseline, reporting):
    unknown = set(map(str, reporting or {})) - set(map(str, baseline))
    if unknown:
        raise KeyError(f"Reporting data for meters not in baseline: {sorted(unknown)}.")


def _fit_meters(baseline, model_frequency, settings, ignore_disqualification, reporting):
    if model_frequency not in _MODEL_CLASSES:
        raise ValueError(
            f"model_frequency must be one of {list(_MODEL_CLASSES)}, got {model_frequency!r}"
        )

    if not baseline:
        raise ValueError("A population must contain at least one meter.")

    _check_reporting_ids(baseline, reporting)
    baseline = _by_string_id(baseline)
    reporting = _by_string_id(reporting)

    baseline_cls = BASELINE_TYPES[model_frequency]
    for meter_id, bdata in baseline.items():
        if not isinstance(bdata, baseline_cls):
            raise TypeError(f"Meter {meter_id}: baseline data must be {baseline_cls.__name__}.")

    disqualification_ledger = baseline_disqualification_ledger(
        {meter_id: bdata.disqualification for meter_id, bdata in baseline.items()},
        ignore_disqualification,
    )
    fit_ids = kept_ids(list(baseline), disqualification_ledger)

    if not fit_ids:
        raise ValueError(
            f"No meter remains: every meter left is disqualified ({list(baseline)}); "
            "ignore_disqualification=True keeps them."
        )

    model_cls = _MODEL_CLASSES[model_frequency]
    meter_inputs = {}
    ledger = empty_ledger()

    for meter_id in fit_ids:
        bdata = baseline[meter_id]
        model = model_cls(settings=settings)

        # The check above has judged the baseline data. A baseline fitted before
        # holds that fit's warnings in its own list, which eemeter would refuse.
        try:
            model.fit(bdata, ignore_disqualification=True)
        except DataSufficiencyError as exc:
            detail = "; ".join(distinct_details(model_warnings(bdata.disqualification)))
            detail = detail or str(exc)
            ledger = append(
                ledger,
                [meter_id],
                "population",
                "baseline_data",
                "baseline data insufficient to fit a model",
                severity="infeasible",
                excluded=True,
                detail=detail,
            )
            continue
        except (EEMeterError, ValueError) as exc:
            ledger = append(
                ledger,
                [meter_id],
                "population",
                "model",
                "model fit failed",
                severity="infeasible",
                excluded=True,
                detail=str(exc),
            )
            continue

        meter_inputs[meter_id] = _MeterInput(
            id=meter_id,
            model=model,
            baseline_data=bdata,
            reporting_data=reporting.get(meter_id),
        )

    if not meter_inputs:
        summary = "; ".join(f"{row.id}: {row.reason} ({row.detail})" for row in ledger.itertuples())
        raise ValueError(f"All meters failed to fit: {summary}")

    model_rows = model_disqualification_ledger(
        {
            meter_id: meter_input.model.disqualification
            for meter_id, meter_input in meter_inputs.items()
        },
        ignore_disqualification,
    )
    disqualification_ledger = extended(disqualification_ledger, model_rows)

    return meter_inputs, ledger, disqualification_ledger


def _pool_trim(ids, max_pool_size, seed):
    """Split ``ids`` into ``(kept, trimmed)``, each in input order. The kept ids
    are the ``max_pool_size`` with the smallest SHA-256 of seed and id. SHA-256
    is stable across processes, so the kept set depends on neither input order
    nor the process. ``None`` keeps every id."""
    ids = [str(meter_id) for meter_id in ids]
    if max_pool_size is None or len(ids) <= max_pool_size:
        return ids, []

    def rank(meter_id):
        return hashlib.sha256(f"{seed}:{meter_id}".encode()).digest()

    kept_set = set(sorted(ids, key=rank)[:max_pool_size])
    kept = [meter_id for meter_id in ids if meter_id in kept_set]
    trimmed = [meter_id for meter_id in ids if meter_id not in kept_set]

    return kept, trimmed


def _record_pool_trim(ledger, trimmed):
    ledger = append(
        ledger,
        trimmed,
        "population",
        "pool_trim",
        "outside the max_pool_size lowest seeded id hashes",
        severity="",
        excluded=True,
    )

    return ledger


def _trim_meters(meters, ledger, max_pool_size, seed):
    meters = _by_string_id(meters)
    kept, trimmed = _pool_trim(meters, max_pool_size, seed)

    if ledger is None:
        ledger = empty_ledger()

    ledger = _record_pool_trim(ledger, trimmed)

    return {meter_id: meters[meter_id] for meter_id in kept}, ledger


def _serialize_unc(unc):
    if unc is None:
        return None

    if isinstance(unc, pd.Series):
        table = unc.rename("observed_unc").to_frame().to_json(orient="table", double_precision=15)

        return {"series": table}

    return float(unc)


def _deserialize_unc(payload, tz):
    if payload is None:
        return None

    if isinstance(payload, dict):
        frame = pd.read_json(StringIO(payload["series"]), orient="table")
        series = frame["observed_unc"]
        series.index = series.index.tz_convert(tz)

        return series

    return float(payload)


class _MeterInput:
    __slots__ = ("id", "model", "baseline_data", "reporting_data", "observed_unc")

    def __init__(self, id, model, baseline_data=None, reporting_data=None, observed_unc=None):
        self.id = str(id)
        self.model = model
        self.baseline_data = baseline_data
        self.reporting_data = reporting_data
        self.observed_unc = observed_unc


class _MeterRecord:
    """A held meter's model. Its data is in the population's ``PopulationData``."""

    __slots__ = ("id", "model")

    def __init__(self, id, model):
        self.id = str(id)
        self.model = model


class MeterPopulation:
    """Per-meter energy models that share one model frequency, timezone and
    ``is_electricity_data`` flag, with their baseline and reporting data. Meter
    ids are stored as strings; two ids equal as strings raise.

    A meter may lack baseline data only when ``is_electricity_data`` is given; it
    supplies that meter's flag. Selection leaves such a meter out, and
    loadshapes and baseline predictions need baseline data. ``features`` is an
    optional DataFrame of stratification features indexed by meter id.
    ``ledger`` is the initial ledger, empty when omitted.

    A meter is disqualified when its model's ``disqualification`` or its baseline
    data's is non-empty: each distinct warning is one population-stage
    ``disqualified`` row, ``baseline_data`` for the baseline data's warnings and
    ``model`` for the model's own, those
    ``disqualification.MODEL_WARNING_NAMES`` names. If
    ``ignore_disqualification`` is False, the rows exclude their meters, which
    are left out. If it is True, the rows have ``excluded`` false, the meters
    are kept, a ``UserWarning`` names them, and every prediction passes
    ``ignore_disqualification=True`` to the model.

    Raises:
        ValueError: ``meters`` is empty, ``model_frequency`` is unknown, a meter
            has neither baseline data nor ``is_electricity_data``, a meter's
            model and data timezones differ, the meters disagree on timezone,
            ``is_electricity_data`` or solar, every meter is disqualified, an
            ``observed_unc`` is invalid (``PopulationData`` describes the rules),
            or two meter ids are equal as strings.
        TypeError: A model or data object does not match the model frequency,
            an ``observed_unc`` is neither a number nor a Series, or
            ``features`` is not a DataFrame.
    """

    _role = "population"

    def __init__(
        self,
        meters,
        model_frequency,
        features=None,
        is_electricity_data=None,
        ledger=None,
        ignore_disqualification=False,
    ):
        self._set_inputs(meters, model_frequency, features, ledger, ignore_disqualification)
        facts = self._facts()
        rows = disqualification_rows(
            {meter_id: rec.baseline_data for meter_id, rec in self._meters.items()},
            facts,
            ignore_disqualification,
        )
        self._build_population_data(is_electricity_data, facts, rows)

    @classmethod
    def _from_inputs(
        cls,
        meter_inputs,
        model_frequency,
        disqualification_ledger,
        features=None,
        is_electricity_data=None,
        ledger=None,
        ignore_disqualification=False,
    ):
        population = cls.__new__(cls)
        population._set_inputs(
            meter_inputs, model_frequency, features, ledger, ignore_disqualification
        )
        population._build_population_data(
            is_electricity_data, population._facts(), disqualification_ledger
        )

        return population

    def _set_inputs(self, meters, model_frequency, features, ledger, ignore_disqualification):
        if not meters:
            raise ValueError("A population must contain at least one meter.")

        if model_frequency not in _MODEL_CLASSES:
            raise ValueError(
                f"model_frequency must be one of {list(_MODEL_CLASSES)}, got {model_frequency!r}"
            )

        self.model_frequency = model_frequency
        self.ignore_disqualification = ignore_disqualification
        self._meters = _by_string_id(meters)
        self.features = self._validate_features(features)

        if ledger is None:
            ledger = empty_ledger()

        self._ledger = ledger
        self._baseline_pred = {}
        self._reporting_pred = {}

    def _facts(self):
        facts = {meter_id: _model_facts(rec.model) for meter_id, rec in self._meters.items()}

        return facts

    def _build_population_data(self, is_electricity_data, facts, disqualification_ledger):
        self._data = PopulationData(
            {meter_id: rec.baseline_data for meter_id, rec in self._meters.items()},
            {meter_id: rec.reporting_data for meter_id, rec in self._meters.items()},
            {meter_id: rec.observed_unc for meter_id, rec in self._meters.items()},
            facts,
            self.model_frequency,
            is_electricity_data,
            self.ignore_disqualification,
            disqualification_ledger,
        )
        self._meters = {
            meter_id: _MeterRecord(meter_id, self._meters[meter_id].model)
            for meter_id in self._data.ids
        }

        self._ledger = extended(self._ledger, self._data.ledger)
        self.tz = self._data.tz
        self.is_electricity_data = self._data.is_electricity_data
        self._warn_of_kept_disqualified_meters()

    def _warn_of_kept_disqualified_meters(self):
        ledger = self._ledger
        kept = ledger[
            (ledger["stage"] == "population")
            & (ledger["severity"] == "disqualified")
            & ~ledger["excluded"].astype(bool)
            & ledger["id"].isin(self._meters)
        ]
        if kept.empty:
            return

        warnings.warn(
            "Population includes disqualified meters or baselines: "
            f"{list(pd.unique(kept['id']))}.",
            stacklevel=_user_stacklevel(),
        )

    @classmethod
    def from_fit_models(cls, meters, model_frequency=None, features=None, **kwargs):
        """Build a population from per-meter fitted models.

        Args:
            meters: ``{id: {model, baseline_data=None, reporting_data=None,
                observed_unc=None}}``. ``model`` is a fitted instance, a
                ``to_dict()`` payload or a ``to_json()`` string. A meter's
                ``baseline_data`` must be the data its model was fitted on;
                nothing checks the pairing. ``observed_unc`` is the meter's
                observed uncertainty in its energy unit: a scalar per original
                row (per hour for hourly, per day for daily, per read for
                billing), or a Series on the meter's prediction grid (per
                day for billing), read over the reporting rows as
                ``PopulationData`` describes. ``None``, a NaN scalar and a Series
                with no finite value carry none, and a meter carrying none
                reads 0: its observed values are taken as exact.
            model_frequency: Required when any model is a payload. For fitted
                instances it is inferred from the type, and a supplied value
                that does not match raises ``TypeError``.
            features: Optional DataFrame indexed by meter id.
            **kwargs: The constructor's other arguments.
        """
        if model_frequency is not None and model_frequency not in _MODEL_CLASSES:
            raise ValueError(
                f"model_frequency must be one of {list(_MODEL_CLASSES)}, got {model_frequency!r}"
            )

        meter_inputs = {}
        resolved = model_frequency

        for meter_id, entry in _by_string_id(meters).items():
            model_obj = entry["model"]

            if isinstance(model_obj, (dict, str)):
                if model_frequency is None:
                    raise ValueError(
                        "model_frequency is required when models are passed as dict or JSON "
                        "payloads."
                    )
                inferred = model_frequency
                model = _model_from_payload(_MODEL_CLASSES[inferred], model_obj)

            else:
                # A model type that does not match the declared frequency raises
                # in the constructor's validation, which runs after the pool trim.
                inferred = _model_frequency_of_model(model_obj)
                model = model_obj

            if resolved is None:
                resolved = inferred

            meter_inputs[meter_id] = _MeterInput(
                id=meter_id,
                model=model,
                baseline_data=entry.get("baseline_data"),
                reporting_data=entry.get("reporting_data"),
                observed_unc=entry.get("observed_unc"),
            )

        if resolved is None:
            raise ValueError("Could not resolve model_frequency; pass it explicitly.")

        return cls(meter_inputs, resolved, features=features, **kwargs)

    @classmethod
    def from_data(
        cls,
        baseline,
        model_frequency,
        settings=None,
        ignore_disqualification=False,
        features=None,
        reporting=None,
    ):
        """Fit one model per meter, serially.

        Each meter's baseline data is judged for disqualification before any
        fit, as the class docstring describes, and only the meters it keeps are
        fitted. A meter whose fit raises is excluded with an ``infeasible`` ledger
        row, ``baseline_data`` for a data-sufficiency error and ``model`` for any
        other eemeter error or ``ValueError``, and the loop continues. The fitted
        models' own disqualification is then handled as the class docstring
        describes. Each fit appends its model's warnings to the baseline data's
        own ``disqualification`` list.

        Args:
            baseline: ``{id: BaselineData}`` for ``model_frequency``.
            settings: The model class's settings, used for every meter's fit;
                its defaults when omitted.
            features: Optional DataFrame indexed by meter id.
            reporting: Optional ``{id: ReportingData}``. Reporting data of an
                excluded meter is ignored.

        Raises:
            ValueError: ``baseline`` is empty, ``model_frequency`` is unknown,
                every meter is disqualified, or every meter left fails to fit.
            TypeError: A baseline value is not the frequency's baseline data class.
            KeyError: A ``reporting`` id is not in ``baseline``.
        """
        meter_inputs, ledger, disqualification_ledger = _fit_meters(
            baseline, model_frequency, settings, ignore_disqualification, reporting
        )
        population = cls._from_inputs(
            meter_inputs,
            model_frequency,
            disqualification_ledger,
            features=features,
            ledger=ledger,
            ignore_disqualification=ignore_disqualification,
        )

        return population

    def _validate_features(self, features):
        if features is None:
            return None

        if not isinstance(features, pd.DataFrame):
            raise TypeError("features must be a pandas DataFrame indexed by meter id.")

        validated = features.copy()
        validated.index = validated.index.astype(str)

        return validated

    @property
    def ids(self):
        """The ids of the meters held, as strings, in input order."""
        return list(self._meters.keys())

    def meter(self, meter_id):
        """The record of meter ``meter_id`` (compared as a string), holding its ``id``
        and ``model``, or ``None`` when the population holds no such meter. The
        record is the population's own; callers must not modify it."""
        return self._meters.get(str(meter_id))

    @property
    def role(self):
        """The population's name in error messages."""
        return self._role

    @property
    def ledger(self):
        """The findings recorded when the population was built, one row each, including
        those on meters it left out. Its columns are ``common.ledger.COLUMNS``."""
        return self._ledger

    def __len__(self):
        return len(self._meters)

    def _predict_record(self, rec, period):
        if period == "baseline":
            data = self._data.baseline_data(rec.id)
        else:
            data = self._data.reporting_data(rec.id)

        if data is None:
            raise ValueError(f"Meter {rec.id}: no {period} data attached.")

        # Billing predictions stay on the daily grid (aggregation=None), so a
        # billing meter's loadshapes are built from daily rows.
        if self.model_frequency == "billing":
            pred = rec.model.predict(
                data, aggregation=None, ignore_disqualification=self.ignore_disqualification
            )
        else:
            pred = rec.model.predict(data, ignore_disqualification=self.ignore_disqualification)

        observed = pred["observed"].to_numpy() if "observed" in pred.columns else np.nan
        frame = pd.DataFrame(
            {
                "observed": observed,
                "modeled": pred["predicted"].to_numpy(),
                "modeled_unc": pred["predicted_unc"].to_numpy(),
            },
            index=pred.index,
        )
        frame.index.name = "datetime"

        return frame

    def prediction_frames(self, period, ids=None):
        """Per-meter prediction frames ``{id: frame}``, each indexed by tz-aware
        ``datetime`` with columns ``observed``, ``modeled`` and ``modeled_unc``.

        A meter not yet predicted for ``period`` is predicted and cached; the cache
        is never invalidated. A model prediction error propagates and caches
        nothing for that meter. The frames are the cached objects; callers must
        not modify them.

        Args:
            period: ``"baseline"`` or ``"reporting"``.
            ids: Meter ids in the order to return, compared as strings; every
                meter when omitted.

        Raises:
            ValueError: ``period`` is unknown, or a requested meter has no
                ``period`` data attached.
            KeyError: An id is not in the population.
        """
        if period == "baseline":
            cache = self._baseline_pred
        elif period == "reporting":
            cache = self._reporting_pred
        else:
            raise ValueError(f"period must be 'baseline' or 'reporting', got {period!r}.")

        if ids is None:
            ids = list(self._meters)
        else:
            ids = [str(meter_id) for meter_id in ids]

        for meter_id in ids:
            if meter_id not in cache:
                cache[meter_id] = self._predict_record(self._meters[meter_id], period)

        preds = {meter_id: cache[meter_id] for meter_id in ids}

        return preds

    def prediction_matrices(self, period, ids=None):
        """Predictions as ``(index, ids, observed, modeled, modeled_unc,
        observed_unc)``. ``index`` is the sorted union of the meters' timestamps
        and ``ids`` the column ids as strings. Each array is new, float32
        ``[T, M]``, and NaN where a meter has no row.

        For ``"reporting"`` each meter's rows are its
        ``PopulationData.correction_frame``: ``observed_unc`` holds the meter's
        observed uncertainty, 0 for a meter carrying none, and ``observed`` and
        ``observed_unc`` are NaN at a row its observed uncertainty Series
        lacks. For ``"baseline"``, whose observed uncertainty bears on no
        result, ``observed_unc`` is 0 at each meter's rows.

        Args:
            period: ``"baseline"`` or ``"reporting"``.
            ids: Meter ids for the columns, in order, compared as strings; every
                meter when omitted.

        Raises:
            ValueError, KeyError: As ``prediction_frames``.
        """
        preds = self.prediction_frames(period, ids)
        ids = list(preds)

        index = None
        for frame in preds.values():
            if index is None:
                index = frame.index
            else:
                index = index.union(frame.index)

        if index is None:
            index = pd.DatetimeIndex([], tz=self.tz)

        index = index.sort_values()

        n_times = len(index)
        n_meters = len(ids)
        # float32 halves the memory of large pools; its rounding (about 1e-7
        # relative) is below any reported precision.
        observed = np.full((n_times, n_meters), np.nan, dtype=np.float32)
        modeled = np.full((n_times, n_meters), np.nan, dtype=np.float32)
        modeled_unc = np.full((n_times, n_meters), np.nan, dtype=np.float32)
        observed_unc = np.full((n_times, n_meters), np.nan, dtype=np.float32)

        for col, meter_id in enumerate(ids):
            frame = preds[meter_id]
            if period == "reporting":
                frame = self._data.correction_frame(meter_id, frame)
            else:
                frame = frame.assign(observed_unc=0.0)

            rows = index.get_indexer(frame.index)
            observed[rows, col] = frame["observed"].to_numpy(dtype=np.float32)
            modeled[rows, col] = frame["modeled"].to_numpy(dtype=np.float32)
            modeled_unc[rows, col] = frame["modeled_unc"].to_numpy(dtype=np.float32)
            observed_unc[rows, col] = frame["observed_unc"].to_numpy(dtype=np.float32)

        return index, ids, observed, modeled, modeled_unc, observed_unc

    def _header(self):
        header = {
            "schema_version": SCHEMA_VERSION,
            "model_frequency": self.model_frequency,
            "role": self._role,
            "tz": self.tz,
            "is_electricity_data": bool(self.is_electricity_data),
            "ignore_disqualification": bool(self.ignore_disqualification),
            "ledger": self._ledger.to_json(orient="table"),
        }

        return header

    def _serialize_record(self, rec):
        record = {
            "id": rec.id,
            "model": rec.model.to_json(),
            "observed_unc": _serialize_unc(self._data.observed_unc[rec.id]),
        }

        return record

    def to_ndjson(self):
        """One JSON object per line: the header, then one meter record (model and
        observed uncertainty) per line. Baseline and reporting data and
        ``features`` are not written; ``from_ndjson`` takes them again. A meter
        carrying no observed uncertainty writes ``null``.
        """
        lines = [json.dumps({"header": self._header()}, allow_nan=False)]

        for rec in self._meters.values():
            lines.append(json.dumps(self._serialize_record(rec), allow_nan=False))

        text = "\n".join(lines)

        return text

    @classmethod
    def _from_payload(cls, header, meter_dicts, baseline, reporting, features):
        if header["schema_version"] != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version {header['schema_version']}; "
                f"expected {SCHEMA_VERSION}."
            )

        if header["role"] != cls._role:
            raise ValueError(
                f"Serialized role {header['role']!r} does not match {cls.__name__} "
                f"role {cls._role!r}."
            )

        model_frequency = header["model_frequency"]
        model_cls = _MODEL_CLASSES[model_frequency]
        tz = header["tz"]
        baseline = _by_string_id(baseline)
        reporting = _by_string_id(reporting)
        meter_inputs = {}

        for meter in meter_dicts:
            meter_id = str(meter["id"])
            model = model_cls.from_json(meter["model"])
            observed_unc = _deserialize_unc(meter["observed_unc"], tz)
            meter_inputs[meter_id] = _MeterInput(
                id=meter_id,
                model=model,
                baseline_data=baseline.get(meter_id),
                reporting_data=reporting.get(meter_id),
                observed_unc=observed_unc,
            )

        # The saved ledger is the record of construction: a reload writes no
        # disqualification row.
        population = cls._from_inputs(
            meter_inputs,
            model_frequency,
            empty_ledger(),
            features=features,
            is_electricity_data=header["is_electricity_data"],
            ledger=ledger_from_json(header["ledger"]),
            ignore_disqualification=header["ignore_disqualification"],
            **cls._header_settings(header),
        )

        return population

    @classmethod
    def _header_settings(cls, header):
        return {}

    @classmethod
    def from_ndjson(cls, text, baseline=None, reporting=None, features=None):
        """Rebuild from ``to_ndjson()`` output, attaching the given baseline and
        reporting data by string id. ``ignore_disqualification`` and the ledger
        come from the payload; the meters it holds are kept, with no
        disqualification row written and a ``UserWarning`` for the kept
        disqualified meters its ledger names.

        Args:
            baseline: Optional ``{id: BaselineData}``, each the data the meter's
                model was fitted on; nothing checks the pairing. A meter without
                an entry takes its ``is_electricity_data`` flag from the
                header, is excluded by
                selection and cannot be baseline-predicted.
            reporting: Optional ``{id: ReportingData}``.
            features: Optional feature frame indexed by meter id.

        Raises:
            ValueError: The ``schema_version`` is not supported, or the serialized
                role differs from this class's.
        """
        lines = [line for line in text.splitlines() if line.strip()]
        header = json.loads(lines[0])["header"]
        meter_dicts = [json.loads(line) for line in lines[1:]]

        return cls._from_payload(header, meter_dicts, baseline, reporting, features)


class TreatmentGroup(MeterPopulation):
    """The meters whose savings are computed."""

    _role = "treatment"


class ComparisonPool(MeterPopulation):
    """A population in the comparison-pool role, and the only one that applies
    the ``max_pool_size`` trim, recorded in its ``ledger``.

    ``max_pool_size`` caps the pool's meters; ``None`` means no cap. For a given
    ``seed`` the same meters are kept whatever the input order and the builder.
    Any ``seed``, ``None`` included, is hashed as text, so every seed is
    deterministic; one that is not an integer, a string or ``None`` is written by
    ``to_ndjson`` as that text. A disqualified kept meter is left out and not
    replaced, so the pool can end below the cap. A ``from_ndjson`` reload trims
    no meter, because a written pool holds no more meters than its cap.
    """

    _role = "pool"

    def __init__(
        self,
        meters,
        model_frequency,
        features=None,
        is_electricity_data=None,
        ledger=None,
        ignore_disqualification=False,
        max_pool_size=_DEFAULT_MAX_POOL_SIZE,
        seed=0,
    ):
        self.max_pool_size = max_pool_size
        self.seed = seed
        # Trimmed before the base constructor's checks, so a trimmed meter cannot
        # fail construction.
        if meters:
            meters, ledger = _trim_meters(meters, ledger, max_pool_size, seed)

        super().__init__(
            meters,
            model_frequency,
            features=features,
            is_electricity_data=is_electricity_data,
            ledger=ledger,
            ignore_disqualification=ignore_disqualification,
        )

    @classmethod
    def _from_inputs(
        cls,
        meter_inputs,
        model_frequency,
        disqualification_ledger,
        max_pool_size=_DEFAULT_MAX_POOL_SIZE,
        seed=0,
        **kwargs,
    ):
        pool = super()._from_inputs(
            meter_inputs, model_frequency, disqualification_ledger, **kwargs
        )
        pool.max_pool_size = max_pool_size
        pool.seed = seed

        return pool

    @classmethod
    def from_data(
        cls,
        baseline,
        model_frequency,
        settings=None,
        ignore_disqualification=False,
        features=None,
        reporting=None,
        max_pool_size=_DEFAULT_MAX_POOL_SIZE,
        seed=0,
    ):
        """``MeterPopulation.from_data`` that fits only the meters the
        ``max_pool_size`` trim keeps. The others get a ``pool_trim`` ledger row
        and no fit or disqualification check. A kept meter that fails to fit or
        is disqualified is not replaced, so the pool can end below the cap.
        Reporting data of a trimmed meter is dropped with it.

        Raises:
            ValueError, TypeError, KeyError: As ``MeterPopulation.from_data``.
        """
        _check_reporting_ids(baseline, reporting)
        kept_baseline, trim_rows = _trim_meters(baseline, None, max_pool_size, seed)
        kept_reporting = {
            meter_id: data
            for meter_id, data in (reporting or {}).items()
            if str(meter_id) in kept_baseline
        }

        meter_inputs, ledger, disqualification_ledger = _fit_meters(
            kept_baseline, model_frequency, settings, ignore_disqualification, kept_reporting
        )
        ledger = extended(ledger, trim_rows)
        pool = cls._from_inputs(
            meter_inputs,
            model_frequency,
            disqualification_ledger,
            features=features,
            ledger=ledger,
            ignore_disqualification=ignore_disqualification,
            max_pool_size=max_pool_size,
            seed=seed,
        )

        return pool

    def _header(self):
        header = super()._header()
        header["max_pool_size"] = self.max_pool_size
        header["seed"] = self.seed

        # JSON takes no numpy integer.
        if self.max_pool_size is not None:
            header["max_pool_size"] = int(self.max_pool_size)

        if isinstance(self.seed, np.integer):
            header["seed"] = int(self.seed)
        elif not isinstance(self.seed, (int, str, type(None))):
            header["seed"] = f"{self.seed}"

        return header

    @classmethod
    def _header_settings(cls, header):
        settings = {"max_pool_size": header["max_pool_size"], "seed": header["seed"]}

        return settings

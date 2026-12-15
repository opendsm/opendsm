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

"""The comparison-groups ledger: every finding and exclusion, one row each.

A ledger frame holds one row per finding, with columns
``[id, stage, origin, reason, detail, severity, excluded]``. ``excluded`` is a
bool; every other column is str and ``detail`` may be empty. ``stage`` is the
pipeline stage that recorded the finding, ``origin`` names the source of the
problem, ``reason`` is a short human string, and ``detail`` carries the
finding's specifics: counts or coverage, an eemeter warning's qualified name and
description, or exception text. ``severity`` is one of ``SEVERITIES``:
``infeasible``, ``disqualified``, ``advisory``, or empty for a bookkeeping row
about the analysis rather than the meter's data, such as a pool trim.
``excluded`` says whether the row removes its meter; a reader filtering meter
ids or counting exclusions reads ``excluded`` through ``excluded_meter_ids``.
"""

from __future__ import annotations

from io import StringIO

import pandas as pd

from opendsm.eemeter.common.exceptions import EEMeterError



COLUMNS = ["id", "stage", "origin", "reason", "detail", "severity", "excluded"]

STAGES = ("loadshape", "population", "selection", "correction")

SEVERITIES = ("infeasible", "disqualified", "advisory", "")


class MeterCorrectionError(EEMeterError):
    """A treatment meter cannot be corrected at all.

    ``ledger`` carries the ledger rows explaining the drop in the shared
    ledger schema, so a caller looping over
    treatment meters can record why this one failed and move on. Subclassing
    ``EEMeterError`` lets that caller catch a guard and a raw model failure
    together.
    """

    def __init__(self, message, ledger):
        super().__init__(message)
        self.ledger = ledger


def empty_ledger():
    """An empty ledger frame with the shared columns (``excluded`` bool, the rest str)."""
    frame = pd.DataFrame(
        {
            column: pd.Series(dtype=bool if column == "excluded" else str)
            for column in COLUMNS
        }
    )

    return frame


def append(ledger, ids, stage, origin, reason, *, severity, excluded, detail=""):
    """Return ``ledger`` with one row per id sharing every column but ``id``.

    Args:
        ids: Meter ids to record, each stored as a string.
        stage: Pipeline stage that recorded the finding, one of ``STAGES``.
        severity: The finding's class, one of ``SEVERITIES``.
        excluded: Whether the rows remove their meters.

    Returns:
        The extended ledger, or ``ledger`` itself when ``ids`` is empty.

    Raises:
        ValueError: ``stage`` is not one of ``STAGES`` or ``severity`` is not one
            of ``SEVERITIES``.
    """
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {list(STAGES)}, got {stage!r}")

    if severity not in SEVERITIES:
        raise ValueError(f"severity must be one of {list(SEVERITIES)}, got {severity!r}")

    ids = [str(x) for x in ids]
    if not ids:
        return ledger

    rows = pd.DataFrame(
        {
            "id": ids,
            "stage": stage,
            "origin": origin,
            "reason": reason,
            "detail": detail,
            "severity": severity,
            "excluded": bool(excluded),
        }
    )
    combined = extended(ledger, rows)

    return combined


def extended(ledger, *more):
    """``ledger`` with each ledger of ``more`` appended after it, in order."""
    frames = [frame for frame in (ledger, *more) if not frame.empty]

    if not frames:
        return ledger

    if len(frames) == 1:
        return frames[0].reset_index(drop=True)

    combined = pd.concat(frames, ignore_index=True)

    return combined


def excluded_meter_ids(ledger):
    """The ids of the meters ``ledger`` removes: those on a row whose
    ``excluded`` is true, each once, in row order."""
    ids = list(pd.unique(ledger.loc[ledger["excluded"].astype(bool), "id"]))

    return ids


def kept_ids(ids, *ledgers):
    """``ids`` that no row of ``ledgers`` excludes, in order."""
    excluded = set()
    for ledger in ledgers:
        excluded.update(excluded_meter_ids(ledger))

    remaining = [meter_id for meter_id in ids if meter_id not in excluded]

    return remaining


def merge(*ledgers):
    """Merge ledger frames into one view ordered by stage (in ``STAGES``
    order) then id; rows sharing a stage and id keep their
    incoming relative order.

    Args:
        *ledgers: Ledger frames to merge; empty ones are skipped.

    Returns:
        The merged ledger, or an empty ledger when every input is empty.
    """
    frames = [ledger for ledger in ledgers if not ledger.empty]

    if not frames:
        return empty_ledger()

    combined = pd.concat(frames, ignore_index=True)
    stage_rank = {stage: rank for rank, stage in enumerate(STAGES)}
    combined["_stage_rank"] = combined["stage"].map(stage_rank)
    combined = combined.sort_values(["_stage_rank", "id"])
    combined = combined.drop(columns="_stage_rank").reset_index(drop=True)

    return combined


def format_warning(warning):
    """Format an eemeter warning as ledger detail: its qualified name, with its
    description when present.

    Args:
        warning: An eemeter warning, with a ``qualified_name`` and an optional
            ``description``.

    Returns:
        The detail string.
    """
    if warning.description:
        return f"{warning.qualified_name}: {warning.description}"

    return warning.qualified_name


def distinct_details(warnings):
    """Each distinct ``format_warning`` entry of ``warnings``, in first-seen
    order. A baseline fitted more than once holds every fit's warnings, so a
    repeated warning is one finding."""
    details = list(dict.fromkeys(format_warning(warning) for warning in warnings))

    return details


def ledger_from_json(payload):
    """Rebuild a ledger from ``to_json(orient="table")`` output, pinning its
    dtypes.

    Args:
        payload: JSON string written by ``to_json(orient="table")`` from a frame
            with every column in ``COLUMNS``.

    Returns:
        The ledger with ``excluded`` as bool and every other column as strings;
        an empty ledger when the payload holds no rows.
    """
    frame = pd.read_json(StringIO(payload), orient="table")

    if frame.empty:
        return empty_ledger()

    dtypes = {column: bool if column == "excluded" else str for column in COLUMNS}
    ledger = frame[COLUMNS].astype(dtypes).reset_index(drop=True)

    return ledger

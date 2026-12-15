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

"""Local calendar days and ``(start, end)`` time windows in a meter's timezone."""

from __future__ import annotations

import numpy as np
import pandas as pd



def _at_local_midnight(days, tz):
    """The tz-naive midnights ``days`` in ``tz``. If DST skips a midnight, the
    day starts at the first time that exists. If DST repeats it, the day starts
    at the first occurrence."""
    midnights = days.tz_localize(
        tz, ambiguous=np.ones(len(days), dtype=bool), nonexistent="shift_forward"
    )

    return midnights


def local_midnights(index):
    """The start of each tz-aware ``index`` row's local calendar day, as
    ``_at_local_midnight`` places it."""
    midnights = _at_local_midnight(index.tz_localize(None).normalize(), index.tz)

    return midnights


def local_days(start, end):
    """The start of every local calendar day from ``start``'s through
    ``end``'s, both tz-aware in the same zone."""
    first = start.tz_localize(None).normalize()
    last = end.tz_localize(None).normalize()
    days = _at_local_midnight(pd.date_range(first, last, freq="D"), start.tz)

    return days


def next_local_midnight(stamp):
    """The local midnight that starts the day after the tz-aware ``stamp``'s
    local day, so a final day on a DST transition keeps its 23 or 25 hours.
    If DST skips that midnight, the day starts at the first time that exists.
    If DST repeats it, the day starts at the first occurrence."""
    next_day = stamp.tz_localize(None).normalize() + pd.Timedelta(days=1)
    midnight = next_day.tz_localize(stamp.tz, ambiguous=True, nonexistent="shift_forward")

    return midnight


def timestamp_in_zone(value, tz):
    """``value`` as a ``Timestamp`` in ``tz``. A naive value is read as local
    time in ``tz`` and an aware one is converted to it.

    Raises:
        ValueError: a naive value that DST makes ambiguous or nonexistent in
            ``tz``.
    """
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        return stamp.tz_convert(tz)

    local = stamp.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
    if pd.isna(local):
        raise ValueError(f"{stamp} is ambiguous or nonexistent in {tz} under DST")

    return local


def coerce_window(window, tz):
    """``window``, a ``(start, end)`` pair or ``None``, with each bound passed
    through ``timestamp_in_zone``, whose ``ValueError`` it raises. Does not check
    that start precedes end."""
    if window is None:
        return None

    start, end = window
    window = (timestamp_in_zone(start, tz), timestamp_in_zone(end, tz))

    return window


def window_to_json(window):
    if window is None:
        return None

    start, end = window
    bounds = [start.isoformat(), end.isoformat()]

    return bounds

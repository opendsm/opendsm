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

import numpy as np
import pandas as pd
import pytest

from opendsm.comparison_groups.common.ledger import append, empty_ledger
from opendsm.comparison_groups.correction.alignment import (
    _billing_bounds,
    meter_error,
    native_bounds,
    periods_from_read_starts,
)
from opendsm.comparison_groups.population.population_data import _period_codes

_DAILY_INDEX = pd.date_range("2021-01-01", periods=90, freq="D", tz="Etc/GMT+5")


@pytest.mark.parametrize(
    ("read_starts", "expected"),
    [
        pytest.param(
            _DAILY_INDEX[[0, 30, 60]],
            [(0, 29), (30, 59), (60, 89)],
            id="each_read_opens_a_period",
        ),
        pytest.param(
            _DAILY_INDEX[[30]],
            [(0, 29), (30, 89)],
            id="rows_before_the_first_read_are_the_first_period",
        ),
        pytest.param(
            pd.DatetimeIndex([_DAILY_INDEX[30], _DAILY_INDEX[89] + pd.Timedelta(days=1)]),
            [(0, 29), (30, 89)],
            id="read_the_day_after_the_last_row_adds_no_period",
        ),
        pytest.param(
            _DAILY_INDEX[[0, 30]].append(_DAILY_INDEX[[30]] + pd.Timedelta(hours=12)),
            [(0, 29), (30, 89)],
            id="two_reads_on_one_day_open_one_period",
        ),
    ],
)
def test_read_starts_open_each_period_at_their_days_row(read_starts, expected):
    """Each day holding a read start opens one period at its row, the first row
    opens one whether or not a read starts there, and a read past the last row
    opens none."""
    periods = periods_from_read_starts(_DAILY_INDEX, read_starts)

    assert periods == [(_DAILY_INDEX[start], _DAILY_INDEX[end]) for start, end in expected]


@pytest.mark.parametrize(
    "start, counts",
    [("2019-11-02", [24, 25, 24, 24]), ("2019-03-09", [24, 23, 24, 24])],
    ids=["fall_back", "spring_forward"],
)
def test_native_bounds_bin_a_dst_day_by_its_local_hours(start, counts):
    """Daily periods are local days: the hourly rows of a DST transition day
    (25 on fall-back, 23 on spring-forward) all bin into that day and no other."""
    daily = pd.date_range(start, periods=4, freq="D", tz="America/Chicago")
    hourly = pd.date_range(daily[0], periods=sum(counts), freq="h")

    codes = _period_codes(hourly.as_unit("ns").asi8, *native_bounds(daily))

    np.testing.assert_array_equal(np.bincount(codes, minlength=4), counts)


def test_billing_bounds_bin_hourly_rows_by_local_read_days_across_dst():
    """Read periods are inclusive local-day spans: a read holding the
    spring-forward day collects one hour fewer than its days times 24, one
    holding the fall-back day one hour more, and every hourly row lands in
    exactly one read."""
    tz = "America/Chicago"
    periods = [
        (pd.Timestamp(start, tz=tz), pd.Timestamp(end, tz=tz))
        for start, end in [
            ("2019-03-01", "2019-03-31"),
            ("2019-04-01", "2019-10-31"),
            ("2019-11-01", "2019-11-30"),
        ]
    ]
    hourly = pd.date_range(
        periods[0][0], pd.Timestamp("2019-12-01", tz=tz), freq="h", inclusive="left"
    )

    codes = _period_codes(hourly.as_unit("ns").asi8, *_billing_bounds(periods))

    expected = [31 * 24 - 1, 214 * 24, 30 * 24 + 1]
    np.testing.assert_array_equal(np.bincount(codes, minlength=3), expected)


@pytest.mark.parametrize(
    "tz, last, hours",
    [
        ("America/Chicago", "2019-11-03", 25),
        ("America/Chicago", "2019-03-10", 23),
        # 2024-09-08 has no local midnight in America/Santiago
        ("America/Santiago", "2024-09-07", 24),
        # 2024-11-03 has two local midnights in America/Havana
        ("America/Havana", "2024-11-02", 24),
    ],
    ids=["fall_back", "spring_forward", "skipped_next_midnight", "repeated_next_midnight"],
)
def test_final_edge_closes_a_dst_day_at_the_next_local_midnight(tz, last, hours):
    """The final daily period and the final read both close at the first instant of the
    next local day, also when daylight saving skips or repeats its midnight."""
    first = pd.Timestamp(last) - pd.Timedelta(days=2)
    daily = pd.date_range(first, periods=3, freq="D", tz=tz)
    hourly = pd.date_range(daily[0], periods=24 * 5, freq="h")
    i8 = hourly.as_unit("ns").asi8

    native_codes = _period_codes(i8, *native_bounds(daily))
    billing_codes = _period_codes(i8, *_billing_bounds([(daily[0], daily[-1])]))

    np.testing.assert_array_equal(
        np.bincount(native_codes[native_codes >= 0], minlength=3), [24, 24, hours]
    )
    np.testing.assert_array_equal(np.bincount(billing_codes[billing_codes >= 0]), [48 + hours])


def test_billing_bounds_leave_the_days_between_two_reads_out_of_both():
    """A read ends at the local midnight after its last day, so a day between
    one read's end and the next read's start belongs to neither."""
    tz = "America/Chicago"
    periods = [
        (pd.Timestamp("2019-01-01", tz=tz), pd.Timestamp("2019-01-10", tz=tz)),
        (pd.Timestamp("2019-01-13", tz=tz), pd.Timestamp("2019-01-20", tz=tz)),
    ]
    days = pd.date_range("2019-01-01", "2019-01-20", freq="D", tz=tz)

    codes = _period_codes(days.as_unit("ns").asi8, *_billing_bounds(periods))

    np.testing.assert_array_equal(codes[9:13], [0, -1, -1, 1])


def test_meter_error_lists_only_the_treatment_meters_excluded_rows():
    """The error message names the reasons on the treatment meter's excluded
    rows only; a row that keeps the meter and a pool meter's row are left out."""
    ledger = append(
        empty_ledger(),
        ["t1"],
        "correction",
        "reporting_data",
        "filled",
        severity="advisory",
        excluded=False,
    )
    ledger = append(
        ledger,
        ["t1", "p1"],
        "correction",
        "model",
        "model prediction failed",
        severity="infeasible",
        excluded=True,
    )

    error = meter_error(ledger, "t1")

    assert str(error) == "treatment meter t1 cannot be corrected: model prediction failed"

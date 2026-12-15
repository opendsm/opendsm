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

from copy import deepcopy
from typing import Optional

from opendsm.comparison_groups.common.data_settings import Data_Settings
from opendsm.comparison_groups.common import const as _const
from opendsm.comparison_groups.common.ledger import (
    append,
    empty_ledger,
    excluded_meter_ids,
    merge,
)
import pandas as pd
import numpy as np



_STAGE = "loadshape"
_ORIGIN = "data_validation"

_BELOW_MINIMUM_REASON = "fewer loadshape times present than min_data_pct_required"
_INCOMPLETE_REASON = "missing loadshape times with interpolate_missing off"
_NULL_READINGS_REASON = "only null readings in a loadshape time"
_NO_READINGS_REASON = "no readings in any loadshape time"
_COARSE_INTERVAL_REASON = "Minimum time interval is more than the specified TimePeriod"
_MISSING_MONTHS_REASON = "fewer than 12 months in the time series"
_EMPTY_SEASON_REASON = "a season block has no readings"
_NULL_FEATURES_REASON = "null values in features_df"
_NO_FEATURES_REASON = "no row in features_df"
_FILLED_REASON = "missing loadshape times filled"


class NoMetersRemainError(ValueError):
    """No meter of a loadshape set remains after the checks that exclude meters."""


def is_datetime(x: pd.Series) -> bool:
    is_dt = [
        pd.api.types.is_datetime64_any_dtype(x),
        # pd.api.types.is_datetime64_ns_dtype(x),
        # pd.api.types.is_datetime64_dtype(x),
        # isinstance(x.dtype, pd.DatetimeTZDtype)
    ]

    return any(is_dt)


def fill_missing(
    matrix: np.ndarray,
    layout: list[tuple[str, int]],
) -> np.ndarray:
    """Fill the NaN times of a meters x times loadshape matrix, returning a filled copy.

    Each row is interpolated linearly. When layout contains a season column, matrix's
    columns must be layout's times in layout order with season outermost; each row is then
    interpolated within each season block and never draws on another season's readings.
    Without a season column the whole row is one block. Times before the first or after the
    last reading of a block take that reading; a block with no readings stays NaN.

    Args:
        matrix: Meters x times loadshape values, NaN where a time is missing.
        layout: The time layout as ``(column, count)`` pairs, outermost first.

    Returns:
        A filled copy of ``matrix``.
    """
    filled = np.array(matrix, dtype=float)
    n_blocks = dict(layout).get("season", 1)
    block_len = filled.shape[1] // n_blocks
    positions = np.arange(block_len)

    for start in range(0, filled.shape[1], block_len):
        for row in filled[:, start:start + block_len]:
            missing = np.isnan(row)
            if missing.any() and not missing.all():
                row[missing] = np.interp(positions[missing], positions[~missing], row[~missing])

    return filled


def _keep_smallest_abs(df: pd.DataFrame, column: str, subset: list[str]) -> pd.DataFrame:
    """Of each group of rows duplicated on subset, keep the row with the smallest |column|.

    NaN sorts last and ties keep the earliest row. Unduplicated rows keep their order and
    precede the kept duplicates.
    """
    duplicated = df.duplicated(subset=subset, keep=False)
    if not duplicated.any():
        return df

    kept = (
        df[duplicated]
        .sort_values(by=column, key=abs, kind="stable")
        .drop_duplicates(subset=subset, keep="first")
    )
    deduplicated = pd.concat([df[~duplicated], kept])

    return deduplicated


def _aggregate_cells(
    key: np.ndarray, values: np.ndarray, n_cells: int, agg_type: _const.AggType
) -> np.ndarray:
    """Aggregate the values sharing each integer cell key in [0, n_cells).

    values must hold no NaN. A cell without values is NaN.

    Raises:
        ValueError: agg_type is neither mean nor median.
    """
    aggregated = np.full(n_cells, np.nan)

    if agg_type == _const.AggType.MEAN:
        counts = np.bincount(key, minlength=n_cells)
        sums = np.bincount(key, weights=values, minlength=n_cells)
        np.divide(sums, counts, out=aggregated, where=counts > 0)

    elif agg_type == _const.AggType.MEDIAN:
        medians = pd.Series(values).groupby(key).median()
        aggregated[medians.index.to_numpy()] = medians.to_numpy()

    else:
        raise ValueError(f"Unknown agg_type {agg_type!r}")

    return aggregated


class Data:
    """A loadshape set: per-meter loadshapes, features or both, with the ledger of the
    checks that built it.

    Build one with ``Data.from_time_series``, ``Data.from_loadshape`` or ``Data.concat``.
    Every check runs on every meter and records one ledger row per finding, so a meter
    failing several checks has a row for each; only the meters with an ``excluded`` row are
    left out of ``loadshape`` and ``features``.
    """

    def __init__(self, *args, **kwargs):
        raise TypeError(
            "Build Data with Data.from_time_series, Data.from_loadshape or Data.concat."
        )


    @classmethod
    def _empty(cls, settings: Data_Settings) -> "Data":
        data = cls.__new__(cls)
        data._settings = settings
        data._loadshape = None
        data._features = None
        data._ledger = empty_ledger()

        return data


    @classmethod
    def from_time_series(
        cls,
        time_series_df: pd.DataFrame,
        settings: Optional[Data_Settings] = None,
        features_df: Optional[pd.DataFrame] = None,
    ) -> "Data":
        """Build the loadshapes of many meters from their time series.

        Each meter's readings are aggregated (``settings.agg_type``) into the loadshape times
        of ``settings.time_period``. Of two readings of one meter at one datetime, the one
        with the smallest absolute value is kept. A naive datetime lands in the time of its
        wall-clock reading. A tz-aware datetime is converted to UTC first, so it lands in
        the time of its UTC reading. A daylight-saving fall-back hour repeats in naive local
        time, and only one of its two readings is kept.

        Args:
            time_series_df: Long frame, one row per meter and datetime, with columns ``id``,
                ``datetime`` (a datetime dtype) and the ``settings.loadshape_type`` column; the
                ``error`` loadshape type takes ``error`` or, without it, ``observed`` and
                ``modeled``.
            settings: Loadshape settings with ``time_period`` set; ``Data_Settings()`` when
                None.
            features_df: Optional features, columns ``[id, {feature_1}, ...]``; when given,
                a meter without a row is excluded.

        Returns:
            The loadshape set, ``loadshape`` indexed by id with one column per time, 1 to
            ``settings.n_times``.

        Raises:
            ValueError: A required column is missing, ``datetime`` is not a datetime dtype,
                or no meter remains after the checks.
        """
        if settings is None:
            settings = Data_Settings()

        data = cls._empty(settings)
        loadshape = data._convert_timeseries_to_loadshape(time_series_df)
        data._set_data(loadshape, features_df)

        return data


    @classmethod
    def from_loadshape(
        cls,
        loadshape_df: Optional[pd.DataFrame],
        settings: Optional[Data_Settings] = None,
        features_df: Optional[pd.DataFrame] = None,
    ) -> "Data":
        """Build from loadshapes the caller computed, or from features alone.

        Times are integer labels starting at 1, or at the smallest time when that is 0 or
        below; every time up to the largest is a loadshape time.

        Args:
            loadshape_df: Long frame with columns ``[id, time, loadshape]`` or wide frame
                with ``id`` and one column per time; None for features alone.
            settings: Settings with ``agg_type``, ``loadshape_type`` and ``time_period``
                None; those three None when settings is None.
            features_df: Optional features, columns ``[id, {feature_1}, ...]``; when given
                with loadshapes, a loadshape meter without a row is excluded.

        Raises:
            ValueError: Neither frame is given, ``settings.time_period`` is set, a required
                column or time label is missing, or no meter remains after the checks.
        """
        if settings is None:
            settings = Data_Settings(agg_type=None, loadshape_type=None, time_period=None)

        if loadshape_df is None and features_df is None:
            raise ValueError("A loadshape or features dataframe must be provided.")

        if settings.time_period is not None:
            raise ValueError(
                "Time period is set, but no time series dataframe is provided. Build from a "
                "time series with Data.from_time_series."
            )

        data = cls._empty(settings)
        loadshape = None
        if loadshape_df is not None:
            loadshape = data._validate_format_loadshape(loadshape_df)

        data._set_data(loadshape, features_df)

        return data


    @classmethod
    def concat(cls, parts: list["Data"]) -> "Data":
        """Join loadshape sets built with equal settings into a new one.

        Loadshapes, features and ledgers are joined and the loadshape checks run once over
        the joined loadshapes, so the ledger can gain rows. A meter id in more than one part
        is refused, counting ids that only a part's ledger holds.

        Args:
            parts: Loadshape sets, ids compared as strings.

        Raises:
            ValueError: ``parts`` is empty, a setting differs between parts, the parts that have
                features differ in their columns, a meter id is in more than one part, or no
                meter remains after the checks.
        """
        if not parts:
            raise ValueError("Data.concat needs at least one part.")

        settings = parts[0]._settings
        reference = settings.model_dump()
        seen = set()
        repeated = set()

        for part in parts:
            dump = part._settings.model_dump()
            differing = sorted(name for name, value in reference.items() if dump[name] != value)
            if differing:
                raise ValueError(f"Data parts differ in settings {differing}.")

            frames = [frame for frame in (part._loadshape, part._features) if frame is not None]
            part_ids = set(part._ledger["id"]).union(*(frame.index.astype(str) for frame in frames))
            repeated |= seen & part_ids
            seen |= part_ids

        if repeated:
            raise ValueError(f"Meter ids in more than one Data part: {sorted(repeated)}")

        loadshapes = [part._loadshape for part in parts if part._loadshape is not None]
        features = [part._features for part in parts if part._features is not None]

        # a column one part lacks would join as NaN and exclude every meter of that part
        columns = [set(frame.columns) for frame in features]
        if columns and set.union(*columns) != set.intersection(*columns):
            partial = sorted(set.union(*columns) - set.intersection(*columns))
            raise ValueError(f"Data parts differ in feature columns {partial}.")

        data = cls._empty(settings)
        data._ledger = merge(*(part._ledger for part in parts))

        loadshape = None
        if loadshapes:
            loadshape = data._time_matrix(pd.concat(loadshapes))

        features_df = None
        if features:
            features_df = pd.concat(features)

        data._set_data(loadshape, features_df)

        return data


    def _without_meters(self, ids) -> "Data":
        """A copy without the meters in ids (compared as strings). The ledger keeps every
        row, removed meters' included; no check reruns and no row is added."""
        removed = [str(meter_id) for meter_id in ids]
        data = type(self)._empty(self._settings)
        data._ledger = self._ledger.copy()

        if self._loadshape is not None:
            data._loadshape = self._loadshape[~self._loadshape.index.astype(str).isin(removed)]

        if self._features is not None:
            data._features = self._features[~self._features.index.astype(str).isin(removed)]

        return data


    def _add_index_columns_from_datetime(self, df: pd.DataFrame) -> pd.DataFrame:
        # Add hour column
        if "hour" in self._settings.time_period:
            df["hour"] = df['datetime'].dt.hour

        # Add month column
        if "month" in self._settings.time_period:
            df["month"] = df['datetime'].dt.month - 1

        # Add day_of_week column
        if "day_of_week" in self._settings.time_period:
            df["day_of_week"] = df['datetime'].dt.day_of_week

        # Add weekday_weekend column
        if "weekday_weekend" in self._settings.time_period:
            df["weekday_weekend"] = df['datetime'].dt.day_of_week

            # Setting the ordering to weekday, weekend
            df["weekday_weekend"] = (
                df["weekday_weekend"]
                .map(self._settings.weekday_weekend._num_dict)
                .map(self._settings.weekday_weekend._order)
            )

        # Add season column
        if "season" in self._settings.time_period:
            df["season"] = df['datetime'].dt.month.map(self._settings.season._num_dict).map(
                self._settings.season._order
            )

        return df


    def _record(self, ids, reason: str, *, severity: str, excluded: bool, detail: str = "") -> None:
        """Append one loadshape-stage ledger row per distinct id in `ids`, in first-seen order."""
        self._ledger = append(
            self._ledger,
            pd.unique(np.asarray(ids)),
            _STAGE,
            _ORIGIN,
            reason,
            severity=severity,
            excluded=excluded,
            detail=detail,
        )


    def _check_loadshape(self, loadshape: pd.DataFrame) -> None:
        """Record each meter of an id-indexed meters x times frame with fewer times present
        than `min_data_pct_required`; with interpolation off, each missing a time; with it
        on, each with a season block of no readings, which the fill would leave NaN."""
        ids = loadshape.index
        missing = loadshape.isna().to_numpy()
        n_times = missing.shape[1]
        present = n_times - missing.sum(axis=1)

        below = present < self._settings.min_data_pct_required * n_times
        self._record(ids[below], _BELOW_MINIMUM_REASON, severity="disqualified", excluded=True)

        if not self._settings.interpolate_missing:
            incomplete = present < n_times
            self._record(
                ids[incomplete], _INCOMPLETE_REASON, severity="disqualified", excluded=True
            )

        else:
            n_seasons = dict(self._settings.time_layout).get("season")
            if n_seasons is not None:
                blocks = missing.reshape(len(ids), n_seasons, -1)
                empty_season = blocks.all(axis=2).any(axis=1)
                self._record(
                    ids[empty_season], _EMPTY_SEASON_REASON, severity="disqualified", excluded=True
                )


    def _fill(self, loadshape: pd.DataFrame) -> pd.DataFrame:
        """Fill the missing times of an id-indexed meters x times frame with `fill_missing`,
        recording one advisory row per filled meter with its filled-time count."""
        n_filled = loadshape.isna().sum(axis=1)
        n_filled = n_filled[n_filled > 0]
        for count, group in n_filled.groupby(n_filled):
            self._record(
                group.index,
                _FILLED_REASON,
                severity="advisory",
                excluded=False,
                detail=f"{count} of {loadshape.shape[1]} loadshape times filled",
            )

        filled = pd.DataFrame(
            fill_missing(loadshape.to_numpy(), self._settings.time_layout),
            index=loadshape.index,
            columns=loadshape.columns,
        )

        return filled


    def _time_matrix(self, matrix: pd.DataFrame) -> pd.DataFrame:
        """Reindex an id-indexed matrix's time columns to a contiguous range of integer
        times, with float values, sorted by id.

        Columns must be integer-valued time labels. Times start at 1, or at the smallest column
        when that is below 1 (0-based hour of week is common), so a first time every meter lacks
        is still a missing time; a last time every meter lacks is not detectable here.

        Raises:
            ValueError: a time label is null.
        """
        if matrix.columns.isna().any():
            raise ValueError("Loadshape times must not be null.")

        matrix = matrix.set_axis(matrix.columns.astype(int), axis=1)
        times = range(min(1, int(matrix.columns.min())), int(matrix.columns.max()) + 1)
        matrix = (
            matrix.reindex(columns=times)
            .rename_axis(None, axis=1)
            .sort_index()
            .astype(float)
        )

        return matrix


    def _validate_unstacked_loadshape(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.set_index("id")
        matrix = self._time_matrix(df)

        return matrix


    def _validate_format_loadshape(self, df: pd.DataFrame) -> pd.DataFrame:
        # Reset index to remove any existing index
        df = df.reset_index()
        df = df.drop(columns="index", errors="ignore")

        # Check columns missing in loadshape_df
        expected_columns = ["id", "time", "loadshape"]
        missing_columns = [c for c in expected_columns if c not in df.columns]

        if missing_columns:
            # TODO : handle the case when index is the id. Then we don't need to check for id in the columns. But how to ensure we don't have wrong index?
            if "loadshape" in missing_columns and "time" in missing_columns and "id" not in missing_columns:
                # Handle loadshapes in unstacked version
                return self._validate_unstacked_loadshape(df)

            else:
                raise ValueError(f"Missing columns in loadshape_df: {missing_columns}")

        subset_columns = expected_columns[:-1]

        df = _keep_smallest_abs(df, "loadshape", subset_columns)

        matrix = df.pivot(index="id", columns="time", values="loadshape")
        matrix = self._time_matrix(matrix)

        return matrix


    def _validate_format_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # Reset index to remove any existing index
        df = df.reset_index()
        df = df.drop(columns="index", errors="ignore")

        # Check columns missing in features_df
        if "id" not in df.columns:
            raise ValueError(f"Missing columns in features_df: 'id'")

        self._record(
            df[df.isnull().any(axis=1)]["id"].values,
            _NULL_FEATURES_REASON,
            severity="infeasible",
            excluded=True,
        )

        # remove any rows with missing values
        df = df.dropna()

        df = df.drop_duplicates(keep="first")

        df = (
            df.reset_index()
            .set_index("id")
            .drop(columns="index", errors="ignore")
        )

        # sort by id
        df = df.sort_index()

        return df


    def _convert_timeseries_to_loadshape(
        self, time_series_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Aggregate a time series into an id-indexed meters x times frame, recording the
        checks that need the readings: a data interval coarser than the time period, fewer
        than 12 months (``MONTH``, and ``HOURLY_MONTH`` when interpolating), no readings in
        any time and, with interpolation off, a time with only null readings.

        Args:
            time_series_df: Columns ``id``, ``datetime`` and the ``loadshape_type`` column, as
                in ``from_time_series``.

        Returns:
            Every meter's loadshape, columns 1 to ``n_times``, NaN where a time has no
            non-null reading.
        """

        base_df = time_series_df.copy()  # don't change the original dataframe

        # Reset index to remove any existing index
        base_df = base_df.reset_index()
        base_df = base_df.drop(columns="index", errors="ignore")

        # Check columns missing in time_series_df
        df_type = self._settings.loadshape_type
        expected_columns = ["id", "datetime"]
        if (df_type == "error") and ("error" in base_df.columns):
            expected_columns.append("error")
        elif (df_type == "error") and ("error" not in base_df.columns):
            expected_columns.extend(["observed", "modeled"])
        else:
            expected_columns.append(df_type)

        missing_columns = [c for c in expected_columns if c not in base_df.columns]
        if missing_columns:
            raise ValueError(f"Missing columns in time_series_df: {missing_columns}")

        # Check that the datetime column is actually of type datetime
        if is_datetime(base_df["datetime"]):
            base_df["datetime"] = pd.to_datetime(base_df["datetime"], utc=True)
        else:
            raise ValueError("The 'datetime' column must be of datetime type")

        if df_type == "error" and ("error" not in base_df.columns):
            base_df["error"] = 1 - base_df["observed"] / base_df["modeled"]

        base_df = _keep_smallest_abs(base_df, df_type, ["id", "datetime"])

        # Order by (id, datetime), which the per-meter interval diff relies on
        meter, ids = pd.factorize(base_df["id"], sort=True)
        timestamp = pd.DatetimeIndex(base_df["datetime"]).asi8
        order = np.lexsort((timestamp, meter))
        base_df = base_df.iloc[order]
        meter = meter[order]

        base_df = self._add_index_columns_from_datetime(base_df) # Add month / day_of_week / hour / etc columns

        # Readings that land in a time column: known id and datetime
        has_time = (meter >= 0) & base_df["datetime"].notna().to_numpy()
        time_period = self._settings.time_period
        interpolate = self._settings.interpolate_missing

        if time_period != _const.TimePeriod.MONTH:
            # A meter whose finest data interval exceeds the time period's maximum cannot fill
            # its times
            base_df["time_diff"] = base_df.groupby("id")["datetime"].diff()
            min_time_diff_per_id = base_df.groupby("id")["time_diff"].min() / np.timedelta64(1, 'm')
            max_interval = _const.max_data_interval_minutes_per_time_period[time_period]
            coarse = min_time_diff_per_id.index[min_time_diff_per_id > max_interval]
            self._record(coarse, _COARSE_INTERVAL_REASON, severity="infeasible", excluded=True)

        if time_period == _const.TimePeriod.MONTH or (
            time_period == _const.TimePeriod.HOURLY_MONTH and interpolate
        ):
            # A month counts only where a reading has a value, so interpolation never fills a
            # month the meter has no readings in
            counted = has_time & base_df[df_type].notna().to_numpy()
            month = pd.Series(base_df["month"].to_numpy()[counted])
            n_months = month.groupby(meter[counted]).nunique()
            n_months = n_months.reindex(range(len(ids)), fill_value=0).to_numpy()
            self._record(
                ids[n_months < 12], _MISSING_MONTHS_REASON, severity="disqualified", excluded=True
            )

        # Key each reading to its cell: meter ordinal, then a mixed-radix time index over the
        # grouping columns in time_layout order
        key = meter[has_time].astype(np.int64)
        for column, cardinality in self._settings.time_layout:
            digit = base_df[column].to_numpy()[has_time]
            key = key * cardinality + digit.astype(np.int64)

        values = base_df[df_type].to_numpy(dtype=float)[has_time]
        observed = ~np.isnan(values)
        n_meters = len(ids)
        n_times = self._settings.n_times
        readings = np.bincount(key, minlength=n_meters * n_times).reshape(n_meters, n_times)
        loadshape = _aggregate_cells(
            key[observed], values[observed], n_meters * n_times, self._settings.agg_type
        ).reshape(n_meters, n_times)

        no_readings = readings.sum(axis=1) == 0
        self._record(ids[no_readings], _NO_READINGS_REASON, severity="infeasible", excluded=True)

        if not interpolate:
            null_rows, _ = np.nonzero((readings > 0) & np.isnan(loadshape))
            null_ids = ids[np.unique(null_rows)]
            self._record(null_ids, _NULL_READINGS_REASON, severity="infeasible", excluded=True)

        loadshape_df = pd.DataFrame(
            loadshape, index=pd.Index(ids, name="id"), columns=range(1, n_times + 1)
        )

        return loadshape_df


    def _set_data(
        self, loadshape: Optional[pd.DataFrame], features_df: Optional[pd.DataFrame]
    ) -> None:
        """Run the loadshape and features checks, record each loadshape meter without a
        features row when features are given, keep the meters no ledger row excludes, fill
        their missing times when interpolating and set the frames.

        Args:
            loadshape: Id-indexed meters x times loadshape frame, NaN where a time is missing,
                or None.
            features_df: Features, columns ``[id, {feature_1}, ...]``, or None.

        Raises:
            ValueError: No meter remains in the loadshape or, without a loadshape, in the
                features.
        """
        if loadshape is not None:
            self._check_loadshape(loadshape)

        features = None
        if features_df is not None:
            features = self._validate_format_features(features_df)

        if loadshape is not None and features is not None:
            # A null row is dropped from features but has its own ledger row
            null_rows = self._ledger[self._ledger["reason"] == _NULL_FEATURES_REASON]
            with_row = set(features.index.astype(str)).union(null_rows["id"])
            without_row = loadshape.index[~loadshape.index.astype(str).isin(with_row)]
            self._record(without_row, _NO_FEATURES_REASON, severity="infeasible", excluded=True)

        excluded = excluded_meter_ids(self._ledger)

        if loadshape is not None:
            loadshape = loadshape[~loadshape.index.astype(str).isin(excluded)]
            if loadshape.empty:
                raise self._no_meters_error("loadshape")

            if self._settings.interpolate_missing:
                loadshape = self._fill(loadshape)

            self._loadshape = loadshape

        if features is not None:
            features = features[~features.index.astype(str).isin(excluded)]
            if not features.empty:
                self._features = features

        if self._loadshape is None and self._features is None:
            raise self._no_meters_error("features")


    def _no_meters_error(self, frame: str) -> NoMetersRemainError:
        reasons = "; ".join(pd.unique(self._ledger.loc[self._ledger["excluded"], "reason"]))

        return NoMetersRemainError(
            f"No meters remain in the {frame}. Exclusion reasons: {reasons}"
        )

    @property
    def settings(self):
        return self._settings.model_copy()

    @property
    def loadshape(self):
        if self._loadshape is None:
            return None
        else :
            return self._loadshape.copy()

    @property
    def features(self):
        if self._features is None:
            return None
        else :
            return self._features.copy()

    @property
    def ids(self):
        if isinstance(self._loadshape, pd.DataFrame):
            return deepcopy(self._loadshape.index.unique().to_list())
        elif isinstance(self._features, pd.DataFrame):
            return deepcopy(self._features.index.unique().to_list())
        else:
            return None

    @property
    def ledger(self) -> pd.DataFrame:
        """Every row this loadshape set's checks wrote, with the ledger's columns, ordered
        by id and, within an id, by the order the checks ran."""
        return merge(self._ledger)

    @property
    def excluded_ids(self) -> pd.DataFrame:
        """One row per excluded meter, ordered by id: ``id`` (str) and ``reason``, its
        excluding rows' reasons joined by ``"; "``."""
        ledger = self.ledger
        excluded = ledger[ledger["excluded"]]
        reasons = excluded.groupby("id", sort=False)["reason"].agg("; ".join)

        return reasons.rename_axis("id").reset_index()

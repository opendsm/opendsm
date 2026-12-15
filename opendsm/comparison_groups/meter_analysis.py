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

from __future__ import annotations

from opendsm.comparison_groups.common.ledger import (
    MeterCorrectionError,
    empty_ledger,
    merge,
)
from opendsm.comparison_groups.correction.correction import correct_reporting_model
from opendsm.comparison_groups.savings.savings import compute_savings



def _scoped(ledger, ids):
    rows = ledger[ledger["id"].isin(ids)]

    return rows


class MeterAnalysis:
    """Correction and savings for ONE treatment meter against an already-chosen
    comparison group.

    ``select_comparison_group`` is the group-level entry point and runs once for
    the whole treatment population; the selection it returns is passed here per
    meter. The stages run in order: ``correct()`` corrects this meter's
    reporting-period model with its comparison group, then ``savings()`` reduces
    the correction to avoided energy. Each stage stores its result and returns
    ``self`` so calls chain. A stage clears its own result and every later
    stage's before it runs, so a stage that raises leaves no stale result.

    A meter that cannot be corrected at all raises ``MeterCorrectionError``;
    individual timesteps that cannot be corrected come back as NaN rows instead.

    ``selection`` is a ``ComparisonGroupSelection``, ``treatment`` a
    ``TreatmentGroup`` and ``pool`` a ``ComparisonPool``, both with reporting
    data. ``treatment_id`` is read as a string. ``correction_settings``
    (``CGCorrectionSettings``) defaults to the package defaults.
    """

    def __init__(self, selection, treatment, pool, treatment_id, correction_settings=None):
        self.selection = selection
        self.treatment = treatment
        self.pool = pool
        self.treatment_id = str(treatment_id)
        self.correction_settings = correction_settings
        self._clear_results()

    def _clear_results(self):
        self.correction_result = None
        self.savings_result = None
        self.correction_error_ledger = empty_ledger()

    def correct(self, window=None):
        """Correct this meter's reporting-period model with its comparison group.

        Args:
            window: as ``correct_reporting_model``'s ``window``; it filters the
                emitted rows and never changes a corrected value.

        Raises:
            MeterCorrectionError: the meter cannot be corrected; its ledger rows
                are kept for ``ledger()``.
            ValueError: as ``correct_reporting_model``.
        """
        self._clear_results()

        try:
            correction = correct_reporting_model(
                self.selection,
                self.treatment,
                self.pool,
                self.treatment_id,
                settings=self.correction_settings,
                window=window,
            )
        except MeterCorrectionError as error:
            # A raising guard leaves no CorrectionResult, so its rows would be
            # unreachable from ledger(), the one place that explains the failure.
            self.correction_error_ledger = error.ledger
            raise

        self.correction_result = correction

        return self

    def savings(self, aggregation="native", season_def=None):
        """Reduce the stored correction to avoided energy.

        Args:
            aggregation: ``"native"``, ``"monthly"``, ``"seasonal"``, ``"annual"``
                or ``"total"``.
            season_def: month-name to season mapping; the package default when
                omitted.

        Raises:
            RuntimeError: ``correct()`` has not run.
            ValueError: as ``compute_savings``.
        """
        if self.correction_result is None:
            raise RuntimeError("run correct() first before savings().")

        self.savings_result = None
        savings = compute_savings(
            self.correction_result,
            aggregation=aggregation,
            season_def=season_def,
        )
        self.savings_result = savings

        return self

    def ledger(self):
        """The merged ledger for this meter and its comparison-group
        members, with the columns of ``common.ledger.COLUMNS``, ordered
        population, selection, correction, then meter id.

        Scope is this analysis: the treatment meter's own rows plus pool-side
        rows for the meters in its comparison group, so a drop that starved the
        group is visible without dragging in unrelated pool meters. When the
        treatment meter is also in the pool, the selection's ``pool_overlap``
        row is about its pool copy and is left out.
        Population-wide ledgers are on each population's ``ledger``.
        The comparison group is as the selection gave it, so it includes meters
        the correction dropped.
        Correction rows appear once ``correct()`` has run, including when it
        raised.
        """
        members, _ = self.selection._comparison_group(self.treatment_id)
        member_ids = {meter_id for meter_id, _ in members}
        scope = member_ids | {self.treatment_id}
        selection_ledger = self.selection.ledger
        selection_ledger = selection_ledger[selection_ledger["origin"] != "pool_overlap"]
        ledgers = [
            _scoped(self.treatment.ledger, {self.treatment_id}),
            _scoped(self.pool.ledger, member_ids),
            _scoped(selection_ledger, scope),
            _scoped(self.correction_error_ledger, scope),
        ]

        if self.correction_result is not None:
            ledgers.append(_scoped(self.correction_result.ledger, scope))

        merged = merge(*ledgers)

        return merged

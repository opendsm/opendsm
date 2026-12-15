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

"""Correction of a treatment meter's reporting-period model with its comparison
group."""

from opendsm.comparison_groups.correction.correction import (
    CorrectionResult,
    correct_reporting_model,
)
from opendsm.comparison_groups.correction.model_correction import model_correction_matrix
from opendsm.comparison_groups.correction.settings import CGCorrectionSettings



__all__ = [
    "CGCorrectionSettings",
    "CorrectionResult",
    "correct_reporting_model",
    "model_correction_matrix",
]

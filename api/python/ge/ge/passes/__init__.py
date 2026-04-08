#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""User-facing import alias for Python GE passes."""

import importlib

_pass_module = importlib.import_module("ge.pass")

DecomposePass = _pass_module.DecomposePass
FusionBasePass = _pass_module.FusionBasePass
MatchResult = _pass_module.MatchResult
PassContext = _pass_module.PassContext
PassStage = _pass_module.PassStage
PatternFusionPass = _pass_module.PatternFusionPass
clear_registered_passes = _pass_module.clear_registered_passes
get_registered_pass_by_descriptor_key = _pass_module.get_registered_pass_by_descriptor_key
get_registered_pass_dicts = _pass_module.get_registered_pass_dicts
get_registered_passes = _pass_module.get_registered_passes
register_decompose_pass = _pass_module.register_decompose_pass
register_fusion_pass = _pass_module.register_fusion_pass
CustomPassContext = _pass_module.CustomPassContext

__all__ = [
    "DecomposePass",
    "FusionBasePass",
    "MatchResult",
    "PassContext",
    "PassStage",
    "PatternFusionPass",
    "clear_registered_passes",
    "get_registered_pass_by_descriptor_key",
    "get_registered_pass_dicts",
    "get_registered_passes",
    "register_decompose_pass",
    "register_fusion_pass",
    "CustomPassContext",
]

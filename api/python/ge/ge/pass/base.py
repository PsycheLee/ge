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

"""Base definitions for Python GE passes."""

import os
import sys
import importlib
from enum import Enum
from typing import Any, List, Optional
from dataclasses import dataclass, field

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'build'))
try:
    _ge_pass_native = importlib.import_module('ge_pass_native')
    PassContext = _ge_pass_native.PassContext
except ImportError:
    class PassContext:
        def __init__(self):
            raise RuntimeError("C++ PassContext module not available. Please ensure GE is properly installed.")


class PassStage(str, Enum):
    """Python-facing pass stage names."""

    BEFORE_INFER_SHAPE = "BeforeInferShape"
    AFTER_INFER_SHAPE = "AfterInferShape"
    AFTER_ASSIGN_LOGIC_STREAM = "AfterAssignLogicStream"
    AFTER_BUILTIN_FUSION_PASS = "AfterBuiltinFusionPass"
    AFTER_ORIGIN_GRAPH_OPTIMIZE = "AfterOriginGraphOptimize"


@dataclass(frozen=True)
class MatchResult:
    """Placeholder for future native MatchResult binding."""

    captured_nodes: dict = field(default_factory=dict)
    captured_tensors: dict = field(default_factory=dict)


class FusionBasePass:
    """Python FusionBasePass contract."""

    def run(self, graph: Any, context: PassContext) -> Any:
        raise NotImplementedError("FusionBasePass.run must be implemented")

    # Keep a C++-style alias for migration convenience.
    def Run(self, graph: Any, context: PassContext) -> Any:  # noqa: N802
        return self.run(graph, context)


class PatternFusionPass(FusionBasePass):
    """Python PatternFusionPass contract."""

    def patterns(self) -> List[Any]:
        raise NotImplementedError("PatternFusionPass.patterns must be implemented")

    def Patterns(self) -> List[Any]:  # noqa: N802
        return self.patterns()

    def meet_requirements(self, match_result: MatchResult) -> bool:
        return True

    def MeetRequirements(self, match_result: MatchResult) -> bool:  # noqa: N802
        return self.meet_requirements(match_result)

    def replacement(self, match_result: MatchResult) -> Any:
        raise NotImplementedError("PatternFusionPass.replacement must be implemented")

    def Replacement(self, match_result: MatchResult) -> Any:  # noqa: N802
        return self.replacement(match_result)


class DecomposePass(FusionBasePass):
    """Python DecomposePass contract."""

    op_types: Optional[List[str]] = None

    def meet_requirements(self, node: Any) -> bool:
        return True

    def MeetRequirements(self, node: Any) -> bool:  # noqa: N802
        return self.meet_requirements(node)

    def replacement(self, node: Any) -> Any:
        raise NotImplementedError("DecomposePass.replacement must be implemented")

    def Replacement(self, node: Any) -> Any:  # noqa: N802
        return self.replacement(node)

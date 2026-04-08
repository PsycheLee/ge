#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

from __future__ import annotations

from pathlib import Path

import numpy as np

from ge.es.graph_builder import GraphBuilder
from ge.graph.types import DataType


def build_add_graph():
    builder = GraphBuilder("OfflineAddGraph")
    input_x = builder.create_input(index=0, name="input_x", data_type=DataType.DT_FLOAT, shape=[2, 3])
    input_y = builder.create_input(index=1, name="input_y", data_type=DataType.DT_FLOAT, shape=[2, 3])
    builder.set_graph_output(input_x + input_y, 0)
    return builder.build_and_reset()


def build_mul_graph():
    builder = GraphBuilder("OfflineMulGraph")
    input_x = builder.create_input(index=0, name="input_x", data_type=DataType.DT_FLOAT, shape=[2, 3])
    input_y = builder.create_input(index=1, name="input_y", data_type=DataType.DT_FLOAT, shape=[2, 3])
    builder.set_graph_output(input_x * input_y, 0)
    return builder.build_and_reset()


def create_sample_inputs():
    input_x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    input_y = np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], dtype=np.float32)
    return [input_x, input_y]


def create_mul_expected_output():
    input_x, input_y = create_sample_inputs()
    return input_x * input_y


def default_model_file() -> str:
    """单模型样例默认 om 文件。"""
    return str(Path(__file__).resolve().parents[1] / "offline_add")


def default_bundle_model_file() -> str:
    """Bundle 模型样例默认 om 文件。"""
    return str(Path(__file__).resolve().parents[1] / "offline_bundle_add_mul")

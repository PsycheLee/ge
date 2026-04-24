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

"""Python DecomposePass sample for grouped Conv2D decomposition."""

from types import ModuleType

from ge.es import GraphBuilder, TensorHolder, get_plugin
from ge.graph import Graph, Node
from ge.passes import DecomposePass, PassStage, register_decompose_pass


def _require_es_all_plugin() -> ModuleType:
    plugin = get_plugin("all")
    if plugin is None:
        raise RuntimeError(
            "未找到 ge.es plugin 'all'。请先生成并安装 gen_es_api 产生的 es_all-*.whl，"
            "并确保当前环境的 PYTHONPATH / site-packages 中可以发现该插件。"
        )
    return plugin


def _concat_tensors(plugin: ModuleType, tensors: list[TensorHolder]) -> TensorHolder:
    if hasattr(plugin, "Concat"):
        return plugin.Concat(1, tensors, len(tensors))
    if hasattr(plugin, "ConcatV2"):
        return plugin.ConcatV2(tensors, 1, N=len(tensors))
    raise RuntimeError("es_all plugin 中未找到 Concat 或 ConcatV2 接口")


@register_decompose_pass(
    name="PythonDecomposeGroupedConvToSplitedPass",
    stage=PassStage.AFTER_INFER_SHAPE,
    op_types=["Conv2D"],
)
class PythonDecomposeGroupedConvToSplitedPass(DecomposePass):
    """Split grouped Conv2D into Split + Conv2D + Concat."""

    def meet_requirements(self, node: Node) -> bool:
        print("Define MeetRequirements for DecomposeGroupedConvToSplitedPass")
        try:
            groups = node.get_attr("groups")
            data_format = node.get_attr("data_format")
        except RuntimeError:
            print("Get attributes failed")
            return False
        return groups != 1 and data_format == "NCHW"

    def replacement(self, node: Node) -> Graph:
        print("Define Replacement for DecomposeGroupedConvToSplitedPass")
        try:
            groups = node.get_attr("groups")
            strides = node.get_attr("strides")
            pads = node.get_attr("pads")
            dilations = node.get_attr("dilations")
            data_format = node.get_attr("data_format")
        except RuntimeError as exc:
            raise RuntimeError("Get attributes failed") from exc

        plugin = _require_es_all_plugin()
        split = getattr(plugin, "Split", None)
        conv2d = getattr(plugin, "Conv2D", None)
        if split is None or conv2d is None:
            raise RuntimeError("es_all plugin 中缺少 Split 或 Conv2D 接口")

        builder = GraphBuilder("replacement")
        input_tensor, filter_tensor = builder.create_inputs(2)
        input_slices = split(1, input_tensor, groups, num_split=groups)
        filter_slices = split(0, filter_tensor, groups, num_split=groups)

        conv_outputs: list[TensorHolder] = []
        for input_slice, filter_slice in zip(input_slices, filter_slices):
            conv_outputs.append(
                conv2d(
                    input_slice,
                    filter_slice,
                    None,
                    None,
                    strides,
                    pads,
                    dilations,
                    1,
                    data_format,
                )
            )

        result = _concat_tensors(plugin, conv_outputs)
        return builder.build_and_reset([result])


if __name__ == "__main__":
    print("PythonDecomposeGroupedConvToSplitedPass 已注册。")
    print("请先生成并安装 gen_es_api 产出的 es_all-*.whl，然后通过 ASCEND_GE_PY_PASS_PATH 指向本文件，例如：")
    print("  export ASCEND_GE_PY_PASS_PATH=$PWD/python/src/test_python_decompose_pass.py")

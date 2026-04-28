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

"""Python FusionBasePass sample equivalent to ConvTransFormatPass (C++ graph_base sample)."""

from __future__ import annotations

from collections import deque
from typing import Iterable

from ge.graph import Graph, Node
from ge.passes import FusionBasePass, PassStage, register_fusion_pass


_TARGET_TYPES = {"Conv2D", "Conv2DV2"}
_PERM1 = [0, 2, 3, 1]
_PERM2 = [0, 3, 1, 2]


def _is_match_any_of_type(node_type: str) -> bool:
    return node_type in _TARGET_TYPES


def _get_const_list_int(node: Node, attr_name: str) -> list[int] | None:
    try:
        value = node.get_attr(attr_name)
    except RuntimeError:
        return None

    # value is expected to be ge.graph.Tensor
    try:
        data = value.data  # TensorLike
    except Exception:
        return None

    if isinstance(data, list) and all(isinstance(x, int) for x in data):
        return [int(x) for x in data]
    return None


def _judge_transpose_perm(transpose_node: Node, cnt: int) -> tuple[bool, int]:
    # perm is input #1 of Transpose: (data, perm)
    try:
        perm_node, _ = transpose_node.get_in_data_nodes_and_port_indexes(1)
    except RuntimeError:
        return False, cnt

    if perm_node.type != "Const":
        return False, cnt

    perm = _get_const_list_int(perm_node, "value")
    if perm is None:
        return False, cnt

    if cnt == 0 and perm == _PERM1:
        return True, 1
    if cnt == 1 and perm == _PERM2:
        return True, 2
    return False, cnt


def _remove_transpose_and_relink(graph: Graph, transpose_node: Node) -> bool:
    try:
        data_node, data_out_idx = transpose_node.get_in_data_nodes_and_port_indexes(0)
        perm_node, perm_out_idx = transpose_node.get_in_data_nodes_and_port_indexes(1)
    except RuntimeError:
        return False

    try:
        graph.remove_edge(data_node, int(data_out_idx), transpose_node, 0)
        graph.remove_edge(perm_node, int(perm_out_idx), transpose_node, 1)
    except RuntimeError:
        return False

    try:
        out_edges = transpose_node.get_out_data_nodes_and_port_indexes(0)
    except RuntimeError:
        return False

    for out_node, out_in_idx in out_edges:
        try:
            graph.remove_edge(transpose_node, 0, out_node, int(out_in_idx))
            graph.add_data_edge(data_node, int(data_out_idx), out_node, int(out_in_idx))
        except RuntimeError:
            return False

    try:
        graph.remove_node(perm_node)
        graph.remove_node(transpose_node)
    except RuntimeError:
        return False
    return True


def _delete_transpose_pair_behind_if_exist(graph: Graph, conv_node: Node) -> bool:
    q: deque[Node] = deque()
    transpose_cnt = 0

    for out_idx in range(conv_node.get_outputs_size()):
        for out_node, _ in conv_node.get_out_data_nodes_and_port_indexes(out_idx):
            q.append(out_node)

    visited = set()
    while q:
        node = q.popleft()
        if node._handle.value in visited:  # type: ignore[attr-defined]
            continue
        visited.add(node._handle.value)  # type: ignore[attr-defined]

        for out_idx in range(node.get_outputs_size()):
            for out_node, _ in node.get_out_data_nodes_and_port_indexes(out_idx):
                q.append(out_node)

        if node.type != "Transpose":
            continue

        matched, new_cnt = _judge_transpose_perm(node, transpose_cnt)
        if not matched:
            continue

        if not _remove_transpose_and_relink(graph, node):
            return False

        transpose_cnt = new_cnt
        if transpose_cnt == 2:
            return True

    return True


def _find_nchw_conv_nodes(graph: Graph) -> list[Node]:
    conv_nodes: list[Node] = []
    for node in graph.get_direct_nodes():
        if not _is_match_any_of_type(node.type):
            continue
        try:
            fmt = node.get_attr("data_format")
        except RuntimeError:
            continue
        if fmt == "NCHW":
            conv_nodes.append(node)
    return conv_nodes


@register_fusion_pass(name="PythonConvTransFormatPass", stage=PassStage.BEFORE_INFER_SHAPE)
class PythonConvTransFormatPass(FusionBasePass):
    def run(self, graph: Graph, context) -> bool:
        print("PythonConvTransFormatPass is starting")
        conv_nodes = _find_nchw_conv_nodes(graph)
        if not conv_nodes:
            return True

        for node in conv_nodes:
            try:
                node.set_attr("data_format", "NHWC")
            except RuntimeError:
                return False
            if not _delete_transpose_pair_behind_if_exist(graph, node):
                return False

        print("PythonConvTransFormatPass completed")
        return True


if __name__ == "__main__":
    print("PythonConvTransFormatPass 已注册。")
    print("请通过 ASCEND_GE_PY_PASS_PATH 指向本文件，例如：")
    print("  export ASCEND_GE_PY_PASS_PATH=$PWD/python/src/python_modify_conv_data_format_pass.py")


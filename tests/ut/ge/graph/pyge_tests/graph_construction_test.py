#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

"""
Graph Construction Test - 使用 pytest 框架
测试使用 es_ut_test 包的算子接口进行图构建
"""

import pytest

try:
    from ge.es.graph_builder import GraphBuilder, TensorHolder
    from ge.graph import Graph, Tensor
    from ge.graph.types import DataType, Format
    from es_ut_test import phony_1i_1o, Add, Const
except Exception as e:
    import traceback
    print(f'Error: {e}')
    traceback.print_exc()


class TestGraphConstruction:
    """Graph construction test using es_ut_test operators"""

    @pytest.fixture
    def builder(self):
        """创建 GraphBuilder 实例的 fixture"""
        return GraphBuilder("test_graph")

    def test_basic_graph_construction(self, builder):
        """测试基本的图构建功能 - 使用 phony_1i_1o 算子"""
        # 创建输入 tensor
        input_tensor = builder.create_input(
            index=0,
            name="input",
            data_type=DataType.DT_FLOAT,
            format=Format.FORMAT_NCHW,
            shape=[1, 3, 224, 224]
        )
        assert input_tensor is not None
        
        # 使用 es_ut_test 包中的 phony_1i_1o 算子
        output_tensor = phony_1i_1o(input_tensor, index=1)
        assert isinstance(output_tensor, TensorHolder)
        
        # 再用 Add 算子连接
        result_tensor = Add(output_tensor, input_tensor)
        assert isinstance(result_tensor, TensorHolder)
        
        # 设置输出
        builder.set_graph_output(result_tensor, 0)
        
        # 构建图
        graph = builder.build()
        assert isinstance(graph, Graph)
        assert graph.name == "test_graph"
        
        # 验证图包含节点
        nodes = graph.get_all_nodes()
        assert len(nodes) > 0
        
        # 验证包含预期的节点类型
        node_types = [node.type for node in nodes]
        assert "Data" in node_types
        assert "phony_1i_1o" in node_types
        assert "Add" in node_types
        assert "NetOutput" in node_types
        
        # 验证节点数量
        node_type_count = {}
        for node_type in node_types:
            node_type_count[node_type] = node_type_count.get(node_type, 0) + 1
        
        assert node_type_count.get("Data") == 1
        assert node_type_count.get("phony_1i_1o") == 1
        assert node_type_count.get("Add") == 1
        assert node_type_count.get("NetOutput") == 1
        
        # 验证连边关系
        # 找到各个节点
        data_node = None
        phony_node = None
        add_node = None
        netoutput_node = None
        
        for node in nodes:
            if node.type == "Data":
                data_node = node
            elif node.type == "phony_1i_1o":
                phony_node = node
            elif node.type == "Add":
                add_node = node
            elif node.type == "NetOutput":
                netoutput_node = node
        
        assert data_node is not None
        assert phony_node is not None
        assert add_node is not None
        assert netoutput_node is not None
        
        # 验证 phony_1i_1o 的输入连接到 Data
        phony_in_node, phony_in_port = phony_node.get_in_data_nodes_and_port_indexes(0)
        assert phony_in_node.name == data_node.name
        assert phony_in_port == 0
        
        # 验证 Add 的两个输入
        add_in0_node, add_in0_port = add_node.get_in_data_nodes_and_port_indexes(0)
        assert add_in0_node.name == phony_node.name
        assert add_in0_port == 0
        
        add_in1_node, add_in1_port = add_node.get_in_data_nodes_and_port_indexes(1)
        assert add_in1_node.name == data_node.name
        assert add_in1_port == 0
        
        # 验证 NetOutput 的输入连接到 Add
        netoutput_in_node, netoutput_in_port = netoutput_node.get_in_data_nodes_and_port_indexes(0)
        assert netoutput_in_node.name == add_node.name
        assert netoutput_in_port == 0

    def test_const_graph_construction(self, builder):
        input_tensor = builder.create_input(
            index=0,
            name="input",
            data_type=DataType.DT_FLOAT,
            format=Format.FORMAT_NCHW,
            shape=[1, 3, 224, 224]
        )
        tensor = Tensor([1,2,3,4,5], shape=[1, 3, 224, 224])

        const = Const(builder, value=tensor)
        assert isinstance(const, TensorHolder)

        input_tensor1 = Add(input_tensor, const)
        assert isinstance(input_tensor1, TensorHolder)

        builder.set_graph_output(input_tensor1, 0)
        graph = builder.build()
        graph.set_attr("float_attr", 3.14)

        # 验证图包含节点
        nodes = graph.get_all_nodes()
        assert len(nodes) > 0

        # 验证包含预期的节点类型
        node_types = [node.type for node in nodes]
        assert "Data" in node_types
        assert "Const" in node_types
        assert "Add" in node_types
        assert "NetOutput" in node_types

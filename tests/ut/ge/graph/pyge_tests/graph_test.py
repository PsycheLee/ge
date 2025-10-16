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
Graph 功能测试 - 使用 pytest 框架
测试 graph.py 中的 Graph 类的各种功能
"""

import pytest
import sys
import os
import ctypes

# 添加 ge 到 Python 路径
try:
    from ge.graph import Graph
    from ge.graph._attr import _AttrValue as AttrValue
    from ge.graph.types import AttrValueType, DataType
except ImportError as e:
    pytest.skip(f"无法导入 ge 模块: {e}", allow_module_level=True)


class TestGraph:
    """Graph 功能测试类"""

    @pytest.fixture
    def graph(self):
        """创建 Graph 实例的 fixture"""
        return Graph("test_graph")

    def test_graph_creation(self):
        """测试 Graph 创建"""
        graph = Graph("my_graph")
        assert graph is not None
        assert hasattr(graph, '_handle')
        assert hasattr(graph, 'name')

    def test_graph_creation_with_default_name(self):
        """测试使用默认名称创建 Graph"""
        graph = Graph()
        assert graph is not None
        assert graph.name == "graph"

    def test_graph_creation_invalid_name(self):
        """测试无效名称创建 Graph"""
        with pytest.raises(TypeError, match="Graph name must be a string"):
            Graph(123)

    def test_graph_create_from_invalid(self):
        """测试从无效指针创建 Graph"""
        with pytest.raises(ValueError, match="Graph pointer cannot be None"):
            Graph._create_from(None)

    def test_graph_name_property(self, graph):
        """测试 Graph name 属性"""
        name = graph.name
        assert isinstance(name, str)
        assert name == "test_graph"

    def test_get_all_nodes(self, graph):
        """测试获取所有节点"""
        nodes = graph.get_all_nodes()
        assert isinstance(nodes, list)
        # 新创建的图应该没有节点
        assert len(nodes) == 0

    def test_get_attr(self, graph):
        """测试获取属性"""
        # 先设置一个属性
        graph.set_attr("test_attr", "test_value")
        
        # 获取属性
        retrieved_attr = graph.get_attr("test_attr")
        assert isinstance(retrieved_attr, str)
        assert retrieved_attr == "test_value"

    def test_get_attr_invalid_key(self, graph):
        """测试获取无效键属性"""
        with pytest.raises(TypeError, match="Attribute key must be a string"):
            graph.get_attr(123)

    def test_set_attr(self, graph):
        """测试设置属性"""
        # 设置属性
        graph.set_attr("test_attr", "test_value")
        
        # 验证设置成功
        retrieved_attr = graph.get_attr("test_attr")
        assert retrieved_attr == "test_value"

    def test_set_attr_invalid_key(self, graph):
        """测试设置无效键属性"""
        with pytest.raises(TypeError, match="Attribute key must be a string"):
            graph.set_attr(123, "test_value")

    def test_copy_not_supported(self, graph):
        """测试复制不支持"""
        with pytest.raises(RuntimeError, match="Graph does not support copy"):
            graph.__copy__()

    def test_deepcopy_not_supported(self, graph):
        """测试深复制不支持"""
        with pytest.raises(RuntimeError, match="Graph does not support deepcopy"):
            graph.__deepcopy__({})

    def test_attr_operations_with_different_types(self, graph):
        """测试不同属性类型的操作"""
        # 测试字符串属性
        graph.set_attr("str_attr", "hello")
        retrieved_str = graph.get_attr("str_attr")
        assert retrieved_str == "hello"

        # 测试整数属性
        graph.set_attr("int_attr", 42)
        retrieved_int = graph.get_attr("int_attr")
        assert retrieved_int == 42

        # 测试浮点数属性
        graph.set_attr("float_attr", 3.14)
        retrieved_float = graph.get_attr("float_attr")
        assert abs(retrieved_float - 3.14) < 1e-6

        # 测试布尔属性
        graph.set_attr("bool_attr", True)
        retrieved_bool = graph.get_attr("bool_attr")
        assert retrieved_bool is True

    def test_attr_operations_with_lists(self, graph):
        """测试列表属性操作"""
        # 测试整数列表
        graph.set_attr("int_list_attr", [1, 2, 3, 4])
        retrieved_int_list = graph.get_attr("int_list_attr")
        assert retrieved_int_list == [1, 2, 3, 4]

        # 测试浮点数列表
        graph.set_attr("float_list_attr", [1.0, 2.0, 3.0])
        retrieved_float_list = graph.get_attr("float_list_attr")
        assert len(retrieved_float_list) == 3

        # 测试字符串列表
        graph.set_attr("str_list_attr", ["hello", "world"])
        retrieved_str_list = graph.get_attr("str_list_attr")
        assert retrieved_str_list == ["hello", "world"]

    def test_multiple_attr_operations(self, graph):
        """测试多个属性操作"""
        attrs = {}
        
        # 设置多个属性
        for i in range(10):
            attr_name = f"attr_{i}"
            graph.set_attr(attr_name, f"value_{i}")
            attrs[attr_name] = f"value_{i}"
        
        # 验证所有属性
        for attr_name, expected_value in attrs.items():
            retrieved_attr = graph.get_attr(attr_name)
            assert retrieved_attr == expected_value

    def test_transfer_ownership(self):
        """测试所有权转移"""
        from ge.es.graph_builder import GraphBuilder
        builder = GraphBuilder()
        graph = builder.build()
        assert graph.name == "graph"
        assert graph._owner is None
        assert graph._owns_handle is True
        assert graph._handle is not None
        # 测试所有权转移, 当graph作为子图参数传递给builder时, 所有权转移给builder, 
        # 因转移是在es gen的If, While, Case等操作中C接口自动完成的, 所以这里仅仅是覆盖率测试
        graph._transfer_ownership_when_pass_as_subgraph(builder)
        assert graph._owner is not None
        assert graph._owner == builder
        assert graph._owns_handle is False
        assert graph._handle is not None
        assert graph.name == "graph"
        with pytest.raises(RuntimeError, match="Graph :graph already has an new owner builder :graph, cannot transfer ownership again"):
            graph._transfer_ownership_when_pass_as_subgraph(builder)
        # 还原为了避免内存泄漏
        graph._owns_handle = True

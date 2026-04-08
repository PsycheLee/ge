#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
aclgrph 模块功能测试 - 使用 pytest 框架
测试 aclgrph.py 中的离线图编译相关接口
"""

import copy
import ctypes
import os
import tempfile
from pathlib import Path

import pytest

try:
    from ge.aclgrph import (
        GraphWithOptions,
        ModelBuffer,
        aclgrph_build_finalize,
        aclgrph_build_initialize,
        aclgrph_build_model,
        aclgrph_bundle_build_model,
        aclgrph_bundle_save_model,
        aclgrph_save_model,
    )
    from ge._capi.pyaclgrph_wrapper import get_aclgrph_wrapper_lib, is_aclgrph_wrapper_lib_loaded
    from ge.es.graph_builder import GraphBuilder
    from ge.es import TensorHolder
    from ge.es.ut_test import Add
    from ge.graph import Graph
    from ge.graph.types import DataType
except ImportError as e:
    pytest.skip(f"无法导入 ge 模块: {e}", allow_module_level=True)


def _build_simple_add_graph(name="test_add_graph"):
    """构建一个简单的 Add 图用于测试"""
    builder = GraphBuilder(name)
    input_x = builder.create_input(index=0, name="input_x", data_type=DataType.DT_FLOAT, shape=[2, 3])
    input_y = builder.create_input(index=1, name="input_y", data_type=DataType.DT_FLOAT, shape=[2, 3])
    builder.set_graph_output(input_x + input_y, 0)
    return builder.build_and_reset()


class TestAclgrphWrapperLib:
    """测试 aclgrph wrapper 库加载工具函数"""

    def test_lib_is_loaded(self):
        assert is_aclgrph_wrapper_lib_loaded() is True

    def test_get_lib_not_none(self):
        lib = get_aclgrph_wrapper_lib()
        assert lib is not None


class TestGraphWithOptions:
    """测试 GraphWithOptions 数据类"""

    def test_valid_construction(self):
        g = Graph("test_graph")
        gwo = GraphWithOptions(g, {"key": "val"})
        assert gwo.graph is g
        assert gwo.build_options == {"key": "val"}

    def test_default_options(self):
        gwo = GraphWithOptions(Graph("test_graph"))
        assert gwo.build_options == {}

    def test_none_options_normalized_to_empty(self):
        gwo = GraphWithOptions(Graph("test_graph"), None)
        assert gwo.build_options == {}

    def test_invalid_graph_type(self):
        with pytest.raises(TypeError, match="graph must be a Graph"):
            GraphWithOptions("not_a_graph", {})

    def test_invalid_options_type(self):
        with pytest.raises(TypeError, match="build_options must be a dictionary"):
            GraphWithOptions(Graph("test_graph"), "invalid")

    def test_non_string_option_key(self):
        with pytest.raises(TypeError, match="build_options keys and values must be strings"):
            GraphWithOptions(Graph("test_graph"), {1: "val"})

    def test_non_string_option_value(self):
        with pytest.raises(TypeError, match="build_options keys and values must be strings"):
            GraphWithOptions(Graph("test_graph"), {"key": 1})

    def test_multiple_options(self):
        opts = {"input_format": "ND", "precision_mode_v2": "fp16"}
        gwo = GraphWithOptions(Graph("test_graph"), opts)
        assert gwo.build_options == opts


class TestModelBuffer:
    """测试 ModelBuffer 类"""

    def test_direct_init_raises(self):
        """ModelBuffer 不能直接实例化"""
        with pytest.raises(RuntimeError, match="ModelBuffer objects should not be created directly"):
            ModelBuffer()

    def test_create_from_none_raises(self):
        """None handle 不能创建 ModelBuffer"""
        with pytest.raises(ValueError, match="Failed to create ModelBuffer"):
            ModelBuffer._create_from(None)

    def test_copy_raises(self):
        """ModelBuffer 不支持 copy"""
        model = ModelBuffer._create_from(ctypes.c_void_p(0x1))
        model._owns_handle = False
        with pytest.raises(RuntimeError, match="ModelBuffer does not support copy"):
            copy.copy(model)

    def test_deepcopy_raises(self):
        """ModelBuffer 不支持 deepcopy"""
        model = ModelBuffer._create_from(ctypes.c_void_p(0x1))
        model._owns_handle = False
        with pytest.raises(RuntimeError, match="ModelBuffer does not support deepcopy"):
            copy.deepcopy(model)

    def test_create_from_valid_handle(self):
        """从有效 handle 创建 ModelBuffer"""
        model = ModelBuffer._create_from(ctypes.c_void_p(0x1))
        assert model._owns_handle is True
        model._owns_handle = False


class TestBuildInitialize:
    """测试 aclgrph_build_initialize 参数校验"""

    def test_invalid_options_type_string(self):
        with pytest.raises(TypeError, match="global_options must be a dictionary"):
            aclgrph_build_initialize("bad")

    def test_invalid_options_type_list(self):
        with pytest.raises(TypeError, match="global_options must be a dictionary"):
            aclgrph_build_initialize([1, 2])

    def test_invalid_option_key_type(self):
        with pytest.raises(TypeError, match="global_options keys and values must be strings"):
            aclgrph_build_initialize({1: "v"})

    def test_invalid_option_value_type(self):
        with pytest.raises(TypeError, match="global_options keys and values must be strings"):
            aclgrph_build_initialize({"k": 2})

    def test_success_and_finalize(self):
        """测试初始化和反初始化的完整流程"""
        from ge._capi.pyes_graph_builder_wrapper import _dir
        # /home/dh/ge/cmake-build-debug/tests/ge/ut/ge/graph/pyge_tests/ge_py_install/ge/_capi
        # /home/dh/ge/cmake-build-debug/tests/ge/opp

        opp_path = Path(_dir).parents[6] / "opp"
        aclgrph_build_initialize({"ge.socVersion": "Ascend910B1", "ge.host_env_os": "linux", "ge.host_env_cpu": "x86_64", "ge.opp_path": opp_path})
        aclgrph_build_finalize()
    #
    # def test_success_with_none(self):
    # def test_success_with_none(self):
    #     aclgrph_build_initialize(None)
    #     aclgrph_build_finalize()
    #
    # def test_success_default_arg(self):
    #     aclgrph_build_initialize()
    #     aclgrph_build_finalize()
    #
    # def test_success_with_multiple_options(self):
    #     aclgrph_build_initialize({"ge.socVersion": "Ascend910B1", "ge.exec.deviceId": "0"})
    #     aclgrph_build_finalize()
    #
    # def test_finalize_without_initialize(self):
    #     """未初始化直接 finalize 不会崩溃"""
    #     aclgrph_build_finalize()


class TestBuildModel:
    """测试 aclgrph_build_model 参数校验"""

    def test_invalid_graph_type_string(self):
        with pytest.raises(TypeError, match="graph must be a Graph"):
            aclgrph_build_model("not_a_graph")

    def test_invalid_graph_type_int(self):
        with pytest.raises(TypeError, match="graph must be a Graph"):
            aclgrph_build_model(123)

    def test_invalid_options_type(self):
        with pytest.raises(TypeError, match="build_options must be a dictionary"):
            aclgrph_build_model(Graph("test_graph"), "bad")

    def test_invalid_option_key_type(self):
        with pytest.raises(TypeError, match="build_options keys and values must be strings"):
            aclgrph_build_model(Graph("test_graph"), {1: "v"})

    def test_invalid_option_value_type(self):
        with pytest.raises(TypeError, match="build_options keys and values must be strings"):
            aclgrph_build_model(Graph("test_graph"), {"k": 1})

    # def test_build_model_without_initialize_raises(self):
    #     """未初始化时编译模型应该失败"""
    #     # aclgrph_build_finalize()
    #     with pytest.raises(RuntimeError, match="Failed to build model"):
    #         aclgrph_build_model(Graph("test_graph"), {"input_format": "ND"})


class TestSaveModel:
    """测试 aclgrph_save_model 参数校验"""

    def test_invalid_output_file_type_int(self):
        model = ModelBuffer._create_from(ctypes.c_void_p(0x1))
        model._owns_handle = False
        with pytest.raises(TypeError, match="output_file must be a string"):
            aclgrph_save_model(123, model)

    def test_invalid_output_file_type_list(self):
        model = ModelBuffer._create_from(ctypes.c_void_p(0x1))
        model._owns_handle = False
        with pytest.raises(TypeError, match="output_file must be a string"):
            aclgrph_save_model(["out.om"], model)

    def test_invalid_model_type_string(self):
        with pytest.raises(TypeError, match="model must be a ModelBuffer"):
            aclgrph_save_model("test.om", "not_model")

    def test_invalid_model_type_none(self):
        with pytest.raises(TypeError, match="model must be a ModelBuffer"):
            aclgrph_save_model("test.om", None)


class TestBundleBuildModel:
    """测试 aclgrph_bundle_build_model 参数校验"""

    def test_invalid_container_type_string(self):
        with pytest.raises(TypeError, match="graph_with_options must be a list"):
            aclgrph_bundle_build_model("bad")

    def test_invalid_container_type_dict(self):
        with pytest.raises(TypeError, match="graph_with_options must be a list"):
            aclgrph_bundle_build_model({})

    def test_empty_list(self):
        with pytest.raises(ValueError, match="graph_with_options size must be larger than 1"):
            aclgrph_bundle_build_model([])

    def test_invalid_item_type_graph(self):
        with pytest.raises(TypeError, match="Each item in graph_with_options must be a GraphWithOptions"):
            aclgrph_bundle_build_model([Graph("test_graph")])

    def test_invalid_item_type_string(self):
        with pytest.raises(TypeError, match="Each item in graph_with_options must be a GraphWithOptions"):
            aclgrph_bundle_build_model(["bad"])

    def test_invalid_options_size(self):
        with pytest.raises(ValueError, match="graph_with_options size must be larger than 1"):
            aclgrph_bundle_build_model([
                GraphWithOptions(Graph("g1"), {"input_format": "ND", }),
            ])

    # def test_bundle_build_without_initialize_raises(self):
    #     """未初始化时 bundle 编译应该失败"""
    #     aclgrph_build_finalize()
    #     with pytest.raises(RuntimeError, match="Failed to build bundle model"):
    #         aclgrph_bundle_build_model([
    #             GraphWithOptions(Graph("g1"), {"input_format": "ND", }),
    #             GraphWithOptions(Graph("g2"), {"input_format": "ND", }),
    #         ])


class TestBundleSaveModel:
    """测试 aclgrph_bundle_save_model 参数校验"""

    def test_invalid_output_file_type_int(self):
        model = ModelBuffer._create_from(ctypes.c_void_p(0x1))
        model._owns_handle = False
        with pytest.raises(TypeError, match="output_file must be a string"):
            aclgrph_bundle_save_model(999, model)

    def test_invalid_output_file_type_none(self):
        model = ModelBuffer._create_from(ctypes.c_void_p(0x1))
        model._owns_handle = False
        with pytest.raises(TypeError, match="output_file must be a string"):
            aclgrph_bundle_save_model(None, model)

    def test_invalid_model_type_string(self):
        with pytest.raises(TypeError, match="model must be a ModelBuffer"):
            aclgrph_bundle_save_model("bundle.om", "not_model")

    def test_invalid_model_type_int(self):
        with pytest.raises(TypeError, match="model must be a ModelBuffer"):
            aclgrph_bundle_save_model("bundle.om", 42)


class TestBuildAndSaveModel:
    """测试 build_model 和 save_model 的正常完整流程"""

    def test_build_model_success(self, monkeypatch):
        """初始化后编译模型应返回 ModelBuffer"""
        from ge._capi.pyes_graph_builder_wrapper import get_generated_lib, _dir
        def mock_get_math_lib(self):
            return get_generated_lib("libes_ut_test.so")
        monkeypatch.setattr(TensorHolder, '_get_math_operator_lib', mock_get_math_lib)


        print("--------------------dir:", _dir)

        graph = _build_simple_add_graph()
        aclgrph_build_initialize({"ge.socVersion": "Ascend910B1"})
        try:
            model = aclgrph_build_model(graph, {"input_format": "ND"})
            assert isinstance(model, ModelBuffer)
            assert model.length > 0
        finally:
            aclgrph_build_finalize()

    def test_build_model_without_options(self):
        """不传 build_options 也能编译"""
        graph = _build_simple_add_graph("no_opts_graph")
        aclgrph_build_initialize({"ge.socVersion": "Ascend910B1"})
        try:
            model = aclgrph_build_model(graph)
            assert isinstance(model, ModelBuffer)
            assert model.length > 0
        finally:
            aclgrph_build_finalize()

    def test_build_model_to_bytes(self):
        """编译后的 ModelBuffer 可以导出为 bytes"""
        graph = _build_simple_add_graph("to_bytes_graph")
        aclgrph_build_initialize({"ge.socVersion": "Ascend910B1"})
        try:
            model = aclgrph_build_model(graph, {"input_format": "ND"})
            data = model.to_bytes()
            assert isinstance(data, bytes)
            assert len(data) == model.length
            assert len(data) > 0
        finally:
            aclgrph_build_finalize()

    def test_save_model_success(self):
        """编译后可以保存为 om 文件"""
        graph = _build_simple_add_graph("save_graph")
        aclgrph_build_initialize({"ge.socVersion": "Ascend910B1"})
        try:
            model = aclgrph_build_model(graph, {"input_format": "ND"})
            with tempfile.TemporaryDirectory() as tmpdir:
                om_path = os.path.join(tmpdir, "test_model.om")
                aclgrph_save_model(om_path, model)
                assert os.path.exists(om_path)
                assert os.path.getsize(om_path) > 0
        finally:
            aclgrph_build_finalize()

    def test_full_build_save_flow(self):
        """完整流程：初始化 -> 编译 -> 导出bytes -> 保存文件 -> 反初始化"""
        graph = _build_simple_add_graph("full_flow_graph")
        aclgrph_build_initialize({"ge.socVersion": "Ascend910B1"})
        try:
            model = aclgrph_build_model(graph, {"input_format": "ND"})
            assert isinstance(model, ModelBuffer)
            assert model.length > 0

            data = model.to_bytes()
            assert len(data) == model.length

            with tempfile.TemporaryDirectory() as tmpdir:
                om_path = os.path.join(tmpdir, "full_flow.om")
                aclgrph_save_model(om_path, model)
                assert os.path.exists(om_path)
                file_size = os.path.getsize(om_path)
                assert file_size > 0
        finally:
            aclgrph_build_finalize()


# ---------------------------------------------------------------------------
# 正常场景：bundle_build_model -> bundle_save_model
# ---------------------------------------------------------------------------
class TestBundleBuildAndSaveModel:
    """测试 bundle_build_model 和 bundle_save_model 的正常完整流程"""

    def test_bundle_build_model_success(self):
        """初始化后 bundle 编译多个图应返回 ModelBuffer"""
        graph1 = _build_simple_add_graph("bundle_g1")
        graph2 = _build_simple_add_graph("bundle_g2")
        aclgrph_build_initialize({"ge.socVersion": "Ascend910B1"})
        try:
            model = aclgrph_bundle_build_model([
                GraphWithOptions(graph1, {"input_format": "ND"}),
                GraphWithOptions(graph2, {"input_format": "ND"}),
            ])
            assert isinstance(model, ModelBuffer)
            assert model.length > 0
        finally:
            aclgrph_build_finalize()

    def test_bundle_save_model_success(self):
        """bundle 编译后可以保存为 om 文件"""
        graph1 = _build_simple_add_graph("bundle_save_g1")
        graph2 = _build_simple_add_graph("bundle_save_g2")
        aclgrph_build_initialize({"ge.socVersion": "Ascend910B1"})
        try:
            model = aclgrph_bundle_build_model([
                GraphWithOptions(graph1, {"input_format": "ND"}),
                GraphWithOptions(graph2, {"input_format": "ND"}),
            ])
            with tempfile.TemporaryDirectory() as tmpdir:
                om_path = os.path.join(tmpdir, "bundle_model.om")
                aclgrph_bundle_save_model(om_path, model)
                assert os.path.exists(om_path)
                assert os.path.getsize(om_path) > 0
        finally:
            aclgrph_build_finalize()

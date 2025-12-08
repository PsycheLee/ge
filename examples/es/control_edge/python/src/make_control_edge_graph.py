#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright Huawei Technologies Co., Ltd 2025. All rights reserved.

import numpy as np

from ge.es.graph_builder import GraphBuilder, TensorHolder
from ge.graph import Tensor
from ge.graph.types import DataType, Format
from ge.graph import Graph, DumpFormat
from ge.ge_global import GeApi
from ge.session import Session
from ge.es.all import es_Add
from ge.es.graph_builder import control_dependency_scope


def build_control_edge_graph():
    # 1. 创建图构建器
    builder = GraphBuilder("control_dep_scope_example")
    # 2. 创建依赖源节点

    tensor_a = builder.create_scalar_float(1.0)
    tensor_b = builder.create_scalar_float(2.0)
    # 3. 使用 scope：在 scope 内创建的所有节点自动依赖 tensor_a 和 tensor_b
    with builder.control_dependency_scope([tensor_a, tensor_b]):
        # 在此 scope 内创建的节点会自动添加控制依赖
        tensor_c = builder.create_scalar_float(3.0)
        tensor_d = es_Add(tensor_a, tensor_c)
        # tensor_c 和 tensor_d 的生产节点都自动依赖 tensor_a 和 tensor_b
    # 4. 设置输出并构建
    builder.set_graph_output(tensor_d, 0)
    return builder.build_and_reset()


def dump_control_edge_graph(graph):
    graph.dump_to_file(format=DumpFormat.kOnnx, suffix="make_control_edge_graph")


def run_graph(graph) -> None:
    config = {
        "ge.exec.deviceId": "0",
        "ge.graphRunMode": "0"  # 0: 图模式, 1: 单算子模式
    }
    ge_api = GeApi()
    ret = ge_api.ge_initialize(config)
    if ret != 0:
        print(f"GE初始化失败，返回码: {ret}")
        return ret
    print("GE环境初始化成功 (Device ID: 0)")

    try:
        session = Session()
        graph_id = 1
        ret = session.add_graph(graph_id, graph)
        if ret != 0:
            print(f"添加图失败，返回码: {ret}")
            return ret
        print(f"图已添加到Session (Graph ID: {graph_id})")

        # 4. 准备输入数据
        tensor1 = Tensor(2.0, None, DataType.DT_FLOAT, Format.FORMAT_ND, [])
        tensor2 = Tensor(1.0, None, DataType.DT_FLOAT, Format.FORMAT_ND, [])
        # 创建Tensor对象
        inputs = [tensor1, tensor2]
        # 5. 运行图
        ret = session.run_graph(graph_id, inputs)
        if not ret:
            print(f"运行图失败，返回码: {ret}")
            return ret
        print("图运行成功！")
        return 0

    except Exception as e:
        print(f"[Error] 执行过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return -1

    finally:
        # 6. 清理GE环境
        print("[Info] 清理GE环境...")
        ge_api.ge_finalize()
        print("[Success] GE环境已清理")


graph = build_control_edge_graph()
dump_control_edge_graph(graph)
run_graph(graph)

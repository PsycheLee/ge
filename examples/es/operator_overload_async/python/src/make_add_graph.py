#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import traceback

import acl
from utils import copy_device_output_to_host
from ge.es.graph_builder import GraphBuilder
from ge.ge_global import GeApi
from ge.graph import DumpFormat, Tensor
from ge.graph.types import DataType, Format, Placement
from ge.session import Session

DEVICE_ID = 0
GRAPH_ID = 1


def build_overload_graph():
    # 1、创建图构建器
    builder = GraphBuilder("MakeAddGraph")
    # 2、创建图输入节点
    input_tensor_holder1 = builder.create_input(
        index=0,
        name="input1",
        data_type=DataType.DT_FLOAT,
        shape=[2, 3]
    )
    input_tensor_holder2 = builder.create_input(
        index=1,
        name="input2",
        data_type=DataType.DT_INT64,
        shape=[2, 3]
    )
    input_tensor_holder3 = builder.create_input(
        index=2,
        name="input3",
        data_type=DataType.DT_INT64,
        shape=[2, 3]
    )
    # 操作符重载
    add_tensor_holder2 = input_tensor_holder1 + input_tensor_holder2 + input_tensor_holder3
    # 3、设置图输出节点
    builder.set_graph_output(add_tensor_holder2, 0)
    # 4、构建图
    return builder.build_and_reset()

def build_overload_dynamic_graph():
    # 1、创建图构建器
    builder = GraphBuilder("MakeAddGraph")
    # 2、创建图输入节点
    input_tensor_holder1 = builder.create_input(
        index=0,
        name="input1",
        data_type=DataType.DT_FLOAT,
        shape=[-1, 3]
    )
    input_tensor_holder2 = builder.create_input(
        index=1,
        name="input2",
        data_type=DataType.DT_INT64,
        shape=[-1, 3]
    )
    input_tensor_holder3 = builder.create_input(
        index=2,
        name="input3",
        data_type=DataType.DT_INT64,
        shape=[-1, 3]
    )
    # 操作符重载
    add_tensor_holder2 = input_tensor_holder1 + input_tensor_holder2 + input_tensor_holder3
    # 3、设置图输出节点
    builder.set_graph_output(add_tensor_holder2, 0)
    # 4、构建图
    return builder.build_and_reset()


def dump_overload_graph(graph):
    graph.dump_to_file(format=DumpFormat.kOnnx, suffix="make_add_graph")


def run_graph_add_with_session(graph) -> int:
    session = None
    stream = None
    outputs = None
    graph_added = False

    try:
        session = Session()

        # ret = acl.rt.set_device(DEVICE_ID)
        # if ret != 0:
        #     raise RuntimeError(f"acl.rt.set_device failed after Session, ret={ret}")

        input0 = Tensor([1.0, 1.0, 2.0, 2.0, 3.0, 3.0], None, DataType.DT_FLOAT, Format.FORMAT_ND, [2, 3], Placement.PLACEMENT_DEVICE)
        input1 = Tensor([1, 1, 2, 2, 3, 3], None, DataType.DT_INT64, Format.FORMAT_ND, [2, 3], Placement.PLACEMENT_DEVICE)
        input2 = Tensor([1, 1, 2, 2, 3, 3], None, DataType.DT_INT64, Format.FORMAT_ND, [2, 3], Placement.PLACEMENT_DEVICE)
        print("input设置成功")

        session.add_graph(GRAPH_ID, graph)
        session.compile_graph(GRAPH_ID)
        print("session 编译成功")

        ret = acl.rt.set_device(DEVICE_ID)
        if ret != 0:
            raise RuntimeError(f"acl.rt.set_device failed before create_stream, ret={ret}")

        stream, ret = acl.rt.create_stream()
        if ret != 0:
            raise RuntimeError(f"acl.rt.create_stream failed, ret={ret}")
        print("stream 创建成功")

        ret = acl.rt.set_device(DEVICE_ID)
        if ret != 0:
            raise RuntimeError(f"acl.rt.set_device failed before run_graph_with_stream_async, ret={ret}")
        outputs = session.run_graph_with_stream_async(GRAPH_ID, stream, [input0, input1, input2])
        print("session 异步执行成功")
        ret = acl.rt.synchronize_stream(stream)
        if ret != 0:
            raise RuntimeError(f"acl.rt.synchronize_stream failed, ret={ret}")
        print("[Info] 图运行成功！")
        ok, host_outputs = copy_device_output_to_host(outputs)
        if not ok:
            raise RuntimeError("copy_device_output_to_host failed")
        for idx, tensor in enumerate(host_outputs, start=1):
            print(f"Tensor{idx}详情：{tensor}")
        return 0
    except Exception as exc:
        print(f"[Error] graph execution failed: {exc}")
        traceback.print_exc()
        return -1
    finally:
        # if outputs is not None:
        #     for tensor in outputs:
        #         tensor.close()
        if stream is not None:
            ret = acl.rt.destroy_stream(stream)
            if ret != 0:
                print(f"[Warn] acl.rt.destroy_stream failed, ret={ret}")
                return -1
        if graph_added:
            session.remove_graph(GRAPH_ID)


def run_graph(graph) -> int:
    config = {
        "ge.exec.deviceId": str(DEVICE_ID),
        "ge.graphRunMode": "0"  # 0: 图模式, 1: 单算子模式
    }
    ge_api = GeApi()
    ge_api.ge_initialize(config)
    print(f"GE环境初始化成功 (Device ID: {DEVICE_ID})")

    acl_initialized = False
    device_set = False
    try:
        ret = acl.init()
        if ret != 0:
            raise RuntimeError(f"acl.init failed, ret={ret}")
        acl_initialized = True
        print("ACL环境初始化成功")
        ret = acl.rt.set_device(DEVICE_ID)
        if ret != 0:
            raise RuntimeError(f"acl.rt.set_device failed, device_id={DEVICE_ID}, ret={ret}")
        device_set = True
        print("ACL设备设置成功 (Device ID: 0)")

        ret = run_graph_add_with_session(graph)
        if ret != 0:
            raise RuntimeError(f"run_graph_add_with_session failed, ret={ret}")
    except Exception as exc:
        print(f"[Error] graph execution failed: {exc}")
        traceback.print_exc()
        return -1
    finally:
        print("[Info] 清理运行环境...")
        if device_set:
            ret = acl.rt.reset_device(DEVICE_ID)
            if ret != 0:
                print(f"acl.rt.reset_device failed, device_id={DEVICE_ID}, ret={ret}")
                return -1
        print("ACL设备重置成功 (Device ID: 0)")
        if acl_initialized:
            ret = acl.finalize()
            if ret != 0:
                print(f"acl.finalize failed, ret={ret}")
                return -1
        print("ACL环境已清理")
        ge_api.ge_finalize()
        print("[Success] GE环境已清理")


# graph = build_overload_graph()
graph = build_overload_dynamic_graph()
dump_overload_graph(graph)
run_graph(graph)

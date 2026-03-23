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
import ctypes
from utils import copy_device_output_to_host, create_device_input_tensor, create_device_output_tensor
from ge.es.graph_builder import GraphBuilder
from ge.ge_global import GeApi
from ge.graph import DumpFormat
from ge.graph.types import DataType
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


def dump_overload_graph(graph):
    graph.dump_to_file(format=DumpFormat.kOnnx, suffix="make_add_graph")


def run_graph(graph) -> int:
    config = {
        "ge.exec.deviceId": str(DEVICE_ID),
        "ge.graphRunMode": "0"  # 0: 图模式, 1: 单算子模式
    }
    ge_api = GeApi()
    session = None
    stream = None
    device_ptrs = []
    graph_added = False
    acl_initialized = False
    device_set = False

    try:
        ge_api.ge_initialize(config)
        print(f"GE环境初始化成功 (Device ID: {DEVICE_ID})")

        ret = acl.init()
        if ret != 0:
            raise RuntimeError(f"acl.init failed, ret={ret}")
        acl_initialized = True
        print("ACL环境初始化成功")
        ret = acl.rt.set_device(DEVICE_ID)
        if ret != 0:
            raise RuntimeError(f"acl.rt.set_device failed, ret={ret}")
        device_set = True
        print("ACL设备设置成功 (Device ID: 0)")

        session = Session()

        ret = acl.rt.set_device(DEVICE_ID)
        if ret != 0:
            raise RuntimeError(f"acl.rt.set_device failed after Session, ret={ret}")
        ok, input0, input0_ptr = create_device_input_tensor([1.0, 1.0, 2.0, 2.0, 3.0, 3.0], DataType.DT_FLOAT, [2, 3])
        if not ok or input0 is None:
            raise RuntimeError("create_device_input_tensor for input0 failed")
        print("input0 设置成功")
        ok, input1, input1_ptr = create_device_input_tensor([1, 1, 2, 2, 3, 3], DataType.DT_INT64, [2, 3])
        if not ok or input1 is None:
            raise RuntimeError("create_device_input_tensor for input1 failed")
        ok, input2, input2_ptr = create_device_input_tensor([1, 1, 2, 2, 3, 3], DataType.DT_INT64, [2, 3])
        if not ok or input2 is None:
            raise RuntimeError("create_device_input_tensor for input2 failed")
        device_ptrs.extend([input0_ptr, input1_ptr, input2_ptr])
        print("input设置成功")

        ok, output0, output0_ptr = create_device_output_tensor(DataType.DT_FLOAT, [2, 3])
        if not ok or output0 is None:
            raise RuntimeError("create_device_output_tensor for output0 failed")
        device_ptrs.append(output0_ptr)
        print("output设置成功")


        session.add_graph(GRAPH_ID, graph)
        graph_added = True
        session.compile_graph(GRAPH_ID)
        print("session 编译成功")


        ret = acl.rt.set_device(DEVICE_ID)
        stream, ret = acl.rt.create_stream()
        if ret != 0:
            raise RuntimeError(f"acl.rt.create_stream failed, ret={ret}")
        print("stream 创建成功")

        ret = acl.rt.set_device(DEVICE_ID)
        outputs = session.run_graph_with_stream_async(
            GRAPH_ID, ctypes.c_void_p(stream), [input0, input1, input2], [output0]
        )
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
        print("[Info] 清理GE环境...")
        for device_ptr in reversed(device_ptrs):
            ret = acl.rt.free(device_ptr)
            if ret != 0:
                print(f"[Warn] acl.rt.free failed, ret={ret}")
        if stream is not None:
            ret = acl.rt.destroy_stream(stream)
            if ret != 0:
                print(f"[Warn] acl.rt.destroy_stream failed, ret={ret}")
        if graph_added and session is not None:
            session.remove_graph(GRAPH_ID)
        if device_set:
            ret = acl.rt.reset_device(DEVICE_ID)
            if ret != 0:
                print(f"[Warn] acl.rt.reset_device failed, ret={ret}")
        if acl_initialized:
            ret = acl.finalize()
            if ret != 0:
                print(f"[Warn] acl.finalize failed, ret={ret}")
        ge_api.ge_finalize()
        print("[Success] GE环境已清理")


graph = build_overload_graph()
dump_overload_graph(graph)
run_graph(graph)

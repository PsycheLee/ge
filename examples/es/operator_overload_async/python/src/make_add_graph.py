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
import acl

from ge.es.graph_builder import GraphBuilder
from ge.ge_global import GeApi
from ge.graph import DumpFormat, Graph, Tensor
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


def dump_overload_graph(graph: Graph) -> None:
    graph.dump_to_file(format=DumpFormat.kOnnx, suffix="make_add_graph")


def run_graph_add_with_session(graph: Graph, session: Session) -> int:
    stream = None
    graph_added = False
    try:
        #
        # ret = acl.rt.set_device(DEVICE_ID)
        # if ret != 0:
        #     raise RuntimeError(f"acl.rt.set_device failed before create_stream, ret={ret}")

        # 5. 创建Stream
        stream, ret = acl.rt.create_stream()
        if ret != 0:
            raise RuntimeError(f"acl.rt.create_stream failed, ret={ret}")
        print("stream 创建成功")

        # 申请input内存及数据传输
        input0 = Tensor([1.0, 1.0, 2.0, 2.0, 3.0, 3.0], None, DataType.DT_FLOAT, Format.FORMAT_ND, [2, 3], Placement.PLACEMENT_DEVICE)
        input1 = Tensor([1, 1, 2, 2, 3, 3], None, DataType.DT_INT64, Format.FORMAT_ND, [2, 3], Placement.PLACEMENT_DEVICE)
        input2 = Tensor([1, 1, 2, 2, 3, 3], None, DataType.DT_INT64, Format.FORMAT_ND, [2, 3], Placement.PLACEMENT_DEVICE)

        ret = acl.rt.set_device(DEVICE_ID)
        if ret != 0:
            raise RuntimeError(f"acl.rt.set_device failed before run_graph_with_stream_async, ret={ret}")
        # 添加Graph对象
        session.add_graph(GRAPH_ID, graph)
        # 编译Graph
        session.compile_graph(GRAPH_ID)
        # 异步执行Graph，输出执行结果
        device_outputs = session.run_graph_with_stream_async(GRAPH_ID, stream, [input0, input1, input2])
        # 调用aclrtSynchronizeStream接口，阻塞应用程序运行，直到指定Stream中的所有任务都完成
        ret = acl.rt.synchronize_stream(stream)
        if ret != 0:
            raise RuntimeError(f"acl.rt.synchronize_stream failed, ret={ret}")
        print("[Info] 异步执行 Graph 成功！")

        # 将Device数据传回Host
        host_outputs = []
        for device_output in device_outputs:
            host_outputs.append(device_output.to_host())
        print("output 转换成功")
        for idx, tensor in enumerate(host_outputs, start=1):
            print(f"Tensor{idx}详情：{tensor}")
        return 0
    except Exception as exc:
        print(f"[Error] graph execution failed: {exc}")
        import traceback
        traceback.print_exc()
        return -1
    finally:
        # if device_outputs is not None:
        #     for tensor in device_outputs:
        #         tensor.close()
        if stream is not None:
            ret = acl.rt.destroy_stream(stream)
            if ret != 0:
                print(f"[Warn] acl.rt.destroy_stream failed, ret={ret}")
                return -1
        if graph_added and session is not None:
            session.remove_graph(GRAPH_ID)


def run_graph(graph) -> int:
    config = {
        "ge.exec.deviceId": str(DEVICE_ID),
        "ge.graphRunMode": "0"  # 0: 图模式, 1: 单算子模式
    }
    # 1. 系统初始化
    ge_api = GeApi()
    ge_api.ge_initialize(config)
    print(f"GE环境初始化成功 (Device ID: {DEVICE_ID})")

    acl_initialized = False
    device_set = False
    try:
        # 2. 初始化acl
        ret = acl.init()
        if ret != 0:
            raise RuntimeError(f"acl.init failed, ret={ret}")
        acl_initialized = True

        # 3. 创建Session
        session = Session()
        # 4. 指定运行的Device
        ret = acl.rt.set_device(DEVICE_ID)
        if ret != 0:
            raise RuntimeError(f"acl.rt.set_device failed, device_id={DEVICE_ID}, ret={ret}")
        device_set = True

        ret = run_graph_add_with_session(graph, session)
        if ret != 0:
            raise RuntimeError(f"run_graph_add_with_session failed, ret={ret}")
    except Exception as exc:
        print(f"[Error] graph execution failed: {exc}")
        import traceback
        traceback.print_exc()
        return -1
    finally:
        # 清理运行环境
        print("[Info] 清理运行环境...")
        if device_set:
            ret = acl.rt.reset_device(DEVICE_ID)
            if ret != 0:
                print(f"acl.rt.reset_device failed, device_id={DEVICE_ID}, ret={ret}")
                return -1
        if acl_initialized:
            ret = acl.finalize()
            if ret != 0:
                print(f"acl.finalize failed, ret={ret}")
                return -1
        ge_api.ge_finalize()
        print("[Success] GE环境已清理")


# graph = build_overload_graph()
graph = build_overload_dynamic_graph()
dump_overload_graph(graph)
run_graph(graph)

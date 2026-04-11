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
"""
自定义 Allocator 示例：继承 Allocator 基类，在 malloc/free 中打印内存分配信息，
并通过 Session.register_external_allocator 注册到指定 stream。
其余图构建和执行逻辑与 make_add_graph.py 保持一致。
"""
import acl

from ge.allocator import Allocator, MemBlock
from ge.es.graph_builder import GraphBuilder
from ge.ge_global import GeApi
from ge.graph import DumpFormat, Graph, Tensor
from ge.graph.types import DataType, Format, Placement
from ge.session import Session

ACL_SUCCESS = 0
DEVICE_ID = 0
GRAPH_ID = 1
ACL_MEM_MALLOC_NORMAL_ONLY = 2
# ACL_MEMCPY_HOST_TO_DEVICE = 1
# ACL_MEMCPY_DEVICE_TO_HOST = 2


def check_ret(name: str, ret: int) -> None:
    if ret != ACL_SUCCESS:
        raise RuntimeError("{} failed, ret={}".format(name, ret))


# ---------- 自定义 Allocator ----------

class PrintingAllocator(Allocator):
    """演示用自定义 allocator：每次 malloc/free 均打印内存地址和大小。

    GE 在执行 run_graph_with_stream_async 时，会通过此 allocator 为输出 Tensor 申请设备内存。
    用户可在此处替换为自己的内存池实现。
    """

    def malloc(self, size: int) -> MemBlock:
        """申请设备内存，使用 acl.rt.malloc 完成实际分配。"""
        ptr, ret = acl.rt.malloc(size, ACL_MEM_MALLOC_NORMAL_ONLY)
        if ret != ACL_SUCCESS:
            raise RuntimeError(
                f"[PrintingAllocator] malloc failed: size={size} bytes, ret={ret}"
            )
        print(f"[PrintingAllocator] malloc: size={size} bytes, addr=0x{ptr:016x}")
        return MemBlock(addr=ptr, size=size)

    def free(self, block: MemBlock) -> None:
        """释放设备内存，使用 acl.rt.free 完成实际释放。"""
        print(
            f"[PrintingAllocator] free:  addr=0x{block.addr:016x}, size={block.size} bytes"
        )
        ret = acl.rt.free(block.addr)
        if ret != ACL_SUCCESS:
            print(f"[PrintingAllocator] WARNING: free returned non-zero: ret={ret}")


# ---------- 图构建（与 make_add_graph.py 一致）----------

def build_overload_dynamic_graph():
    builder = GraphBuilder("MakeAddGraph")
    input_tensor_holder1 = builder.create_input(
        index=0, name="input1", data_type=DataType.DT_FLOAT, shape=[-1, 3]
    )
    input_tensor_holder2 = builder.create_input(
        index=1, name="input2", data_type=DataType.DT_INT64, shape=[-1, 3]
    )
    input_tensor_holder3 = builder.create_input(
        index=2, name="input3", data_type=DataType.DT_INT64, shape=[-1, 3]
    )
    add_tensor_holder = input_tensor_holder1 + input_tensor_holder2 + input_tensor_holder3
    builder.set_graph_output(add_tensor_holder, 0)
    return builder.build_and_reset()


def dump_overload_graph(graph: Graph) -> None:
    graph.dump_to_file(format=DumpFormat.kOnnx, suffix="make_add_graph")


# ---------- 图执行（注册自定义 allocator）----------

def run_graph_add_with_session(graph: Graph, session: Session) -> int:
    stream = None
    allocator_registered = False
    try:
        # 5. 创建 Stream
        stream, ret = acl.rt.create_stream()
        check_ret("acl.rt.create_stream", ret)

        # 6. 注册自定义 allocator
        allocator = PrintingAllocator()
        session.register_external_allocator(stream, allocator)
        allocator_registered = True
        print("[Info] 自定义 allocator 已注册到 stream")

        # 7. 创建 device input
        input0 = Tensor(
            [1.0, 1.0, 2.0, 2.0, 3.0, 3.0], None,
            DataType.DT_FLOAT, Format.FORMAT_ND, [2, 3], Placement.PLACEMENT_DEVICE
        )
        input1 = Tensor(
            [1, 1, 2, 2, 3, 3], None,
            DataType.DT_INT64, Format.FORMAT_ND, [2, 3], Placement.PLACEMENT_DEVICE
        )
        input2 = Tensor(
            [1, 1, 2, 2, 3, 3], None,
            DataType.DT_INT64, Format.FORMAT_ND, [2, 3], Placement.PLACEMENT_DEVICE
        )

        # 8. 添加 Graph
        session.add_graph(GRAPH_ID, graph)

        # 9. 异步执行：GE 将通过 PrintingAllocator.malloc 为输出分配内存
        device_outputs = session.run_graph_with_stream_async(
            GRAPH_ID, stream, [input0, input1, input2]
        )

        # 10. 等待 stream 上的任务完成
        check_ret("acl.rt.synchronize_stream", acl.rt.synchronize_stream(stream))
        print("[Info] 异步执行 Graph 成功！")

        # 11. 将 Device 数据传回 Host
        host_outputs = [device_output.to_host() for device_output in device_outputs]
        for idx, tensor in enumerate(host_outputs, start=1):
            print(f"Tensor{idx} 详情：{tensor}")
        return 0
    finally:
        # 12. 清理：先 unregister allocator，再销毁 stream
        print("[Info] 清理运行环境...")
        if allocator_registered:
            session.unregister_external_allocator(stream)
            print("[Info] 自定义 allocator 已注销")
        if stream is not None:
            check_ret("acl.rt.destroy_stream", acl.rt.destroy_stream(stream))


def run_graph(graph: Graph) -> int:
    config = {
        "ge.exec.deviceId": str(DEVICE_ID),
        "ge.graphRunMode": "0",
    }
    ge_api = GeApi()
    ge_api.ge_initialize(config)
    print(f"GE 环境初始化成功 (Device ID: {DEVICE_ID})")

    try:
        check_ret("acl.init", acl.init())
        session = Session()
        check_ret("acl.rt.set_device", acl.rt.set_device(DEVICE_ID))
        return run_graph_add_with_session(graph, session)
    except Exception as e:
        print(f"[Error] 执行过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return -1
    finally:
        acl.rt.reset_device(DEVICE_ID)
        acl.finalize()
        ge_api.ge_finalize()
        print("[Success] 运行环境已清理")


graph = build_overload_dynamic_graph()
dump_overload_graph(graph)
run_graph(graph)

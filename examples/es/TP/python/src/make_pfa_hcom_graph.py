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

import numpy as np
import os
import sys

from ge.es import GraphBuilder
from ge.graph import Tensor, DumpFormat
from ge.graph.types import DataType, Format
from ge.ge_global import GeApi
from ge.session import Session
from ge.es.all import *


def _save_tensor_to_file(tensor, filename):
    """
    将Tensor保存到文件

    Args:
        tensor: Tensor对象
        filename: 输出文件名
    """
    with open(filename, 'w') as f:
        # 获取tensor的shape
        shape = tensor.shape
        if shape:
            f.write(f"tensor shape: {','.join(map(str, shape))}\n")
        else:
            f.write("tensor shape: scalar\n")

        # 获取tensor数据
        data = tensor.data
        f.write("tensor data:  ")

        # 根据数据类型写入数据
        if data:
            if len(data) <= 10:
                # 如果数据量小，全部输出
                f.write(','.join(map(str, data)))
            else:
                # 如果数据量大，输出前10个
                f.write(','.join(map(str, data[:10])) + ',...')
        f.write("\n")


def build_pfa_hcom_graph():


    # 1、创建图构建器
    builder = GraphBuilder("MakePfaHcomGraph")

    # 2、创建图输入节点 - 使用FP32，在图内部转换为FP16
    query = builder.create_input(
        index=0,
        name="query",
        data_type=DataType.DT_FLOAT,
        shape=[2, 128, 512]
    )

    key = builder.create_input(
        index=1,
        name="key",
        data_type=DataType.DT_FLOAT,
        shape=[2, 128, 512]
    )

    value = builder.create_input(
        index=2,
        name="value",
        data_type=DataType.DT_FLOAT,
        shape=[2, 128, 512]
    )

    atten_mask = builder.create_input(
        index=3,
        name="atten_mask",
        data_type=DataType.DT_FLOAT,
        shape=[2, 128, 128]
    )

    quant_scale2 = builder.create_input(
        index=4,
        name="quant_scale2",
        data_type=DataType.DT_FLOAT,
        shape=[1]
    )

    quant_offset2 = builder.create_input(
        index=5,
        name="quant_offset2",
        data_type=DataType.DT_FLOAT,
        shape=[1]
    )

    mm_x2 = builder.create_input(
        index=6,
        name="mm_x2",
        data_type=DataType.DT_FLOAT,
        shape=[2, 512, 512]
    )

    arn_x1 = builder.create_input(
        index=7,
        name="arn_x1",
        data_type=DataType.DT_FLOAT,
        shape=[2, 128, 512]
    )

    arn_gamma = builder.create_input(
        index=8,
        name="arn_gamma",
        data_type=DataType.DT_FLOAT,
        shape=[512]
    )

    # 3、将输入转换为FP16
    query_fp16 = Cast(query, dst_type=DataType.DT_FLOAT16)
    key_fp16 = Cast(key, dst_type=DataType.DT_FLOAT16)
    value_fp16 = Cast(value, dst_type=DataType.DT_FLOAT16)
    atten_mask_fp16 = Cast(atten_mask, dst_type=DataType.DT_FLOAT16)
    quant_scale2_fp16 = Cast(quant_scale2, dst_type=DataType.DT_FLOAT16)
    quant_offset2_fp16 = Cast(quant_offset2, dst_type=DataType.DT_FLOAT16)
    mm_x2_fp16 = Cast(mm_x2, dst_type=DataType.DT_FLOAT16)
    arn_x1_fp16 = Cast(arn_x1, dst_type=DataType.DT_FLOAT16)
    arn_gamma_fp16 = Cast(arn_gamma, dst_type=DataType.DT_FLOAT16)

    # 4、构建核心计算图
    # PromptFlashAttention计算
    pfa_output = PromptFlashAttention(
        query_fp16,           # query
        key_fp16,             # key
        value_fp16,           # value
        None,                 # pse_shift（可选）
        atten_mask_fp16,      # atten_mask
        None,                 # actual_seq_lengths（可选）
        None,                 # actual_seq_lengths_kv（可选）
        None,                 # dequant_scale1（可选）
        None,                 # quant_scale1（可选）
        None,                 # dequant_scale2（可选）
        quant_scale2_fp16,    # quant_scale2
        quant_offset2_fp16,   # quant_offset2
        num_heads=8,          # 注意力头数
        scale_value=1.0,      # 缩放因子
        pre_tokens=214748647, # 预分配token数
        next_tokens=0,        # 下一轮token数
        input_layout="BSH",   # 输入布局：Batch, Sequence, Hidden
        num_key_value_heads=8,# KV头数
        sparse_mode=0,        # 稀疏模式
        inner_precise=1       # 内部精度
    )

    # Reshape变换
    reshape_shape = builder.create_vector_int64([2, 128, 512])
    reshape_output = Reshape(pfa_output, reshape_shape)

    # BatchMatMul矩阵乘法
    mm_output = BatchMatMul(reshape_output, mm_x2_fp16)

    # HcomAllReduce多卡通信（AllReduce规约）
    hcom_output = HcomAllReduce(
        mm_output,
        reduction="sum",           # 规约操作：求和
        group="hccl_world_group"   # 通信组
    )

    # 再次Cast为FP16（用于AddRmsNorm）
    cast_output = Cast(hcom_output, dst_type=DataType.DT_FLOAT16)

    # AddRmsNorm归一化
    arn_output = AddRmsNorm(arn_x1_fp16, cast_output, arn_gamma_fp16)

    # 5、将中间结果转换回FP32作为输出
    mm_output_fp32 = Cast(mm_output, dst_type=DataType.DT_FLOAT)
    hcom_output_fp32 = Cast(hcom_output, dst_type=DataType.DT_FLOAT)
    arn_output_fp32 = Cast(arn_output.y, dst_type=DataType.DT_FLOAT)

    # 6、设置图输出节点
    builder.set_graph_output(mm_output_fp32, 0)
    builder.set_graph_output(hcom_output_fp32, 1)
    builder.set_graph_output(arn_output_fp32, 2)

    # 7、构建图
    return builder.build_and_reset()


def build_pfa_hcom_graph_and_dump(graph):
    graph.dump_to_file(format=DumpFormat.kOnnx, suffix="make_pfa_hcom_graph")
    print("[Info] 图已导出为ONNX格式: make_pfa_hcom_graph.onnx")


def run_graph(graph, device_id="0") -> int:


    # 1. 初始化GE环境
    # 获取环境变量
    rank_id = os.environ.get("RANK_ID", None)
    rank_table_file = os.environ.get("RANK_TABLE_FILE", None)

    # 构建配置字典
    config = {
        "ge.exec.deviceId": str(device_id),
        "ge.graphRunMode": "1"  # 0: 图模式, 1: 单算子模式 (多卡需要使用1)
    }

    # 如果是多卡模式，需要添加HCCL相关配置
    if rank_id is not None and rank_table_file is not None:
        config["ge.exec.rankTableFile"] = rank_table_file
        config["ge.exec.rankId"] = rank_id
        print(f"[Info] 多卡模式 - RANK_ID: {rank_id}, RANK_TABLE_FILE: {rank_table_file}")
    else:
        print("[Info] 单卡模式 - 未检测到RANK_ID和RANK_TABLE_FILE环境变量")

    ge_api = GeApi()
    ret = ge_api.ge_initialize(config)
    if ret != 0:
        print(f"[Error] GE初始化失败，返回码: {ret}")
        return ret

    print(f"[Info] GE环境初始化成功 (Device ID: {device_id}, RANK_ID: {rank_id if rank_id else 'N/A'})")

    try:
        # 2. 创建Session
        session = Session()

        # 3. 添加图到Session
        graph_id = 1
        ret = session.add_graph(graph_id, graph)
        if ret != 0:
            print(f"[Error] 添加图失败，返回码: {ret}")
            return ret
        print(f"[Info] 图已添加到Session (Graph ID: {graph_id})")

        # 4. 准备输入数据（使用FP32，图内部会转换为FP16）
        query_data = np.ones((2, 128, 512), dtype=np.float32)
        key_data = np.ones((2, 128, 512), dtype=np.float32)
        value_data = np.ones((2, 128, 512), dtype=np.float32)
        atten_mask_data = np.zeros((2, 128, 128), dtype=np.float32)
        quant_scale2_data = np.ones((1,), dtype=np.float32)
        quant_offset2_data = np.zeros((1,), dtype=np.float32)
        mm_x2_data = np.ones((2, 512, 512), dtype=np.float32)
        arn_x1_data = np.ones((2, 128, 512), dtype=np.float32)
        arn_gamma_data = np.ones((512,), dtype=np.float32)

        # 创建Tensor对象
        tensor_query = Tensor(
            query_data.flatten().tolist(),
            None,
            DataType.DT_FLOAT,
            Format.FORMAT_ND,
            [2, 128, 512]
        )

        tensor_key = Tensor(
            key_data.flatten().tolist(),
            None,
            DataType.DT_FLOAT,
            Format.FORMAT_ND,
            [2, 128, 512]
        )

        tensor_value = Tensor(
            value_data.flatten().tolist(),
            None,
            DataType.DT_FLOAT,
            Format.FORMAT_ND,
            [2, 128, 512]
        )

        tensor_atten_mask = Tensor(
            atten_mask_data.flatten().tolist(),
            None,
            DataType.DT_FLOAT,
            Format.FORMAT_ND,
            [2, 128, 128]
        )

        tensor_quant_scale2 = Tensor(
            quant_scale2_data.flatten().tolist(),
            None,
            DataType.DT_FLOAT,
            Format.FORMAT_ND,
            [1]
        )

        tensor_quant_offset2 = Tensor(
            quant_offset2_data.flatten().tolist(),
            None,
            DataType.DT_FLOAT,
            Format.FORMAT_ND,
            [1]
        )

        tensor_mm_x2 = Tensor(
            mm_x2_data.flatten().tolist(),
            None,
            DataType.DT_FLOAT,
            Format.FORMAT_ND,
            [2, 512, 512]
        )

        tensor_arn_x1 = Tensor(
            arn_x1_data.flatten().tolist(),
            None,
            DataType.DT_FLOAT,
            Format.FORMAT_ND,
            [2, 128, 512]
        )

        tensor_arn_gamma = Tensor(
            arn_gamma_data.flatten().tolist(),
            None,
            DataType.DT_FLOAT,
            Format.FORMAT_ND,
            [512]
        )

        inputs = [
            tensor_query, tensor_key, tensor_value,
            tensor_atten_mask, tensor_quant_scale2, tensor_quant_offset2,
            tensor_mm_x2, tensor_arn_x1, tensor_arn_gamma
        ]

        print("[Info] 输入数据已准备，共9个输入tensor")

        # 5. 运行图
        ret = session.run_graph(graph_id, inputs)
        print("[Success] 图运行成功！")
        print(f"[Info] 输出tensor数量: {len(ret)}")

        # 6. 保存输出数据到文件
        output_prefix = "PfaHcomTP"
        for idx, tensor in enumerate(ret):
            output_filename = f"{output_prefix}_{idx}.data"
            _save_tensor_to_file(tensor, output_filename)
            print(f"[Info] 输出Tensor{idx}已保存到: {output_filename}")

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


if __name__ == "__main__":
    # 解析命令行参数
    device_id = "0"
    if len(sys.argv) > 1:
        device_id = sys.argv[1]

    rank_id = os.environ.get("RANK_ID", "N/A")
    rank_table_file = os.environ.get("RANK_TABLE_FILE", "N/A")

    print("=" * 60)
    print("构建TP场景下的PFA+HCOM图（Python版本）")
    print("=" * 60)
    print(f"[Info] Device ID: {device_id}")
    print(f"[Info] RANK_ID: {rank_id}")
    print(f"[Info] RANK_TABLE_FILE: {rank_table_file}")
    print("=" * 60)

    # 构建图
    graph = build_pfa_hcom_graph()
    print("[Success] 图构建完成")

    # 导出ONNX
    build_pfa_hcom_graph_and_dump(graph)

    # 运行图
    ret = run_graph(graph, device_id)
    if ret == 0:
        print("\n" + "=" * 60)
        print("示例运行完成！")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print(f"示例运行失败，返回码: {ret}")
        print("=" * 60)

    sys.exit(ret)

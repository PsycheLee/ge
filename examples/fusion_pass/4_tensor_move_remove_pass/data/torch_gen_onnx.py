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
ONNX 构造脚本 - 为 TensorMoveRemovePass 生成测试图

Pass 识别并消除如下模式中的两个 TensorMove 节点：

    kv_cache_raw ──► TM1(TensorMove) ──► MlaPrologV3.input[9]
                                         MlaPrologV3.output[2](ref_kv_cache)
                                                  │
                                                  ▼
                                          TM2(TensorMove)
                                                  │
                                                  ▼
                                         ScatterNdUpdate.input[0]

替换后 TM1/TM2 被去除，kv_cache_raw 和 ref_kv_cache 直接相连。

运行方式：
  pip install onnx
  python torch_gen_onnx.py

然后执行 ATC：
  export DUMP_GE_GRAPH=1
  atc --model=./model.onnx --framework=5 --soc_version=<SOC> --output=./model

编译日志中应出现：
  Define pattern for TensorMoveRemovePass
  Define replacement for TensorMoveRemovePass
"""

import onnx
from onnx import helper, TensorProto

# GE 自定义算子 domain
GE_DOMAIN = "ge"

# 测试用形状（仅保证图结构正确，pass 匹配只看拓扑）
B, S, H = 1, 1, 64    # batch, seq_len, hidden
KV_LEN  = 32          # kv cache seq length
R       = 32          # rope / reduced dim


def make_inputs():
    """构造 14 个图输入，与 pass 中 CreateInputs<14>() 一一对应。"""
    F16 = TensorProto.FLOAT16
    I32 = TensorProto.INT32
    return [
        helper.make_tensor_value_info("token_x",           F16, [B, S, H]),      # in0
        helper.make_tensor_value_info("weight_dq",         F16, [H, R]),          # in1
        helper.make_tensor_value_info("weight_uq_qr",      F16, [H, R]),          # in2
        helper.make_tensor_value_info("weight_uk",         F16, [R, H]),          # in3
        helper.make_tensor_value_info("weight_dkv_kr",     F16, [H, R]),          # in4
        helper.make_tensor_value_info("rmsnorm_gamma_cq",  F16, [H]),             # in5
        helper.make_tensor_value_info("rmsnorm_gamma_ckv", F16, [H]),             # in6
        helper.make_tensor_value_info("rope_sin",          F16, [B, S, R]),       # in7
        helper.make_tensor_value_info("rope_cos",          F16, [B, S, R]),       # in8
        helper.make_tensor_value_info("kv_cache_raw",      F16, [B, KV_LEN, H]), # in9  → TM1
        helper.make_tensor_value_info("kr_cache",          F16, [B, KV_LEN, R]), # in10
        helper.make_tensor_value_info("cache_index",       I32, [1]),             # in11
        helper.make_tensor_value_info("scatter_indices",   I32, [1, 1]),          # in12
        helper.make_tensor_value_info("scatter_updates",   F16, [1, H]),          # in13
    ]


def make_nodes():
    """
    构造 pass 所匹配的 4 节点子图：
      TM1 → MlaPrologV3 → TM2 → ScatterNdUpdate
    """
    # TM1: TensorMove(kv_cache_raw) → tm1_out
    tm1 = helper.make_node(
        op_type="TensorMove",
        inputs=["kv_cache_raw"],
        outputs=["tm1_out"],
        domain=GE_DOMAIN,
        name="TM1",
    )

    # MlaPrologV3: 12 有效输入，4 输出
    #   input[9] = tm1_out (kv_cache, 经 TM1 包裹)
    #   output[2] = mla_kv_cache (ref_kv_cache, 被 TM2 包裹后送 ScatterNdUpdate)
    mla = helper.make_node(
        op_type="MlaPrologV3",
        inputs=[
            "token_x",           # 0
            "weight_dq",         # 1
            "weight_uq_qr",      # 2
            "weight_uk",         # 3
            "weight_dkv_kr",     # 4
            "rmsnorm_gamma_cq",  # 5
            "rmsnorm_gamma_ckv", # 6
            "rope_sin",          # 7
            "rope_cos",          # 8
            "tm1_out",           # 9  ← TM1 输出
            "kr_cache",          # 10
            "cache_index",       # 11
        ],
        outputs=["mla_out0", "mla_out1", "mla_kv_cache", "mla_out3"],
        domain=GE_DOMAIN,
        name="MlaPrologV3",
    )

    # TM2: TensorMove(mla_kv_cache) → tm2_out
    tm2 = helper.make_node(
        op_type="TensorMove",
        inputs=["mla_kv_cache"],
        outputs=["tm2_out"],
        domain=GE_DOMAIN,
        name="TM2",
    )

    # ScatterNdUpdate(tm2_out, scatter_indices, scatter_updates) → scatter_out
    scatter = helper.make_node(
        op_type="ScatterNdUpdate",
        inputs=["tm2_out", "scatter_indices", "scatter_updates"],
        outputs=["scatter_out"],
        domain=GE_DOMAIN,
        name="ScatterNdUpdate",
    )

    return [tm1, mla, tm2, scatter]


def make_outputs():
    """
    图输出：
      - scatter_out   : ScatterNdUpdate 的结果
      - mla_kv_cache  : MlaPrologV3.output[2]，在 pass 中被标记为 multi-referenced output，
                        需作为图输出保留外部边
      - mla_out0      : MlaPrologV3.output[0]，attention 结果
    """
    F16 = TensorProto.FLOAT16
    return [
        helper.make_tensor_value_info("scatter_out",  F16, None),
        helper.make_tensor_value_info("mla_kv_cache", F16, None),
        helper.make_tensor_value_info("mla_out0",     F16, None),
    ]


def convert():
    graph = helper.make_graph(
        nodes=make_nodes(),
        name="TensorMoveRemovePass_test",
        inputs=make_inputs(),
        outputs=make_outputs(),
    )

    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 11),
            helper.make_opsetid(GE_DOMAIN, 1),
        ],
    )
    model.ir_version = 7

    # 跳过 custom op 的 shape 推导检查
    onnx.checker.check_model(model, full_check=False)
    onnx.save(model, "model.onnx")
    print("Exported model.onnx  —  contains TM1→MlaPrologV3→TM2→ScatterNdUpdate pattern")
    print("After TensorMoveRemovePass, TM1 and TM2 should be eliminated.")


if __name__ == "__main__":
    convert()

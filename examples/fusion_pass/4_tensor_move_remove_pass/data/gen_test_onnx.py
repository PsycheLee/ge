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
ATC 集成测试图生成脚本 - TensorMoveRemovePass

Pass 识别并消除如下模式中的两个 TensorMove 节点：

    kv_cache_raw ──► TM1(ge:TensorMove) ──► MlaPrologV3.input[9]
                                             MlaPrologV3.output[2] (ref_kv_cache)
                                                      │
                                                      ▼
                                              TM2(ge:TensorMove)
                                                      │
                                                      ▼
                                             ScatterNdUpdate.input[0]

替换后 TM1/TM2 被去除，kv_cache_raw 和 ref_kv_cache 直接相连。

形状参考（来自 ge_onnx_00000045_graph_0_PreRunBegin.pbtxt，按比例缩小）：
  真实                              测试
  token_x      [8, 1,  6144]   →   [1, 1,  64]
  weight_dq    [6144,  1536]   →   [64,    16]
  weight_uq_qr [1536,  1536]   →   [16,    16]
  weight_uk    [8, 128,  512]  →   [1,  4,  16]
  weight_dkv_kr[6144,   576]   →   [64,    16]
  gamma_cq     [1536]          →   [16]
  gamma_ckv    [512]           →   [16]
  rope_sin/cos [8, 1, 64]      →   [1, 1,   8]
  kv_cache     [3847,128,1,512]→   [16, 4, 1, 16]
  kr_cache     [3847,128,1, 64]→   [16, 4, 1,  8]
  cache_index  [8]  int64      →   [1]  int64

运行方式：
  pip install onnx
  python gen_test_onnx.py          # 生成 test_tm_remove.onnx

ATC 集成测试：
  export DUMP_GE_GRAPH=1
  atc --model=test_tm_remove.onnx --framework=5 --soc_version=<SOC> --output=test_tm_remove

验证：编译日志应出现
  Define pattern for TensorMoveRemovePass
  Define replacement for TensorMoveRemovePass
  编译后 DUMP 的图中不再含 ge:TensorMove 节点。
"""

import onnx
from onnx import helper, TensorProto

GE_DOMAIN = ""  # 空 domain，ATC 按 op_type 在 GE 全局 registry 中查找

# ── 缩小后的形状常量 ────────────────────────────────────────────────────────
B        = 1    # batch (real: 8)
S        = 1    # seq len, decode step
H        = 64   # hidden (real: 6144)
DQ_R     = 16   # dq rank (real: 1536)
UQ_R     = 16   # uq/uk rank (real: 1536)
DKV_R    = 16   # dkv_kr rank (real: 576)
ROPE     = 8    # rope dim (real: 64)
N_HEADS  = 4    # kv heads (real: 128)
KV_DIM   = 16   # kv lora rank (real: 512)
KR_DIM   = 8    # kr dim (real: 64)
KV_LEN   = 16   # kv cache capacity (real: 3847)
# ────────────────────────────────────────────────────────────────────────────

BF16 = TensorProto.BFLOAT16
I64  = TensorProto.INT64


def _vi(name, dtype, shape):
    return helper.make_tensor_value_info(name, dtype, shape)


def make_inputs():
    """14 个图输入，与 pass CreateInputs<14>() 一一对应，dtype 与真实模型一致。"""
    return [
        _vi("token_x",           BF16, [B, S, H]),                  # in0
        _vi("weight_dq",         BF16, [H, DQ_R]),                   # in1
        _vi("weight_uq_qr",      BF16, [DQ_R, UQ_R]),                # in2
        _vi("weight_uk",         BF16, [B, N_HEADS, KV_DIM]),        # in3
        _vi("weight_dkv_kr",     BF16, [H, DKV_R]),                  # in4
        _vi("rmsnorm_gamma_cq",  BF16, [UQ_R]),                      # in5
        _vi("rmsnorm_gamma_ckv", BF16, [KV_DIM]),                    # in6
        _vi("rope_sin",          BF16, [B, S, ROPE]),                 # in7
        _vi("rope_cos",          BF16, [B, S, ROPE]),                 # in8
        _vi("kv_cache_raw",      BF16, [KV_LEN, N_HEADS, 1, KV_DIM]), # in9  → TM1
        _vi("kr_cache",          BF16, [KV_LEN, N_HEADS, 1, KR_DIM]), # in10
        _vi("cache_index",       I64,  [B]),                          # in11
        _vi("scatter_indices",   I64,  [1, 1]),                       # in12
        _vi("scatter_updates",   BF16, [1, N_HEADS, 1, KV_DIM]),     # in13
    ]


def make_nodes():
    """
    精确还原 pass 匹配的 4 节点拓扑：
      TM1 → MlaPrologV3 → TM2 → ScatterNdUpdate
    """
    # TM1: kv_cache_raw → tm1_out
    tm1 = helper.make_node(
        "TensorMove",
        inputs=["kv_cache_raw"],
        outputs=["tm1_out"],
        domain=GE_DOMAIN,
        name="TM1",
    )

    # MlaPrologV3: 12 inputs, 4 outputs
    #   input[9]  = tm1_out      (kv_cache 经 TM1 包裹)
    #   output[2] = mla_kv_cache (ref_kv_cache，被 TM2 消费)
    mla = helper.make_node(
        "MlaPrologV3",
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
        cache_mode="PA_BSND",
    )

    # TM2: mla_kv_cache → tm2_out
    tm2 = helper.make_node(
        "TensorMove",
        inputs=["mla_kv_cache"],
        outputs=["tm2_out"],
        domain=GE_DOMAIN,
        name="TM2",
    )

    # ScatterNdUpdate: (tm2_out, scatter_indices, scatter_updates) → scatter_out
    scatter = helper.make_node(
        "ScatterNdUpdate",
        inputs=["tm2_out", "scatter_indices", "scatter_updates"],
        outputs=["scatter_out"],
        domain=GE_DOMAIN,
        name="ScatterNdUpdate",
    )

    return [tm1, mla, tm2, scatter]


def make_outputs():
    """
    - scatter_out   : ScatterNdUpdate 结果（更新后的 kv_cache）
    - mla_kv_cache  : MlaPrologV3.output[2]，pass 中 multi-referenced，需保留为图输出
    - mla_out0      : MlaPrologV3.output[0]，attention 输出
    """
    return [
        _vi("scatter_out",  BF16, None),
        _vi("mla_kv_cache", BF16, None),
        _vi("mla_out0",     BF16, None),
    ]


def generate(output_path="test_tm_remove.onnx"):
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

    onnx.save(model, output_path)

    print(f"Generated: {output_path}")
    print("  Topology: TM1(TensorMove) → MlaPrologV3 → TM2(TensorMove) → ScatterNdUpdate")
    print("  Expected: TensorMoveRemovePass eliminates TM1 and TM2.")


if __name__ == "__main__":
    generate()

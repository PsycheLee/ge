#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
# ----------------------------------------------------------------------------
"""
GE Session 集成测试 - TensorMoveRemovePass（多引用场景）

图结构：
  in9 → TM1(TensorMove) → MlaPrologV3.kv_cache
                           MlaPrologV3.ref_kv_cache ──► TM2(TensorMove) → ScatterNdUpdate
                                                    └──► TM3(TensorMove)   ← 额外消费者（多引用）

运行方式：
  source /home/hugo/ascend_pkg/toolkit/cann-8.5.0-beta.1/set_env.sh
  PY38_SITE=$(conda run -n pass_sample_py38 python -c \
      "import site; print(site.getsitepackages()[0])")
  PYTHONPATH=$PY38_SITE:$PYTHONPATH \\
  LD_LIBRARY_PATH=../build/gen_es_api:$LD_LIBRARY_PATH \\
  DUMP_GE_GRAPH=1 \\
  conda run -n pass_sample_py38 python test_pass_session.py

验证：
  grep 'ge:TensorMove' ge_onnx_*_RunCustomPassBeforeInferShape.pbtxt
  期望：TM1/TM2 消除，TM3 保留
"""

import os
import sys
import ctypes
import math

os.environ.setdefault("DUMP_GE_GRAPH", "1")

# ── 路径配置 ─────────────────────────────────────────────────────────────────
_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
_ROOT        = os.path.dirname(_SCRIPT_DIR)
_BUILD       = os.path.join(_ROOT, "build")
GEN_OPS_DIR  = os.path.join(_BUILD, "generated_ops")
GEN_LIB_PATH = os.path.join(_BUILD, "gen_es_api", "libesb_generated_shared.so")

sys.path.insert(0, GEN_OPS_DIR)

# ── 将 libesb_generated_shared.so 注册为 libes_all.so ────────────────────────
from ge._capi import pyes_graph_builder_wrapper as _pw
_our_lib = ctypes.CDLL(GEN_LIB_PATH)
_pw._lib_cache["libes_all.so"] = _our_lib
_pw._default_lib               = _our_lib
_pw._default_lib_available     = True

from es_TensorMove      import TensorMove
from es_MlaPrologV3     import MlaPrologV3
from es_ScatterNdUpdate import ScatterNdUpdate

from ge.es              import GraphBuilder
from ge.graph.types     import DataType, Format
from ge.graph.tensor    import Tensor
from ge.ge_global.geapi import GeApi
from ge.session.session import Session

# ── 形状常量（与 test_tm_remove.onnx 对齐，dtype 改 FLOAT 以兼容 Tensor 构造）
B, S, H        = 1, 1, 64
DQ_R, UQ_R     = 16, 16
DKV_R, ROPE    = 16, 8
N_HEADS        = 4
KV_DIM, KR_DIM = 16, 8
KV_LEN         = 16

FP32 = DataType.DT_FLOAT
I64  = DataType.DT_INT64
ND   = Format.FORMAT_ND

# 14 个输入的 (dtype, shape) 定义，与图构造保持一致
INPUT_SPECS = [
    (FP32, [B, S, H]),                      # 0  token_x
    (FP32, [H, DQ_R]),                      # 1  weight_dq
    (FP32, [DQ_R, UQ_R]),                   # 2  weight_uq_qr
    (FP32, [B, N_HEADS, KV_DIM]),           # 3  weight_uk
    (FP32, [H, DKV_R]),                     # 4  weight_dkv_kr
    (FP32, [UQ_R]),                         # 5  rmsnorm_gamma_cq
    (FP32, [KV_DIM]),                       # 6  rmsnorm_gamma_ckv
    (FP32, [B, S, ROPE]),                   # 7  rope_sin
    (FP32, [B, S, ROPE]),                   # 8  rope_cos
    (FP32, [KV_LEN, N_HEADS, 1, KV_DIM]),  # 9  kv_cache_raw → TM1
    (FP32, [KV_LEN, N_HEADS, 1, KR_DIM]),  # 10 kr_cache
    (I64,  [B]),                            # 11 cache_index
    (I64,  [1, 1]),                         # 12 scatter_indices
    (FP32, [1, N_HEADS, 1, KV_DIM]),       # 13 scatter_updates
]

INPUT_NAMES = [
    "token_x", "weight_dq", "weight_uq_qr", "weight_uk", "weight_dkv_kr",
    "rmsnorm_gamma_cq", "rmsnorm_gamma_ckv", "rope_sin", "rope_cos",
    "kv_cache_raw", "kr_cache", "cache_index", "scatter_indices", "scatter_updates",
]


def _numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def make_input_tensors():
    """构造 14 个零填充输入 Tensor，用于 run_graph。"""
    tensors = []
    for dtype, shape in INPUT_SPECS:
        n = _numel(shape)
        if dtype == I64:
            data = [0] * n
        else:
            data = [0.0] * n
        tensors.append(Tensor(data=data, data_type=dtype, format=ND, shape=shape))
    return tensors


def build_graph():
    """
    多引用图：
      ref_kv_cache 同时被 TM2（pass 内）和 TM3（pass 外额外消费者）引用。
    """
    gb = GraphBuilder("TensorMoveRemovePassTest")

    inputs = [
        gb.create_input(i, name=INPUT_NAMES[i], data_type=dtype, shape=shape)
        for i, (dtype, shape) in enumerate(INPUT_SPECS)
    ]
    in0, in1, in2, in3, in4, in5, in6, in7, in8 = inputs[:9]
    in9, in10, in11, in12, in13 = inputs[9:]

    # TM1: pass 待消除
    tm1 = TensorMove(in9)

    mla = MlaPrologV3(
        token_x=in0, weight_dq=in1, weight_uq_qr=in2, weight_uk=in3,
        weight_dkv_kr=in4, rmsnorm_gamma_cq=in5, rmsnorm_gamma_ckv=in6,
        rope_sin=in7, rope_cos=in8,
        kv_cache=tm1,
        kr_cache=in10,
        cache_index=in11,
        cache_mode="PA_BSND",
    )

    # TM2: pass 待消除
    tm2     = TensorMove(mla.ref_kv_cache)
    scatter = ScatterNdUpdate(tm2, in12, in13)

    # TM3: ref_kv_cache 的额外消费者，制造多引用（pass 不应消除）
    tm3 = TensorMove(mla.ref_kv_cache)

    return gb.build_and_reset(outputs=[scatter, tm3, mla.ref_kv_cache, mla.query])


def main():
    print("=" * 60)
    print("TensorMoveRemovePass  GE Session 集成测试（多引用场景）")
    print("=" * 60)

    GeApi.ge_initialize({
        "ge.exec.deviceId": "0",
        "ge.graphRunMode":  "0",
        "ge.socVersion":    "Ascend910B",
    })
    print("[GE] Initialized")

    try:
        graph = build_graph()
        print("[Graph] Built:")
        print("  in9 → TM1 → MlaPrologV3.kv_cache")
        print("               ref_kv_cache ──► TM2 → ScatterNdUpdate")
        print("                            └──► TM3  (多引用消费者)")

        session = Session()
        session.add_graph(0, graph)
        print("[Session] add_graph done")

        inputs = make_input_tensors()
        outputs = session.run_graph(0, inputs)
        print(f"[Session] run_graph done, outputs: {len(outputs)}")
        print()
        print("Pass 验证：")
        print("  grep 'ge:TensorMove' ge_onnx_*_RunCustomPassBeforeInferShape.pbtxt")
        print("  期望：TM1/TM2 已消除，TM3 保留")

    except Exception as e:
        print(f"[ERROR] {e}")
        raise
    finally:
        GeApi.ge_finalize()
        print("[GE] Finalized")


if __name__ == "__main__":
    main()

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

import numpy as np


def verify_fusion_equivalence():
    """验证融合前后结果一致性"""
    
    b, m, k, n = 4, 3, 5, 2
    
    A = np.random.randn(b, m, k).astype(np.float32)
    B = np.random.randn(k, n).astype(np.float32)
    
    C_original = np.zeros((b, m, n), dtype=np.float32)
    for i in range(b):
        C_original[i] = A[i] @ B
    
    A_flat = A.reshape(b * m, k)
    C_flat = A_flat @ B
    C_fused = C_flat.reshape(b, m, n)
    
    max_diff = np.max(np.abs(C_original - C_fused))
    print(f"Batch size: {b}, m: {m}, k: {k}, n: {n}")
    print(f"Maximum difference: {max_diff}")
    
    assert max_diff < 1e-6, f"Fusion verification failed! max_diff={max_diff}"
    print("✓ Verification passed! Fusion is mathematically equivalent.")


if __name__ == "__main__":
    verify_fusion_equivalence()
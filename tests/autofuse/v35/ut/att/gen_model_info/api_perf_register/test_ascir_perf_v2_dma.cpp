/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "test_ascir_perf_v2_common.h"

// GetDmaParams no swap：dims.size <= kMaxDmaLen, 所有维度都使用
// dims=[z0t, 34], kMaxDmaLen=4
// 期望: used_dims=[z0t, 34], outer_repeat=1
TEST_F(UTestAscirPerfV2, TestGetDmaParamsNoSwap) {
  Expr z0t = CreateExpr("z0t");
  vector<Expr> dims = {z0t, CreateExpr(34)};
  Expr outer_repeat;
  vector<Expr> used_dims;
  const int32_t kMaxDmaLen = 4;

  EXPECT_EQ(ge::SUCCESS, att::GetDmaParams(dims, outer_repeat, used_dims, kMaxDmaLen, false));

  ASSERT_EQ(used_dims.size(), 2U);
  EXPECT_EQ(Str(used_dims[0]), "z0t");
  EXPECT_EQ(Str(used_dims[1]), "34");
  EXPECT_EQ(Str(outer_repeat), "1");
}

// GetDmaParams swap=true：将倒数第3维换入，倒数第2维外抛
// dims=[z1z2z3t, z0t, 34], kMaxDmaLen=2
// 实现:
//   outer_repeat = accumulate(dims.begin(), dims.end()-3, ...) = dims[0] = z1z2z3t
//   first_dim_index = 3 - 2 - 1 = 0
//   used_dims = [dims[0], dims[1]] = [z1z2z3t, z0t]
//   outer_repeat = outer_repeat * dims[1] = z1z2z3t * z0t
TEST_F(UTestAscirPerfV2, TestGetDmaParamsSwap) {
  Expr z1z2z3t = CreateExpr("z1z2z3t");
  Expr z0t = CreateExpr("z0t");
  vector<Expr> dims = {z1z2z3t, z0t, CreateExpr(34)};
  Expr outer_repeat;
  vector<Expr> used_dims;
  const int32_t kMaxDmaLen = 2;

  EXPECT_EQ(ge::SUCCESS, att::GetDmaParams(dims, outer_repeat, used_dims, kMaxDmaLen, true));

  ASSERT_EQ(used_dims.size(), 2U);
  EXPECT_EQ(Str(used_dims[0]), "z1z2z3t");
  EXPECT_EQ(Str(used_dims[1]), "z0t");
  EXPECT_EQ(Str(outer_repeat), "z0t");
}

// GetDmaParams swap=true，4维场景：kMaxDmaLen=4
// dims=[A, B, C, D, E]，swap 将倒数第5维换入，倒数第4维外抛
// 实现:
//   outer_repeat = accumulate(dims.begin(), dims.end()-5, ...) = dims[0] = A
//   first_dim_index = 5 - 4 - 1 = 0
//   used_dims = [dims[0], dims[1], dims[2], dims[3]] = [A, B, C, D]
//   outer_repeat = outer_repeat * dims[1] = A * B
TEST_F(UTestAscirPerfV2, TestGetDmaParamsSwapFourDim) {
  Expr a = CreateExpr("A");
  Expr b = CreateExpr("B");
  Expr c = CreateExpr("C");
  Expr d = CreateExpr("D");
  Expr e = CreateExpr("E");
  vector<Expr> dims = {a, b, c, d, e};
  Expr outer_repeat;
  vector<Expr> used_dims;
  const int32_t kMaxDmaLen = 4;

  EXPECT_EQ(ge::SUCCESS, att::GetDmaParams(dims, outer_repeat, used_dims, kMaxDmaLen, true));

  ASSERT_EQ(used_dims.size(), 4U);
  EXPECT_EQ(Str(used_dims[0]), "A");
  EXPECT_EQ(Str(used_dims[1]), "B");
  EXPECT_EQ(Str(used_dims[2]), "C");
  EXPECT_EQ(Str(used_dims[3]), "D");
  EXPECT_EQ(Str(outer_repeat), "B");
}

// GetDmaParams swap=true，dims.size <= kMaxDmaLen 场景
// dims=[z0t, 34], kMaxDmaLen=4
// 期望: used_dims=[z0t, 34], outer_repeat=1 (所有维度都使用，不需要swap)
TEST_F(UTestAscirPerfV2, TestGetDmaParamsSwapDimLessEqual) {
  Expr z0t = CreateExpr("z0t");
  vector<Expr> dims = {z0t, CreateExpr(34)};
  Expr outer_repeat;
  vector<Expr> used_dims;
  const int32_t kMaxDmaLen = 4;

  EXPECT_EQ(ge::SUCCESS, att::GetDmaParams(dims, outer_repeat, used_dims, kMaxDmaLen, true));

  ASSERT_EQ(used_dims.size(), 2U);
  EXPECT_EQ(Str(used_dims[0]), "z0t");
  EXPECT_EQ(Str(used_dims[1]), "34");
  EXPECT_EQ(Str(outer_repeat), "1");
}

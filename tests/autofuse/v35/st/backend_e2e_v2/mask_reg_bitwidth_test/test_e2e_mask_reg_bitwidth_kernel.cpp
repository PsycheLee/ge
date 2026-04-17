/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <cmath>
#include "tikicpulib.h"

#include "autofuse_tiling_data.h"
extern "C" __global__ __aicore__ void mask_reg_bitwidth_test(GM_ADDR x1, GM_ADDR x2, GM_ADDR x3, GM_ADDR x4, GM_ADDR x5,
                                                             GM_ADDR x6, GM_ADDR x7, GM_ADDR x8, GM_ADDR x9,
                                                             GM_ADDR x10, GM_ADDR y1, GM_ADDR workspace,
                                                             GM_ADDR tiling);
extern "C" int64_t AutofuseTiling(uint32_t s0, uint32_t s1, AutofuseTilingData *tiling, uint32_t *workspaceSize,
                                  uint32_t *blockDim, uint32_t aiv_num, uint32_t ub_size);

class E2E_BackendMaskRegBitwidth_Code : public testing::Test, public testing::WithParamInterface<std::vector<int>> {};

TEST_P(E2E_BackendMaskRegBitwidth_Code, CalculateCorrect) {
  auto test_shape = GetParam();

  uint32_t block_dim = 48;

  int test_size = test_shape[0] * test_shape[1];

  AutofuseTilingData tiling_data;

  // 阶段1: Compare(INT16) -> Where(INT32) [MaskUnPack]
  int16_t *x1 = (int16_t *)AscendC::GmAlloc(test_size * sizeof(int16_t) + 32);
  int16_t *x2 = (int16_t *)AscendC::GmAlloc(test_size * sizeof(int16_t) + 32);
  int32_t *x3 = (int32_t *)AscendC::GmAlloc(test_size * sizeof(int32_t) + 32);
  int32_t *x4 = (int32_t *)AscendC::GmAlloc(test_size * sizeof(int32_t) + 32);

  // 阶段2: Compare(INT32) -> Where(INT16) [MaskPack]
  int32_t *x5 = (int32_t *)AscendC::GmAlloc(test_size * sizeof(int32_t) + 32);
  int16_t *x6 = (int16_t *)AscendC::GmAlloc(test_size * sizeof(int16_t) + 32);
  int16_t *x7 = (int16_t *)AscendC::GmAlloc(test_size * sizeof(int16_t) + 32);

  // 阶段3: Cast + Compare(INT8) -> Where(INT8)
  int8_t *x8 = (int8_t *)AscendC::GmAlloc(test_size * sizeof(int8_t) + 32);
  int8_t *x9 = (int8_t *)AscendC::GmAlloc(test_size * sizeof(int8_t) + 32);
  int8_t *x10 = (int8_t *)AscendC::GmAlloc(test_size * sizeof(int8_t) + 32);

  // 输出
  int8_t *y1 = (int8_t *)AscendC::GmAlloc(test_size * sizeof(int8_t) + 32);
  int8_t *expect = (int8_t *)AscendC::GmAlloc(test_size * sizeof(int8_t) + 32);

  // Prepare test and expect data - 模拟串行链路计算
  srand(1);
  for (int i = 0; i < test_size; i++) {
    // 阶段1: INT16 Compare -> Where INT32
    x1[i] = rand() % 1000;
    x2[i] = rand() % 1000;
    x3[i] = rand() % 10000;
    x4[i] = rand() % 10000;
    bool mask1 = x1[i] >= x2[i];
    int32_t result1 = mask1 ? x3[i] : x4[i];

    // 阶段2: INT32 Compare -> Where INT16 (使用result1)
    x5[i] = rand() % 10000;
    bool mask2 = result1 >= x5[i];
    x6[i] = rand() % 100;
    x7[i] = rand() % 100;
    int16_t result2 = mask2 ? x6[i] : x7[i];

    // 阶段3: Cast(INT16->INT8) + INT8 Compare -> Where INT8
    int8_t result2_cast = (int8_t)result2;  // Cast
    x8[i] = rand() % 50;
    bool mask3 = result2_cast >= x8[i];
    x9[i] = rand() % 50;
    x10[i] = rand() % 50;
    expect[i] = mask3 ? x9[i] : x10[i];
  }

  // Launch
  uint32_t ws_size = 0;
  AutofuseTiling(test_shape[0], test_shape[1], &tiling_data, &ws_size, &block_dim, 48, 192 * 1024);
  printf("tiling key: %d, core_num: %d\n", tiling_data.tiling_key, tiling_data.block_dim);

  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(mask_reg_bitwidth_test, tiling_data.block_dim, (uint8_t *)x1, (uint8_t *)x2, (uint8_t *)x3, (uint8_t *)x4,
              (uint8_t *)x5, (uint8_t *)x6, (uint8_t *)x7, (uint8_t *)x8, (uint8_t *)x9, (uint8_t *)x10, (uint8_t *)y1,
              nullptr, (uint8_t *)&tiling_data);

  // Count difference
  uint32_t diff_count = 0;
  for (int i = 0; i < test_size; i++) {
    if (y1[i] != expect[i]) diff_count++;
  }

  EXPECT_EQ(diff_count, 0) << " of " << test_size;

  AscendC::GmFree(x1);
  AscendC::GmFree(x2);
  AscendC::GmFree(x3);
  AscendC::GmFree(x4);
  AscendC::GmFree(x5);
  AscendC::GmFree(x6);
  AscendC::GmFree(x7);
  AscendC::GmFree(x8);
  AscendC::GmFree(x9);
  AscendC::GmFree(x10);
  AscendC::GmFree(y1);
  AscendC::GmFree(expect);
}

INSTANTIATE_TEST_SUITE_P(CalcWithDifferentShape, E2E_BackendMaskRegBitwidth_Code,
                         ::testing::Values(std::vector<int>{3, 77}));
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

// Kernel函数声明
extern "C" __global__ __aicore__ void mask_reg_chain_test(GM_ADDR x1, GM_ADDR x2, GM_ADDR x3, GM_ADDR x4, GM_ADDR x5,
                                                          GM_ADDR x6, GM_ADDR x7, GM_ADDR y1, GM_ADDR workspace,
                                                          GM_ADDR tiling);
extern "C" int64_t AutofuseTiling(uint32_t s0, uint32_t s1, AutofuseTilingData *tiling, uint32_t *workspaceSize,
                                  uint64_t *blockDim, uint32_t aiv_num, uint32_t ub_size);

class E2E_BackendMaskRegChain_Code : public testing::Test, public testing::WithParamInterface<std::vector<int>> {};

TEST_P(E2E_BackendMaskRegChain_Code, CalculateCorrect) {
  auto test_shape = GetParam();

  uint64_t block_dim = 48;
  int test_size = test_shape[0] * test_shape[1];

  AutofuseTilingData tiling_data;

  // 阶段1: UINT8 Compare -> Where (UINT8→INT32) [MaskUnPack]
  uint8_t *x1 = (uint8_t *)AscendC::GmAlloc(test_size * sizeof(uint8_t) + 32);

  // Where0 输入 (INT32)
  int32_t *x2 = (int32_t *)AscendC::GmAlloc(test_size * sizeof(int32_t) + 32);
  int32_t *x3 = (int32_t *)AscendC::GmAlloc(test_size * sizeof(int32_t) + 32);

  // 阶段2: INT32 Compare -> Where (INT32→INT16) [MaskPack]
  int32_t *x4 = (int32_t *)AscendC::GmAlloc(test_size * sizeof(int32_t) + 32);

  // Where1 输入 (INT16)
  int16_t *x5 = (int16_t *)AscendC::GmAlloc(test_size * sizeof(int16_t) + 32);
  int16_t *x6 = (int16_t *)AscendC::GmAlloc(test_size * sizeof(int16_t) + 32);

  // 阶段3/4: INT8 Compare
  int8_t *x7 = (int8_t *)AscendC::GmAlloc(test_size * sizeof(int8_t) + 32);

  // 输出 (BOOL)
  uint8_t *y1 = (uint8_t *)AscendC::GmAlloc(test_size * sizeof(uint8_t) + 32);
  uint8_t *expect = (uint8_t *)AscendC::GmAlloc(test_size * sizeof(uint8_t) + 32);

  // Prepare test data - 模拟链式计算
  srand(1);
  for (int i = 0; i < test_size; i++) {
    // 阶段1: UINT8 load0 直接作为 Where0 的 mask 输入
    // mask = x1[i]，如果 x1[i] != 0 (truthy)，选择 x2，否则选择 x3
    x1[i] = rand() % 200;
    x2[i] = rand() % 10000;
    x3[i] = rand() % 10000;
    bool mask0 = (x1[i] != 0);  // UINT8值直接作为mask，非零为true
    int32_t result0 = mask0 ? x2[i] : x3[i];

    // 阶段2: INT32 Ge1(result0>=x4) -> Where1(x5, x6)
    x4[i] = rand() % 10000;
    bool mask1 = result0 >= x4[i];
    x5[i] = rand() % 100;
    x6[i] = rand() % 100;
    int16_t result1 = mask1 ? x5[i] : x6[i];

    // 阶段3: Cast (INT16->INT8)
    int8_t result1_cast = (int8_t)result1;

    // 阶段4: INT8 Ge2(result1_cast>=x7) -> Store
    x7[i] = rand() % 50;
    expect[i] = (result1_cast >= x7[i]) ? 1 : 0;  // BOOL输出
  }

  // Launch kernel
  uint32_t ws_size = 0;
  AutofuseTiling(test_shape[0], test_shape[1], &tiling_data, &ws_size, &block_dim, 48, 192 * 1024);
  printf("tiling key: %d, core_num: %d\n", tiling_data.tiling_key, tiling_data.block_dim);

  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(mask_reg_chain_test, tiling_data.block_dim, (uint8_t *)x1, (uint8_t *)x2, (uint8_t *)x3, (uint8_t *)x4,
              (uint8_t *)x5, (uint8_t *)x6, (uint8_t *)x7, (uint8_t *)y1, nullptr, (uint8_t *)&tiling_data);

  // Count difference
  uint32_t diff_count = 0;
  // 打印前20个元素用于调试
  printf("Debug: test_size=%d\n", test_size);
  printf("Debug: First 20 elements comparison:\n");
  for (int i = 0; i < 20 && i < test_size; i++) {
    printf("  i=%d: y1=%u, expect=%u, match=%s\n", i, y1[i], expect[i], y1[i] == expect[i] ? "yes" : "no");
  }
  for (int i = 0; i < test_size; i++) {
    if (y1[i] != expect[i]) diff_count++;
  }
  printf("Debug: diff_count=%u\n", diff_count);

  EXPECT_EQ(diff_count, 0) << " of " << test_size;

  AscendC::GmFree(x1);
  AscendC::GmFree(x2);
  AscendC::GmFree(x3);
  AscendC::GmFree(x4);
  AscendC::GmFree(x5);
  AscendC::GmFree(x6);
  AscendC::GmFree(x7);
  AscendC::GmFree(y1);
  AscendC::GmFree(expect);
}

INSTANTIATE_TEST_SUITE_P(CalcWithDifferentShape, E2E_BackendMaskRegChain_Code,
                         ::testing::Values(std::vector<int>{3, 77}));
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
extern "C" __global__ __aicore__ void mask_reg_restriction_test(GM_ADDR x0, GM_ADDR x1, GM_ADDR x2, GM_ADDR x3, GM_ADDR x4, GM_ADDR y0, GM_ADDR y1, GM_ADDR workspace, GM_ADDR tiling);
extern "C" int64_t AutofuseTiling(uint32_t s0, uint32_t s1, AutofuseTilingData* tiling, uint32_t* workspaceSize, uint32_t *blockDim, uint32_t aiv_num, uint32_t ub_size);

class E2E_BackendMaskRegRestriction_Code : public testing::Test, public testing::WithParamInterface<std::vector<int>> {
};

TEST_P(E2E_BackendMaskRegRestriction_Code, CalculateCorrect) {
  auto test_shape = GetParam();

  uint32_t block_dim = 48;

  int test_size = test_shape[0] * test_shape[1];

  AutofuseTilingData tiling_data;
  int32_t* x0 = (int32_t *)AscendC::GmAlloc(test_size * sizeof(int32_t) + 32);
  int32_t* x1 = (int32_t *)AscendC::GmAlloc(test_size * sizeof(int32_t) + 32);
  int32_t* x2 = (int32_t *)AscendC::GmAlloc(test_size * sizeof(int32_t) + 32);
  int32_t* x3 = (int32_t *)AscendC::GmAlloc(test_size * sizeof(int32_t) + 32);
  int32_t* x4 = (int32_t *)AscendC::GmAlloc(test_size * sizeof(int32_t) + 32);
  int32_t* y0 = (int32_t *)AscendC::GmAlloc(test_size * sizeof(int32_t) + 32);
  int32_t* y1 = (int32_t *)AscendC::GmAlloc(test_size * sizeof(int32_t) + 32);
  int32_t* expect0 = (int32_t *)AscendC::GmAlloc(test_size * sizeof(int32_t) + 32);
  int32_t* expect1 = (int32_t *)AscendC::GmAlloc(test_size * sizeof(int32_t) + 32);

  // Prepare test and expect data
  srand(1);
  for (int i = 0; i < test_size; i++) {
    x0[i] = rand() % 100;
    x1[i] = rand() % 100;
    x2[i] = rand() % 100;
    x3[i] = rand() % 100;
    x4[i] = rand() % 100;
    bool cond = (x0[i] == x1[i]);
    expect0[i] = (cond ? 1 : 0) + x0[i];
    int abs_val = (x2[i] >= 0) ? x2[i] : -x2[i];
    expect1[i] = (abs_val > 50) ? x3[i] : x4[i];
  }

  // Launch
  uint32_t ws_size = 0;
  AutofuseTiling(test_shape[0], test_shape[1], &tiling_data, &ws_size, &block_dim, 48, 192*1024);
  printf("tiling key: %d, core_num: %d\n", tiling_data.tiling_key, tiling_data.block_dim);

  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(mask_reg_restriction_test, tiling_data.block_dim, (uint8_t *)x0, (uint8_t *)x1, (uint8_t *)x2, (uint8_t *)x3, (uint8_t *)x4, (uint8_t *)y0, (uint8_t *)y1, nullptr, (uint8_t*)&tiling_data);

  // Count difference
  uint32_t diff_count = 0;
  for (int i = 0; i < test_size; i++) {
    if (y0[i] != expect0[i]) {
      diff_count++;
    }
    if (y1[i] != expect1[i]) {
      diff_count++;
    }
  }

  EXPECT_EQ(diff_count, 0) << " of " << test_size * 2;

  AscendC::GmFree(x0);
  AscendC::GmFree(x1);
  AscendC::GmFree(x2);
  AscendC::GmFree(x3);
  AscendC::GmFree(x4);
  AscendC::GmFree(y0);
  AscendC::GmFree(y1);
  AscendC::GmFree(expect0);
  AscendC::GmFree(expect1);
}

INSTANTIATE_TEST_SUITE_P(CalcWithDifferentShape, E2E_BackendMaskRegRestriction_Code,
                        ::testing::Values(std::vector<int>{8, 8}
                                          ));

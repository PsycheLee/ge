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
#include <algorithm>
#include "tikicpulib.h"

#include "autofuse_tiling_data.h"
extern "C" __global__ __aicore__ void vf_scalar_fusion_comprehensive_test(GM_ADDR x0, GM_ADDR x1, GM_ADDR x2, GM_ADDR x3, GM_ADDR x4, GM_ADDR x5, GM_ADDR x6, GM_ADDR x7, GM_ADDR x8, GM_ADDR x9, GM_ADDR x10, GM_ADDR x11, GM_ADDR y0, GM_ADDR y1, GM_ADDR y2, GM_ADDR y3, GM_ADDR y4, GM_ADDR workspace, GM_ADDR tiling);
extern "C" int64_t AutofuseTiling(uint32_t s0, uint32_t s1, uint32_t s2, AutofuseTilingData* tiling, uint3_t* workspaceSize, uint64_t *blockDim, uint32_t aiv_num, uint32_t ub_size);

class E2E_BackendVfScalarFusionComprehensive_Code : public testing::Test, public testing::WithParamInterface<std::vector<int>> {
};

TEST_P(E2E_BackendVfScalarFusionComprehensive_Code, CalculateCorrect) {
  auto test_shape = GetParam();

  uint64_t block_dim = 48;

  int test_size = test_shape[0] * test_shape[1] * test_shape[2];

  AutofuseTilingData tiling_data;
  float* input0 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* input1 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* input2 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* input3 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* input4 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* input5 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* input6 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* input7 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* input8 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* input9 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* input10 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* input11 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* output0 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* output1 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* output2 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* output3 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* output4 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* expect0 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* expect1 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* expect2 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* expect3 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float* expect4 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);

  // Prepare test and expect data
  srand(1);
  float scalar_val0 = rand() / (double)RAND_MAX;
  float scalar_val1 = rand() / (double)RAND_MAX;
  float scalar_val4 = rand() / (double)RAND_MAX;
  float scalar_val6 = rand() / (double)RAND_MAX;
  float scalar_val10 = rand() / (double)RAND_MAX;

  for (int i = 0; i < test_size; i++) {
    input0[i] = scalar_val0;  // scalar input for add
    input1[i] = scalar_val1;  // scalar input (will be broadcasted)
    input2[i] = rand() / (double)RAND_MAX;
    input3[i] = rand() / (double)RAND_MAX;
    input4[i] = scalar_val4;  // scalar input for min
    input5[i] = rand() / (double)RAND_MAX;
    input6[i] = scalar_val6;  // scalar input for max
    input7[i] = rand() / (double)RAND_MAX;
    input8[i] = rand() / (double)RAND_MAX;
    input9[i] = rand() / (double)RAND_MAX;
    input10[i] = scalar_val10;  // scalar input for logicaland2
    input11[i] = rand() / (double)RAND_MAX;

    // Expectation for Add: scalar0 + input3
    expect0[i] = scalar_val0 + input3[i];
    // Expectation for Min: min(scalar4, input5)
    expect1[i] = std::min(scalar_val4, input5[i]);
    // Expectation for Max: max(scalar6, input7)
    expect2[i] = std::max(scalar_val6, input7[i]);
    // Expectation for LogicalAnd1 (tensor + tensor): input8 != 0 && input9 != 0 ? 1.0f : 0.0f
    expect3[i] = ((input8[i] != 0.0f) && (input9[i] != 0.0f)) ? 1.0f : 0.0f;
    // Expectation for LogicalAnd2 (scalar + tensor): scalar10 != 0 && input11 != 0 ? 1.0f : 0.0f
    expect4[i] = ((scalar_val10 != 0.0f) && (input11[i] != 0.0f)) ? 1.0f : 0.0f;
  }

  // Launch
  uint32_t ws_size = 0;
  AutofuseTiling(test_shape[0], test_shape[1], test_shape[2], &tiling_data, &ws_size, &block_dim, 48, 192*1024);
  printf("tiling key: %d, core_num: %d\n", tiling_data.tiling_key, tiling_data.block_dim);

  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(vf_scalar_fusion_comprehensive_test, tiling_data.block_dim,
              (uint8_t *)input0, (uint8_t *)input1, (uint8_t *)input2, (uint8_t *)input3,
              (uint8_t *)input4, (uint8_t *)input5, (uint8_t *)input6, (uint8_t *)input7,
              (uint8_t *)input8, (uint8_t *)input9, (uint8_t *)input10, (uint8_t *)input11,
              (uint8_t *)output0, (uint8_t *)output1, (uint8_t *)output2, (uint8_t *)output3, (uint8_t *)output4,
              nullptr, (uint8_t*)&tiling_data);

  // Count difference
  uint32_t diff_count0 = 0;
  uint32_t diff_count1 = 0;
  uint32_t diff_count2 = 0;
  uint32_t diff_count3 = 0;
  uint32_t diff_count4 = 0;
  for (int i = 0; i < test_size; i++) {
    if (output0[i] != expect0[i]) {
      diff_count0++;
    }
    if (output1[i] != expect1[i]) {
      diff_count1++;
    }
    if (output2[i] != expect2[i]) {
      diff_count2++;
    }
    if (output3[i] != expect3[i]) {
      diff_count3++;
    }
    if (output4[i] != expect4[i]) {
      diff_count4++;
    }
  }

  EXPECT_EQ(diff_count0, 0) << " (Add output) of " << test_size;
  EXPECT_EQ(diff_count1, 0) << " (Min output) of " << test_size;
  EXPECT_EQ(diff_count2, 0) << " (Max output) of " << test_size;
  EXPECT_EQ(diff_count3, 0) << " (LogicalAnd1 output) of " << test_size;
  EXPECT_EQ(diff_count4, 0) << " (LogicalAnd2 output) of " << test_size;

  AscendC::GmFree(input0);
  AscendC::GmFree(input1);
  AscendC::GmFree(input2);
  AscendC::GmFree(input3);
  AscendC::GmFree(input4);
  AscendC::GmFree(input5);
  AscendC::GmFree(input6);
  AscendC::GmFree(input7);
  AscendC::GmFree(input8);
  AscendC::GmFree(input9);
  AscendC::GmFree(input10);
  AscendC::GmFree(input11);
  AscendC::GmFree(output0);
  AscendC::GmFree(output1);
  AscendC::GmFree(output2);
  AscendC::GmFree(output3);
  AscendC::GmFree(output4);
  AscendC::GmFree(expect0);
  AscendC::GmFree(expect1);
  AscendC::GmFree(expect2);
  AscendC::GmFree(expect3);
  AscendC::GmFree(expect4);
}

INSTANTIATE_TEST_SUITE_P(CalcWithDifferentShape, E2E_BackendVfScalarFusionComprehensive_Code,
    ::testing::Values(std::vector<int>{32, 16, 16},  // 用例输入的维度需要与构图接口的dims_size匹配
                      std::vector<int>{32, 16, 18},
                      std::vector<int>{32, 512, 15}
                      ));

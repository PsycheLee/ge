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

  // 计算packed格式所需的字节数
  // x1: UINT8 mask tensor, packed format - 每个字节存储8个mask bits
  // y1: UINT8 output tensor, packed format - 每个字节存储8个结果bits
  int mask_bytes = (test_size + 7) / 8;  // ceil(test_size/8)
  int output_bytes = (test_size + 7) / 8;

  // 阶段1: UINT8 mask tensor (packed format)
  // 分配test_size字节，虽然packed format只使用前mask_bytes部分，但模拟器需要完整大小的内存
  uint8_t *x1 = (uint8_t *)AscendC::GmAlloc(test_size * sizeof(uint8_t) + 32);

  // Where0 输入 (INT32)
  int32_t *x2 = (int32_t *)AscendC::GmAlloc(test_size * sizeof(int32_t) + 32);
  int32_t *x3 = (int32_t *)AscendC::GmAlloc(test_size * sizeof(int32_t) + 32);

  // 阶段2: INT32 Compare -> Where (INT32→INT16) [MaskPack]
  int32_t *x4 = (int32_t *)AscendC::GmAlloc(test_size * sizeof(int32_t) + 32);

  // Where1 输入 (INT16)
  int16_t *x5 = (int16_t *)AscendC::GmAlloc(test_size * sizeof(int16_t) + 32);
  int16_t *x6 = (int16_t *)AscendC::GmAlloc(test_size * sizeof(int16_t) + 32);

  // 阶段3: INT16 Compare (去掉Cast，直接INT16比较)
  int16_t *x7 = (int16_t *)AscendC::GmAlloc(test_size * sizeof(int16_t) + 32);

  // 输出 (packed format)
  // 分配test_size字节，虽然packed format只使用前output_bytes部分，但模拟器需要完整大小的内存
  uint8_t *y1 = (uint8_t *)AscendC::GmAlloc(test_size * sizeof(uint8_t) + 32);
  uint8_t *expect = (uint8_t *)AscendC::GmAlloc(test_size * sizeof(uint8_t) + 32);

  // Prepare test data
  srand(1);

  // 先生成所有非mask的输入数据
  for (int i = 0; i < test_size; i++) {
    x2[i] = rand() % 10000;
    x3[i] = rand() % 10000;
    x4[i] = rand() % 10000;
    x5[i] = rand() % 100;
    x6[i] = rand() % 100;
    x7[i] = rand() % 100;  // INT16范围
  }

  // 生成 mask tensor - packed bit format
  // 每个字节存储8个mask bits，bit 0-7 对应 element 0-7, etc.
  // 先初始化全0
  for (int i = 0; i < test_size; i++) {
    x1[i] = 0;
    y1[i] = 0;
    expect[i] = 0;
  }
  for (int byte_idx = 0; byte_idx < mask_bytes; byte_idx++) {
    uint8_t packed_mask = 0;
    for (int bit_idx = 0; bit_idx < 8; bit_idx++) {
      int elem_idx = byte_idx * 8 + bit_idx;
      if (elem_idx < test_size) {
        bool mask_bit = (rand() % 2) == 1;
        if (mask_bit) {
          packed_mask |= (1 << bit_idx);
        }
      }
    }
    x1[byte_idx] = packed_mask;
  }

  for (int i = 0; i < test_size; i++) {
    // 阶段1: 从packed UINT8 mask tensor读取对应的bit
    int byte_idx = i / 8;
    int bit_idx = i % 8;
    bool mask0 = (x1[byte_idx] & (1 << bit_idx)) != 0;
    int32_t result0 = mask0 ? x2[i] : x3[i];

    // 阶段2: INT32 Ge0(result0>=x4) -> Where1(x5, x6)
    bool mask1 = result0 >= x4[i];
    int16_t result1 = mask1 ? x5[i] : x6[i];

    // 阶段3: INT16 Ge1(result1>=x7) -> Store (去掉Cast，直接INT16比较)
    bool output_bit = (result1 >= x7[i]);

    // 将结果写入packed output的对应bit位置
    int out_byte_idx = i / 8;
    int out_bit_idx = i % 8;
    if (output_bit) {
      expect[out_byte_idx] |= (1 << out_bit_idx);
    }
  }

  // Launch kernel
  uint32_t ws_size = 0;
  AutofuseTiling(test_shape[0], test_shape[1], &tiling_data, &ws_size, &block_dim, 48, 192 * 1024);

  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(mask_reg_chain_test, tiling_data.block_dim, (uint8_t *)x1, (uint8_t *)x2, (uint8_t *)x3, (uint8_t *)x4,
              (uint8_t *)x5, (uint8_t *)x6, (uint8_t *)x7, (uint8_t *)y1, nullptr, (uint8_t *)&tiling_data);

  // Count difference - packed bit format
  uint32_t diff_count = 0;
  printf("Debug: test_size=%d, mask_bytes=%d, output_bytes=%d\n", test_size, mask_bytes, output_bytes);

  // 打印前20个元素的对比
  printf("Debug: First 20 elements comparison:\n");
  for (int i = 0; i < 20 && i < test_size; i++) {
    int byte_idx = i / 8;
    int bit_idx = i % 8;
    uint8_t y1_bit = (y1[byte_idx] & (1 << bit_idx)) ? 1 : 0;
    uint8_t expect_bit = (expect[byte_idx] & (1 << bit_idx)) ? 1 : 0;
    printf("  i=%d: y1=%u, expect=%u, match=%s\n", i, y1_bit, expect_bit,
           y1_bit == expect_bit ? "yes" : "no");
  }

  // 统计差异并打印不匹配元素
  for (int i = 0; i < test_size; i++) {
    int byte_idx = i / 8;
    int bit_idx = i % 8;
    uint8_t y1_bit = (y1[byte_idx] & (1 << bit_idx)) ? 1 : 0;
    uint8_t expect_bit = (expect[byte_idx] & (1 << bit_idx)) ? 1 : 0;
    if (y1_bit != expect_bit) {
      diff_count++;
      // 打印不匹配元素的详细信息
      bool mask0 = (x1[byte_idx] & (1 << bit_idx)) != 0;
      int32_t result0 = mask0 ? x2[i] : x3[i];
      bool mask1 = result0 >= x4[i];
      int16_t result1 = mask1 ? x5[i] : x6[i];
      bool expect_out = (result1 >= x7[i]);
      printf("Mismatch at i=%d (byte=%d, bit=%d):\n", i, byte_idx, bit_idx);
      printf("  Inputs: x1[byte]=0x%02x, x2=%d, x3=%d, x4=%d, x5=%d, x6=%d, x7=%d\n",
             x1[byte_idx], x2[i], x3[i], x4[i], x5[i], x6[i], x7[i]);
      printf("  Expected: mask0=%d, result0=%d, mask1=%d, result1=%d, expect=%u\n",
             mask0, result0, mask1, result1, expect_out);
      printf("  Actual: y1[byte]=0x%02x, y1_bit=%u\n", y1[byte_idx], y1_bit);
    }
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
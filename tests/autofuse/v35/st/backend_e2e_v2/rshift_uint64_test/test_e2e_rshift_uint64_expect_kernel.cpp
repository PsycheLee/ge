/**
* Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
* http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*/
#include <gtest/gtest.h>
#include <cmath>
#include "tikicpulib.h"
#include "autofuse_tiling_data.h"

extern "C" __global__ __aicore__ void rshift_uint64_test(GM_ADDR x0, GM_ADDR x1, GM_ADDR output, GM_ADDR workspace, GM_ADDR gm_tiling_data);
extern "C" int64_t AutofuseTiling(uint32_t s0, uint32_t s1, uint32_t s2, AutofuseTilingData* tiling, uint32_t* workspaceSize, uint64_t *blockDim, uint32_t aiv_num, uint32_t ub_size);

namespace {
class E2E_RShiftUint64_Code : public testing::Test, public testing::WithParamInterface<std::vector<int>> {
};

TEST_P(E2E_RShiftUint64_Code, CalculateCorrect){
  auto test_shape = GetParam();

  uint64_t block_dim = 48;

  int test_size = test_shape[0] * test_shape[1] * test_shape[2];

  AutofuseTilingData tiling_data;
  uint64_t* x0 = (uint64_t *)AscendC::GmAlloc(test_size * sizeof(uint64_t) + 32);
  int64_t* x1 = (int64_t *)AscendC::GmAlloc(test_size * sizeof(int64_t) + 32);
  uint64_t* y = (uint64_t *)AscendC::GmAlloc(test_size * sizeof(uint64_t) + 32);
  uint64_t *expect = (uint64_t *)AscendC::GmAlloc(test_size * sizeof(uint64_t) + 32);

  // Prepare test and expect data
  for (int i = 0; i < test_size; i++) {
    // 生成 uint64_t 范围的测试数据，避免 0 值
    x0[i] = static_cast<uint64_t>((i * 123456789ULL) % (1ULL << 63)); // 1到2^63之间
    x1[i] = static_cast<int64_t>((i * 13579ULL) % 64); // 0-63位之间的移动位数
    // 计算期望结果
    if (x1[i] < 0) {
      // 负数移动位，根据 C++ 标准，结果是未定义的，但 AscendC 可能有特定行为
      // 这里我们处理为负数移动位时返回 0
      expect[i] = 0;
    } else if (x1[i] >= 64) {
      // 移动 64位 或更多位，对于 64位 类型，结果是 0
      expect[i] = 0;
    } else {
      // 正数移动位，无符号右移
      expect[i] = x0[i] >> static_cast<uint64_t>(x1[i]);
    }
  }

  // Launch
  uint32_t ws_size = 0;
  AutofuseTiling(test_shape[0], test_shape[1], test_shape[2], &tiling_data, &ws_size, &block_dim, 48, 192*1024);
  printf("tiling key: %d, core_num: %d\n", tiling_data.tiling_key, tiling_data.block_dim);

  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(rshift_uint64_test, tiling_data.block_dim, (uint8_t *)x0, (uint8_t *)x1, (uint8_t *)y, nullptr, (uint8_t*)&tiling_data);

  // Count difference
  uint32_t diff_count = 0;
  for (int i = 0; i < test_size; i++) {
    auto diff = (double)(y[i] - expect[i]);
    if(diff < -1e-5 || diff > 1e-5) {
        printf("Index %d: x0=%f, x1=%f, y=%f, expect=%f, diff=%f\n", i, static_cast<float>(x0[i]), static_cast<float>(x1[i]), static_cast<float>(y[i]),
                static_cast<float>(expect[i]), std::fabs(static_cast<float>(y[i]) - static_cast<float>(expect[i])));
      diff_count++;
    }
  }

  EXPECT_EQ(diff_count, 0) << " of " << test_size;

  AscendC::GmFree(x0);
  AscendC::GmFree(x1);
  AscendC::GmFree(y);
  AscendC::GmFree(expect);
}

INSTANTIATE_TEST_SUITE_P(CalcWithDifferentShape, E2E_RShiftUint64_Code,
                        ::testing::Values(std::vector<int>{2, 8, 8}));

}

**dtype_map**: 数据类型映射表

```json
{  
  "DT_FLOAT": "float",
  "DT_FLOAT16": "half",
  "DT_BF16": "bfloat16_t",
  "DT_INT8": "int8_t",
  "DT_INT16": "int16_t",
  "DT_INT32": "int",
  "DT_INT64": "int64_t",
  "DT_UINT8": "uint8_t",
  "DT_UINT16": "uint16_t",
  "DT_UINT32": "uint32_t",
  "DT_UINT64": "uint64_t"
}
```

**精度校验规则**

| 数据类型          | 校验方式 | EPS  |
| ----------------- | -------- | ---- |
| 整数类型          | 精确相等 | 0    |
| float/half/double | 容差比较 | 1e-6 |
| bfloat16_t        | 容差比较 | 1e-2 |

```cpp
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
// 输入输出数量与{graph}中描述一致
extern "C" __global__ __aicore__ void {case_name}_test(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
// 确保轴数量与{dim_nums}匹配, 与{case_name}_backend_generator.cpp中的shape_info声明的轴数量一致
extern "C" int64_t AutofuseTiling(uint32_t s0, uint32_t s1, uint32_t s2, AutofuseTilingData* tiling, uint32_t* workspaceSize, uint64_t *blockDim, uint32_t aiv_num, uint32_t ub_size);

class E2E_Backend{case_name}_Code : public testing::Test, public testing::WithParamInterface<std::vector<int>> {
};

TEST_P(E2E_Backend{case_name}_Code, CalculateCorrect) {
  auto test_shape = GetParam();

  uint64_t block_dim = 48;
  
  //  test_shape的size与{dim_nums}匹配
  int test_size = test_shape[0] * test_shape[1] * ... * test_shape[{dim_nums}-1];

  AutofuseTilingData tiling_data;
  // 输入输出数量与{graph}中描述一致
  // 根据{dtype_map}和{dtype}生成正确的dtype_val, 如
  // uint8_t* input1 = (uint8_t *)AscendC::GmAlloc(test_size * sizeof(uint8_t) + 32);
  dtype_val* input1 = (dtype_val *)AscendC::GmAlloc(test_size * sizeof(dtype_val) + 32);
  dtype_val* input2 = (dtype_val *)AscendC::GmAlloc(test_size * sizeof(dtype_val) + 32);
  dtype_val* y = (dtype_val *)AscendC::GmAlloc(test_size * sizeof(dtype_val) + 32);
  dtype_val *expect = (dtype_val *)AscendC::GmAlloc(test_size * sizeof(dtype_val) + 32);

  // Prepare test and expect data
  srand(1);  // 固定随机种子
  for (int i = 0; i < test_size; i++) {
      input[i] = rand() / (double)RAND_MAX;  // 浮点类型 [0,1)
      // input[i] = rand() % 256;  // 整数类型
      expect[i] = <使用标准数学库计算>;
  }

  // Launch
  uint32_t ws_size = 0;
  // test_shape的size与{dim_nums}匹配, 入参数量与函数声明保持一致
  AutofuseTiling(test_shape[0], test_shape[1], test_shape[2], &tiling_data, &ws_size, &block_dim, 48, 192*1024);
  printf("tiling key: %d, core_num: %d\n", tiling_data.tiling_key, tiling_data.block_dim);

  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  // 输入输出数量与{graph}中描述和函数声明一致
  ICPU_RUN_KF({case_name}_test, tiling_data.block_dim, (uint8_t *)input1, (uint8_t *)input2, (uint8_t *)y, nullptr, (uint8_t*)&tiling_data);

  // 根据精度校验规则 
  uint32_t diff_count = 0;
  for (int i = 0; i < test_size; i++) {
      #if 整数类型
          if (y[i] != expect[i]) diff_count++;
      #else
          if (std::fabs(y[i] - expect[i]) > EPS) diff_count++;
      #endif
  }

  EXPECT_EQ(diff_count, 0) << " of " << test_size;

  // 保持与变量声明一致
  AscendC::GmFree(input1);
  AscendC::GmFree(input2);
  AscendC::GmFree(y);
  AscendC::GmFree(expect);
}

// 用例输入的维度需要与构图接口的dims_size匹配
INSTANTIATE_TEST_SUITE_P(CalcWithDifferentShape, E2E_BackendAddExp2_Code,
    ::testing::Values(std::vector<int>{32, 16, 16}));
```
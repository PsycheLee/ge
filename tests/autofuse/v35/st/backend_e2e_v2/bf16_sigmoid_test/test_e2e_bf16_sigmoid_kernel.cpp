/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <fstream>
#include <gtest/gtest.h>
#include <exception>
#include <filesystem>
#include "codegen.h"
#include "optimize.h"
#include "share_graph.h"
#include "backend_common.h"

#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include "runtime_stub.h"
#include "common/platform_context.h"
#include <cmath>

class TestBf16SigmoidKernelE2e : public testing::Test {
 protected:
  void SetUp() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
    ge::PlatformContext::GetInstance().Reset();
    auto stub_v2 = std::make_shared<ge::RuntimeStubV2>();
    ge::RuntimeStub::SetInstance(stub_v2);
  }
  void TearDown() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
    ge::RuntimeStub::Reset();
  }
};

TEST_F(TestBf16SigmoidKernelE2e, Bf16SigmoidKernelE2eRun) {
  uint32_t total_size = 32 * 32;
  auto x = new half[total_size];
  auto y = new half[total_size];

  for (uint32_t i = 0; i < total_size; ++i) {
    x[i] = (half)(i - 512.0f);  // Test with negative values too
  }

  struct AutofuseTilingData {
    uint32_t block_dim;
    uint32_t s0;
    uint32_t s1;
  };

  AutofuseTilingData tiling_data;
  tiling_data.block_dim = 1;
  tiling_data.s0 = 32;
  tiling_data.s1 = 32;

  extern "C" __global__ __aicore__ void sigmoid_bf16_test(GM_ADDR x1, GM_ADDR y1, GM_ADDR workspace, GM_ADDR tiling);
  ICPU_RUN_KF(sigmoid_bf16_test, tiling_data.block_dim, (uint8_t *)x, (uint8_t *)y, nullptr, (uint8_t *)&tiling_data);

  for (uint32_t i = 0; i < total_size; ++i) {
    float expected = 1.0f / (1.0f + std::exp(-(float)x[i]));
    EXPECT_NEAR((float)y[i], expected, 1e-3f);
  }

  delete[] x;
  delete[] y;
}
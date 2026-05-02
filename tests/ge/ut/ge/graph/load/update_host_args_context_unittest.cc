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
#include <vector>
#include "exe_graph/runtime/update_host_args_context.h"

namespace gert {
namespace {

class UpdateHostArgsContextTest : public testing::Test {
 protected:
  void SetUp() override {
    ctx_ = UpdateHostArgsContext(2U, 1U, 1U);
  }

  UpdateHostArgsContext ctx_;
};

TEST_F(UpdateHostArgsContextTest, InitSuccess) {
  EXPECT_EQ(ctx_.GetInputCount(), 2U);
  EXPECT_EQ(ctx_.GetOutputCount(), 1U);
  EXPECT_EQ(ctx_.GetWorkspaceCount(), 1U);
}

TEST_F(UpdateHostArgsContextTest, UpdateActiveAddrs) {
  std::vector<void *> input_addrs = {reinterpret_cast<void *>(0x1000U), reinterpret_cast<void *>(0x2000U)};
  std::vector<void *> output_addrs = {reinterpret_cast<void *>(0x3000U)};
  std::vector<void *> workspace_addrs = {reinterpret_cast<void *>(0x4000U)};

  ctx_.UpdateActiveAddrs(input_addrs, output_addrs, workspace_addrs);

  EXPECT_EQ(ctx_.GetInputTensorAddr(0U), reinterpret_cast<void *>(0x1000U));
  EXPECT_EQ(ctx_.GetInputTensorAddr(1U), reinterpret_cast<void *>(0x2000U));
  EXPECT_EQ(ctx_.GetOutputTensorAddr(0U), reinterpret_cast<void *>(0x3000U));
  EXPECT_EQ(ctx_.GetWorkspaceAddr(0U), reinterpret_cast<void *>(0x4000U));
}

TEST_F(UpdateHostArgsContextTest, SetHostArgsBuffer) {
  uint8_t buffer[64U] = {0U};
  ctx_.SetHostArgsBuffer(buffer, 64U);

  EXPECT_EQ(ctx_.GetHostArgsBuffer(), buffer);
  EXPECT_EQ(ctx_.GetHostArgsSize(), 64U);
}

TEST_F(UpdateHostArgsContextTest, GetVersion) {
  EXPECT_EQ(ctx_.GetVersion(), 1U);
}

TEST_F(UpdateHostArgsContextTest, OutOfBoundsReturnsNull) {
  EXPECT_EQ(ctx_.GetInputTensorAddr(100U), nullptr);
  EXPECT_EQ(ctx_.GetOutputTensorAddr(100U), nullptr);
  EXPECT_EQ(ctx_.GetWorkspaceAddr(100U), nullptr);
}

TEST_F(UpdateHostArgsContextTest, MoveConstructor) {
  UpdateHostArgsContext moved_ctx(std::move(ctx_));
  EXPECT_EQ(moved_ctx.GetInputCount(), 2U);
  EXPECT_EQ(moved_ctx.GetOutputCount(), 1U);
}

}  // namespace
}  // namespace gert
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

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "framework/common/types.h"
#include "graph/custom_op.h"
#include "graph/custom_op_factory.h"

namespace ge {
namespace {
class TestPortableOpForPartition : public PortableOp {
 public:
  ge::graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    (void)ctx;
    return ge::GRAPH_SUCCESS;
  }

  ge::graphStatus Serialize(std::vector<uint8_t> &buffer) override {
    (void)buffer;
    return ge::GRAPH_SUCCESS;
  }

  ge::graphStatus Deserialize(const std::vector<uint8_t> &buffer) override {
    (void)buffer;
    return ge::GRAPH_SUCCESS;
  }
};

std::vector<uint8_t> BuildCustomKernelPartition(const std::string &op_type, const std::vector<uint8_t> &bin) {
  CustomKernelItemHeader header{kCustomKernelItemMagic, static_cast<uint32_t>(op_type.size()),
                                static_cast<uint32_t>(bin.size())};
  std::vector<uint8_t> payload(sizeof(CustomKernelItemHeader) + op_type.size() + bin.size(), 0U);

  (void)memcpy_s(payload.data(), payload.size(), &header, sizeof(CustomKernelItemHeader));
  (void)memcpy_s(payload.data() + sizeof(CustomKernelItemHeader), payload.size() - sizeof(CustomKernelItemHeader),
                 op_type.data(), op_type.size());
  if (!bin.empty()) {
    (void)memcpy_s(payload.data() + sizeof(CustomKernelItemHeader) + op_type.size(),
                   payload.size() - sizeof(CustomKernelItemHeader) - op_type.size(), bin.data(), bin.size());
  }
  return payload;
}
}  // namespace

class TestCustomKernelsPartition : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

TEST_F(TestCustomKernelsPartition, load_custom_kernels_partition_success) {
  const std::string op_type = "StPortableOpForPartition";
  const auto reg_ret = CustomOpFactory::RegisterCustomOpCreator(op_type.c_str(), []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<TestPortableOpForPartition>();
  });
  EXPECT_TRUE((reg_ret == GRAPH_SUCCESS) || (reg_ret == GRAPH_FAILED));

  const std::vector<uint8_t> fake_bin = {0x1U, 0x2U, 0x3U};
  const auto payload = BuildCustomKernelPartition(op_type, fake_bin);
  EXPECT_EQ(GRAPH_SUCCESS, CustomOpFactory::LoadCustomKernelsPartition(payload.data(), payload.size()));
}

TEST_F(TestCustomKernelsPartition, load_custom_kernels_partition_unregistered_op_failed) {
  const std::string op_type = "StNoSuchPortableOpForPartition";
  const std::vector<uint8_t> fake_bin = {0x5AU};
  const auto payload = BuildCustomKernelPartition(op_type, fake_bin);

  EXPECT_EQ(GRAPH_FAILED, CustomOpFactory::LoadCustomKernelsPartition(payload.data(), payload.size()));
}
}  // namespace ge

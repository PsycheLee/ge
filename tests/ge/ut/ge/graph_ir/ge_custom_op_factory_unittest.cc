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

#include <algorithm>

#include "../graph/custom_ops_stub.h"
#include "graph/custom_op_factory.h"
#include "ge/ge_api_error_codes.h"
#include "macro_utils/dt_public_scope.h"
#include "macro_utils/dt_public_unscope.h"

using namespace ge;
class UtestCustomOpFactory : public testing::Test {
 protected:
  void SetUp() {}

  void TearDown() {}
};

TEST(UtestCustomOpFactory, create_custom_op) {
  EXPECT_EQ(true, CustomOpFactory::IsExistOp("MyCustomOp"));
  EXPECT_EQ(true, CustomOpFactory::IsExistOp("MySerializableCustomOp"));
  const auto op = CustomOpFactory::CreateCustomOp("MyCustomOp");
  const auto op2 = CustomOpFactory::CreateCustomOp("NonExists");
  EXPECT_EQ(true, op != nullptr);
  EXPECT_EQ(true, op2 == nullptr);
}

TEST(UtestCustomOpFactory, get_all_ops) {
  std::vector<AscendString> all_registered_ops;
  const auto ret = CustomOpFactory::GetAllRegisteredOps(all_registered_ops);
  EXPECT_EQ(ge::SUCCESS, ret);
  const auto has_my_custom_op = std::any_of(all_registered_ops.begin(), all_registered_ops.end(),
      [](const AscendString &op_name) { return op_name == "MyCustomOp"; });
  const auto has_my_serializable_custom_op = std::any_of(all_registered_ops.begin(), all_registered_ops.end(),
      [](const AscendString &op_name) { return op_name == "MySerializableCustomOp"; });
  EXPECT_EQ(true, has_my_custom_op);
  EXPECT_EQ(true, has_my_serializable_custom_op);
}

TEST(UtestCustomOpFactory, register_custom_op_creator) {
  const auto reg_ret = CustomOpFactory::RegisterCustomOpCreator(
      "MyCustomOp3", []() -> std::unique_ptr<BaseCustomOp> { return std::make_unique<MyCustomOp>(); });
  const auto reg_null_ret = CustomOpFactory::RegisterCustomOpCreator("MyCustomOp4", nullptr);
  EXPECT_EQ(ge::SUCCESS, reg_ret);
  EXPECT_EQ(ge::GRAPH_PARAM_INVALID, reg_null_ret);
  EXPECT_EQ(true, CustomOpFactory::IsExistOp("MyCustomOp3"));
  EXPECT_EQ(false, CustomOpFactory::IsExistOp("MyCustomOp4"));
}

TEST(UtestCustomOpFactory, creator_register) {
  CustomOpCreatorRegister(
      "MyCustomOp5", []() -> std::unique_ptr<BaseCustomOp> { return std::make_unique<MyCustomOp>(); });
  CustomOpCreatorRegister(
    "MyCustomOp5", []() -> std::unique_ptr<BaseCustomOp> { return std::make_unique<MyCustomOp>(); });
  EXPECT_EQ(true, CustomOpFactory::IsExistOp("MyCustomOp5"));
}

TEST(UtestCustomOpFactory, load_custom_kernels_partition_invalid_data) {
  uint8_t payload[1] = {0U};
  EXPECT_EQ(ge::GRAPH_PARAM_INVALID, CustomOpFactory::LoadCustomKernelsPartition(nullptr, sizeof(payload)));
  EXPECT_EQ(ge::GRAPH_PARAM_INVALID, CustomOpFactory::LoadCustomKernelsPartition(payload, 0U));
}

TEST(UtestCustomOpFactory, load_custom_kernels_partition_empty_registry) {
  uint8_t payload[2] = {1U, 2U};
  EXPECT_EQ(ge::SUCCESS, CustomOpFactory::LoadCustomKernelsPartition(payload, sizeof(payload)));
}

TEST(UtestCustomOpFactory, load_custom_kernels_partition_with_registered_op_success) {
  uint8_t payload[4] = {1U, 2U, 3U, 4U};
  EXPECT_EQ(ge::SUCCESS, CustomOpFactory::LoadCustomKernelsPartition(payload, sizeof(payload)));
}

TEST(UtestCustomOpFactory, load_custom_kernels_partition_with_registered_op_failed) {
  const auto reg_ret = CustomOpFactory::RegisterCustomOpCreator(
      "MySerializableCustomOpFailed", []() -> std::unique_ptr<BaseCustomOp> {
        return std::make_unique<MySerializableCustomOpFailed>();
      });
  EXPECT_EQ(ge::SUCCESS, reg_ret);

  uint8_t payload[4] = {1U, 2U, 3U, 4U};
  EXPECT_EQ(ge::GRAPH_FAILED, CustomOpFactory::LoadCustomKernelsPartition(payload, sizeof(payload)));
}
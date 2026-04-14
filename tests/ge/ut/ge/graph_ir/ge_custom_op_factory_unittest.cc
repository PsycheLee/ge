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
#include <string>
#include <vector>

#include "framework/common/types.h"
#include "../graph/custom_ops_stub.h"
#include "graph/custom_op_factory.h"
#include "ge/ge_api_error_codes.h"
#include "macro_utils/dt_public_scope.h"
#include "macro_utils/dt_public_unscope.h"
#include "securec.h"

using namespace ge;
class UtestCustomOpFactory : public testing::Test {
 protected:
  void SetUp() {}

  void TearDown() {}
};


TEST(UtestCustomOpFactory, create_or_get_custom_op) {
  EXPECT_EQ(true, CustomOpFactory::IsExistOp("MyCustomOp"));
  EXPECT_EQ(false, CustomOpFactory::IsExistOp("MyPortableOp"));
  const auto op = CustomOpFactory::CreateOrGetCustomOp("MyCustomOp");
  const auto op2 = CustomOpFactory::CreateOrGetCustomOp("NonExists");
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
      [](const AscendString &op_name) { return op_name == "MyPortableOp"; });
  EXPECT_EQ(true, has_my_custom_op);
  EXPECT_EQ(false, has_my_serializable_custom_op);
}

TEST(UtestCustomOpFactory, register_custom_op_creator) {
  const auto reg_ret = CustomOpFactory::RegisterCustomOpCreator(
      "MyCustomOp3", []() -> std::unique_ptr<BaseCustomOp> { return std::make_unique<MyCustomOp>(); });
  const auto reg_null_ret = CustomOpFactory::RegisterCustomOpCreator("MyCustomOp4", nullptr);
  EXPECT_TRUE((reg_ret == ge::SUCCESS) || (reg_ret == ge::GRAPH_FAILED));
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

TEST(UtestCustomOpFactory, test_compilable_op) {
  const auto my_custom_op_2 = CustomOpFactory::CreateOrGetCustomOp("MyCustomOp2");
  const auto my_custom_op_3 = CustomOpFactory::CreateOrGetCustomOp("MyCustomOp3");
  const auto compilable_op_2 = dynamic_cast<CompilableOp *>(my_custom_op_2);
  const auto compilable_op_3 = dynamic_cast<CompilableOp *>(my_custom_op_3);
  EXPECT_EQ(true, compilable_op_2 == nullptr);
  EXPECT_EQ(true, compilable_op_3 != nullptr);
  compilable_op_3->Compile(nullptr);
  const auto casted_my_custom_op_3 = dynamic_cast<MyCustomOp3 *>(my_custom_op_3);
  std::string res;
  casted_my_custom_op_3->GetStubCompiledPath(res);
  EXPECT_EQ("stub_compiled_path", res);
}

TEST(UtestCustomOpFactory, create_or_get_returns_same_instance) {
  const auto base_custom_op = CustomOpFactory::CreateOrGetCustomOp("MyCustomOp");
  const auto base_custom_op2 = CustomOpFactory::CreateOrGetCustomOp("MyCustomOp");
  EXPECT_EQ(true, base_custom_op == base_custom_op2);
}

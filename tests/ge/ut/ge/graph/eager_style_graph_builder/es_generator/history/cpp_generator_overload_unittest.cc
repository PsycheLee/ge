/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cpp_generator.h"

#include <gtest/gtest.h>

#include "graph/operator_reg.h"
#include "op_desc_utils.h"

using namespace ge;

namespace {
ge::es::history::Param MakeParam(const ge::es::history::ParamCxxKind kind,
                                 const ge::es::history::ParamRole role,
                                 const std::string &ir_name,
                                 const std::string &name,
                                 const bool has_default = false,
                                 const std::string &default_expr = "") {
  ge::es::history::Param param;
  param.kind = kind;
  param.role = role;
  param.ir_name = ir_name;
  param.name = name;
  param.has_default = has_default;
  param.default_expr = default_expr;
  return param;
}
} // namespace
class CppGeneratorOverloadTest : public ::testing::Test {
  protected:
    void SetUp() override {
      generator_ = std::make_unique<es::CppGenerator>();
    }

    void TearDown() override {
      generator_.reset();
    }

    std::unique_ptr<es::CppGenerator> generator_;
};
TEST_F(CppGeneratorOverloadTest, GenOpKeepsSingleSignature) {
  auto op_desc = OpDescUtils::GetOpDescFromOperator(
    ge::OperatorFactory::CreateOperator("phony_1i1opi_1o", "phony_1i1opi_1o"));
  generator_->GenOp(op_desc);
  const auto &per_ops = generator_->GetPerOpContents();
  auto it = per_ops.find("phony_1i1opi_1o");
  ASSERT_NE(it, per_ops.end());
  const std::string content = it->second.str();
  EXPECT_NE(content.find("phony_1i1opi_1o("), std::string::npos);
}

TEST_F(CppGeneratorOverloadTest, GenOpWithPlanUsesOwnerBuilderFromSignatureOnly) {
  auto op_desc = OpDescUtils::GetOpDescFromOperator(
    ge::OperatorFactory::CreateOperator("phony_3opi_1o", "phony_3opi_1o"));
  generator_->GenOp(op_desc);
  ge::es::history::OverloadPlan plan;
  ge::es::history::Signature sig;
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kEsTensorLikeRef,
                                    ge::es::history::ParamRole::kInput,
                                    "x1",
                                    "x1",
                                    true,
                                    "=nullptr"));
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kEsTensorLikeRef,
                                    ge::es::history::ParamRole::kInput,
                                    "x2",
                                    "x2",
                                    false));
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kEsTensorLikeRef,
                                    ge::es::history::ParamRole::kInput,
                                    "x3",
                                    "x3",
                                    true,
                                    "=nullptr"));
  plan.signatures.emplace_back(sig);

  std::vector<std::string> warnings;
  generator_->GenOpWithPlan(op_desc, plan, warnings);
  const auto &per_ops = generator_->GetPerOpContents();
  auto it = per_ops.find("phony_3opi_1o");
  ASSERT_NE(it, per_ops.end());
  const std::string content = it->second.str();

  EXPECT_NE(content.find("ResolveBuilder(x1, x2, x3);"), std::string::npos);
  EXPECT_EQ(content.find("ResolveBuilder(x1, x2, x3, owner_builder);"), std::string::npos);
  EXPECT_EQ(content.find("owner_builder == nullptr ? nullptr : owner_builder->GetCGraphBuilder()"), std::string::npos);
}

TEST_F(CppGeneratorOverloadTest, GenOpWithPlanUsesSignatureNamesForDynamicOutputAndSubgraph) {
  auto op_desc = OpDescUtils::GetOpDescFromOperator(
    ge::OperatorFactory::CreateOperator("phony_Case", "phony_Case"));
  generator_->GenOp(op_desc);
  ge::es::history::OverloadPlan plan;
  ge::es::history::Signature sig;
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kTensorHolderRef,
                                    ge::es::history::ParamRole::kInput,
                                    "branch_index",
                                    "branch_index"));
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kTensorHoldersVecRef,
                                    ge::es::history::ParamRole::kInput,
                                    "input",
                                    "input"));
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kInt64,
                                    ge::es::history::ParamRole::kDynamicOutputNum,
                                    "output",
                                    "my_output_num"));
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kGraphsVec,
                                    ge::es::history::ParamRole::kSubgraph,
                                    "branches",
                                    "my_branches"));
  plan.signatures.emplace_back(sig);

  std::vector<std::string> warnings;
  generator_->GenOpWithPlan(op_desc, plan, warnings);
  const auto &per_ops = generator_->GetPerOpContents();
  auto it = per_ops.find("phony_Case");
  ASSERT_NE(it, per_ops.end());
  const std::string content = it->second.str();

  EXPECT_NE(content.find("int64_t my_output_num"), std::string::npos);
  EXPECT_NE(content.find("std::vector<std::unique_ptr<ge::Graph>> my_branches"), std::string::npos);
  EXPECT_NE(content.find("auto esb_my_branches= static_cast<int64_t>(my_branches.size());"), std::string::npos);
  EXPECT_NE(content.find("GeGraphsToEsCGraphs(std::move(my_branches)).data()"), std::string::npos);
  EXPECT_NE(content.find("esb_my_branches"), std::string::npos);
  EXPECT_EQ(content.find("auto esb_branches= static_cast<int64_t>(branches.size());"), std::string::npos);
}

TEST_F(CppGeneratorOverloadTest, GenOpWithDuplicateInputAndAttrNamesPassesAttrParams) {
  auto op_desc = OpDescUtils::GetOpDescFromOperator(
    ge::OperatorFactory::CreateOperator("phony_dup_name", "phony_dup_name"));
  generator_->GenOp(op_desc);
  const auto &per_ops = generator_->GetPerOpContents();
  auto it = per_ops.find("phony_dup_name");
  ASSERT_NE(it, per_ops.end());
  const std::string content = it->second.str();

  EXPECT_NE(content.find("int64_t attr_x=1"), std::string::npos);
  EXPECT_NE(content.find("int64_t attr_dx=2"), std::string::npos);
  EXPECT_NE(content.find("value.release())), attr_x, attr_dx);"), std::string::npos);
  EXPECT_EQ(content.find("value.release())), x, dx);"), std::string::npos);
}

TEST_F(CppGeneratorOverloadTest, GenOpWithPlanMissingDynamicOutputParamGeneratesDeletedOverload) {
  auto op_desc = OpDescUtils::GetOpDescFromOperator(
    ge::OperatorFactory::CreateOperator("phony_Case", "phony_Case"));
  ge::es::history::OverloadPlan plan;
  ge::es::history::Signature sig;
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kTensorHolderRef,
                                    ge::es::history::ParamRole::kInput,
                                    "branch_index",
                                    "branch_index"));
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kTensorHoldersVecRef,
                                    ge::es::history::ParamRole::kInput,
                                    "input",
                                    "input"));
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kGraphsVec,
                                    ge::es::history::ParamRole::kSubgraph,
                                    "branches",
                                    "branches"));
  plan.signatures.emplace_back(sig);

  std::vector<std::string> warnings;
  generator_->GenOpWithPlan(op_desc, plan, warnings);
  const auto &per_ops = generator_->GetPerOpContents();
  auto it = per_ops.find("phony_Case");
  ASSERT_NE(it, per_ops.end());
  const std::string content = it->second.str();

  EXPECT_NE(content.find("= delete;"), std::string::npos);
  EXPECT_NE(content.find("Invalid overload signature blocked: missing dynamic_output_num params for [output]"),
            std::string::npos);
  EXPECT_EQ(content.find("static_cast<int64_t>(0)"), std::string::npos);
  ASSERT_FALSE(warnings.empty());
  EXPECT_NE(warnings.back().find("missing dynamic_output_num params for [output], emit deleted overload"),
            std::string::npos);
}

TEST_F(CppGeneratorOverloadTest, GenOpWithPlanMissingSubgraphParamGeneratesDeletedOverload) {
  auto op_desc = OpDescUtils::GetOpDescFromOperator(
    ge::OperatorFactory::CreateOperator("phony_Case", "phony_Case"));
  ge::es::history::OverloadPlan plan;
  ge::es::history::Signature sig;
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kTensorHolderRef,
                                    ge::es::history::ParamRole::kInput,
                                    "branch_index",
                                    "branch_index"));
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kTensorHoldersVecRef,
                                    ge::es::history::ParamRole::kInput,
                                    "input",
                                    "input"));
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kInt64,
                                    ge::es::history::ParamRole::kDynamicOutputNum,
                                    "output",
                                    "output_num"));
  plan.signatures.emplace_back(sig);

  std::vector<std::string> warnings;
  generator_->GenOpWithPlan(op_desc, plan, warnings);
  const auto &per_ops = generator_->GetPerOpContents();
  auto it = per_ops.find("phony_Case");
  ASSERT_NE(it, per_ops.end());
  const std::string content = it->second.str();

  EXPECT_NE(content.find("= delete;"), std::string::npos);
  EXPECT_NE(content.find("Invalid overload signature blocked: missing subgraph params for [branches]"),
            std::string::npos);
  EXPECT_EQ(content.find("static_cast<EsCGraph **>(nullptr), static_cast<int64_t>(0)"), std::string::npos);
  ASSERT_FALSE(warnings.empty());
  EXPECT_NE(warnings.back().find("missing subgraph params for [branches], emit deleted overload"),
            std::string::npos);
}

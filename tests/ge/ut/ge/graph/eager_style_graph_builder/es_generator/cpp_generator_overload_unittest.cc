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
                                 const std::string &name,
                                 const bool has_default = false,
                                 const std::string &default_expr = "") {
  ge::es::history::Param param;
  param.kind = kind;
  param.name = name;
  param.has_default = has_default;
  param.default_expr = default_expr;
  return param;
}
}  // namespace

TEST(CppGeneratorOverloadUT, GenOpKeepsSingleSignature) {
  es::CppGenerator generator;
  auto op_desc = OpDescUtils::GetOpDescFromOperator(
    ge::OperatorFactory::CreateOperator("phony_1i1opi_1o", "phony_1i1opi_1o"));
  generator.GenOp(op_desc);
  const auto &per_ops = generator.GetPerOpContents();
  auto it = per_ops.find("phony_1i1opi_1o");
  ASSERT_NE(it, per_ops.end());
  const std::string content = it->second.str();
  EXPECT_NE(content.find("phony_1i1opi_1o("), std::string::npos);
}

TEST(CppGeneratorOverloadUT, GenOpWithPlanUsesOwnerBuilderFromSignatureOnly) {
  es::CppGenerator generator;
  auto op_desc = OpDescUtils::GetOpDescFromOperator(
    ge::OperatorFactory::CreateOperator("phony_3opi_1o", "phony_3opi_1o"));
  ge::es::history::OverloadPlan plan;
  ge::es::history::Signature sig;
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kEsTensorLikeRef, "x1", true, "=nullptr"));
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kEsTensorLikeRef, "x2", false));
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kEsTensorLikeRef, "x3", true, "=nullptr"));
  plan.signatures.emplace_back(sig);

  generator.GenOpWithPlan(op_desc, plan);
  const auto &per_ops = generator.GetPerOpContents();
  auto it = per_ops.find("phony_3opi_1o");
  ASSERT_NE(it, per_ops.end());
  const std::string content = it->second.str();

  EXPECT_NE(content.find("ResolveBuilder(x1, x2, x3);"), std::string::npos);
  EXPECT_EQ(content.find("ResolveBuilder(x1, x2, x3, owner_builder);"), std::string::npos);
  EXPECT_EQ(content.find("owner_builder == nullptr ? nullptr : owner_builder->GetCGraphBuilder()"), std::string::npos);
}

TEST(CppGeneratorOverloadUT, GenOpWithPlanUsesSignatureNamesForDynamicOutputAndSubgraph) {
  es::CppGenerator generator;
  auto op_desc = OpDescUtils::GetOpDescFromOperator(
    ge::OperatorFactory::CreateOperator("phony_Case", "phony_Case"));
  ge::es::history::OverloadPlan plan;
  ge::es::history::Signature sig;
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kTensorHolderRef, "branch_index"));
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kTensorHoldersVecRef, "input"));
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kInt64, "my_output_num"));
  sig.params.emplace_back(MakeParam(ge::es::history::ParamCxxKind::kGraphsVec, "my_branches"));
  plan.signatures.emplace_back(sig);

  generator.GenOpWithPlan(op_desc, plan);
  const auto &per_ops = generator.GetPerOpContents();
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

TEST(CppGeneratorOverloadUT, GenOpWithDuplicateInputAndAttrNamesPassesAttrParams) {
  es::CppGenerator generator;
  auto op_desc = OpDescUtils::GetOpDescFromOperator(
    ge::OperatorFactory::CreateOperator("phony_dup_name", "phony_dup_name"));
  generator.GenOp(op_desc);
  const auto &per_ops = generator.GetPerOpContents();
  auto it = per_ops.find("phony_dup_name");
  ASSERT_NE(it, per_ops.end());
  const std::string content = it->second.str();

  EXPECT_NE(content.find("int64_t attr_x=1"), std::string::npos);
  EXPECT_NE(content.find("int64_t attr_dx=2"), std::string::npos);
  EXPECT_NE(content.find("value.release())), attr_x, attr_dx);"), std::string::npos);
  EXPECT_EQ(content.find("value.release())), x, dx);"), std::string::npos);
}

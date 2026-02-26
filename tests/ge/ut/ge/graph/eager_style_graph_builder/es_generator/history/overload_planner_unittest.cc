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

#include "history/overload_planner.h"
#include "history/warning_formatter.h"

using namespace ge::es::history;

namespace {
bool HasDefaultBeforeRequired(const Signature &sig) {
  bool seen_default = false;
  for (const auto &param: sig.params) {
    if (param.has_default) {
      seen_default = true;
      continue;
    }
    if (seen_default) {
      return true;
    }
  }
  return false;
}

bool HasOwnerBuilderParam(const Signature &sig) {
  for (const auto &param: sig.params) {
    if (param.name == "owner_builder") {
      return true;
    }
  }
  return false;
}

bool HasTensorLikeInputParam(const Signature &sig) {
  for (const auto &param: sig.params) {
    if (param.kind == ParamCxxKind::kEsTensorLikeRef) {
      return true;
    }
  }
  return false;
}
} // namespace

class OverloadPlannerUT : public ::testing::Test {
  protected:
    IrOpProto BuildProto(const std::vector<IrInput> &inputs,
                         const std::vector<IrAttr> &attrs = {},
                         const std::vector<IrOutput> &outputs = {},
                         const std::vector<IrSubgraph> &subgraphs = {}) const {
      IrOpProto proto;
      proto.op_type = "Foo";
      proto.inputs = inputs;
      proto.attrs = attrs;
      proto.outputs = outputs;
      proto.subgraphs = subgraphs;
      return proto;
    }

    HistoryContext BuildHistory(const std::vector<IrOpProto> &chain) const {
      HistoryContext context;
      context.proto_chain = chain;
      return context;
    }

    OverloadPlanner planner_;
};

TEST_F(OverloadPlannerUT, PlanWithoutHistoryReturnsSingleA0Signature) {
  const auto current = BuildProto({{"x", ge::kIrInputRequired, {}}, {"xo", ge::kIrInputOptional, {}}});
  const auto plan = planner_.Plan(current, HistoryContext{});
  ASSERT_EQ(plan.signatures.size(), 1U);
  ASSERT_EQ(plan.signatures[0].params.size(), 2U);
  EXPECT_EQ(plan.signatures[0].params[0].kind, ParamCxxKind::kEsTensorLikeRef);
  EXPECT_EQ(plan.signatures[0].params[1].kind, ParamCxxKind::kEsTensorLikeRef);
  EXPECT_TRUE(plan.signatures[0].params[1].has_default);
  EXPECT_EQ(plan.signatures[0].params[1].default_expr, "=nullptr");
}

TEST_F(OverloadPlannerUT, PlanA0WhenTailOptionalInputIsSafeToMerge) {
  const auto v1 = BuildProto({{"x", ge::kIrInputRequired, {}}});
  const auto current = BuildProto({{"x", ge::kIrInputRequired, {}}, {"xo2", ge::kIrInputOptional, {}}});
  const auto plan = planner_.Plan(current, BuildHistory({v1}));
  ASSERT_EQ(plan.signatures.size(), 1U);
  ASSERT_EQ(plan.signatures[0].params.size(), 2U);
  EXPECT_EQ(plan.signatures[0].params[1].name, "xo2");
  EXPECT_TRUE(plan.signatures[0].params[1].has_default);
  EXPECT_EQ(plan.signatures[0].params[1].default_expr, "=nullptr");
  EXPECT_TRUE(plan.warnings.empty());
}

TEST_F(OverloadPlannerUT, PlanUpgradeToA1WhenTry0IsAmbiguous) {
  const IrAttr mode = {"mode", "String", false, "\"xx\""};
  const auto v1 = BuildProto({{"x", ge::kIrInputRequired, {}}, {"xo1", ge::kIrInputRequired, {}}}, {mode});
  const auto current = BuildProto({
                                    {"x", ge::kIrInputRequired, {}},
                                    {"xo1", ge::kIrInputRequired, {}},
                                    {"xo2", ge::kIrInputOptional, {}}
                                  },
                                  {mode});
  const auto plan = planner_.Plan(current, BuildHistory({v1}));
  ASSERT_EQ(plan.signatures.size(), 3U);

  // v1 legacy signature: no xo2.
  EXPECT_EQ(plan.signatures[0].params.size(), 3U);
  EXPECT_EQ(plan.signatures[0].params[0].name, "x");
  EXPECT_EQ(plan.signatures[0].params[1].name, "xo1");
  EXPECT_EQ(plan.signatures[0].params[2].name, "mode");

  // v2 A1 signature: xo2 is required EsTensorLike.
  EXPECT_EQ(plan.signatures[1].params[2].name, "xo2");
  EXPECT_EQ(plan.signatures[1].params[2].kind, ParamCxxKind::kEsTensorLikeRef);
  EXPECT_FALSE(plan.signatures[1].params[2].has_default);

  // nullptr guard.
  EXPECT_TRUE(plan.signatures[2].is_deleted);
  EXPECT_TRUE(plan.signatures[2].is_deprecated);
  EXPECT_EQ(plan.signatures[2].params[2].kind, ParamCxxKind::kNullptrT);
}

TEST_F(OverloadPlannerUT, PlanUpgradeToA2WhenA1StillAmbiguousWithScalarLiteral) {
  const IrAttr a = {"a", "Int", false, "0"};
  const IrAttr b = {"b", "Int", false, "0"};
  const auto v1 = BuildProto({{"x", ge::kIrInputRequired, {}}, {"xo1", ge::kIrInputRequired, {}}}, {a});
  const auto current = BuildProto({
                                    {"x", ge::kIrInputRequired, {}},
                                    {"xo1", ge::kIrInputRequired, {}},
                                    {"xo2", ge::kIrInputOptional, {}}
                                  },
                                  {a, b});
  const auto plan = planner_.Plan(current, BuildHistory({v1}));
  ASSERT_EQ(plan.signatures.size(), 3U);
  EXPECT_EQ(plan.signatures[1].params[2].name, "xo2");
  EXPECT_EQ(plan.signatures[1].params[2].kind, ParamCxxKind::kTensorHolderRef);
  EXPECT_FALSE(plan.signatures[1].params[2].has_default);
  EXPECT_TRUE(plan.signatures[2].is_deleted);
  EXPECT_EQ(plan.signatures[2].params[2].kind, ParamCxxKind::kNullptrT);
  EXPECT_NE(plan.signatures[2].deprecate_msg.find("CreateScalar"), std::string::npos);
}

TEST_F(OverloadPlannerUT, PlanOnlyNewOptionalAttrKeepsSingleLatestSignature) {
  const auto v1 = BuildProto({{"x", ge::kIrInputRequired, {}}});
  const IrAttr axis = {"axis", "Int", false, "7"};
  const auto current = BuildProto({{"x", ge::kIrInputRequired, {}}}, {axis});
  const auto plan = planner_.Plan(current, BuildHistory({v1}));
  ASSERT_EQ(plan.signatures.size(), 1U);
  ASSERT_EQ(plan.signatures[0].params.size(), 2U);
  const auto &param = plan.signatures[0].params[1];
  EXPECT_EQ(param.kind, ParamCxxKind::kInt64);
  EXPECT_TRUE(param.has_default);
  EXPECT_EQ(param.default_expr, "=7");
}

TEST_F(OverloadPlannerUT, PlanA1WithTwoNewInputsBuildsTwoNullptrGuards) {
  const IrAttr mode = {"mode", "String", false, "\"xx\""};
  const auto v1 = BuildProto({{"x", ge::kIrInputRequired, {}}, {"xo1", ge::kIrInputRequired, {}}}, {mode});
  const auto current = BuildProto({
                                    {"x", ge::kIrInputRequired, {}},
                                    {"xo1", ge::kIrInputRequired, {}},
                                    {"xo2", ge::kIrInputOptional, {}},
                                    {"xo3", ge::kIrInputOptional, {}}
                                  },
                                  {mode});
  const auto plan = planner_.Plan(current, BuildHistory({v1}));
  ASSERT_EQ(plan.signatures.size(), 4U);

  const auto &v2 = plan.signatures[1];
  ASSERT_GE(v2.params.size(), 5U);
  EXPECT_EQ(v2.params[2].name, "xo2");
  EXPECT_EQ(v2.params[2].kind, ParamCxxKind::kEsTensorLikeRef);
  EXPECT_FALSE(v2.params[2].has_default);
  EXPECT_EQ(v2.params[3].name, "xo3");
  EXPECT_EQ(v2.params[3].kind, ParamCxxKind::kEsTensorLikeRef);
  EXPECT_FALSE(v2.params[3].has_default);

  const auto &guard_xo2 = plan.signatures[2];
  const auto &guard_xo3 = plan.signatures[3];
  EXPECT_TRUE(guard_xo2.is_deleted);
  EXPECT_TRUE(guard_xo3.is_deleted);
  EXPECT_EQ(guard_xo2.params[2].kind, ParamCxxKind::kNullptrT);
  EXPECT_EQ(guard_xo3.params[3].kind, ParamCxxKind::kNullptrT);
}

TEST_F(OverloadPlannerUT, PlanAllOptionalInputsWithNewInputFallsBackToA0) {
  const IrAttr mode = {"mode", "String", false, "\"xx\""};
  const auto v1 = BuildProto({{"x", ge::kIrInputOptional, {}}}, {mode});
  const auto current = BuildProto({{"x", ge::kIrInputOptional, {}}, {"xo2", ge::kIrInputOptional, {}}}, {mode});
  const auto plan = planner_.Plan(current, BuildHistory({v1}));
  ASSERT_EQ(plan.signatures.size(), 1U);
  bool has_owner_builder = false;
  for (const auto &param: plan.signatures[0].params) {
    if (param.name == "owner_builder") {
      has_owner_builder = true;
      EXPECT_EQ(param.kind, ParamCxxKind::kGraphBuilderPtr);
      EXPECT_TRUE(param.has_default);
      EXPECT_EQ(param.default_expr, "=nullptr");
    }
  }
  EXPECT_TRUE(has_owner_builder);
  EXPECT_EQ(plan.signatures[0].params[1].name, "xo2");
  EXPECT_TRUE(plan.signatures[0].params[1].has_default);
  EXPECT_EQ(plan.signatures[0].params[1].default_expr, "=nullptr");
  ASSERT_FALSE(plan.warnings.empty());
  const auto &warning = plan.warnings.back();
  EXPECT_EQ(warning.code, WarningCode::kFallbackToA0);
  EXPECT_NE(warning.detail.find("op Foo"), std::string::npos);
  EXPECT_NE(warning.detail.find("new optional inputs [xo2]"), std::string::npos);
  EXPECT_NE(warning.detail.find("ambiguity remains after A2"), std::string::npos);
  const auto formatted = FormatWarning(warning);
  EXPECT_NE(formatted.find("Context: op Foo, new optional inputs [xo2]."), std::string::npos);
  EXPECT_NE(formatted.find("Cause: ambiguity remains after A2."), std::string::npos);
  EXPECT_NE(formatted.find("Action: fall back to A0 single-signature plan"), std::string::npos);
}

TEST_F(OverloadPlannerUT, PlanA0ContainsDynamicOutputAndSubgraphParamsInOrder) {
  const auto current = BuildProto({{"x", ge::kIrInputRequired, {}}},
                                  {},
                                  {{"dy", ge::kIrOutputDynamic, {}}},
                                  {{"then_branch", ge::kStatic}, {"branches", ge::kDynamic}});
  const auto plan = planner_.Plan(current, HistoryContext{});
  ASSERT_EQ(plan.signatures.size(), 1U);
  ASSERT_EQ(plan.signatures[0].params.size(), 4U);
  EXPECT_EQ(plan.signatures[0].params[0].name, "x");
  EXPECT_EQ(plan.signatures[0].params[0].kind, ParamCxxKind::kTensorHolderRef);
  EXPECT_EQ(plan.signatures[0].params[1].name, "dy_num");
  EXPECT_EQ(plan.signatures[0].params[1].kind, ParamCxxKind::kInt64);
  EXPECT_EQ(plan.signatures[0].params[2].name, "then_branch");
  EXPECT_EQ(plan.signatures[0].params[2].kind, ParamCxxKind::kGraphUniquePtr);
  EXPECT_EQ(plan.signatures[0].params[3].name, "branches");
  EXPECT_EQ(plan.signatures[0].params[3].kind, ParamCxxKind::kGraphsVec);
}

TEST_F(OverloadPlannerUT, PlanA0AllOptionalPlacesOwnerBuilderBeforeDynamicOutputAndSubgraph) {
  const auto current = BuildProto({{"x", ge::kIrInputOptional, {}}},
                                  {},
                                  {{"dy", ge::kIrOutputDynamic, {}}},
                                  {{"then_branch", ge::kStatic}, {"branches", ge::kDynamic}});
  const auto plan = planner_.Plan(current, HistoryContext{});
  ASSERT_EQ(plan.signatures.size(), 1U);
  ASSERT_EQ(plan.signatures[0].params.size(), 5U);
  EXPECT_EQ(plan.signatures[0].params[0].name, "x");
  EXPECT_EQ(plan.signatures[0].params[0].kind, ParamCxxKind::kEsTensorLikeRef);
  EXPECT_EQ(plan.signatures[0].params[1].name, "owner_builder");
  EXPECT_EQ(plan.signatures[0].params[1].kind, ParamCxxKind::kGraphBuilderPtr);
  EXPECT_EQ(plan.signatures[0].params[2].name, "dy_num");
  EXPECT_EQ(plan.signatures[0].params[2].kind, ParamCxxKind::kInt64);
  EXPECT_EQ(plan.signatures[0].params[3].name, "then_branch");
  EXPECT_EQ(plan.signatures[0].params[3].kind, ParamCxxKind::kGraphUniquePtr);
  EXPECT_EQ(plan.signatures[0].params[4].name, "branches");
  EXPECT_EQ(plan.signatures[0].params[4].kind, ParamCxxKind::kGraphsVec);
}

TEST_F(OverloadPlannerUT, PlanHistoryIncompatibleWithoutNewInputsFallsBackToA0) {
  const auto v1 = BuildProto({{"x", ge::kIrInputRequired, {}}});
  const auto current = BuildProto({{"y", ge::kIrInputRequired, {}}});
  const auto plan = planner_.Plan(current, BuildHistory({v1}));
  ASSERT_EQ(plan.signatures.size(), 1U);
  ASSERT_FALSE(plan.warnings.empty());
  const auto &warning = plan.warnings.back();
  EXPECT_EQ(warning.code, WarningCode::kFallbackToA0);
  EXPECT_NE(warning.detail.find("op Foo"), std::string::npos);
  EXPECT_NE(warning.detail.find("incompatible schema change without new optional inputs"), std::string::npos);
  const auto formatted = FormatWarning(warning);
  EXPECT_NE(formatted.find("Context: op Foo."), std::string::npos);
  EXPECT_NE(formatted.find("Cause: incompatible schema change without new optional inputs."), std::string::npos);
  EXPECT_NE(formatted.find("Action: fall back to A0 single-signature plan"), std::string::npos);
}

TEST_F(OverloadPlannerUT, ValidationShouldRejectDefaultBeforeRequiredOrder) {
  const IrAttr keep = {"keep", "Int", true, ""};
  const auto current = BuildProto({
                                    {"x", ge::kIrInputRequired, {}},
                                    {"y", ge::kIrInputOptional, {}},
                                    {"z", ge::kIrInputOptional, {}}
                                  },
                                  {keep});
  const auto v1 = BuildProto({
                               {"x", ge::kIrInputRequired, {}},
                               {"y", ge::kIrInputOptional, {}}
                             },
                             {keep});
  const auto plan = planner_.Plan(current, BuildHistory({v1}));

  bool has_invalid_signature = false;
  for (const auto &sig: plan.signatures) {
    if (sig.is_deleted) {
      continue;
    }
    if (HasDefaultBeforeRequired(sig)) {
      has_invalid_signature = true;
      break;
    }
  }
  EXPECT_FALSE(has_invalid_signature);
}

TEST_F(OverloadPlannerUT, ValidationShouldRejectTensorLikeSignatureWithoutOwnerBuilderForAllOptionalInputs) {
  const IrAttr mode = {"mode", "String", false, "\"xx\""};
  const auto current = BuildProto({
                                    {"x", ge::kIrInputOptional, {}},
                                    {"y", ge::kIrInputOptional, {}}
                                  },
                                  {mode},
                                  {},
                                  {{"branches", ge::kDynamic}});
  const auto v1 = BuildProto({{"x", ge::kIrInputOptional, {}}},
                             {mode},
                             {},
                             {{"branches", ge::kDynamic}});
  const auto plan = planner_.Plan(current, BuildHistory({v1}));

  bool has_invalid_signature = false;
  for (const auto &sig: plan.signatures) {
    if (sig.is_deleted) {
      continue;
    }
    if (HasTensorLikeInputParam(sig) && !HasOwnerBuilderParam(sig)) {
      has_invalid_signature = true;
      break;
    }
  }
  EXPECT_FALSE(has_invalid_signature);
}

TEST_F(OverloadPlannerUT, ValidationShouldNormalizeKeywordNamesForDynamicOutputAndSubgraph) {
  const auto current = BuildProto({{"x", ge::kIrInputRequired, {}}},
                                  {},
                                  {{"class", ge::kIrOutputDynamic, {}}},
                                  {{"class", ge::kStatic}});
  const auto plan = planner_.Plan(current, HistoryContext{});
  ASSERT_EQ(plan.signatures.size(), 1U);
  const auto &signature = plan.signatures[0];

  bool has_normalized_dynamic_output_name = false;
  bool has_normalized_subgraph_name = false;
  for (const auto &param: signature.params) {
    if (param.name == "out_class_num") {
      has_normalized_dynamic_output_name = true;
    }
    if (param.name == "subgraph_class") {
      has_normalized_subgraph_name = true;
    }
  }
  EXPECT_TRUE(has_normalized_dynamic_output_name);
  EXPECT_TRUE(has_normalized_subgraph_name);
}

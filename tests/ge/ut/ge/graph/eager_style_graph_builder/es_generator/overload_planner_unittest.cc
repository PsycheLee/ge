/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "overload_planner.h"

#include <gtest/gtest.h>

using namespace ge::es::history;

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
  const auto current = BuildProto({{"x", ge::kIrInputRequired, {}},
                                   {"xo1", ge::kIrInputRequired, {}},
                                   {"xo2", ge::kIrInputOptional, {}}},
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
  const auto current = BuildProto({{"x", ge::kIrInputRequired, {}},
                                   {"xo1", ge::kIrInputRequired, {}},
                                   {"xo2", ge::kIrInputOptional, {}}},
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
  const auto current = BuildProto({{"x", ge::kIrInputRequired, {}},
                                   {"xo1", ge::kIrInputRequired, {}},
                                   {"xo2", ge::kIrInputOptional, {}},
                                   {"xo3", ge::kIrInputOptional, {}}},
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
  for (const auto &param : plan.signatures[0].params) {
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
  EXPECT_EQ(plan.warnings.back(), "fallback_to_a0");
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

TEST_F(OverloadPlannerUT, PlanHistoryIncompatibleWithoutNewInputsFallsBackToA0) {
  const auto v1 = BuildProto({{"x", ge::kIrInputRequired, {}}});
  const auto current = BuildProto({{"y", ge::kIrInputRequired, {}}});
  const auto plan = planner_.Plan(current, BuildHistory({v1}));
  ASSERT_EQ(plan.signatures.size(), 1U);
  ASSERT_FALSE(plan.warnings.empty());
  EXPECT_EQ(plan.warnings.back(), "fallback_to_a0");
}

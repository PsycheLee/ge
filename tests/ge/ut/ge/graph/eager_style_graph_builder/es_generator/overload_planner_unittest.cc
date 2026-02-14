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

namespace {
IrOpProto BuildProto(const std::vector<IrInput> &inputs,
                     const std::vector<IrAttr> &attrs = {}) {
  IrOpProto proto;
  proto.op_type = "Foo";
  proto.inputs = inputs;
  proto.attrs = attrs;
  return proto;
}

HistoryContext BuildHistory(const std::vector<IrOpProto> &chain) {
  HistoryContext context;
  context.proto_chain = chain;
  return context;
}
}  // namespace

TEST(OverloadPlannerUT, PlanWithEmptyHistory) {
  OverloadPlanner planner;
  const auto current = BuildProto({{"x", ge::kIrInputRequired, {}}, {"xo", ge::kIrInputOptional, {}}});
  const auto plan = planner.Plan(current, HistoryContext{});
  ASSERT_EQ(plan.signatures.size(), 1U);
  ASSERT_EQ(plan.signatures[0].params.size(), 2U);
  EXPECT_EQ(plan.signatures[0].params[0].kind, ParamCxxKind::kEsTensorLikeRef);
  EXPECT_EQ(plan.signatures[0].params[1].kind, ParamCxxKind::kEsTensorLikeRef);
  EXPECT_TRUE(plan.signatures[0].params[1].has_default);
  EXPECT_EQ(plan.signatures[0].params[1].default_expr, "=nullptr");
}

TEST(OverloadPlannerUT, OptionalInputBeforeRequiredHasNoDefault) {
  OverloadPlanner planner;
  const auto current = BuildProto({{"x", ge::kIrInputRequired, {}},
                                   {"xo", ge::kIrInputOptional, {}},
                                   {"y", ge::kIrInputRequired, {}}});
  const auto plan = planner.Plan(current, HistoryContext{});
  ASSERT_EQ(plan.signatures.size(), 1U);
  ASSERT_EQ(plan.signatures[0].params.size(), 3U);
  EXPECT_FALSE(plan.signatures[0].params[1].has_default);
  EXPECT_TRUE(plan.signatures[0].params[1].default_expr.empty());
}

TEST(OverloadPlannerUT, PlanWithCompatibleHistory) {
  OverloadPlanner planner;
  const auto v1 = BuildProto({{"x", ge::kIrInputRequired, {}}});
  const auto current = BuildProto({{"x", ge::kIrInputRequired, {}}, {"xo", ge::kIrInputOptional, {}}});
  const auto plan = planner.Plan(current, BuildHistory({v1}));
  ASSERT_EQ(plan.signatures.size(), 1U);
  EXPECT_TRUE(plan.warnings.empty());
}

TEST(OverloadPlannerUT, PlanWithIncompatibleHistoryFallback) {
  OverloadPlanner planner;
  const auto v1 = BuildProto({{"x", ge::kIrInputRequired, {}}});
  const auto current = BuildProto({{"y", ge::kIrInputRequired, {}}});
  const auto plan = planner.Plan(current, BuildHistory({v1}));
  ASSERT_EQ(plan.signatures.size(), 1U);
  ASSERT_FALSE(plan.warnings.empty());
}

TEST(OverloadPlannerUT, AttrMappingAddsDefaults) {
  OverloadPlanner planner;
  IrAttr attr;
  attr.name = "axis";
  attr.av_type = "Int";
  attr.required = false;
  attr.default_value = "7";
  const auto current = BuildProto({{"x", ge::kIrInputRequired, {}}}, {attr});
  const auto plan = planner.Plan(current, HistoryContext{});
  ASSERT_EQ(plan.signatures.size(), 1U);
  ASSERT_EQ(plan.signatures[0].params.size(), 2U);
  const auto &param = plan.signatures[0].params[1];
  EXPECT_EQ(param.kind, ParamCxxKind::kInt64);
  EXPECT_TRUE(param.has_default);
  EXPECT_EQ(param.default_expr, "=7");
}

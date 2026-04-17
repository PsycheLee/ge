/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include "graph/operator_reg.h"
#include "graph_utils_ex.h"
#include "node_utils.h"
#include "op_desc_utils.h"

#include "ascir.h"
#include "ascir_ops.h"
#include "ascir_utils.h"
#include "common_utils.h"
#include "common/platform_context.h"

using namespace testing;
using namespace ge::ascir_op;

class IsVectorFunctionSupportedTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Initialize platform context for V2 implementations (registered for "3510", "5102")
        ge::PlatformContext::GetInstance().Reset();
        ge::PlatformContext::GetInstance().SetPlatform("3510");
    }
    void TearDown() override {
        ge::PlatformContext::GetInstance().Reset();
    }
};

// ==================== Compare 算子 IsVectorFunctionSupported 测试 ====================

TEST_F(IsVectorFunctionSupportedTest, CompareGeToWhere_ShouldReturnTrue) {
    ge::AscGraph graph("test");
    auto s0 = graph.CreateSizeVar("s0");
    auto s1 = graph.CreateSizeVar("s1");
    auto z0 = graph.CreateAxis("z0", s0);
    auto z1 = graph.CreateAxis("z1", s1);

    Data x1("x1", graph);
    Data x2("x2", graph);
    ge::ascir_op::Ge ge_op("ge");
    ge::ascir_op::Where where_op("where");
    Data y1("y1", graph);
    Data y2("y2", graph);

    graph.AddNode(ge_op);
    graph.AddNode(where_op);

    ge_op.x1 = x1.y;
    ge_op.x2 = x2.y;
    ge_op.attr.sched.axis = {z0.id, z1.id};
    *ge_op.y.axis = {z0.id, z1.id};
    *ge_op.y.repeats = {s0, s1};
    *ge_op.y.strides = {s1, ge::Symbol(1)};
    *ge_op.y.vectorized_axis = {z0.id, z1.id};
    *ge_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    where_op.x1 = ge_op.y;
    where_op.x2 = y1.y;
    where_op.x3 = y2.y;
    where_op.attr.sched.axis = {z0.id, z1.id};
    *where_op.y.axis = {z0.id, z1.id};
    *where_op.y.repeats = {s0, s1};
    *where_op.y.strides = {s1, ge::Symbol(1)};
    *where_op.y.vectorized_axis = {z0.id, z1.id};
    *where_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    auto ge_node = graph.FindNode("ge");
    // 必须设置输入tensor的axis和repeats，否则IsAllVecAxisContinuous检查会失败
    ge_node->inputs[0].attr.axis = {z0.id, z1.id};
    ge_node->inputs[0].attr.repeats = {s0, s1};
    ge_node->inputs[0].attr.vectorized_axis = {z0.id, z1.id};
    ge_node->inputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};
    ge_node->inputs[1].attr.axis = {z0.id, z1.id};
    ge_node->inputs[1].attr.repeats = {s0, s1};
    ge_node->inputs[1].attr.vectorized_axis = {z0.id, z1.id};
    ge_node->inputs[1].attr.vectorized_strides = {s1, ge::Symbol(1)};
    ge_node->outputs[0].attr.axis = {z0.id, z1.id};
    ge_node->outputs[0].attr.repeats = {s0, s1};
    ge_node->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
    ge_node->outputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};

    bool result = ascgen_utils::IsNodeSupportsVectorFunction(ge_node);
    EXPECT_TRUE(result);
}

TEST_F(IsVectorFunctionSupportedTest, CompareEqToSelect_ShouldReturnTrue) {
    ge::AscGraph graph("test");
    auto s0 = graph.CreateSizeVar("s0");
    auto s1 = graph.CreateSizeVar("s1");
    auto z0 = graph.CreateAxis("z0", s0);
    auto z1 = graph.CreateAxis("z1", s1);

    Data x1("x1", graph);
    Data x2("x2", graph);
    ge::ascir_op::Eq eq_op("eq");
    ge::ascir_op::Select select_op("select");
    Data y1("y1", graph);
    Data y2("y2", graph);

    graph.AddNode(eq_op);
    graph.AddNode(select_op);

    eq_op.x1 = x1.y;
    eq_op.x2 = x2.y;
    eq_op.attr.sched.axis = {z0.id, z1.id};
    *eq_op.y.axis = {z0.id, z1.id};
    *eq_op.y.repeats = {s0, s1};
    *eq_op.y.strides = {s1, ge::Symbol(1)};
    *eq_op.y.vectorized_axis = {z0.id, z1.id};
    *eq_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    select_op.x1 = eq_op.y;
    select_op.x2 = y1.y;
    select_op.x3 = y2.y;
    select_op.attr.sched.axis = {z0.id, z1.id};
    *select_op.y.axis = {z0.id, z1.id};
    *select_op.y.repeats = {s0, s1};
    *select_op.y.strides = {s1, ge::Symbol(1)};
    *select_op.y.vectorized_axis = {z0.id, z1.id};
    *select_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    auto eq_node = graph.FindNode("eq");
    // 必须设置输入tensor的axis和repeats，否则IsAllVecAxisContinuous检查会失败
    eq_node->inputs[0].attr.axis = {z0.id, z1.id};
    eq_node->inputs[0].attr.repeats = {s0, s1};
    eq_node->inputs[0].attr.vectorized_axis = {z0.id, z1.id};
    eq_node->inputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};
    eq_node->inputs[1].attr.axis = {z0.id, z1.id};
    eq_node->inputs[1].attr.repeats = {s0, s1};
    eq_node->inputs[1].attr.vectorized_axis = {z0.id, z1.id};
    eq_node->inputs[1].attr.vectorized_strides = {s1, ge::Symbol(1)};
    eq_node->outputs[0].attr.axis = {z0.id, z1.id};
    eq_node->outputs[0].attr.repeats = {s0, s1};
    eq_node->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
    eq_node->outputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};

    bool result = ascgen_utils::IsNodeSupportsVectorFunction(eq_node);
    EXPECT_TRUE(result);
}

TEST_F(IsVectorFunctionSupportedTest, CompareGtToStore_ShouldReturnTrue) {
    ge::AscGraph graph("test");
    auto s0 = graph.CreateSizeVar("s0");
    auto s1 = graph.CreateSizeVar("s1");
    auto z0 = graph.CreateAxis("z0", s0);
    auto z1 = graph.CreateAxis("z1", s1);

    Data x1("x1", graph);
    Data x2("x2", graph);
    ge::ascir_op::Gt gt_op("gt");
    ge::ascir_op::Store store_op("store");

    graph.AddNode(gt_op);
    graph.AddNode(store_op);

    gt_op.x1 = x1.y;
    gt_op.x2 = x2.y;
    gt_op.attr.sched.axis = {z0.id, z1.id};
    *gt_op.y.axis = {z0.id, z1.id};
    *gt_op.y.repeats = {s0, s1};
    *gt_op.y.strides = {s1, ge::Symbol(1)};
    *gt_op.y.vectorized_axis = {z0.id, z1.id};
    *gt_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    store_op.x = gt_op.y;
    store_op.attr.sched.axis = {z0.id, z1.id};
    *store_op.y.axis = {z0.id, z1.id};
    *store_op.y.repeats = {s0, s1};
    *store_op.y.strides = {s1, ge::Symbol(1)};
    *store_op.y.vectorized_axis = {z0.id, z1.id};
    *store_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    auto gt_node = graph.FindNode("gt");
    // 必须设置输入tensor的axis和repeats，否则IsAllVecAxisContinuous检查会失败
    gt_node->inputs[0].attr.axis = {z0.id, z1.id};
    gt_node->inputs[0].attr.repeats = {s0, s1};
    gt_node->inputs[0].attr.vectorized_axis = {z0.id, z1.id};
    gt_node->inputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};
    gt_node->inputs[1].attr.axis = {z0.id, z1.id};
    gt_node->inputs[1].attr.repeats = {s0, s1};
    gt_node->inputs[1].attr.vectorized_axis = {z0.id, z1.id};
    gt_node->inputs[1].attr.vectorized_strides = {s1, ge::Symbol(1)};
    gt_node->outputs[0].attr.axis = {z0.id, z1.id};
    gt_node->outputs[0].attr.repeats = {s0, s1};
    gt_node->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
    gt_node->outputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};

    bool result = ascgen_utils::IsNodeSupportsVectorFunction(gt_node);
    EXPECT_TRUE(result);
}

TEST_F(IsVectorFunctionSupportedTest, CompareToOtherOp_ShouldReturnFalse) {
    ge::AscGraph graph("test");
    auto s0 = graph.CreateSizeVar("s0");
    auto s1 = graph.CreateSizeVar("s1");
    auto z0 = graph.CreateAxis("z0", s0);
    auto z1 = graph.CreateAxis("z1", s1);

    Data x1("x1", graph);
    Data x2("x2", graph);
    ge::ascir_op::Lt lt_op("lt");
    ge::ascir_op::Add add_op("add");
    Data y1("y1", graph);

    graph.AddNode(lt_op);
    graph.AddNode(add_op);

    lt_op.x1 = x1.y;
    lt_op.x2 = x2.y;
    lt_op.attr.sched.axis = {z0.id, z1.id};
    *lt_op.y.axis = {z0.id, z1.id};
    *lt_op.y.repeats = {s0, s1};
    *lt_op.y.strides = {s1, ge::Symbol(1)};
    *lt_op.y.vectorized_axis = {z0.id, z1.id};
    *lt_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    add_op.x1 = lt_op.y;
    add_op.x2 = y1.y;
    add_op.attr.sched.axis = {z0.id, z1.id};
    *add_op.y.axis = {z0.id, z1.id};
    *add_op.y.repeats = {s0, s1};
    *add_op.y.strides = {s1, ge::Symbol(1)};
    *add_op.y.vectorized_axis = {z0.id, z1.id};
    *add_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    auto lt_node = graph.FindNode("lt");
    // 必须设置输入tensor的axis和repeats，否则IsAllVecAxisContinuous检查会失败
    lt_node->inputs[0].attr.axis = {z0.id, z1.id};
    lt_node->inputs[0].attr.repeats = {s0, s1};
    lt_node->inputs[0].attr.vectorized_axis = {z0.id, z1.id};
    lt_node->inputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};
    lt_node->inputs[1].attr.axis = {z0.id, z1.id};
    lt_node->inputs[1].attr.repeats = {s0, s1};
    lt_node->inputs[1].attr.vectorized_axis = {z0.id, z1.id};
    lt_node->inputs[1].attr.vectorized_strides = {s1, ge::Symbol(1)};
    lt_node->outputs[0].attr.axis = {z0.id, z1.id};
    lt_node->outputs[0].attr.repeats = {s0, s1};
    lt_node->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
    lt_node->outputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};

    bool result = ascgen_utils::IsNodeSupportsVectorFunction(lt_node);
    EXPECT_FALSE(result);
}

// ==================== Where 算子 IsVectorFunctionSupported 测试 ====================

TEST_F(IsVectorFunctionSupportedTest, WhereFromCompare_ShouldReturnTrue) {
    ge::AscGraph graph("test");
    auto s0 = graph.CreateSizeVar("s0");
    auto s1 = graph.CreateSizeVar("s1");
    auto z0 = graph.CreateAxis("z0", s0);
    auto z1 = graph.CreateAxis("z1", s1);

    Data x1("x1", graph);
    Data x2("x2", graph);
    ge::ascir_op::Ge ge_op("ge");
    ge::ascir_op::Where where_op("where");
    Data y1("y1", graph);
    Data y2("y2", graph);

    graph.AddNode(ge_op);
    graph.AddNode(where_op);

    ge_op.x1 = x1.y;
    ge_op.x2 = x2.y;
    ge_op.attr.sched.axis = {z0.id, z1.id};
    *ge_op.y.axis = {z0.id, z1.id};
    *ge_op.y.repeats = {s0, s1};
    *ge_op.y.strides = {s1, ge::Symbol(1)};
    *ge_op.y.vectorized_axis = {z0.id, z1.id};
    *ge_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    where_op.x1 = ge_op.y;
    where_op.x2 = y1.y;
    where_op.x3 = y2.y;
    where_op.attr.sched.axis = {z0.id, z1.id};
    *where_op.y.axis = {z0.id, z1.id};
    *where_op.y.repeats = {s0, s1};
    *where_op.y.strides = {s1, ge::Symbol(1)};
    *where_op.y.vectorized_axis = {z0.id, z1.id};
    *where_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    auto ge_node = graph.FindNode("ge");
    ge_node->inputs[0].attr.axis = {z0.id, z1.id};
    ge_node->inputs[0].attr.repeats = {s0, s1};
    ge_node->inputs[0].attr.vectorized_axis = {z0.id, z1.id};
    ge_node->inputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};
    ge_node->inputs[1].attr.axis = {z0.id, z1.id};
    ge_node->inputs[1].attr.repeats = {s0, s1};
    ge_node->inputs[1].attr.vectorized_axis = {z0.id, z1.id};
    ge_node->inputs[1].attr.vectorized_strides = {s1, ge::Symbol(1)};
    ge_node->outputs[0].attr.axis = {z0.id, z1.id};
    ge_node->outputs[0].attr.repeats = {s0, s1};
    ge_node->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
    ge_node->outputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};

    auto where_node = graph.FindNode("where");
    where_node->inputs[0].attr.axis = {z0.id, z1.id};
    where_node->inputs[0].attr.repeats = {s0, s1};
    where_node->inputs[0].attr.vectorized_axis = {z0.id, z1.id};
    where_node->inputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};
    where_node->inputs[1].attr.axis = {z0.id, z1.id};
    where_node->inputs[1].attr.repeats = {s0, s1};
    where_node->inputs[1].attr.vectorized_axis = {z0.id, z1.id};
    where_node->inputs[1].attr.vectorized_strides = {s1, ge::Symbol(1)};
    where_node->inputs[2].attr.axis = {z0.id, z1.id};
    where_node->inputs[2].attr.repeats = {s0, s1};
    where_node->inputs[2].attr.vectorized_axis = {z0.id, z1.id};
    where_node->inputs[2].attr.vectorized_strides = {s1, ge::Symbol(1)};
    where_node->outputs[0].attr.axis = {z0.id, z1.id};
    where_node->outputs[0].attr.repeats = {s0, s1};
    where_node->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
    where_node->outputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};

    bool result = ascgen_utils::IsNodeSupportsVectorFunction(where_node);
    EXPECT_TRUE(result);
}

TEST_F(IsVectorFunctionSupportedTest, WhereFromLoad_ShouldReturnTrue) {
    ge::AscGraph graph("test");
    auto s0 = graph.CreateSizeVar("s0");
    auto s1 = graph.CreateSizeVar("s1");
    auto z0 = graph.CreateAxis("z0", s0);
    auto z1 = graph.CreateAxis("z1", s1);

    Data x1("x1", graph);
    Load load_op("load");
    ge::ascir_op::Where where_op("where");
    Data y1("y1", graph);
    Data y2("y2", graph);

    graph.AddNode(load_op);
    graph.AddNode(where_op);

    load_op.x = x1.y;
    load_op.attr.sched.axis = {z0.id, z1.id};
    *load_op.y.axis = {z0.id, z1.id};
    *load_op.y.repeats = {s0, s1};
    *load_op.y.strides = {s1, ge::Symbol(1)};
    *load_op.y.vectorized_axis = {z0.id, z1.id};
    *load_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    where_op.x1 = load_op.y;
    where_op.x2 = y1.y;
    where_op.x3 = y2.y;
    where_op.attr.sched.axis = {z0.id, z1.id};
    *where_op.y.axis = {z0.id, z1.id};
    *where_op.y.repeats = {s0, s1};
    *where_op.y.strides = {s1, ge::Symbol(1)};
    *where_op.y.vectorized_axis = {z0.id, z1.id};
    *where_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    auto load_node = graph.FindNode("load");
    load_node->outputs[0].attr.axis = {z0.id, z1.id};
    load_node->outputs[0].attr.repeats = {s0, s1};
    load_node->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
    load_node->outputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};

    auto where_node = graph.FindNode("where");
    where_node->inputs[0].attr.axis = {z0.id, z1.id};
    where_node->inputs[0].attr.repeats = {s0, s1};
    where_node->inputs[0].attr.vectorized_axis = {z0.id, z1.id};
    where_node->inputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};
    where_node->inputs[1].attr.axis = {z0.id, z1.id};
    where_node->inputs[1].attr.repeats = {s0, s1};
    where_node->inputs[1].attr.vectorized_axis = {z0.id, z1.id};
    where_node->inputs[1].attr.vectorized_strides = {s1, ge::Symbol(1)};
    where_node->inputs[2].attr.axis = {z0.id, z1.id};
    where_node->inputs[2].attr.repeats = {s0, s1};
    where_node->inputs[2].attr.vectorized_axis = {z0.id, z1.id};
    where_node->inputs[2].attr.vectorized_strides = {s1, ge::Symbol(1)};
    where_node->outputs[0].attr.axis = {z0.id, z1.id};
    where_node->outputs[0].attr.repeats = {s0, s1};
    where_node->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
    where_node->outputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};

    bool result = ascgen_utils::IsNodeSupportsVectorFunction(where_node);
    EXPECT_TRUE(result);
}

TEST_F(IsVectorFunctionSupportedTest, WhereFromOtherOp_ShouldReturnFalse) {
    ge::AscGraph graph("test");
    auto s0 = graph.CreateSizeVar("s0");
    auto s1 = graph.CreateSizeVar("s1");
    auto z0 = graph.CreateAxis("z0", s0);
    auto z1 = graph.CreateAxis("z1", s1);

    Data x1("x1", graph);
    ge::ascir_op::Abs abs_op("abs");
    ge::ascir_op::Where where_op("where");
    Data y1("y1", graph);
    Data y2("y2", graph);

    graph.AddNode(abs_op);
    graph.AddNode(where_op);

    abs_op.x = x1.y;
    abs_op.attr.sched.axis = {z0.id, z1.id};
    *abs_op.y.axis = {z0.id, z1.id};
    *abs_op.y.repeats = {s0, s1};
    *abs_op.y.strides = {s1, ge::Symbol(1)};
    *abs_op.y.vectorized_axis = {z0.id, z1.id};
    *abs_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    where_op.x1 = abs_op.y;
    where_op.x2 = y1.y;
    where_op.x3 = y2.y;
    where_op.attr.sched.axis = {z0.id, z1.id};
    *where_op.y.axis = {z0.id, z1.id};
    *where_op.y.repeats = {s0, s1};
    *where_op.y.strides = {s1, ge::Symbol(1)};
    *where_op.y.vectorized_axis = {z0.id, z1.id};
    *where_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    auto abs_node = graph.FindNode("abs");
    abs_node->outputs[0].attr.axis = {z0.id, z1.id};
    abs_node->outputs[0].attr.repeats = {s0, s1};
    abs_node->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
    abs_node->outputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};

    auto where_node = graph.FindNode("where");
    where_node->inputs[0].attr.axis = {z0.id, z1.id};
    where_node->inputs[0].attr.repeats = {s0, s1};
    where_node->inputs[0].attr.vectorized_axis = {z0.id, z1.id};
    where_node->inputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};
    where_node->inputs[1].attr.axis = {z0.id, z1.id};
    where_node->inputs[1].attr.repeats = {s0, s1};
    where_node->inputs[1].attr.vectorized_axis = {z0.id, z1.id};
    where_node->inputs[1].attr.vectorized_strides = {s1, ge::Symbol(1)};
    where_node->inputs[2].attr.axis = {z0.id, z1.id};
    where_node->inputs[2].attr.repeats = {s0, s1};
    where_node->inputs[2].attr.vectorized_axis = {z0.id, z1.id};
    where_node->inputs[2].attr.vectorized_strides = {s1, ge::Symbol(1)};
    where_node->outputs[0].attr.axis = {z0.id, z1.id};
    where_node->outputs[0].attr.repeats = {s0, s1};
    where_node->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
    where_node->outputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};

    bool result = ascgen_utils::IsNodeSupportsVectorFunction(where_node);
    EXPECT_FALSE(result);
}

// ==================== Select 算子 IsVectorFunctionSupported 测试 ====================

TEST_F(IsVectorFunctionSupportedTest, SelectFromCompare_ShouldReturnTrue) {
    ge::AscGraph graph("test");
    auto s0 = graph.CreateSizeVar("s0");
    auto s1 = graph.CreateSizeVar("s1");
    auto z0 = graph.CreateAxis("z0", s0);
    auto z1 = graph.CreateAxis("z1", s1);

    Data x1("x1", graph);
    Data x2("x2", graph);
    ge::ascir_op::Le le_op("le");
    ge::ascir_op::Select select_op("select");
    Data y1("y1", graph);
    Data y2("y2", graph);

    graph.AddNode(le_op);
    graph.AddNode(select_op);

    le_op.x1 = x1.y;
    le_op.x2 = x2.y;
    le_op.attr.sched.axis = {z0.id, z1.id};
    *le_op.y.axis = {z0.id, z1.id};
    *le_op.y.repeats = {s0, s1};
    *le_op.y.strides = {s1, ge::Symbol(1)};
    *le_op.y.vectorized_axis = {z0.id, z1.id};
    *le_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    select_op.x1 = le_op.y;
    select_op.x2 = y1.y;
    select_op.x3 = y2.y;
    select_op.attr.sched.axis = {z0.id, z1.id};
    *select_op.y.axis = {z0.id, z1.id};
    *select_op.y.repeats = {s0, s1};
    *select_op.y.strides = {s1, ge::Symbol(1)};
    *select_op.y.vectorized_axis = {z0.id, z1.id};
    *select_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    auto le_node = graph.FindNode("le");
    le_node->inputs[0].attr.axis = {z0.id, z1.id};
    le_node->inputs[0].attr.repeats = {s0, s1};
    le_node->inputs[0].attr.vectorized_axis = {z0.id, z1.id};
    le_node->inputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};
    le_node->inputs[1].attr.axis = {z0.id, z1.id};
    le_node->inputs[1].attr.repeats = {s0, s1};
    le_node->inputs[1].attr.vectorized_axis = {z0.id, z1.id};
    le_node->inputs[1].attr.vectorized_strides = {s1, ge::Symbol(1)};
    le_node->outputs[0].attr.axis = {z0.id, z1.id};
    le_node->outputs[0].attr.repeats = {s0, s1};
    le_node->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
    le_node->outputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};

    auto select_node = graph.FindNode("select");
    select_node->inputs[0].attr.axis = {z0.id, z1.id};
    select_node->inputs[0].attr.repeats = {s0, s1};
    select_node->inputs[0].attr.vectorized_axis = {z0.id, z1.id};
    select_node->inputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};
    select_node->inputs[1].attr.axis = {z0.id, z1.id};
    select_node->inputs[1].attr.repeats = {s0, s1};
    select_node->inputs[1].attr.vectorized_axis = {z0.id, z1.id};
    select_node->inputs[1].attr.vectorized_strides = {s1, ge::Symbol(1)};
    select_node->inputs[2].attr.axis = {z0.id, z1.id};
    select_node->inputs[2].attr.repeats = {s0, s1};
    select_node->inputs[2].attr.vectorized_axis = {z0.id, z1.id};
    select_node->inputs[2].attr.vectorized_strides = {s1, ge::Symbol(1)};
    select_node->outputs[0].attr.axis = {z0.id, z1.id};
    select_node->outputs[0].attr.repeats = {s0, s1};
    select_node->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
    select_node->outputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};

    bool result = ascgen_utils::IsNodeSupportsVectorFunction(select_node);
    EXPECT_TRUE(result);
}

TEST_F(IsVectorFunctionSupportedTest, SelectFromLoad_ShouldReturnTrue) {
    ge::AscGraph graph("test");
    auto s0 = graph.CreateSizeVar("s0");
    auto s1 = graph.CreateSizeVar("s1");
    auto z0 = graph.CreateAxis("z0", s0);
    auto z1 = graph.CreateAxis("z1", s1);

    Data x1("x1", graph);
    Load load_op("load");
    ge::ascir_op::Select select_op("select");
    Data y1("y1", graph);
    Data y2("y2", graph);

    graph.AddNode(load_op);
    graph.AddNode(select_op);

    load_op.x = x1.y;
    load_op.attr.sched.axis = {z0.id, z1.id};
    *load_op.y.axis = {z0.id, z1.id};
    *load_op.y.repeats = {s0, s1};
    *load_op.y.strides = {s1, ge::Symbol(1)};
    *load_op.y.vectorized_axis = {z0.id, z1.id};
    *load_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    select_op.x1 = load_op.y;
    select_op.x2 = y1.y;
    select_op.x3 = y2.y;
    select_op.attr.sched.axis = {z0.id, z1.id};
    *select_op.y.axis = {z0.id, z1.id};
    *select_op.y.repeats = {s0, s1};
    *select_op.y.strides = {s1, ge::Symbol(1)};
    *select_op.y.vectorized_axis = {z0.id, z1.id};
    *select_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    auto load_node = graph.FindNode("load");
    load_node->outputs[0].attr.axis = {z0.id, z1.id};
    load_node->outputs[0].attr.repeats = {s0, s1};
    load_node->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
    load_node->outputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};

    auto select_node = graph.FindNode("select");
    select_node->inputs[0].attr.axis = {z0.id, z1.id};
    select_node->inputs[0].attr.repeats = {s0, s1};
    select_node->inputs[0].attr.vectorized_axis = {z0.id, z1.id};
    select_node->inputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};
    select_node->inputs[1].attr.axis = {z0.id, z1.id};
    select_node->inputs[1].attr.repeats = {s0, s1};
    select_node->inputs[1].attr.vectorized_axis = {z0.id, z1.id};
    select_node->inputs[1].attr.vectorized_strides = {s1, ge::Symbol(1)};
    select_node->inputs[2].attr.axis = {z0.id, z1.id};
    select_node->inputs[2].attr.repeats = {s0, s1};
    select_node->inputs[2].attr.vectorized_axis = {z0.id, z1.id};
    select_node->inputs[2].attr.vectorized_strides = {s1, ge::Symbol(1)};
    select_node->outputs[0].attr.axis = {z0.id, z1.id};
    select_node->outputs[0].attr.repeats = {s0, s1};
    select_node->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
    select_node->outputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};

    bool result = ascgen_utils::IsNodeSupportsVectorFunction(select_node);
    EXPECT_TRUE(result);
}

TEST_F(IsVectorFunctionSupportedTest, SelectFromOtherOp_ShouldReturnFalse) {
    ge::AscGraph graph("test");
    auto s0 = graph.CreateSizeVar("s0");
    auto s1 = graph.CreateSizeVar("s1");
    auto z0 = graph.CreateAxis("z0", s0);
    auto z1 = graph.CreateAxis("z1", s1);

    Data x1("x1", graph);
    ge::ascir_op::Neg neg_op("neg");
    ge::ascir_op::Select select_op("select");
    Data y1("y1", graph);
    Data y2("y2", graph);

    graph.AddNode(neg_op);
    graph.AddNode(select_op);

    neg_op.x = x1.y;
    neg_op.attr.sched.axis = {z0.id, z1.id};
    *neg_op.y.axis = {z0.id, z1.id};
    *neg_op.y.repeats = {s0, s1};
    *neg_op.y.strides = {s1, ge::Symbol(1)};
    *neg_op.y.vectorized_axis = {z0.id, z1.id};
    *neg_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    select_op.x1 = neg_op.y;
    select_op.x2 = y1.y;
    select_op.x3 = y2.y;
    select_op.attr.sched.axis = {z0.id, z1.id};
    *select_op.y.axis = {z0.id, z1.id};
    *select_op.y.repeats = {s0, s1};
    *select_op.y.strides = {s1, ge::Symbol(1)};
    *select_op.y.vectorized_axis = {z0.id, z1.id};
    *select_op.y.vectorized_strides = {s1, ge::Symbol(1)};

    auto neg_node = graph.FindNode("neg");
    neg_node->outputs[0].attr.axis = {z0.id, z1.id};
    neg_node->outputs[0].attr.repeats = {s0, s1};
    neg_node->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
    neg_node->outputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};

    auto select_node = graph.FindNode("select");
    select_node->inputs[0].attr.axis = {z0.id, z1.id};
    select_node->inputs[0].attr.repeats = {s0, s1};
    select_node->inputs[0].attr.vectorized_axis = {z0.id, z1.id};
    select_node->inputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};
    select_node->inputs[1].attr.axis = {z0.id, z1.id};
    select_node->inputs[1].attr.repeats = {s0, s1};
    select_node->inputs[1].attr.vectorized_axis = {z0.id, z1.id};
    select_node->inputs[1].attr.vectorized_strides = {s1, ge::Symbol(1)};
    select_node->inputs[2].attr.axis = {z0.id, z1.id};
    select_node->inputs[2].attr.repeats = {s0, s1};
    select_node->inputs[2].attr.vectorized_axis = {z0.id, z1.id};
    select_node->inputs[2].attr.vectorized_strides = {s1, ge::Symbol(1)};
    select_node->outputs[0].attr.axis = {z0.id, z1.id};
    select_node->outputs[0].attr.repeats = {s0, s1};
    select_node->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
    select_node->outputs[0].attr.vectorized_strides = {s1, ge::Symbol(1)};

    bool result = ascgen_utils::IsNodeSupportsVectorFunction(select_node);
    EXPECT_FALSE(result);
}

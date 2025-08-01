/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "gtest/gtest.h"

#include "ascendc_ir.h"
#include "ascendc_ir_def.h"
#include "ascir_ops.h"
#define private public
#include "optimize.h"
#include "autoschedule/autoschedule.h"
#undef private
#include "ascir_utils.h"
#include "ascir_ops_utils.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/compute_graph.h"
#include "graph/node.h"
#include "graph/utils/graph_utils.h"
#include "attr_utils.h"
#include "graph/debug/ge_op_types.h"
#include "autoschedule/axis_group.h"
#include "schedule_utils.h"
#include "platform/common/platform_context.h"
#include "platform/v1/platformv1.h"

using namespace std;
using namespace ge;
using namespace ge::ops;
using namespace ge::ascir_op;

namespace optimize {
void CreatSomeInputFusedConcatGraph(ge::AscGraph &graph) {
  auto ONE = Symbol(1);
  const Expression s0 = graph.CreateSizeVar("s0");
  const Expression s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1 + s1 + s1 + s1 );

  Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  *data0.y.axis = {z0.id, z1.id};
  *data0.y.repeats = {s0, s1};
  *data0.y.strides = {s1, ONE};
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.x = data0.y;
  load0.attr.sched.axis = {z0.id, z1.id};
  *load0.y.axis = {z0.id, z1.id};
  *load0.y.repeats = {s0, s1};
  *load0.y.strides = {s1, ONE};

  Abs abs0("abs0");
  abs0.x = load0.y;
  abs0.attr.sched.axis = {z0.id, z1.id};
  *abs0.y.axis = {z0.id, z1.id};
  *abs0.y.repeats = {s0, s1};
  *abs0.y.strides = {s1, ONE};

  Exp exp0("exp0");
  exp0.x = abs0.y;
  exp0.attr.sched.axis = {z0.id, z1.id};
  *exp0.y.axis = {z0.id, z1.id};
  *exp0.y.repeats = {s0, s1};
  *exp0.y.strides = {s1, ONE};

  Data data1("data1", graph);
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  *data1.y.repeats = {s0, s1};
  *data1.y.strides = {s1, ONE};
  data1.ir_attr.SetIndex(1);

  Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, ONE};

  Data data2("data2", graph);
  data2.attr.sched.axis = {z0.id, z1.id};
  *data2.y.axis = {z0.id, z1.id};
  *data2.y.repeats = {s0, s1};
  *data2.y.strides = {s1, ONE};
  data2.ir_attr.SetIndex(2);

  Load load2("load2");
  load2.x = data2.y;
  load2.attr.sched.axis = {z0.id, z1.id};
  *load2.y.axis = {z0.id, z1.id};
  *load2.y.repeats = {s0, s1};
  *load2.y.strides = {s1, ONE};

  Abs abs2("abs2");
  abs2.x = load2.y;
  abs2.attr.sched.axis = {z0.id, z1.id};
  *abs2.y.axis = {z0.id, z1.id};
  *abs2.y.repeats = {s0, s1};
  *abs2.y.strides = {s1, ONE};

  Exp exp2("exp2");
  exp2.x = abs2.y;
  exp2.attr.sched.axis = {z0.id, z1.id};
  *exp2.y.axis = {z0.id, z1.id};
  *exp2.y.repeats = {s0, s1};
  *exp2.y.strides = {s1, ONE};

  Data data3("data3", graph);
  data3.attr.sched.axis = {z0.id, z1.id};
  *data3.y.axis = {z0.id, z1.id};
  *data3.y.repeats = {s0, s1};
  *data3.y.strides = {s1, ONE};
  data3.ir_attr.SetIndex(3);

  Load load3("load3");
  load3.x = data3.y;
  load3.attr.sched.axis = {z0.id, z1.id};
  *load3.y.axis = {z0.id, z1.id};
  *load3.y.repeats = {s0, s1};
  *load3.y.strides = {s1, ONE};

  Concat concat("concat");
  concat.x = {exp0.y, load1.y, exp2.y, load3.y};
  concat.attr.sched.axis = {z0.id, z1.id};
  *concat.y.axis = {z0.id, z1.id};
  *concat.y.repeats = {s0, s1 + s1 + s1 + s1 };
  *concat.y.strides = {s1 + s1 + s1 + s1 , ONE};

  Store store("store");
  store.x = concat.y;
  store.attr.sched.axis = {z0.id, z1.id};
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, s1 + s1 + s1 + s1 };
  *store.y.strides = {s1 + s1 + s1 + s1 , ONE};

  Output y("output");
  y.x = store.y;
  y.y.dtype = ge::DT_FLOAT16;
  y.ir_attr.SetIndex(0);
}

void CreatNestingLoadGraph(ge::AscGraph &graph) {
  auto ONE = Symbol(1);
  const Expression s0 = graph.CreateSizeVar("s0");
  const Expression s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1 + s1 + s1 + s1);

  Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  *data0.y.axis = {z0.id, z1.id};
  *data0.y.repeats = {s0, s1};
  *data0.y.strides = {s1, ONE};
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.x = data0.y;
  load0.attr.sched.axis = {z0.id, z1.id};
  *load0.y.axis = {z0.id, z1.id};
  *load0.y.repeats = {s0, s1};
  *load0.y.strides = {s1, ONE};

  Data data1("data1", graph);
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  *data1.y.repeats = {s0, s1};
  *data1.y.strides = {s1, ONE};
  data1.ir_attr.SetIndex(1);

  Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, ONE};

  Add add0("add0");
  add0.x1 = load0.y;
  add0.x2 = load1.y;
  add0.attr.sched.axis = {z0.id, z1.id};
  *add0.y.axis = {z0.id, z1.id};
  *add0.y.repeats = {s0, s1};
  *add0.y.strides = {s1, ONE};

  Data data2("data2", graph);
  data2.attr.sched.axis = {z0.id, z1.id};
  *data2.y.axis = {z0.id, z1.id};
  *data2.y.repeats = {s0, s1};
  *data2.y.strides = {s1, ONE};
  data2.ir_attr.SetIndex(2);

  Load load2("load2");
  load2.x = data2.y;
  load2.attr.sched.axis = {z0.id, z1.id};
  *load2.y.axis = {z0.id, z1.id};
  *load2.y.repeats = {s0, s1};
  *load2.y.strides = {s1, ONE};

  Add add1("add1");
  add1.x1 = add0.y;
  add1.x2 = load2.y;
  add1.attr.sched.axis = {z0.id, z1.id};
  *add1.y.axis = {z0.id, z1.id};
  *add1.y.repeats = {s0, s1};
  *add1.y.strides = {s1, ONE};

  Data data3("data3", graph);
  data3.attr.sched.axis = {z0.id, z1.id};
  *data3.y.axis = {z0.id, z1.id};
  *data3.y.repeats = {s0, s1};
  *data3.y.strides = {s1, ONE};
  data3.ir_attr.SetIndex(3);

  Load load3("load3");
  load3.x = data3.y;
  load3.attr.sched.axis = {z0.id, z1.id};
  *load3.y.axis = {z0.id, z1.id};
  *load3.y.repeats = {s0, s1};
  *load3.y.strides = {s1, ONE};

  Add add2("add2");
  add2.x1 = add1.y;
  add2.x2 = load3.y;
  add2.attr.sched.axis = {z0.id, z1.id};
  *add2.y.axis = {z0.id, z1.id};
  *add2.y.repeats = {s0, s1};
  *add2.y.strides = {s1, ONE};

  Data data4("data4", graph);
  data4.attr.sched.axis = {z0.id, z1.id};
  *data4.y.axis = {z0.id, z1.id};
  *data4.y.repeats = {s0, s1};
  *data4.y.strides = {s1, ONE};
  data4.ir_attr.SetIndex(4);

  Load load4("load4");
  load4.x = data4.y;
  load4.attr.sched.axis = {z0.id, z1.id};
  *load4.y.axis = {z0.id, z1.id};
  *load4.y.repeats = {s0, s1};
  *load4.y.strides = {s1, ONE};

  Add add3("add3");
  add3.x1 = add2.y;
  add3.x2 = load4.y;
  add3.attr.sched.axis = {z0.id, z1.id};
  *add3.y.axis = {z0.id, z1.id};
  *add3.y.repeats = {s0, s1};
  *add3.y.strides = {s1, ONE};

  Data data5("data5", graph);
  data5.attr.sched.axis = {z0.id, z1.id};
  *data5.y.axis = {z0.id, z1.id};
  *data5.y.repeats = {s0, s1};
  *data5.y.strides = {s1, ONE};
  data5.ir_attr.SetIndex(5);

  Load load5("load5");
  load5.x = data5.y;
  load5.attr.sched.axis = {z0.id, z1.id};
  *load5.y.axis = {z0.id, z1.id};
  *load5.y.repeats = {s0, s1};
  *load5.y.strides = {s1, ONE};

  Add add4("add4");
  add4.x1 = add3.y;
  add4.x2 = load5.y;
  add4.attr.sched.axis = {z0.id, z1.id};
  *add4.y.axis = {z0.id, z1.id};
  *add4.y.repeats = {s0, s1};
  *add4.y.strides = {s1, ONE};

  Data data6("data6", graph);
  data6.attr.sched.axis = {z0.id, z1.id};
  *data6.y.axis = {z0.id, z1.id};
  *data6.y.repeats = {s0, s1};
  *data6.y.strides = {s1, ONE};
  data6.ir_attr.SetIndex(6);

  Load load6("load6");
  load6.x = data6.y;
  load6.attr.sched.axis = {z0.id, z1.id};
  *load6.y.axis = {z0.id, z1.id};
  *load6.y.repeats = {s0, s1};
  *load6.y.strides = {s1, ONE};

  Add add5("add5");
  add5.x1 = add4.y;
  add5.x2 = load6.y;
  add5.attr.sched.axis = {z0.id, z1.id};
  *add5.y.axis = {z0.id, z1.id};
  *add5.y.repeats = {s0, s1};
  *add5.y.strides = {s1, ONE};

  Add add6("add6");
  add6.x1 = add5.y;
  add6.x2 = load5.y;
  add6.attr.sched.axis = {z0.id, z1.id};
  *add6.y.axis = {z0.id, z1.id};
  *add6.y.repeats = {s0, s1};
  *add6.y.strides = {s1, ONE};

  Add add7("add7");
  add7.x1 = add6.y;
  add7.x2 = load4.y;
  add7.attr.sched.axis = {z0.id, z1.id};
  *add7.y.axis = {z0.id, z1.id};
  *add7.y.repeats = {s0, s1};
  *add7.y.strides = {s1, ONE};

  Add add8("add8");
  add8.x1 = add7.y;
  add8.x2 = load3.y;
  add8.attr.sched.axis = {z0.id, z1.id};
  *add8.y.axis = {z0.id, z1.id};
  *add8.y.repeats = {s0, s1};
  *add8.y.strides = {s1, ONE};

  Add add9("add9");
  add9.x1 = add8.y;
  add9.x2 = load2.y;
  add9.attr.sched.axis = {z0.id, z1.id};
  *add9.y.axis = {z0.id, z1.id};
  *add9.y.repeats = {s0, s1};
  *add9.y.strides = {s1, ONE};

  Add add10("add10");
  add10.x1 = add9.y;
  add10.x2 = load1.y;
  add10.attr.sched.axis = {z0.id, z1.id};
  *add10.y.axis = {z0.id, z1.id};
  *add10.y.repeats = {s0, s1};
  *add10.y.strides = {s1, ONE};

  Add add11("add11");
  add11.x1 = add10.y;
  add11.x2 = load0.y;
  add11.attr.sched.axis = {z0.id, z1.id};
  *add11.y.axis = {z0.id, z1.id};
  *add11.y.repeats = {s0, s1};
  *add11.y.strides = {s1, ONE};

  Store store("store");
  store.x = add11.y;
  store.attr.sched.axis = {z0.id, z1.id};
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, ONE};

  Output y("output");
  y.x = store.y;
  y.y.dtype = ge::DT_FLOAT16;
  y.ir_attr.SetIndex(0);
}

class BufQueReuseSt : public ::testing::Test {
protected:
  void SetUp() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
    PlatformContext::GetInstance().Initialize({.name = kName});
  }
  void TearDown() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
  }

  optimize::Optimizer optimizer;

  BufQueReuseSt() : optimizer(optimize::OptimizerOptions{}) {}

  static std::string ExpressToStr(std::vector<ge::Expression> exprs) {
    std::stringstream ss;
    for (auto &size_expr : exprs) {
      ss << std::string(size_expr.Str().get()) << ", ";
    }
    return ss.str();
  }

  static std::string RepeatsToStr(const ge::AscGraph &graph, const char *node_name) {
    auto node = graph.FindNode(node_name);
    if (node == nullptr) {
      return "";
    }
    return ExpressToStr(node->outputs[0].attr.repeats);
  }

  static std::string StridesToStr(const ge::AscGraph &graph, const char *node_name) {
    auto node = graph.FindNode(node_name);
    if (node == nullptr) {
      return "";
    }
    return ExpressToStr(node->outputs[0].attr.strides);
  }

  static std::string AxisToStr(ge::AscGraph &graph, const char *node_name) {
    auto node = graph.FindNode(node_name);
    if (node == nullptr) {
      return "";
    }
    std::stringstream ss;
    for (auto axis_id : node->outputs[0].attr.axis) {
      ss << graph.FindAxis(axis_id)->name << ", ";
    }
    return ss.str();
  }
};

TEST_F(BufQueReuseSt, TestTQueShareInConcatMultiInputsScene) {
  ge::AscGraph graph("Concat4InputsGraph");
  CreatSomeInputFusedConcatGraph(graph);
  ::ascir::FusedScheduledResult fused_scheduled_result;
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  optimizer.Optimize(graph, fused_scheduled_result);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0].size(), 2UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups.size(), 1UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.size(), 1UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][1].schedule_groups.size(), 4UL);
  auto impl_graph = fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];

  auto load0 = impl_graph.FindNode("load0");
  ASSERT_NE(load0, nullptr);
  auto load1 = impl_graph.FindNode("load1");
  ASSERT_NE(load1, nullptr);
  auto load2 = impl_graph.FindNode("load2");
  ASSERT_NE(load2, nullptr);
  auto load3 = impl_graph.FindNode("load3");
  ASSERT_NE(load3, nullptr);

  // used 2vecin
  EXPECT_EQ(load0->outputs[0].attr.que.id, 0);
  EXPECT_EQ(load0->outputs[0].attr.mem.reuse_id, 0);
  EXPECT_EQ(load1->outputs[0].attr.que.id, 0);  // load1 reuse load0
  EXPECT_EQ(load1->outputs[0].attr.mem.reuse_id, 2);
  EXPECT_EQ(load2->outputs[0].attr.que.id, 1);  // load2 use new que
  EXPECT_EQ(load2->outputs[0].attr.mem.reuse_id, 1);
  EXPECT_EQ(load3->outputs[0].attr.que.id, 0);
  EXPECT_EQ(load3->outputs[0].attr.mem.reuse_id, 2); // load1 share with load0
}

TEST_F(BufQueReuseSt, TestShortenLoadLifeTime) {
  ge::AscGraph graph("NestingLoadGraph");
  CreatNestingLoadGraph(graph);
  ::ascir::FusedScheduledResult fused_scheduled_result;
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  optimizer.Optimize(graph, fused_scheduled_result);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0].size(), 1UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups.size(), 1UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.size(), 1UL);
  auto impl_graph = fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];

  auto load0 = impl_graph.FindNode("load0");
  ASSERT_NE(load0, nullptr);
  auto load1 = impl_graph.FindNode("load1");
  ASSERT_NE(load1, nullptr);
  auto load2 = impl_graph.FindNode("load2");
  ASSERT_NE(load2, nullptr);
  auto load3 = impl_graph.FindNode("load3");
  ASSERT_NE(load3, nullptr);
  auto load4 = impl_graph.FindNode("load4");
  ASSERT_NE(load4, nullptr);
  auto load5 = impl_graph.FindNode("load5");
  ASSERT_NE(load5, nullptr);
  auto load6 = impl_graph.FindNode("load6");
  ASSERT_NE(load6, nullptr);

  // used 2vecin
  EXPECT_EQ(load0->outputs[0].attr.que.id, 0);
  EXPECT_EQ(load0->outputs[0].attr.mem.reuse_id, 0);
  EXPECT_EQ(load1->outputs[0].attr.que.id, 1);  // load1 reuse load0
  EXPECT_EQ(load1->outputs[0].attr.mem.reuse_id, 1);
  EXPECT_EQ(load2->outputs[0].attr.que.id, 0);  // load2 use new que
  EXPECT_EQ(load2->outputs[0].attr.mem.reuse_id, 2);
  EXPECT_EQ(load3->outputs[0].attr.que.id, 1);
  EXPECT_EQ(load3->outputs[0].attr.mem.reuse_id, 3);  // load1 share with load0
  EXPECT_EQ(load4->outputs[0].attr.que.id, 2);
  EXPECT_EQ(load4->outputs[0].attr.mem.reuse_id, 4);  // load1 share with load0
  EXPECT_EQ(load5->outputs[0].attr.que.id, 0);
  EXPECT_EQ(load5->outputs[0].attr.mem.reuse_id, 5);  // load1 share with load0
  EXPECT_EQ(load6->outputs[0].attr.que.id, 3);
  EXPECT_EQ(load6->outputs[0].attr.mem.reuse_id, 6);  // load1 share with load0
}
}
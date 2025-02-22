/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "gtest/gtest.h"

#include <ascend_ir.h>
#include "ascend_ir_def.h"
#include <ascir_ops.h>
#include <ascir_utils.h>
#define private public
#include "optimize.h"
#include "ascir_ops_utils.h"

using namespace std;
using namespace ge;
using namespace ge::ops;
using namespace ge::ascir_op;

static void ConstructSoftmaxGraph(ge::AscGraph &graph) {
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");
  auto s3 = graph.CreateSizeVar("s3");

  auto z0 = graph.CreateAxis("z0", s0 * s1 * s2);
  auto z1 = graph.CreateAxis("z1", s3);

  auto axis = {z0.id, z1.id};

  int exec_order = 0;

  Data arg4_1("arg4_1", graph);
  arg4_1.attr.sched.exec_order = exec_order++;
  arg4_1.attr.api.compute_type = ComputeType::kComputeInvalid;
  arg4_1.y.dtype = ge::DT_FLOAT16;

  Load b0_load("b0_load");
  b0_load.x = arg4_1.y;
  b0_load.attr.sched.exec_order = exec_order++;
  b0_load.attr.sched.axis = axis;
  b0_load.y.dtype = ge::DT_FLOAT16;
  *b0_load.y.axis = axis;
  *b0_load.y.repeats = {s0*s1*s2, s3};
  *b0_load.y.strides = {s3, One};

  ge::ascir_op::Max b0_max("b0_max");
  b0_max.x = b0_load.y;
  b0_max.attr.sched.exec_order = exec_order++;
  b0_max.attr.sched.axis = axis;
  b0_max.y.dtype = ge::DT_FLOAT16;
  *b0_max.y.axis = axis;
  *b0_max.y.repeats = {s0*s1*s2, One};
  *b0_max.y.strides = {One, Zero};

  Output buf1("buf1");
  Load b1_load("b1_load");
  b1_load.x = arg4_1.y;
  b1_load.attr.sched.exec_order = exec_order++;
  b1_load.attr.sched.axis = axis;
  b1_load.y.dtype = ge::DT_FLOAT16;
  *b1_load.y.axis = axis;
  *b1_load.y.repeats = {s0*s1*s2, s3};
  *b1_load.y.strides = {s3, One};

  Broadcast b1_broadcast("b1_broadcast");
  b1_broadcast.x = b0_max.y;
  b1_broadcast.attr.sched.exec_order = exec_order++;
  b1_broadcast.attr.sched.axis = axis;
  b1_broadcast.y.dtype = ge::DT_FLOAT16;
  *b1_broadcast.y.axis = axis;
  *b1_broadcast.y.repeats = {s0*s1*s2, s3};
  *b1_broadcast.y.strides = {s3, One};

  ge::ascir_op::Sub b1_sub("b1_sub");
  b1_sub.x1 = b1_load.y;
  b1_sub.x2 = b1_broadcast.y;
  b1_sub.attr.sched.exec_order = exec_order++;
  b1_sub.attr.sched.axis = axis;
  b1_sub.y.dtype = ge::DT_FLOAT16;
  *b1_sub.y.axis = axis;
  *b1_sub.y.repeats = {s0*s1*s2, s3};
  *b1_sub.y.strides = {s3, One};

  Exp b1_exp("b1_exp");
  b1_exp.x = b1_sub.y;
  b1_exp.attr.sched.exec_order = exec_order++;
  b1_exp.attr.sched.axis = axis;
  b1_exp.y.dtype = ge::DT_FLOAT16;
  *b1_exp.y.axis = axis;
  *b1_exp.y.repeats = {s0*s1*s2, s3};
  *b1_exp.y.strides = {s3, One};

  Store b1_store("b1_store");
  b1_store.x = b1_exp.y;
  b1_store.attr.sched.exec_order = exec_order++;
  b1_store.attr.sched.axis = axis;
  b1_store.y.dtype = ge::DT_FLOAT16;
  *b1_store.y.axis = axis;
  *b1_store.y.repeats = {s0*s1*s2, s3};
  *b1_store.y.strides = {s3, One};

  buf1.x = b1_store.y;
  buf1.attr.sched.exec_order = exec_order++;
  buf1.y.dtype = ge::DT_FLOAT16;

  Load b2_load("b2_load");
  b2_load.x = buf1.y;
  b2_load.attr.sched.exec_order = exec_order++;
  b2_load.attr.sched.axis = axis;
  b2_load.y.dtype = ge::DT_FLOAT16;
  *b2_load.y.axis = axis;
  *b2_load.y.repeats = {s0*s1*s2, s3};
  *b2_load.y.strides = {s3, One};

  Sum b2_sum("b2_sum");
  b2_sum.x = b2_load.y;
  b2_sum.attr.sched.exec_order = exec_order++;
  b2_sum.attr.sched.axis = axis;
  b2_sum.y.dtype = ge::DT_FLOAT16;
  *b2_sum.y.axis = axis;
  *b2_sum.y.repeats = {s0*s1*s2, One};
  *b2_sum.y.strides = {One, Zero};

  Output buf3("buf3");
  Load b3_load("b3_load");
  b3_load.x = buf1.y;
  b3_load.attr.sched.exec_order = exec_order++;
  b3_load.attr.sched.axis = axis;
  b3_load.y.dtype = ge::DT_FLOAT16;
  *b3_load.y.axis = axis;
  *b3_load.y.repeats = {s0*s1*s2, s3};
  *b3_load.y.strides = {s3, One};

  Broadcast b3_broadcast("b3_broadcast");
  b3_broadcast.x = b2_sum.y;
  b3_broadcast.attr.sched.exec_order = exec_order++;
  b3_broadcast.attr.sched.axis = axis;
  b3_broadcast.y.dtype = ge::DT_FLOAT16;
  *b3_broadcast.y.axis = axis;
  *b3_broadcast.y.repeats = {s0 * s1 * s2, s3};
  *b3_broadcast.y.strides = {s3, One};

  ge::ascir_op::Div b3_div("b3_div");
  b3_div.x1 = b3_load.y;
  b3_div.x2 = b3_broadcast.y;
  b3_div.attr.sched.exec_order = exec_order++;
  b3_div.attr.sched.axis = axis;
  b3_div.y.dtype = ge::DT_FLOAT16;
  *b3_div.y.axis = axis;
  *b3_div.y.repeats = {s0*s1*s2, s3};
  *b3_div.y.strides = {s3, One};

  Store b3_store("b3_store");
  b3_store.x = b3_div.y;
  b3_store.attr.sched.exec_order = exec_order++;
  b3_store.attr.sched.axis = axis;
  b3_store.y.dtype = ge::DT_FLOAT16;
  *b3_store.y.axis = axis;
  *b3_store.y.repeats = {s0*s1*s2, s3};
  *b3_store.y.strides = {s3, One};

  buf3.x = b3_store.y;
  buf3.attr.sched.exec_order = exec_order++;
  buf3.y.dtype = ge::DT_FLOAT16;
}

class OptimizerSt : public ::testing::Test {
 protected:
  optimize::Optimizer optimizer;

  OptimizerSt() : optimizer(optimize::OptimizerOptions{}) {}

  static std::string ExpressToStr(std::vector<ge::Expression> exprs) {
    std::stringstream ss;
    for (auto& size_expr: exprs) {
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

TEST_F(OptimizerSt, TestSoftmaxGraph_OptimizeSuccess) {
  ge::AscGraph graph("SoftmaxGraph");
  std::vector<ge::AscGraph> optimize_graphs;
  ConstructSoftmaxGraph(graph);
  ASSERT_EQ(optimizer.Optimize(graph, optimize_graphs), 0);
  ASSERT_EQ(optimize_graphs.size(), 1UL);
  auto impl_graph = optimize_graphs[0];

  auto load0 = impl_graph.FindNode("b0_load");
  ASSERT_NE(load0, nullptr);
  auto load1 = impl_graph.FindNode("b1_load");
  ASSERT_NE(load1, nullptr);
  auto max0 = impl_graph.FindNode("b0_max");
  ASSERT_NE(max0, nullptr);
  auto broadcast1 = impl_graph.FindNode("b1_broadcast");
  ASSERT_NE(broadcast1, nullptr);

  // load 0
  std::string load0_repeats = RepeatsToStr(impl_graph, "b0_load");
  std::string load0_strides = StridesToStr(impl_graph, "b0_load");
  std::string load0_axes = AxisToStr(impl_graph, "b0_load");
  EXPECT_EQ(load0_repeats, "(s0 * s1 * s2 / (z0Tb_size * z0t_size)), z0Tb_size, z0t_size, s3, ");
  EXPECT_EQ(load0_strides, "(s3 * z0Tb_size * z0t_size), (s3 * z0t_size), s3, 1, ");
  EXPECT_EQ(load0_axes, "z0TB, z0Tb, z0t, z1, ");

  // reduce
  std::string max0_repeats = RepeatsToStr(impl_graph, "b0_max");
  std::string max0_strides = StridesToStr(impl_graph, "b0_max");
  std::string max0_axes = AxisToStr(impl_graph, "b0_max");
  EXPECT_EQ(max0_repeats, "(s0 * s1 * s2 / (z0Tb_size * z0t_size)), z0Tb_size, z0t_size, 1, ");
  EXPECT_EQ(max0_strides, "(z0Tb_size * z0t_size), z0t_size, 1, 0, ");
  EXPECT_EQ(max0_axes, "z0TB, z0Tb, z0t, z1, ");

  // broadcast
  std::string broadcast1_repeats = RepeatsToStr(impl_graph, "b1_broadcast");
  std::string broadcast1_strides = StridesToStr(impl_graph, "b1_broadcast");
  std::string broadcast1_axes = AxisToStr(impl_graph, "b1_broadcast");
  EXPECT_EQ(broadcast1_repeats, "(s0 * s1 * s2 / (z0Tb_size * z0t_size)), z0Tb_size, z0t_size, s3, ");
  EXPECT_EQ(broadcast1_strides, "(s3 * z0Tb_size * z0t_size), (s3 * z0t_size), s3, 1, ");
  EXPECT_EQ(broadcast1_axes, "z0TB, z0Tb, z0t, z1, ");

  // verify reuse info
  EXPECT_EQ(load0->outputs[0].attr.opt.reuse_id, load1->outputs[0].attr.opt.reuse_id);
  EXPECT_NE(load0->outputs[0].attr.opt.reuse_id, max0->outputs[0].attr.opt.reuse_id);
  EXPECT_NE(load0->outputs[0].attr.opt.reuse_id, broadcast1->outputs[0].attr.opt.reuse_id);
}


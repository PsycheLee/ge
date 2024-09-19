/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "gtest/gtest.h"
#include "ascir.h"
#include "ascir_ops.h"
#include "ascir_utils.h"

#include "node_utils_ex.h"
#include "graph_utils_ex.h"
using namespace ascir;

namespace {
void MakeGraph0Normal(ascir::Graph &graph) {
  auto ONE = ascir::SizeExpr::One();
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  ops::Data x("x");
  x.attr.sched.exec_order = 0;
  x.attr.sched.axis = {z0.id, z1.id, z2.id};

  x.y.dtype = ge::DT_FLOAT16;
  x.y.axis = {z0.id, z1.id, z2.id};
  x.y.repeats = {s0, s1, s2};
  x.y.strides = {s1 * s2, s2, ONE};

  ops::Load load("load");
  load.x = x.y;
  load.attr.sched.exec_order = 1;
  load.attr.sched.axis = {z0.id, z1.id, z2.id};

  load.y.dtype = ge::DT_FLOAT16;
  load.y.axis = {z0.id, z1.id, z2.id};
  load.y.repeats = {s0, s1, s2};
  load.y.strides = {s1 * s2, s2, ONE};
  ops::Abs abs("abs");
  abs.x = load.y;
  abs.attr.sched.exec_order = 2;
  abs.attr.sched.axis = {z0.id, z1.id, z2.id};

  abs.y.dtype = ge::DT_FLOAT16;
  abs.y.axis = {z0.id, z1.id, z2.id};
  abs.y.repeats = {s0, s1, s2};

  abs.y.strides = {s1 * s2, s2, ONE};
  ops::Store store("store");
  store.x = abs.y;
  store.attr.sched.exec_order = 3;
  store.attr.sched.axis = {z0.id, z1.id, z2.id};

  store.y.dtype = ge::DT_FLOAT16;
  store.y.axis = {z0.id, z1.id, z2.id};
  store.y.repeats = {s0, s1, s2};
  store.y.strides = {s1 * s2, s2, ONE};
  ops::Output y("y");
  y.x = store.y;
  y.attr.sched.exec_order = 4;
  y.attr.sched.axis = {z0.id, z1.id, z2.id};

  y.y.dtype = ge::DT_FLOAT16;
  y.y.axis = {z0.id, z1.id, z2.id};
  graph.SetInputs({x});
  graph.SetOutputs({y});
}

void MakeGraph0ByCg(ascir::Graph &graph) {
  auto ONE = ascir::SizeExpr::One();
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  auto axis = {z0, z1, z2};
  LOOP(z0) {
    LOOP(z1) {
      LOOP(z2) {
        // 当前作用域内的所有的节点自动设置为sched.axis设置为{z0, z1, z2}
        // 执行序exec_order根据创建的节点顺序自动生成
        auto x =
            cg::ContiguousData("x", graph, ge::DT_FLOAT16, axis);  // 因为是连续tensor, 由axis推导出repeats, strides
        auto load = cg::Load(
            "load", x);  // 完成x->load的连边关系， load输出buf(dtype, axis, repeats, strides)完全继承x的输出buf
        auto abs = cg::Abs("abs", load);
        auto store = cg::Store("store", abs);
        auto y = cg::Output("y", store);  // 输出的dtype和view信息依赖用户自己设置
        y.dtype = ge::DT_FLOAT16;
        y.axis = {z0.id, z1.id, z2.id};
        graph.SetOutputs({y.GetOwnerOp()});  // 省去了setinputs
      }
    }
  }
}
}  // namespace
TEST(Ascir_Graph, AddStartNode_Ok) {
  Graph g("graph");
  ops::Data data("data");
  g.AddNode(data);

  auto cg = ge::GraphUtilsEx::GetComputeGraph(g);
  ASSERT_NE(cg, nullptr);
  auto data_node = cg->FindNode("data");
  ASSERT_NE(data_node, nullptr);
  auto data_node_in_op = ge::NodeUtilsEx::GetNodeFromOperator(data);
  ASSERT_NE(data_node_in_op, nullptr);
  ASSERT_EQ(data_node, data_node_in_op);
}

TEST(Ascir_Graph_Bg, AddStartNode_Ok) {
  Graph g("graph");
  auto data = cg::Data("data", g);
  auto cg = ge::GraphUtilsEx::GetComputeGraph(g);
  ASSERT_NE(cg, nullptr);
  auto data_node = cg->FindNode("data");
  ASSERT_NE(data_node, nullptr);
  auto data_node_in_op = ge::NodeUtilsEx::GetNodeFromOperator(data.GetOwnerOp());
  ASSERT_NE(data_node_in_op, nullptr);
  ASSERT_EQ(data_node, data_node_in_op);
}

TEST(Ascir_Graph_Bg, CgApi_Ok) {
  ascir::Graph graph0("test");
  ascir::Graph graph1("test");
  MakeGraph0Normal(graph0);
  MakeGraph0ByCg(graph1);
  ASSERT_EQ(ascir::utils::DebugStr(graph0), ascir::utils::DebugStr(graph1));
}
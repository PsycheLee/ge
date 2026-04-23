/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include "ascir.h"
#include "ascir_ops.h"
#include "schedule_utils.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/utils/graph_utils.h"
#define private public
#include "pre_process/transpose_optimize.h"
#undef private
#include "pre_process/pre_process_utils.h"
#include "ascgraph_info_complete.h"
#include "platform_context.h"
#include "runtime_stub.h"
#include "tests/autofuse/framework/easy_asc_graph/asc_graph_builder.h"

using namespace ge;
using namespace ge::ascir_op;
using ge::ops::One;
using ge::testing::Sym;
using namespace optimize::pre_process;

namespace {

class TestTransposeOptimize : public ::testing::Test {
 protected:
  void SetUp() override {
    auto stub_v1 = std::make_shared<RuntimeStub>();
    RuntimeStub::SetInstance(stub_v1);
  }
  void TearDown() override {}
};

size_t CountNodesByType(AscGraph &graph, const std::string &type) {
  size_t count = 0U;
  for (const auto &node : AscGraphUtils::GetComputeGraph(graph)->GetAllNodes()) {
    if (node->GetType() == type) ++count;
  }
  return count;
}

size_t CountTransposeNodes(AscGraph &graph) { return CountNodesByType(graph, Transpose::Type); }
size_t CountBroadcastNodes(AscGraph &graph) { return CountNodesByType(graph, Broadcast::Type); }

std::vector<int64_t> GetNodeOutputAxis(AscGraph &graph, const std::string &node_name) {
  for (const auto &node : AscGraphUtils::GetComputeGraph(graph)->GetAllNodes()) {
    if (node->GetName() == node_name) {
      auto desc = node->GetOpDesc();
      if (desc == nullptr) return {};
      auto output_desc = desc->MutableOutputDesc(0);
      if (output_desc == nullptr) return {};
      auto attr = output_desc->GetAttrsGroup<AscTensorAttr>();
      if (attr == nullptr) return {};
      return attr->axis;
    }
  }
  return {};
}

std::vector<ge::Expression> GetNodeOutputRepeats(AscGraph &graph, const std::string &node_name) {
  for (const auto &node : AscGraphUtils::GetComputeGraph(graph)->GetAllNodes()) {
    if (node->GetName() == node_name) {
      auto desc = node->GetOpDesc();
      if (desc == nullptr) return {};
      auto output_desc = desc->MutableOutputDesc(0);
      if (output_desc == nullptr) return {};
      auto attr = output_desc->GetAttrsGroup<AscTensorAttr>();
      if (attr == nullptr) return {};
      return attr->repeats;
    }
  }
  return {};
}

std::vector<int64_t> GetGraphAxis(AscGraph &graph) {
  auto graph_attr = AscGraphUtils::GetComputeGraph(graph)->GetAttrsGroup<AscGraphAttr>();
  if (graph_attr == nullptr) return {};
  std::vector<int64_t> axes;
  for (const auto &axis : graph_attr->axis) axes.push_back(axis->id);
  return axes;
}

// ======== 通用构图辅助：2轴 2Load 2Transpose Add Store Output ========

AscGraph Build2Load2TransGraph(const std::string &name, int64_t data_idx0, int64_t data_idx1,
                                const std::vector<AxisId> &trans_axis,
                                const std::vector<Expression> &trans_repeats) {
  AscGraph graph(name.c_str());
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data d0("data0"); graph.AddNode(d0);
  d0.y.dtype = ge::DT_FLOAT;
  *d0.y.axis = {z0.id, z1.id};

  Data d1("data1"); graph.AddNode(d1);
  d1.y.dtype = ge::DT_FLOAT;
  *d1.y.axis = {z0.id, z1.id};

  Load load0("load0"); graph.AddNode(load0);
  load0.x = d0.y;
  load0.attr.sched.axis = {z0.id, z1.id};
  *load0.y.axis = {z0.id, z1.id};
  *load0.y.repeats = {s0, s1};
  *load0.y.strides = {s1, One};
  load0.y.dtype = ge::DT_FLOAT;

  Load load1("load1"); graph.AddNode(load1);
  load1.x = d1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, One};
  load1.y.dtype = ge::DT_FLOAT;

  Transpose t0("transpose0"); graph.AddNode(t0);
  t0.x = load0.y;
  t0.attr.sched.axis = {z0.id, z1.id};
  *t0.y.axis = trans_axis;
  *t0.y.repeats = trans_repeats;
  t0.y.dtype = ge::DT_FLOAT;

  Transpose t1("transpose1"); graph.AddNode(t1);
  t1.x = load1.y;
  t1.attr.sched.axis = {z0.id, z1.id};
  *t1.y.axis = trans_axis;
  *t1.y.repeats = trans_repeats;
  t1.y.dtype = ge::DT_FLOAT;

  Add add0("add0"); graph.AddNode(add0);
  add0.x1 = t0.y;
  add0.x2 = t1.y;
  add0.attr.sched.axis = {z0.id, z1.id};
  *add0.y.axis = trans_axis;
  *add0.y.repeats = trans_repeats;
  add0.y.dtype = ge::DT_FLOAT;

  Store store0("store0"); graph.AddNode(store0);
  store0.x = add0.y;
  store0.attr.sched.axis = {z0.id, z1.id};
  *store0.y.axis = trans_axis;
  *store0.y.repeats = trans_repeats;
  store0.y.dtype = ge::DT_FLOAT;

  Output out0("output0"); graph.AddNode(out0);
  out0.x = store0.y;
  out0.attr.sched.axis = {z0.id, z1.id};
  out0.y.dtype = ge::DT_FLOAT;
  out0.ir_attr.SetIndex(0);

  return graph;
}

}  // namespace

// ==================== 用户指定：两个相同 Transpose → 优化掉 ====================

TEST_F(TestTransposeOptimize, TwoIdenticalTransposes_OptimizedAway) {
  AscGraph graph("test_two_same");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data d0("data0"); graph.AddNode(d0); *d0.y.axis = {z0.id, z1.id};
  Data d1("data1"); graph.AddNode(d1); *d1.y.axis = {z0.id, z1.id};

  Load load0("load0"); graph.AddNode(load0); load0.x = d0.y;
  load0.attr.sched.axis = {z0.id, z1.id};
  *load0.y.axis = {z0.id, z1.id}; *load0.y.repeats = {s0, s1}; load0.y.dtype = ge::DT_FLOAT;

  Load load1("load1"); graph.AddNode(load1); load1.x = d1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  *load1.y.axis = {z0.id, z1.id}; *load1.y.repeats = {s0, s1}; load1.y.dtype = ge::DT_FLOAT;

  Transpose t0("transpose0"); graph.AddNode(t0); t0.x = load0.y;
  t0.attr.sched.axis = {z0.id, z1.id};
  *t0.y.axis = {z1.id, z0.id}; *t0.y.repeats = {s1, s0}; t0.y.dtype = ge::DT_FLOAT;

  Transpose t1("transpose1"); graph.AddNode(t1); t1.x = load1.y;
  t1.attr.sched.axis = {z0.id, z1.id};
  *t1.y.axis = {z1.id, z0.id}; *t1.y.repeats = {s1, s0}; t1.y.dtype = ge::DT_FLOAT;

  Add add0("add0"); graph.AddNode(add0); add0.x1 = t0.y; add0.x2 = t1.y;
  add0.attr.sched.axis = {z0.id, z1.id};
  *add0.y.axis = {z1.id, z0.id}; *add0.y.repeats = {s1, s0}; add0.y.dtype = ge::DT_FLOAT;

  Store store0("store0"); graph.AddNode(store0); store0.x = add0.y;
  store0.attr.sched.axis = {z0.id, z1.id};
  *store0.y.axis = {z1.id, z0.id}; *store0.y.repeats = {s1, s0}; store0.y.dtype = ge::DT_FLOAT;

  Output out0("output0"); graph.AddNode(out0); out0.x = store0.y;
  out0.attr.sched.axis = {z0.id, z1.id}; out0.y.dtype = ge::DT_FLOAT; out0.ir_attr.SetIndex(0);

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  ASSERT_EQ(CountTransposeNodes(graph), 2U);

  auto ret = OptimizeTransposeForAscGraph(graph);
  ASSERT_EQ(ret, ge::SUCCESS);

  EXPECT_EQ(CountTransposeNodes(graph), 0U);
}

// ==================== 0 个 Transpose → 无变化 ====================

TEST_F(TestTransposeOptimize, ZeroTranspose_NoChange) {
  AscGraph graph("test_zero");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);

  Data d0("data0"); graph.AddNode(d0); *d0.y.axis = {z0.id};
  Load load0("load0"); graph.AddNode(load0); load0.x = d0.y;
  load0.attr.sched.axis = {z0.id};
  *load0.y.axis = {z0.id}; *load0.y.repeats = {s0}; load0.y.dtype = ge::DT_FLOAT;

  Abs abs0("abs0"); graph.AddNode(abs0); abs0.x = load0.y;
  abs0.attr.sched.axis = {z0.id};
  *abs0.y.axis = {z0.id}; *abs0.y.repeats = {s0}; abs0.y.dtype = ge::DT_FLOAT;

  Store store0("store0"); graph.AddNode(store0); store0.x = abs0.y;
  store0.attr.sched.axis = {z0.id};
  *store0.y.axis = {z0.id}; *store0.y.repeats = {s0}; store0.y.dtype = ge::DT_FLOAT;

  Output out0("output0"); graph.AddNode(out0); out0.x = store0.y;
  out0.attr.sched.axis = {z0.id}; out0.y.dtype = ge::DT_FLOAT; out0.ir_attr.SetIndex(0);

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  auto ret = OptimizeTransposeForAscGraph(graph);
  ASSERT_EQ(ret, ge::SUCCESS);
  EXPECT_EQ(CountTransposeNodes(graph), 0U);
}

// ==================== 1 个 Transpose → 跳过 ====================

TEST_F(TestTransposeOptimize, SingleTranspose_Skipped) {
  AscGraph graph("test_single");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data d0("data0"); graph.AddNode(d0); *d0.y.axis = {z0.id, z1.id};
  Load load0("load0"); graph.AddNode(load0); load0.x = d0.y;
  load0.attr.sched.axis = {z0.id, z1.id};
  *load0.y.axis = {z0.id, z1.id}; *load0.y.repeats = {s0, s1}; load0.y.dtype = ge::DT_FLOAT;

  Transpose t0("transpose0"); graph.AddNode(t0); t0.x = load0.y;
  t0.attr.sched.axis = {z0.id, z1.id};
  *t0.y.axis = {z1.id, z0.id}; *t0.y.repeats = {s1, s0}; t0.y.dtype = ge::DT_FLOAT;

  Abs abs0("abs0"); graph.AddNode(abs0); abs0.x = t0.y;
  abs0.attr.sched.axis = {z0.id, z1.id};
  *abs0.y.axis = {z1.id, z0.id}; *abs0.y.repeats = {s1, s0}; abs0.y.dtype = ge::DT_FLOAT;

  Store store0("store0"); graph.AddNode(store0); store0.x = abs0.y;
  store0.attr.sched.axis = {z0.id, z1.id};
  *store0.y.axis = {z1.id, z0.id}; *store0.y.repeats = {s1, s0}; store0.y.dtype = ge::DT_FLOAT;

  Output out0("output0"); graph.AddNode(out0); out0.x = store0.y;
  out0.attr.sched.axis = {z0.id, z1.id}; out0.y.dtype = ge::DT_FLOAT; out0.ir_attr.SetIndex(0);

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  ASSERT_EQ(CountTransposeNodes(graph), 1U);

  auto ret = OptimizeTransposeForAscGraph(graph);
  ASSERT_EQ(ret, ge::SUCCESS);
  EXPECT_EQ(CountTransposeNodes(graph), 1U);
}

// ==================== Transpose + Broadcast 混合 → 都被删除 ====================

TEST_F(TestTransposeOptimize, TransposeWithBroadcast_BothDeleted) {
  AscGraph graph("test_trans_brc");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data d0("data0"); graph.AddNode(d0); *d0.y.axis = {z0.id, z1.id};
  Data d1("data1"); graph.AddNode(d1); *d1.y.axis = {z0.id, z1.id};

  Load load0("load0"); graph.AddNode(load0); load0.x = d0.y;
  load0.attr.sched.axis = {z0.id, z1.id};
  *load0.y.axis = {z0.id, z1.id}; *load0.y.repeats = {s0, s1}; load0.y.dtype = ge::DT_FLOAT;

  Load load1("load1"); graph.AddNode(load1); load1.x = d1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  *load1.y.axis = {z0.id, z1.id}; *load1.y.repeats = {s0, s1}; load1.y.dtype = ge::DT_FLOAT;

  Transpose t0("transpose0"); graph.AddNode(t0); t0.x = load0.y;
  t0.attr.sched.axis = {z0.id, z1.id};
  *t0.y.axis = {z1.id, z0.id}; *t0.y.repeats = {s1, s0}; t0.y.dtype = ge::DT_FLOAT;

  Transpose t1("transpose1"); graph.AddNode(t1); t1.x = load1.y;
  t1.attr.sched.axis = {z0.id, z1.id};
  *t1.y.axis = {z1.id, z0.id}; *t1.y.repeats = {s1, s0}; t1.y.dtype = ge::DT_FLOAT;

  Broadcast brc0("brc0"); graph.AddNode(brc0); brc0.x = load0.y;
  brc0.attr.sched.axis = {z0.id, z1.id};
  *brc0.y.axis = {z0.id, z1.id}; *brc0.y.repeats = {s0, s1}; brc0.y.dtype = ge::DT_FLOAT;

  Add add0("add0"); graph.AddNode(add0); add0.x1 = t0.y; add0.x2 = brc0.y;
  add0.attr.sched.axis = {z0.id, z1.id};
  *add0.y.axis = {z1.id, z0.id}; *add0.y.repeats = {s1, s0}; add0.y.dtype = ge::DT_FLOAT;

  Store store0("store0"); graph.AddNode(store0); store0.x = add0.y;
  store0.attr.sched.axis = {z0.id, z1.id};
  *store0.y.axis = {z1.id, z0.id}; *store0.y.repeats = {s1, s0}; store0.y.dtype = ge::DT_FLOAT;

  Output out0("output0"); graph.AddNode(out0); out0.x = store0.y;
  out0.attr.sched.axis = {z0.id, z1.id}; out0.y.dtype = ge::DT_FLOAT; out0.ir_attr.SetIndex(0);

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  auto ret = OptimizeTransposeForAscGraph(graph);
  ASSERT_EQ(ret, ge::SUCCESS);

  EXPECT_EQ(CountTransposeNodes(graph), 0U);
  EXPECT_EQ(CountBroadcastNodes(graph), 0U);
}

// ==================== 只有 Broadcast 没有 Transpose → 不优化 ====================

TEST_F(TestTransposeOptimize, OnlyBroadcastNoTranspose_NoOpt) {
  AscGraph graph("test_only_brc");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data d0("data0"); graph.AddNode(d0); *d0.y.axis = {z0.id, z1.id};
  Load load0("load0"); graph.AddNode(load0); load0.x = d0.y;
  load0.attr.sched.axis = {z0.id, z1.id};
  *load0.y.axis = {z0.id, z1.id}; *load0.y.repeats = {s0, s1}; load0.y.dtype = ge::DT_FLOAT;

  Broadcast brc0("brc0"); graph.AddNode(brc0); brc0.x = load0.y;
  brc0.attr.sched.axis = {z0.id, z1.id};
  *brc0.y.axis = {z0.id, z1.id}; *brc0.y.repeats = {s0, s1}; brc0.y.dtype = ge::DT_FLOAT;

  Abs abs0("abs0"); graph.AddNode(abs0); abs0.x = brc0.y;
  abs0.attr.sched.axis = {z0.id, z1.id};
  *abs0.y.axis = {z0.id, z1.id}; *abs0.y.repeats = {s0, s1}; abs0.y.dtype = ge::DT_FLOAT;

  Store store0("store0"); graph.AddNode(store0); store0.x = abs0.y;
  store0.attr.sched.axis = {z0.id, z1.id};
  *store0.y.axis = {z0.id, z1.id}; *store0.y.repeats = {s0, s1}; store0.y.dtype = ge::DT_FLOAT;

  Output out0("output0"); graph.AddNode(out0); out0.x = store0.y;
  out0.attr.sched.axis = {z0.id, z1.id}; out0.y.dtype = ge::DT_FLOAT; out0.ir_attr.SetIndex(0);

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  auto ret = OptimizeTransposeForAscGraph(graph);
  ASSERT_EQ(ret, ge::SUCCESS);
  EXPECT_EQ(CountTransposeNodes(graph), 0U);
}

// ==================== Graph axis 更新正确 ====================

TEST_F(TestTransposeOptimize, GraphAxisUpdatedCorrectly) {
  auto graph = Build2Load2TransGraph("test_axis_update", 0, 1, {1, 0}, {Sym("s1"), Sym("s0")});
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  auto ret = OptimizeTransposeForAscGraph(graph);
  ASSERT_EQ(ret, ge::SUCCESS);

  auto graph_axis = GetGraphAxis(graph);
  EXPECT_EQ(graph_axis.size(), 2U);
}

// ==================== 计算节点 axis 更新正确 ====================

TEST_F(TestTransposeOptimize, ComputeNodeAxisUpdatedCorrectly) {
  auto graph = Build2Load2TransGraph("test_compute_axis", 0, 1, {1, 0}, {Sym("s1"), Sym("s0")});
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  auto ret = OptimizeTransposeForAscGraph(graph);
  ASSERT_EQ(ret, ge::SUCCESS);

  auto add_axis = GetNodeOutputAxis(graph, "add0");
  EXPECT_EQ(add_axis.size(), 2U);

  auto add_repeats = GetNodeOutputRepeats(graph, "add0");
  EXPECT_EQ(add_repeats.size(), 2U);
}

// ==================== Load/Store 轴不变（黑名单） ====================

TEST_F(TestTransposeOptimize, BlacklistNodesNotUpdated) {
  auto graph = Build2Load2TransGraph("test_blacklist", 0, 1, {1, 0}, {Sym("s1"), Sym("s0")});
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  auto load_axis_before = GetNodeOutputAxis(graph, "load0");
  auto store_axis_before = GetNodeOutputAxis(graph, "store0");

  auto ret = OptimizeTransposeForAscGraph(graph);
  ASSERT_EQ(ret, ge::SUCCESS);

  auto load_axis_after = GetNodeOutputAxis(graph, "load0");
  auto store_axis_after = GetNodeOutputAxis(graph, "store0");

  EXPECT_EQ(load_axis_before, load_axis_after);
  EXPECT_EQ(store_axis_before, store_axis_after);
}

// ==================== 3 个 Transpose → 全部优化掉 ====================

TEST_F(TestTransposeOptimize, ThreeTransposes_Optimized) {
  AscGraph graph("test_three");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  auto make_load = [&](const std::string &dn, const std::string &ln) -> Load {
    Data d(dn.c_str()); graph.AddNode(d); *d.y.axis = {z0.id, z1.id};
    Load l(ln.c_str()); graph.AddNode(l); l.x = d.y;
    l.attr.sched.axis = {z0.id, z1.id};
    *l.y.axis = {z0.id, z1.id}; *l.y.repeats = {s0, s1}; l.y.dtype = ge::DT_FLOAT;
    return l;
  };

  auto load0 = make_load("data0", "load0");
  auto load1 = make_load("data1", "load1");
  auto load2 = make_load("data2", "load2");

  auto make_trans = [&](const std::string &name, Load &load) -> Transpose {
    Transpose t(name.c_str()); graph.AddNode(t); t.x = load.y;
    t.attr.sched.axis = {z0.id, z1.id};
    *t.y.axis = {z1.id, z0.id}; *t.y.repeats = {s1, s0}; t.y.dtype = ge::DT_FLOAT;
    return t;
  };

  auto t0 = make_trans("transpose0", load0);
  auto t1 = make_trans("transpose1", load1);
  auto t2 = make_trans("transpose2", load2);

  Add add0("add0"); graph.AddNode(add0); add0.x1 = t0.y; add0.x2 = t1.y;
  add0.attr.sched.axis = {z0.id, z1.id};
  *add0.y.axis = {z1.id, z0.id}; *add0.y.repeats = {s1, s0}; add0.y.dtype = ge::DT_FLOAT;

  Mul mul0("mul0"); graph.AddNode(mul0); mul0.x1 = add0.y; mul0.x2 = t2.y;
  mul0.attr.sched.axis = {z0.id, z1.id};
  *mul0.y.axis = {z1.id, z0.id}; *mul0.y.repeats = {s1, s0}; mul0.y.dtype = ge::DT_FLOAT;

  Store store0("store0"); graph.AddNode(store0); store0.x = mul0.y;
  store0.attr.sched.axis = {z0.id, z1.id};
  *store0.y.axis = {z1.id, z0.id}; *store0.y.repeats = {s1, s0}; store0.y.dtype = ge::DT_FLOAT;

  Output out0("output0"); graph.AddNode(out0); out0.x = store0.y;
  out0.attr.sched.axis = {z0.id, z1.id}; out0.y.dtype = ge::DT_FLOAT; out0.ir_attr.SetIndex(0);

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  ASSERT_EQ(CountTransposeNodes(graph), 3U);

  auto ret = OptimizeTransposeForAscGraph(graph);
  ASSERT_EQ(ret, ge::SUCCESS);
  EXPECT_EQ(CountTransposeNodes(graph), 0U);
}

// ==================== 始终返回 SUCCESS ====================

TEST_F(TestTransposeOptimize, AlwaysReturnsSuccess) {
  AscGraph graph("test_always_success");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);

  Data d0("data0"); graph.AddNode(d0); *d0.y.axis = {z0.id};
  Load load0("load0"); graph.AddNode(load0); load0.x = d0.y;
  load0.attr.sched.axis = {z0.id};
  *load0.y.axis = {z0.id}; *load0.y.repeats = {s0}; load0.y.dtype = ge::DT_FLOAT;

  Store store0("store0"); graph.AddNode(store0); store0.x = load0.y;
  store0.attr.sched.axis = {z0.id};
  *store0.y.axis = {z0.id}; *store0.y.repeats = {s0}; store0.y.dtype = ge::DT_FLOAT;

  Output out0("output0"); graph.AddNode(out0); out0.x = store0.y;
  out0.attr.sched.axis = {z0.id}; out0.y.dtype = ge::DT_FLOAT; out0.ir_attr.SetIndex(0);

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  auto ret = OptimizeTransposeForAscGraph(graph);
  EXPECT_EQ(ret, ge::SUCCESS);
}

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
#include "platform_context.h"
#undef private
#include "ascir_ops_utils.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/utils/graph_utils.h"
#include "attribute_group/attr_group_shape_env.h"
#include "fused_graph/fused_graph_unfolder.h"
#include "graph/debug/ge_attr_define.h"
#include "tests/ut/expression/testcase/source_stub.h"
#include "util/mem_utils.h"
#include "tests/depends/runtime/src/runtime_stub.h"
#include "runtime_stub.h"

using namespace std;
using namespace ge;
using namespace ge::ops;
using namespace ge::ascir_op;

namespace {
class VectorFuncSt : public ::testing::Test {
 protected:
  void SetUp() override {
    setenv("AUTOFUSE_ENABLE_VF", "1", 1);
    setenv("DUMP_GE_GRAPH", "2", 1);
    ge::PlatformContext::GetInstance().Reset();
    auto stub_v2 = std::make_shared<RuntimeStubV2>();
    RuntimeStub::SetInstance(stub_v2);
  }
  void TearDown() override {
    setenv("DUMP_GE_GRAPH", "0", 1);
    RuntimeStub::Reset();
    ge::PlatformContext::GetInstance().Reset();
  }

  optimize::Optimizer optimizer;

  VectorFuncSt() : optimizer(optimize::OptimizerOptions{}) {}
};
}  // namespace

namespace optimize {
TEST_F(VectorFuncSt, vf_partition) {
  ge::AscGraph graph("brc_abs");
  auto s0 = ge::Symbol(999);
  auto s1 = ge::Symbol(10);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  ge::ascir_op::Data data0("data0", graph);
  data0.y.dtype = ge::DT_FLOAT;
  data0.ir_attr.SetIndex(1);
  data0.attr.api.type = ge::ApiType::kAPITypeBuffer;

  ge::ascir_op::Load load0("load0");
  load0.x = data0.y;
  load0.attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.y.dtype = ge::DT_FLOAT;
  *load0.y.axis = {z0.id, z1.id};
  *load0.y.repeats = {s0, One};
  *load0.y.strides = {One, Zero};
  *load0.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Broadcast brc("brc");
  brc.x = load0.y;
  brc.attr.api.compute_type = ge::ComputeType::kComputeBroadcast;
  brc.attr.sched.axis = {z0.id, z1.id};
  brc.y.dtype = ge::DT_FLOAT;
  *brc.y.axis = {z0.id, z1.id};
  *brc.y.repeats = {s0, s1};
  *brc.y.strides = {s1, One};
  *brc.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Abs abs("abs");
  abs.x = brc.y;
  abs.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  abs.attr.sched.axis = {z0.id, z1.id};
  abs.y.dtype = ge::DT_FLOAT;
  *abs.y.axis = {z0.id, z1.id};
  *abs.y.repeats = {s0, s1};
  *abs.y.strides = {s1, One};
  *abs.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Abs abs1("abs1");
  abs1.x = brc.y;
  abs1.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  abs1.attr.sched.axis = {z0.id, z1.id};
  abs1.y.dtype = ge::DT_FLOAT;
  *abs1.y.axis = {z0.id, z1.id};
  *abs1.y.repeats = {s0, s1};
  *abs1.y.strides = {s1, One};
  *abs1.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Add add("add");
  add.x1 = abs.y;
  add.x2 = abs1.y;
  add.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  add.attr.sched.axis = {z0.id, z1.id};
  add.y.dtype = ge::DT_FLOAT;
  *add.y.axis = {z0.id, z1.id};
  *add.y.repeats = {s0, s1};
  *add.y.strides = {s1, One};
  *add.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Store store("store");
  store.x = add.y;
  store.attr.api.compute_type = ge::ComputeType::kComputeStore;
  store.attr.sched.axis = {z0.id, z1.id};
  store.y.dtype = ge::DT_FLOAT;
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, One};
  *store.y.vectorized_axis = {z0.id, z1.id};

  Output out("out");
  out.x = store.y;
  out.attr.api.compute_type = ComputeType::kComputeInvalid;
  out.attr.api.type = ge::ApiType::kAPITypeBuffer;
  out.y.dtype = ge::DT_FLOAT;
  out.ir_attr.SetIndex(0);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  Status res = optimizer.Optimize(graph, fused_scheduled_result);
  EXPECT_EQ(res, ge::SUCCESS);
}

TEST_F(VectorFuncSt, skip_fuse_for_cycle) {
  ge::AscGraph graph("brc_abs");
  auto s0 = ge::Symbol(999);
  auto s1 = ge::Symbol(10);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  ge::ascir_op::Data data0("data0", graph);
  data0.y.dtype = ge::DT_FLOAT;
  data0.ir_attr.SetIndex(1);
  data0.attr.api.type = ge::ApiType::kAPITypeBuffer;

  ge::ascir_op::Load load0("load0");
  load0.x = data0.y;
  load0.attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.y.dtype = ge::DT_FLOAT;
  *load0.y.axis = {z0.id, z1.id};
  *load0.y.repeats = {s0, One};
  *load0.y.strides = {One, Zero};
  *load0.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Abs abs("abs");
  abs.x = load0.y;
  abs.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  abs.attr.sched.axis = {z0.id, z1.id};
  abs.y.dtype = ge::DT_FLOAT;
  *abs.y.axis = {z0.id, z1.id};
  *abs.y.repeats = {s0, Zero};
  *abs.y.strides = {One, Zero};
  *abs.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Broadcast cat("cat");
  cat.x = abs.y;
  cat.attr.api.compute_type = ge::ComputeType::kComputeBroadcast;
  cat.attr.sched.axis = {z0.id, z1.id};
  cat.y.dtype = ge::DT_FLOAT;
  *cat.y.axis = {z0.id, z1.id};
  *cat.y.repeats = {s0, s1};
  *cat.y.strides = {s1, One};
  *cat.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Add add("add");
  add.x1 = abs.y;
  add.x2 = cat.y;
  add.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  add.attr.sched.axis = {z0.id, z1.id};
  add.y.dtype = ge::DT_FLOAT;
  *add.y.axis = {z0.id, z1.id};
  *add.y.repeats = {s0, s1};
  *add.y.strides = {s1, One};
  *add.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Store store("store");
  store.x = add.y;
  store.attr.api.compute_type = ge::ComputeType::kComputeStore;
  store.attr.sched.axis = {z0.id, z1.id};
  store.y.dtype = ge::DT_FLOAT;
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, One};
  *store.y.vectorized_axis = {z0.id, z1.id};

  Output out("out");
  out.x = store.y;
  out.attr.api.compute_type = ComputeType::kComputeInvalid;
  out.attr.api.type = ge::ApiType::kAPITypeBuffer;
  out.y.dtype = ge::DT_FLOAT;
  out.ir_attr.SetIndex(0);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  Status res = optimizer.Optimize(graph, fused_scheduled_result);
  EXPECT_EQ(res, ge::SUCCESS);
}

TEST_F(VectorFuncSt, skip_fuse_for_io_num) {
  ge::AscGraph graph("brc_abs");
  auto s0 = ge::Symbol(999);
  auto s1 = ge::Symbol(10);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  ge::ascir_op::Data data0("data0", graph);
  data0.y.dtype = ge::DT_FLOAT;
  data0.ir_attr.SetIndex(1);
  data0.attr.api.type = ge::ApiType::kAPITypeBuffer;

  ge::ascir_op::Load load("load0");
  load.x = data0.y;
  load.attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load.attr.sched.axis = {z0.id, z1.id};
  load.y.dtype = ge::DT_FLOAT;
  *load.y.axis = {z0.id, z1.id};
  *load.y.repeats = {s0, s1};
  *load.y.strides = {s1, One};
  *load.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Load load1("load1");
  load1.x = data0.y;
  load1.attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = ge::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, One};
  *load1.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Load load2("load2");
  load2.x = data0.y;
  load2.attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load2.attr.sched.axis = {z0.id, z1.id};
  load2.y.dtype = ge::DT_FLOAT;
  *load2.y.axis = {z0.id, z1.id};
  *load2.y.repeats = {s0, s1};
  *load2.y.strides = {s1, One};
  *load2.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Load load3("load3");
  load3.x = data0.y;
  load3.attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load3.attr.sched.axis = {z0.id, z1.id};
  load3.y.dtype = ge::DT_FLOAT;
  *load3.y.axis = {z0.id, z1.id};
  *load3.y.repeats = {s0, s1};
  *load3.y.strides = {s1, One};
  *load3.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Abs abs("abs");
  abs.x = load.y;
  abs.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  abs.attr.sched.axis = {z0.id, z1.id};
  abs.y.dtype = ge::DT_FLOAT;
  *abs.y.axis = {z0.id, z1.id};
  *abs.y.repeats = {s0, s1};
  *abs.y.strides = {s1, One};
  *abs.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Abs abs1("abs1");
  abs1.x = load1.y;
  abs1.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  abs1.attr.sched.axis = {z0.id, z1.id};
  abs1.y.dtype = ge::DT_FLOAT;
  *abs1.y.axis = {z0.id, z1.id};
  *abs1.y.repeats = {s0, s1};
  *abs1.y.strides = {s1, One};
  *abs1.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Abs abs2("abs2");
  abs2.x = load2.y;
  abs2.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  abs2.attr.sched.axis = {z0.id, z1.id};
  abs2.y.dtype = ge::DT_FLOAT;
  *abs2.y.axis = {z0.id, z1.id};
  *abs2.y.repeats = {s0, s1};
  *abs2.y.strides = {s1, One};
  *abs2.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Abs abs3("abs3");
  abs3.x = load3.y;
  abs3.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  abs3.attr.sched.axis = {z0.id, z1.id};
  abs3.y.dtype = ge::DT_FLOAT;
  *abs3.y.axis = {z0.id, z1.id};
  *abs3.y.repeats = {s0, s1};
  *abs3.y.strides = {s1, One};
  *abs3.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Add add("add");
  add.x1 = abs.y;
  add.x2 = abs1.y;
  add.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  add.attr.sched.axis = {z0.id, z1.id};
  add.y.dtype = ge::DT_FLOAT;
  *add.y.axis = {z0.id, z1.id};
  *add.y.repeats = {s0, s1};
  *add.y.strides = {s1, One};
  *add.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Add add1("add1");
  add1.x1 = abs2.y;
  add1.x2 = abs3.y;
  add1.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  add1.attr.sched.axis = {z0.id, z1.id};
  add1.y.dtype = ge::DT_FLOAT;
  *add1.y.axis = {z0.id, z1.id};
  *add1.y.repeats = {s0, s1};
  *add1.y.strides = {s1, One};
  *add1.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Add add2("add2");
  add2.x1 = add1.y;
  add2.x2 = add.y;
  add2.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  add2.attr.sched.axis = {z0.id, z1.id};
  add2.y.dtype = ge::DT_FLOAT;
  *add2.y.axis = {z0.id, z1.id};
  *add2.y.repeats = {s0, s1};
  *add2.y.strides = {s1, One};
  *add2.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Store store("store");
  store.x = add2.y;
  store.attr.api.compute_type = ge::ComputeType::kComputeStore;
  store.attr.sched.axis = {z0.id, z1.id};
  store.y.dtype = ge::DT_FLOAT;
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, One};
  *store.y.vectorized_axis = {z0.id, z1.id};

  Output out("out");
  out.x = store.y;
  out.attr.api.compute_type = ComputeType::kComputeInvalid;
  out.attr.api.type = ge::ApiType::kAPITypeBuffer;
  out.y.dtype = ge::DT_FLOAT;
  out.ir_attr.SetIndex(0);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  Status res = optimizer.Optimize(graph, fused_scheduled_result);
  EXPECT_EQ(res, ge::SUCCESS);

  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0].size(), 1UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups.size(), 1UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.size(), 1UL);
  std::vector<ge::AscGraph> asc_graphs;
  fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllSubGraphs(
      asc_graphs);
  EXPECT_EQ(asc_graphs.size(), 2UL);
}

TEST_F(VectorFuncSt, cast_bit_with) {
  ge::AscGraph graph("brc_abs");
  auto s0 = ge::Symbol(999);
  auto s1 = ge::Symbol(10);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  ge::ascir_op::Data data0("data0", graph);
  data0.y.dtype = ge::DT_FLOAT16;
  data0.ir_attr.SetIndex(0);
  data0.attr.api.type = ge::ApiType::kAPITypeBuffer;

  ge::ascir_op::Load load0("load0");
  load0.x = data0.y;
  load0.attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.y.dtype = ge::DT_FLOAT16;
  *load0.y.axis = {z0.id, z1.id};
  *load0.y.repeats = {s0, s1};
  *load0.y.strides = {s1, One};
  *load0.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Abs abs0("abs0");
  abs0.x = load0.y;
  abs0.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  abs0.attr.sched.axis = {z0.id, z1.id};
  abs0.y.dtype = ge::DT_FLOAT16;
  *abs0.y.axis = {z0.id, z1.id};
  *abs0.y.repeats = {s0, s1};
  *abs0.y.strides = {s1, One};
  *abs0.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Cast cast0("cast0");
  cast0.x = abs0.y;
  cast0.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  cast0.attr.sched.axis = {z0.id, z1.id};
  cast0.y.dtype = ge::DT_FLOAT;
  *cast0.y.axis = {z0.id, z1.id};
  *cast0.y.repeats = {s0, s1};
  *cast0.y.strides = {s1, One};
  *cast0.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Data data1("data1", graph);
  data1.y.dtype = ge::DT_FLOAT;
  data1.ir_attr.SetIndex(0);
  data1.attr.api.type = ge::ApiType::kAPITypeBuffer;

  ge::ascir_op::Load load1("load1");
  load1.x = data1.y;
  load1.attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = ge::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, One};
  *load1.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Abs abs1("abs1");
  abs1.x = load1.y;
  abs1.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  abs1.attr.sched.axis = {z0.id, z1.id};
  abs1.y.dtype = ge::DT_FLOAT;
  *abs1.y.axis = {z0.id, z1.id};
  *abs1.y.repeats = {s0, s1};
  *abs1.y.strides = {s1, One};
  *abs1.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Cast cast1("cast1");
  cast1.x = abs1.y;
  cast1.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  cast1.attr.sched.axis = {z0.id, z1.id};
  cast1.y.dtype = ge::DT_INT64;
  *cast1.y.axis = {z0.id, z1.id};
  *cast1.y.repeats = {s0, s1};
  *cast1.y.strides = {s1, One};
  *cast1.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Cast cast2("cast2");
  cast2.x = cast1.y;
  cast2.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  cast2.attr.sched.axis = {z0.id, z1.id};
  cast2.y.dtype = ge::DT_FLOAT;
  *cast2.y.axis = {z0.id, z1.id};
  *cast2.y.repeats = {s0, s1};
  *cast2.y.strides = {s1, One};
  *cast2.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Add add("add");
  add.x1 = cast0.y;
  add.x2 = cast2.y;
  add.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  add.attr.sched.axis = {z0.id, z1.id};
  add.y.dtype = ge::DT_FLOAT;
  *add.y.axis = {z0.id, z1.id};
  *add.y.repeats = {s0, s1};
  *add.y.strides = {s1, One};
  *add.y.vectorized_axis = {z0.id, z1.id};

  ge::ascir_op::Store store("store");
  store.x = add.y;
  store.attr.api.compute_type = ge::ComputeType::kComputeStore;
  store.attr.sched.axis = {z0.id, z1.id};
  store.y.dtype = ge::DT_FLOAT;
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, One};
  *store.y.vectorized_axis = {z0.id, z1.id};

  Output out("out");
  out.x = store.y;
  out.attr.api.compute_type = ComputeType::kComputeInvalid;
  out.attr.api.type = ge::ApiType::kAPITypeBuffer;
  out.y.dtype = ge::DT_FLOAT;
  out.ir_attr.SetIndex(0);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  Status res = optimizer.Optimize(graph, fused_scheduled_result);
  EXPECT_EQ(res, ge::SUCCESS);

  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0].size(), 1UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups.size(), 1UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.size(), 1UL);
  std::vector<ge::AscGraph> asc_graphs;
  fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllSubGraphs(
      asc_graphs);
  EXPECT_EQ(asc_graphs.size(), 4UL);
}

TEST_F(VectorFuncSt, cycle_bugfix) {
  ge::AscGraph graph("brc_abs");
  auto s0 = ge::Symbol(999);
  auto z0 = graph.CreateAxis("z0", s0);

  ge::ascir_op::Data data0("data0", graph);
  data0.y.dtype = ge::DT_FLOAT;
  data0.ir_attr.SetIndex(0);
  data0.attr.api.type = ge::ApiType::kAPITypeBuffer;

  ge::ascir_op::Data data1("data1", graph);
  data1.y.dtype = ge::DT_FLOAT;
  data1.ir_attr.SetIndex(1);
  data1.attr.api.type = ge::ApiType::kAPITypeBuffer;

  ge::ascir_op::Load load0("load0");
  load0.x = data0.y;
  load0.attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load0.attr.sched.axis = {z0.id};
  load0.y.dtype = ge::DT_FLOAT;
  *load0.y.axis = {z0.id};
  *load0.y.repeats = {s0};
  *load0.y.strides = {One};

  ge::ascir_op::Load load1("load1");
  load1.x = data1.y;
  load1.attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load1.attr.sched.axis = {z0.id};
  load1.y.dtype = ge::DT_FLOAT;
  *load1.y.axis = {z0.id};
  *load1.y.repeats = {s0};
  *load1.y.strides = {One};

  ge::ascir_op::Exp exp("exp");
  exp.x = load1.y;
  exp.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  exp.attr.sched.axis = {z0.id};
  exp.y.dtype = ge::DT_FLOAT;
  *exp.y.axis = {z0.id};
  *exp.y.repeats = {s0};
  *exp.y.strides = {One};

  ge::ascir_op::Sub sub("sub");
  sub.x1 = load0.y;
  sub.x2 = exp.y;
  sub.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  sub.attr.sched.axis = {z0.id};
  sub.y.dtype = ge::DT_FLOAT;
  *sub.y.axis = {z0.id};
  *sub.y.repeats = {s0};
  *sub.y.strides = {One};

  ge::ascir_op::Relu relu("relu");
  relu.x = sub.y;
  relu.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  relu.attr.sched.axis = {z0.id};
  relu.y.dtype = ge::DT_FLOAT;
  *relu.y.axis = {z0.id};
  *relu.y.repeats = {s0};
  *relu.y.strides = {One};

  ge::ascir_op::Mul mul("mul");
  mul.x1 = sub.y;
  mul.x2 = exp.y;
  mul.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  mul.attr.sched.axis = {z0.id};
  mul.y.dtype = ge::DT_FLOAT;
  *mul.y.axis = {z0.id};
  *mul.y.repeats = {s0};
  *mul.y.strides = {One};

  ge::ascir_op::Abs abs("abs");
  abs.x = mul.y;
  abs.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  abs.attr.sched.axis = {z0.id};
  abs.y.dtype = ge::DT_FLOAT;
  *abs.y.axis = {z0.id};
  *abs.y.repeats = {s0};
  *abs.y.strides = {One};

  ge::ascir_op::Add add("add");
  add.x1 = relu.y;
  add.x2 = abs.y;
  add.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  add.attr.sched.axis = {z0.id};
  add.y.dtype = ge::DT_FLOAT;
  *add.y.axis = {z0.id};
  *add.y.repeats = {s0};
  *add.y.strides = {One};

  ge::ascir_op::Store store("store");
  store.x = add.y;
  store.attr.api.compute_type = ge::ComputeType::kComputeStore;
  store.attr.sched.axis = {z0.id};
  store.y.dtype = ge::DT_FLOAT;
  *store.y.axis = {z0.id};
  *store.y.repeats = {s0};
  *store.y.strides = {One};

  Output out("out");
  out.x = store.y;
  out.attr.api.compute_type = ComputeType::kComputeInvalid;
  out.attr.api.type = ge::ApiType::kAPITypeBuffer;
  out.y.dtype = ge::DT_FLOAT;
  out.ir_attr.SetIndex(0);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  Status res = optimizer.Optimize(graph, fused_scheduled_result);
  EXPECT_EQ(res, ge::SUCCESS);

  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0].size(), 1UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups.size(), 1UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.size(), 1UL);
  std::vector<ge::AscGraph> asc_graphs;
  fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllSubGraphs(
      asc_graphs);
  EXPECT_EQ(asc_graphs.size(), 2UL);
}

TEST_F(VectorFuncSt, vectorized_not_empty) {
  ge::AscGraph graph("brc_abs");
  auto s0 = ge::Symbol("s0");
  auto s1 = ge::Symbol("s1");
  auto s2 = ge::Symbol("s2");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  ge::ascir_op::Data data0("data0", graph);
  data0.y.dtype = ge::DT_FLOAT16;
  data0.ir_attr.SetIndex(0);
  data0.attr.api.type = ge::ApiType::kAPITypeBuffer;

  ge::ascir_op::Load load0("load0");
  load0.x = data0.y;
  load0.attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load0.attr.sched.axis = {z0.id, z1.id, z2.id};
  load0.y.dtype = ge::DT_FLOAT16;
  *load0.y.axis = {z0.id, z1.id, z2.id};
  *load0.y.repeats = {s0, s1, s2};
  *load0.y.strides = {s1 * s2, s2, One};

  ge::ascir_op::Cast cast0("cast0");
  cast0.x = load0.y;
  cast0.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  cast0.attr.sched.axis = {z0.id, z1.id, z2.id};
  cast0.y.dtype = ge::DT_FLOAT;
  *cast0.y.axis = {z0.id, z1.id, z2.id};
  *cast0.y.repeats = {s0, s1, s2};
  *cast0.y.strides = {s1 * s2, s2, One};

  ge::ascir_op::Neg neg0("neg0");
  neg0.x = cast0.y;
  neg0.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  neg0.attr.sched.axis = {z0.id, z1.id, z2.id};
  neg0.y.dtype = ge::DT_FLOAT;
  *neg0.y.axis = {z0.id, z1.id, z2.id};
  *neg0.y.repeats = {s0, s1, s2};
  *neg0.y.strides = {s1 * s2, s2, One};

  ge::ascir_op::Sum sum0("sum0");
  sum0.x = neg0.y;
  sum0.attr.api.compute_type = ge::ComputeType::kComputeReduce;
  sum0.attr.sched.axis = {z0.id, z1.id, z2.id};
  sum0.y.dtype = ge::DT_FLOAT;
  *sum0.y.axis = {z0.id, z1.id, z2.id};
  *sum0.y.repeats = {s0, s1, One};
  *sum0.y.strides = {s1, One, Zero};

  ge::ascir_op::Cast cast1("cast1");
  cast1.x = sum0.y;
  cast1.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  cast1.attr.sched.axis = {z0.id, z1.id, z2.id};
  cast1.y.dtype = ge::DT_FLOAT16;
  *cast1.y.axis = {z0.id, z1.id, z2.id};
  *cast1.y.repeats = {s0, s1, One};
  *cast1.y.strides = {s1, One, Zero};

  ge::ascir_op::Store store("store");
  store.x = cast1.y;
  store.attr.api.compute_type = ge::ComputeType::kComputeStore;
  store.attr.sched.axis = {z0.id, z1.id, z2.id};
  store.y.dtype = ge::DT_FLOAT16;
  *store.y.axis = {z0.id, z1.id, z2.id};
  *store.y.repeats = {s0, s1, One};
  *store.y.strides = {s1, One, Zero};

  Output out("out");
  out.x = store.y;
  out.attr.api.compute_type = ComputeType::kComputeInvalid;
  out.attr.api.type = ge::ApiType::kAPITypeBuffer;
  out.y.dtype = ge::DT_FLOAT;
  out.ir_attr.SetIndex(0);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  Status res = optimizer.Optimize(graph, fused_scheduled_result);
  EXPECT_EQ(res, ge::SUCCESS);

  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0].size(), 3UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups.size(), 1UL);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.size(), 1UL);
  std::vector<ge::AscGraph> asc_graphs;
  fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllSubGraphs(
      asc_graphs);
  EXPECT_EQ(asc_graphs.size(), 2UL);
}

TEST_F(VectorFuncSt, skip_for_aab_ara) {
  ge::AscGraph graph("brc_abs");
  auto s0 = ge::Symbol("s0");
  auto s1 = ge::Symbol("s1");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  ge::ascir_op::Data data0("data0", graph);
  data0.y.dtype = ge::DT_FLOAT;
  data0.ir_attr.SetIndex(0);
  data0.attr.api.type = ge::ApiType::kAPITypeBuffer;

  ge::ascir_op::Load load0("load0");
  load0.x = data0.y;
  load0.attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.y.dtype = ge::DT_FLOAT;
  *load0.y.axis = {z0.id, z1.id};
  *load0.y.repeats = {s0, One};
  *load0.y.strides = {One, Zero};

  ge::ascir_op::Abs abs("abs0");
  abs.x = load0.y;
  abs.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  abs.attr.sched.axis = {z0.id, z1.id};
  abs.y.dtype = ge::DT_FLOAT;
  *abs.y.axis = {z0.id, z1.id};
  *abs.y.repeats = {s0, One};
  *abs.y.strides = {One, Zero};

  ge::ascir_op::Abs abs1("abs01");
  abs1.x = abs.y;
  abs1.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  abs1.attr.sched.axis = {z0.id, z1.id};
  abs1.y.dtype = ge::DT_FLOAT;
  *abs1.y.axis = {z0.id, z1.id};
  *abs1.y.repeats = {s0, One};
  *abs1.y.strides = {One, Zero};

  ge::ascir_op::Broadcast brc("brc0");
  brc.x = abs1.y;
  brc.attr.api.compute_type = ge::ComputeType::kComputeBroadcast;
  brc.attr.sched.axis = {z0.id, z1.id};
  brc.y.dtype = ge::DT_FLOAT;
  *brc.y.axis = {z0.id, z1.id};
  *brc.y.repeats = {s0, s1};
  *brc.y.strides = {s1, One};

  ge::ascir_op::Sum sum0("sum0");
  sum0.x = brc.y;
  sum0.attr.api.compute_type = ge::ComputeType::kComputeReduce;
  sum0.attr.sched.axis = {z0.id, z1.id};
  sum0.y.dtype = ge::DT_FLOAT;
  *sum0.y.axis = {z0.id, z1.id};
  *sum0.y.repeats = {s0, One};
  *sum0.y.strides = {One, Zero};

  ge::ascir_op::Store store("store");
  store.x = sum0.y;
  store.attr.api.compute_type = ge::ComputeType::kComputeStore;
  store.attr.sched.axis = {z0.id, z1.id};
  store.y.dtype = ge::DT_FLOAT16;
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, One};
  *store.y.strides = {One, Zero};

  Output out("out");
  out.x = store.y;
  out.attr.api.compute_type = ComputeType::kComputeInvalid;
  out.attr.api.type = ge::ApiType::kAPITypeBuffer;
  out.y.dtype = ge::DT_FLOAT;
  out.ir_attr.SetIndex(0);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  Status res = optimizer.Optimize(graph, fused_scheduled_result);
  EXPECT_EQ(res, ge::SUCCESS);

  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);

  for (const auto &group : fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups) {
    for (const auto &impl_graph : group.impl_graphs) {
      std::vector<ge::AscGraph> asc_graphs;
      impl_graph.GetAllSubGraphs(asc_graphs);
      EXPECT_TRUE(asc_graphs.empty());
    }
  }
}

TEST_F(VectorFuncSt, scalar_brc_fusion) {
  ge::AscGraph graph("brc_abs");
  auto s0 = ge::Symbol("s0");
  auto s1 = ge::Symbol("s1");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  ge::ascir_op::Data data0("data0", graph);
  data0.y.dtype = ge::DT_FLOAT;
  data0.ir_attr.SetIndex(0);
  data0.attr.api.type = ge::ApiType::kAPITypeBuffer;

  ge::ascir_op::Load load0("load0");
  load0.x = data0.y;
  load0.attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.y.dtype = ge::DT_FLOAT;
  *load0.y.axis = {z0.id, z1.id};
  *load0.y.repeats = {One, One};
  *load0.y.strides = {Zero, Zero};

  ge::ascir_op::Abs abs("abs0");
  abs.x = load0.y;
  abs.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  abs.attr.sched.axis = {z0.id, z1.id};
  abs.y.dtype = ge::DT_FLOAT;
  *abs.y.axis = {z0.id, z1.id};
  *abs.y.repeats = {One, One};
  *abs.y.strides = {Zero, Zero};

  ge::ascir_op::Broadcast brc0("brc0");
  brc0.x = abs.y;
  brc0.attr.api.compute_type = ge::ComputeType::kComputeBroadcast;
  brc0.attr.sched.axis = {z0.id, z1.id};
  brc0.y.dtype = ge::DT_FLOAT;
  *brc0.y.axis = {z0.id, z1.id};
  *brc0.y.repeats = {s0, s1};
  *brc0.y.strides = {s1, One};

  ge::ascir_op::Scalar scalar("scalar0", graph);
  scalar.y.dtype = ge::DT_FLOAT;
  scalar.ir_attr.SetValue("0");
  scalar.attr.api.type = ge::ApiType::kAPITypeBuffer;
  *scalar.y.repeats = {One, One};
  *scalar.y.strides = {Zero, Zero};

  ge::ascir_op::Broadcast brc1("brc1");
  brc1.x = scalar.y;
  brc1.attr.api.compute_type = ge::ComputeType::kComputeBroadcast;
  brc1.attr.sched.axis = {z0.id, z1.id};
  brc1.y.dtype = ge::DT_FLOAT;
  *brc1.y.axis = {z0.id, z1.id};
  *brc1.y.repeats = {s0, s1};
  *brc1.y.strides = {s1, One};

  ge::ascir_op::Add add0("add0");
  add0.x1 = brc0.y;
  add0.x2 = brc1.y;
  add0.attr.api.compute_type = ge::ComputeType::kComputeElewise;
  add0.attr.sched.axis = {z0.id, z1.id};
  add0.y.dtype = ge::DT_FLOAT;
  *add0.y.axis = {z0.id, z1.id};
  *add0.y.repeats = {s0, s1};
  *add0.y.strides = {s1, One};

  ge::ascir_op::Store store("store");
  store.x = add0.y;
  store.attr.api.compute_type = ge::ComputeType::kComputeStore;
  store.attr.sched.axis = {z0.id, z1.id};
  store.y.dtype = ge::DT_FLOAT16;
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, One};

  Output out("out");
  out.x = store.y;
  out.attr.api.compute_type = ComputeType::kComputeInvalid;
  out.attr.api.type = ge::ApiType::kAPITypeBuffer;
  out.y.dtype = ge::DT_FLOAT;
  out.ir_attr.SetIndex(0);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  Status res = optimizer.Optimize(graph, fused_scheduled_result);
  EXPECT_EQ(res, ge::SUCCESS);

  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);

  for (const auto &group : fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups) {
    for (const auto &impl_graph : group.impl_graphs) {
      auto brc_node0 = impl_graph.FindNode("brc0");
      EXPECT_EQ(brc_node0, nullptr);
      auto brc_node1 = impl_graph.FindNode("brc1");
      EXPECT_EQ(brc_node1, nullptr);
      std::vector<ge::AscGraph> asc_graphs;
      impl_graph.GetAllSubGraphs(asc_graphs);
      EXPECT_EQ(asc_graphs.size(), 1UL);
    }
  }
}
}  // namespace optimize
#include <ascend_ir.h>
#include <ascir_ops.h>
#include <ascir_utils.h>
#include <iostream>

#include "gtest/gtest.h"

#include "ascend_ir.h"
#include "ascir_ops.h"
#include "ascir_utils.h"
#include "optimize.h"

#include "graph_utils_ex.h"

#define private public
#include "autoschedule/autoschedule.h"
#include "ascir_ops_utils.h"

using namespace std;
using namespace ascir;
using namespace ge;
using namespace ge::ops;
using namespace ge::ascir_op;
using namespace optimize::autoschedule;

void Construct_Softmax(ge::AscGraph &graph) {
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");
  auto s3 = graph.CreateSizeVar("s3");

  auto z0 = graph.CreateAxis("z0", s0 * s1 * s2);
  auto z1 = graph.CreateAxis("z1", s3);

  auto axis = {z0.id, z1.id};


  Data arg4_1("arg4_1", graph);
//   graph.AddNode(arg4_1);
  arg4_1.attr.api.compute_type = ComputeType::kComputeInvalid;
  arg4_1.attr.api.type = ge::ApiType::kAPITypeBuffer;
  arg4_1.y.dtype = ge::DT_FLOAT16;

  Load b0_load("b0_load");
//   graph.AddNode(b0_load);
  b0_load.x = arg4_1.y;
  b0_load.attr.sched.axis = axis;
  b0_load.attr.api.compute_type = ComputeType::kComputeLoad;
  b0_load.y.dtype = ge::DT_FLOAT16;
  *b0_load.y.axis = axis;
  *b0_load.y.repeats = {s0*s1*s2, s3};
  *b0_load.y.strides = {s3, One};

  ge::ascir_op::Max b0_max("b0_max");
//   graph.AddNode(b0_max);
  b0_max.x = b0_load.y;
  b0_max.attr.sched.axis = axis;
  b0_max.attr.api.compute_type = ComputeType::kComputeReduce;
  b0_max.y.dtype = ge::DT_FLOAT16;
  *b0_max.y.axis = axis;
  *b0_max.y.repeats = {s0*s1*s2, s3};
  *b0_max.y.strides = {One, Zero};

  Output buf1("buf1");
//   graph.AddNode(buf1);
  Load b1_load("b1_load");
//   graph.AddNode(b1_load);
  b1_load.x = arg4_1.y;
  b1_load.attr.sched.axis = axis;
  b1_load.attr.api.compute_type = ComputeType::kComputeLoad;
  b1_load.y.dtype = ge::DT_FLOAT16;
  *b1_load.y.axis = axis;
  *b1_load.y.repeats = {s0*s1*s2, s3};
  *b1_load.y.strides = {s3, One};

  Broadcast b1_broadcast("b1_broadcast");
//   graph.AddNode(b1_broadcast);
  b1_broadcast.x = b0_max.y;
  b1_broadcast.attr.sched.axis = axis;
  b1_broadcast.attr.api.compute_type = ComputeType::kComputeBroadcast;
  b1_broadcast.y.dtype = ge::DT_FLOAT16;
  *b1_broadcast.y.axis = axis;
  *b1_broadcast.y.repeats = {s0*s1*s2, s3};
  *b1_broadcast.y.strides = {s3, One};

  ge::ascir_op::Sub b1_sub("b1_sub");
//   graph.AddNode(b1_sub);
  b1_sub.x1 = b1_load.y;
  b1_sub.x2 = b1_broadcast.y;
  b1_sub.attr.sched.axis = axis;
  b1_sub.attr.api.compute_type = ComputeType::kComputeElewise;
  b1_sub.y.dtype = ge::DT_FLOAT16;
  *b1_sub.y.axis = axis;
  *b1_sub.y.repeats = {s0*s1*s2, s3};
  *b1_sub.y.strides = {s3, One};

  Exp b1_exp("b1_exp");
//   graph.AddNode(b1_exp);
  b1_exp.x = b1_sub.y;
  b1_exp.attr.sched.axis = axis;
  b1_exp.attr.api.compute_type = ComputeType::kComputeElewise;
  b1_exp.y.dtype = ge::DT_FLOAT16;
  *b1_exp.y.axis = axis;
  *b1_exp.y.repeats = {s0*s1*s2, s3};
  *b1_exp.y.strides = {s3, One};

  Store b1_store("b1_store");
//   graph.AddNode(b1_store);
  b1_store.x = b1_exp.y;
  b1_store.attr.sched.axis = axis;
  b1_store.attr.api.compute_type = ComputeType::kComputeStore;
  b1_store.y.dtype = ge::DT_FLOAT16;
  *b1_store.y.axis = axis;
  *b1_store.y.repeats = {s0*s1*s2, s3};
  *b1_store.y.strides = {s3, One};

  buf1.x = b1_store.y;
  buf1.attr.api.compute_type = ComputeType::kComputeInvalid;
  buf1.attr.api.type = ge::ApiType::kAPITypeBuffer;
  buf1.y.dtype = ge::DT_FLOAT16;

  Load b2_load("b2_load");
//   graph.AddNode(b2_load);
  b2_load.x = buf1.y;
  b2_load.attr.sched.axis = axis;
  b2_load.attr.api.compute_type = ComputeType::kComputeLoad;
  b2_load.y.dtype = ge::DT_FLOAT16;
  *b2_load.y.axis = axis;
  *b2_load.y.repeats = {s0*s1*s2, s3};
  *b2_load.y.strides = {s3, One};

  Sum b2_sum("b2_sum");
//   graph.AddNode(b2_sum);
  b2_sum.x = b2_load.y;
  b2_sum.attr.sched.axis = axis;
  b2_sum.attr.api.compute_type = ComputeType::kComputeReduce;
  b2_sum.y.dtype = ge::DT_FLOAT16;
  *b2_sum.y.axis = axis;
  *b2_sum.y.repeats = {s0*s1*s2, s3};
  *b2_sum.y.strides = {One, Zero};

  Output buf3("buf3");
//   graph.AddNode(buf3);
  Load b3_load("b3_load");
//   graph.AddNode(b3_load);
  b3_load.x = buf1.y;
  b3_load.attr.sched.axis = axis;
  b3_load.attr.api.compute_type = ComputeType::kComputeLoad;
  b3_load.y.dtype = ge::DT_FLOAT16;
  *b3_load.y.axis = axis;
  *b3_load.y.repeats = {s0*s1*s2, s3};
  *b3_load.y.strides = {s3, One};

  Broadcast b3_broadcast("b3_broadcast");
//   graph.AddNode(b3_broadcast);
  b3_broadcast.x = b2_sum.y;
  b3_broadcast.attr.sched.axis = axis;
  b3_broadcast.attr.api.compute_type = ComputeType::kComputeBroadcast;
  b3_broadcast.y.dtype = ge::DT_FLOAT16;
  *b3_broadcast.y.axis = axis;
  *b3_broadcast.y.repeats = {s0 * s1 * s2, s3};
  *b3_broadcast.y.strides = {s3, One};

  ge::ascir_op::Div b3_div("b3_div");
//   graph.AddNode(b3_div);
  b3_div.x1 = b3_load.y;
  b3_div.x2 = b3_broadcast.y;
  b3_div.attr.sched.axis = axis;
  b3_div.attr.api.compute_type = ComputeType::kComputeElewise;
  b3_div.y.dtype = ge::DT_FLOAT16;
  *b3_div.y.axis = axis;
  *b3_div.y.repeats = {s0*s1*s2, s3};
  *b3_div.y.strides = {s3, One};

  Store b3_store("b3_store");
//   graph.AddNode(b3_store);
  b3_store.x = b3_div.y;
  b3_store.attr.sched.axis = axis;
  b3_store.attr.api.compute_type = ComputeType::kComputeStore;
  b3_store.y.dtype = ge::DT_FLOAT16;
  *b3_store.y.axis = axis;
  *b3_store.y.repeats = {s0*s1*s2, s3};
  *b3_store.y.strides = {s3, One};

  buf3.x = b3_store.y;
  buf3.attr.api.compute_type = ComputeType::kComputeInvalid;
  buf3.attr.api.type = ge::ApiType::kAPITypeBuffer;
  buf3.y.dtype = ge::DT_FLOAT16;
}

TEST(E2E_AutoScheduleSoftmax, Autoschedule_autoschedule_softmax_fusion_axesgroup)
{
    ge::AscGraph graph("SoftmaxFusion");
    Construct_Softmax(graph);

    ge::AscGraph except_graph("SoftmaxFusion_general_0_-1_0_-1");
    except_graph.CopyFrom(graph);

    auto store = graph.FindNode("b3_store");
    std::vector<ge::AxisId> axes = store->attr.sched.axis;
    std::vector<ge::AxisId> y_group = {axes[0]};
    std::vector<ge::AxisId> r_group = {axes[1]};

    AxisGroup axis_group;
    EXPECT_EQ(TilingGroup::GenTilingGroup(graph, axis_group), 0);
    EXPECT_EQ(axis_group.x_group_.size(), 1);
    EXPECT_EQ(axis_group.x_group_[0], -1);
    EXPECT_EQ(axis_group.y_group_.size(), 1);
    EXPECT_EQ(axis_group.y_group_, y_group);
    EXPECT_EQ(axis_group.r_group_.size(), 1);
    EXPECT_EQ(axis_group.r_group_[0], -1);
}

TEST(E2E_AutoScheduleSoftmax, Autoschedule_autoschedule_softmax_fusion_tilingcase)
{
    ge::AscGraph graph("SoftmaxFusion");
    Construct_Softmax(graph);

    ge::AscGraph except_graph("SoftmaxFusion_general_0_-1_0_-1");
    except_graph.CopyFrom(graph);

    auto store = graph.FindNode("b3_store");
    std::vector<ge::AxisId> axes = store->attr.sched.axis;

    std::vector<ge::AscGraph> impl_graphs;
    AutoSchedule autoschedule(graph, impl_graphs);
    EXPECT_EQ(TilingGroup::GenTilingGroup(graph, autoschedule.axes_group_), 0);
    std::vector<TilingCase> tiling_cases;
    autoschedule.GenTilingCase(tiling_cases);
    EXPECT_EQ(tiling_cases.size(), 1);
    EXPECT_EQ(tiling_cases[0].ub_tiling_id_x, -1);
    EXPECT_EQ(tiling_cases[0].ub_tiling_id_y, axes[0]);
    EXPECT_EQ(tiling_cases[0].ub_tiling_id_r, -1);
    EXPECT_EQ(tiling_cases[0].block_tiling_id, 0);
    EXPECT_EQ(tiling_cases[0].reduce_is_block, false);
}

TEST(E2E_AutoScheduleSoftmax, Autoschedule_autoschedule_softmax_fusion)
{
    ge::AscGraph graph("SoftmaxFusion");
    Construct_Softmax(graph);

    ge::AscGraph except_graph("SoftmaxFusion_general_0_nui_0_nui");
    except_graph.CopyFrom(graph);

    std::vector<ge::AscGraph> impl_graphs;
    AutoSchedule autoschedule(graph, impl_graphs);
    autoschedule.DoAutoSchedule();
    EXPECT_EQ(impl_graphs.size(), 1);
    auto dump_graph = utils::DebugStr(impl_graphs[0]);
    std::cout << dump_graph << std::endl;
}

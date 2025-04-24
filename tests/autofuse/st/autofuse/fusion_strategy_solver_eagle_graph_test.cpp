
/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include <chrono>
#include <gtest/gtest.h>

#include "graph/ascendc_ir/ascendc_ir_core/ascendc_ir.h"
#include "graph/attribute_group/attr_group_symbolic_desc.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/debug/ge_op_types.h"
#include "all_ops_cpp.h"
#include "compliant_op_desc_builder.h"
#include "esb_graph.h"
#include "graph/utils/graph_utils_ex.h"

#include "lowering/loop_api.h"
#include "lowering/lowerings.h"
#include "utils/autofuse_attrs.h"
#include "lowering/asc_ir_lowerer.h"
#include "can_fuse/fusion_strategy_solver.h"
#include "can_fuse/backend/fusion_decider_registry.h"
#include "can_fuse/backend/asc_backend_fusion_decider.h"

using namespace std;
using namespace testing;

namespace ge {
namespace {
}  // namespace

class FusionStrategySolverST : public testing::Test {
 public:
 protected:
  void SetUp() override {
    es_graph_ = std::unique_ptr<es::Graph>(new es::Graph("graph"));
  }
  void TearDown() override {}
  std::unique_ptr<es::Graph> es_graph_;
};

TEST_F(FusionStrategySolverST, ReduceAndConcatCanNotfuse) {
  [this]() {
    auto data0 = es_graph_->CreateInput(0, "data0", nullptr);
    data0.SetSymbolShape({"s0", "s1", "s2"});
    auto abs = es::Abs(data0);
    abs.SetSymbolShape({"s0", "s1", "s2"});
    auto exp = es::Exp(abs);
    exp.SetSymbolShape({"s0", "s1", "s2"});
    auto concat = es::ConcatD({abs}, 0);
    concat.SetSymbolShape({"s0", "s1", "s2"});
    auto sum = es::ReduceSumD(concat, {1}, true);
    sum.SetSymbolShape({"s0", "1", "s2"});
    auto abs1 = es::Abs(sum);
    abs1.SetSymbolShape({"s0", "1", "s2"});
    es_graph_->SetOutput(abs1, 0);
    es_graph_->SetOutput(exp, 1);
  }();

  auto graph = es_graph_->Build();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);

  ge::AscIrLowerer lowerer;
  ASSERT_EQ(lowerer.Lowering(cg), GRAPH_SUCCESS);
  FusionStrategySolver fusion_strategy_solver;
  FusionDeciderRegistry::Instance().Register(std::unique_ptr<FusionDecider>(new AscBackendFusionDecider()));
  EXPECT_EQ(fusion_strategy_solver.Fuse(cg), SUCCESS);
  ASSERT_EQ(lowerer.Lifting(cg), GRAPH_SUCCESS);
  ASSERT_EQ(cg->GetAllNodesSize(), 4U);
}


/*      data
 *        |
 *       abs
 *      /   \
 *  concat-->abs
 *     \     /
 *      netout
 */
TEST_F(FusionStrategySolverST, AbsAndConcatCanfuse) {
  [this]() {
    auto data0 = es_graph_->CreateInput(0, "data0", nullptr);
    data0.SetSymbolShape({"s0", "s1", "s2"});
    auto abs = es::Abs(data0);
    abs.SetSymbolShape({"s0", "s1", "s2"});
    auto concat = es::ConcatD({abs}, 0);
    concat.SetSymbolShape({"s0", "s1", "s2"});
    auto abs1 = es::Abs(abs);
    abs1.SetSymbolShape({"s0", "s1", "s2"});
    es_graph_->SetOutput(abs1, 0);
    es_graph_->SetOutput(concat, 1);
  }();

  auto graph = es_graph_->Build();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  GraphUtils::AddEdge(cg->FindNode("ConcatD_1")->GetOutControlAnchor(), cg->FindNode("Abs_2")->GetInControlAnchor());
  ge::AscIrLowerer lowerer;
  ASSERT_EQ(lowerer.Lowering(cg), GRAPH_SUCCESS);
  FusionStrategySolver fusion_strategy_solver;
  FusionDeciderRegistry::Instance().Register(std::unique_ptr<FusionDecider>(new AscBackendFusionDecider()));
  EXPECT_EQ(fusion_strategy_solver.Fuse(cg), SUCCESS);
  ASSERT_EQ(lowerer.Lifting(cg), GRAPH_SUCCESS);
  ASSERT_EQ(cg->GetAllNodesSize(), 3U);
}

TEST_F(FusionStrategySolverST, AbsAndSliceNotCanfuse) {
  [this]() {
    auto data0 = es_graph_->CreateInput(0, "data0", nullptr);
    data0.SetSymbolShape({"s0", "s1", "s2"});
    auto abs = es::Abs(data0);
    abs.SetSymbolShape({"s0", "s1", "s2"});
    const std::vector<int64_t> begin = {0, 0, 1};
    const std::vector<int64_t> end = {10, 10, 10};
    const std::vector<int64_t> strides = {1, 1, 1};
    auto slice = es::StridedSliceD(abs, begin, end, strides);
    slice.SetSymbolShape({"o0", "o1", "o2"});
    auto abs1 = es::Abs(slice);
    abs1.SetSymbolShape({"o0", "o1", "o2"});
    es_graph_->SetOutput(abs1, 0);
  }();

  auto graph = es_graph_->Build();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ge::AscIrLowerer lowerer;
  ASSERT_EQ(lowerer.Lowering(cg), GRAPH_SUCCESS);
  FusionStrategySolver fusion_strategy_solver;
  FusionDeciderRegistry::Instance().Register(std::unique_ptr<FusionDecider>(new AscBackendFusionDecider()));
  EXPECT_EQ(fusion_strategy_solver.Fuse(cg), SUCCESS);
  ASSERT_EQ(lowerer.Lifting(cg), GRAPH_SUCCESS);
  ASSERT_EQ(cg->GetAllNodesSize(), 4U);
}

TEST_F(FusionStrategySolverST, SliceAndSliceCanfuse) {
  [this]() {
    auto data0 = es_graph_->CreateInput(0, "data0", nullptr);
    data0.SetSymbolShape({"s0", "s1", "s2"});
    const std::vector<int64_t> begin1 = {0, 0, 1};
    const std::vector<int64_t> end1 = {64, 32, 33};
    const std::vector<int64_t> strides1 = {1, 1, 1};
    auto slice1 = es::StridedSliceD(data0, begin1, end1, strides1);
    slice1.SetSymbolShape({"s0", "s1 - 1", "s2 - 1"});

    const std::vector<int64_t> begin2 = {0, 1, 0};
    const std::vector<int64_t> end2 = {64, 17, 32};
    const std::vector<int64_t> strides2 = {1, 1, 1};
    auto slice2 = es::StridedSliceD(slice1, begin2, end2, strides2);
    slice2.SetSymbolShape({"s0", "s1 - 2", "s2 - 2"});
    es_graph_->SetOutput(slice2, 0);
  }();

  dlog_setlevel(0, 0, 0);
  auto graph = es_graph_->Build();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ge::AscIrLowerer lowerer;
  ASSERT_EQ(lowerer.Lowering(cg), GRAPH_SUCCESS);
  FusionStrategySolver fusion_strategy_solver;
  FusionDeciderRegistry::Instance().Register(std::unique_ptr<FusionDecider>(new AscBackendFusionDecider()));
  EXPECT_EQ(fusion_strategy_solver.Fuse(cg), SUCCESS);
  ASSERT_EQ(lowerer.Lifting(cg), GRAPH_SUCCESS);
  ASSERT_EQ(cg->GetAllNodesSize(), 3U);
  dlog_setlevel(0, 3, 0);
}
}  // namespace ge

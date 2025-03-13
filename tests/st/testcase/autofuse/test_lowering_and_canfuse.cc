
/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include <gtest/gtest.h>

#include "graph/attribute_group/attr_group_symbolic_desc.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/debug/ge_op_types.h"
#include "eager_style_graph_builder/all_ops_cpp.h"
#include "eager_style_graph_builder/compliant_op_desc_builder.h"
#include "eager_style_graph_builder/esb_graph.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/node_adapter.h"

#include "compiler/graph/optimize/autofuse/lowering/loop_api.h"
#include "compiler/graph/optimize/autofuse/lowering/asc_ir_lowerer.h"
#include "graph/optimize/autofuse/can_fuse/fusion_strategy_solver.h"
#include "graph/optimize/autofuse/can_fuse/backend/fusion_decider_registry.h"
#include "graph/optimize/autofuse/can_fuse/backend/asc_backend_fusion_decider.h"
#include "compiler/graph/optimize/autofuse/utils/auto_fuse_config.h"

using namespace std;
using namespace testing;

namespace ge {

class LoweringAndCanfuseST : public testing::Test {
  public:
  protected:
    void SetUp() override {
      AutoFuseConfig::MutableConfig().GetMutableFusionStrategySolver().max_fusion_size = 64U;
      es_graph_ = std::unique_ptr<es::Graph>(new es::Graph("graph"));
    }
    void TearDown() override {}
    std::unique_ptr<es::Graph> es_graph_;
};

TEST_F(LoweringAndCanfuseST, EleAndEleLoweringCanfuse) {
  [this]() {
     auto data0 = es_graph_->CreateInput(0, "data0", nullptr);
     data0.SetSymbolShape({"s0", "s1", "s2"});
     auto abs = es::Abs(data0);
     abs.SetSymbolShape({"s0", "s1", "s2"});
     auto exp = es::Exp(abs);
     exp.SetSymbolShape({"s0", "s1", "s2"});
     auto relu = es::Relu(abs);
     relu.SetSymbolShape({"s0", "s1", "s2"});
     auto abs1 = es::Abs(relu);
     abs1.SetSymbolShape({"s0", "s1", "s2"});
     es_graph_->SetOutput(abs1, 0);
     es_graph_->SetOutput(exp, 1);
  }();

  auto graph = es_graph_->Build();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  for (auto &node : graph->GetAllNodes()) {
    NodePtr ori_node = NodeAdapter::GNode2Node(node);
    std::string type = ori_node->GetType();
    std::vector<string> origin_op_types = {ori_node->GetType()};
    std::vector<string> origin_op_names = {ori_node->GetName()};
    ge::AttrUtils::SetListStr(ori_node->GetOpDesc(), ge::ATTR_NAME_DATA_DUMP_ORIGIN_OP_TYPES, origin_op_types);
    ge::AttrUtils::SetListStr(ori_node->GetOpDesc(), ge::ATTR_NAME_DATA_DUMP_ORIGIN_OP_NAMES, origin_op_names);
  }

  ge::AscIrLowerer lowerer;
  ASSERT_EQ(lowerer.Lowering(cg), GRAPH_SUCCESS);
  FusionStrategySolver  fusion_strategy_solver;
  FusionDeciderRegistry::Instance().Register(std::unique_ptr<FusionDecider>(new AscBackendFusionDecider()));
  EXPECT_EQ(fusion_strategy_solver.Fuse(cg), SUCCESS);
  ASSERT_EQ(lowerer.Lifting(cg), GRAPH_SUCCESS);
}

TEST_F(LoweringAndCanfuseST, EleAndReduceLoweringCanfuse) {
  [this]() {
        auto data0 = es_graph_->CreateInput(0, "data0", nullptr);
        data0.SetSymbolShape({"s0", "s1", "s2"});
        auto abs = es::Abs(data0);
        abs.SetSymbolShape({"s0", "s1", "s2"});
        auto exp = es::Exp(abs);
        exp.SetSymbolShape({"s0", "s1", "s2"});
        auto relu = es::Relu(abs);
        relu.SetSymbolShape({"s0", "s1", "s2"});
        auto sum = es::ReduceSumD(relu, {1}, true);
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
  FusionStrategySolver  fusion_strategy_solver;
  FusionDeciderRegistry::Instance().Register(std::unique_ptr<FusionDecider>(new AscBackendFusionDecider()));
  EXPECT_EQ(fusion_strategy_solver.Fuse(cg), SUCCESS);
  ASSERT_EQ(lowerer.Lifting(cg), GRAPH_SUCCESS);
}
} // namespace
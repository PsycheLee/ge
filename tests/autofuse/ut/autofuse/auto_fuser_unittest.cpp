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
#include "all_ops_cpp.h"
#include "esb_graph.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/node_adapter.h"
#include "utils/auto_fuse_config.h"
#include "autofuser.h"

namespace ge {
class AutofuserTest : public testing::Test {
 public:
 protected:
  void SetUp() override {
  }
  void TearDown() override {}

  static ComputeGraphPtr CreateGraphEleAndEle() {
    auto es_graph_ = std::make_unique<es::Graph>("graph");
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
    auto graph = es_graph_->Build();
    return GraphUtilsEx::GetComputeGraph(*graph);
  }

  static ComputeGraphPtr CreateGraphEleAndRed() {
    auto es_graph_ = std::make_unique<es::Graph>("graph");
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
    auto graph = es_graph_->Build();
    return GraphUtilsEx::GetComputeGraph(*graph);
  }
};

TEST_F(AutofuserTest, EleAndEleAutofuse) {
  auto cg = CreateGraphEleAndEle();
  Autofuser autofuser;
  ASSERT_EQ(autofuser.Fuse(cg), SUCCESS);
}

TEST_F(AutofuserTest, EleAndReduceAutofuse) {
  auto cg = CreateGraphEleAndRed();
  Autofuser autofuser;
  ASSERT_EQ(autofuser.Fuse(cg), SUCCESS);
}

TEST_F(AutofuserTest, SubGraphOk) {
  auto cg = CreateGraphEleAndEle();
  auto sub_cg = CreateGraphEleAndRed();
  cg->SetAllSubgraphs({sub_cg});
  sub_cg->SetParentGraph(cg);
  ASSERT_EQ(cg->GetAllSubgraphs().size(), 1);
  Autofuser autofuser;
  ASSERT_EQ(autofuser.Fuse(cg), SUCCESS);
  for (const auto &subgraph : cg->GetAllSubgraphs()) {
    ASSERT_EQ(autofuser.Fuse(subgraph), SUCCESS);
  }
}
}  // namespace ge

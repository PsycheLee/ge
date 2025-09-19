/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <memory>
#include <string>

#include "es_all_ops.h"
#include "utils/graph_utils_ex.h"
#include "common/summary_checker.h"
#include "common/topo_checker.h"

class GraphConstructionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // 创建图构建器，需要一个名称参数
    graph_builder_ = std::make_unique<ge::es::EsGraphBuilder>("test_graph");
  }

  void TearDown() override {
    graph_builder_.reset();
  }

  std::unique_ptr<ge::es::EsGraphBuilder> graph_builder_;
};

// 测试基本的图构建功能
TEST_F(GraphConstructionTest, BasicGraphConstruction) {
  // 创建一个输入tensor
  auto input_tensor = graph_builder_->CreateInput(0, "input", ge::DT_FLOAT, ge::FORMAT_NCHW, {1, 3, 224, 224});
  ASSERT_NE(input_tensor.GetCTensorHolder(), nullptr);
  graph_builder_->SetOutput((phony_1i1o(input_tensor, 1) + input_tensor), 0);
  // 验证图构建器状态 - 检查是否可以构建图
  auto graph = graph_builder_->Build();
  EXPECT_NE(graph, nullptr);
  auto compute_graph = ge::GraphUtilsEx::GetComputeGraph(*graph);
  EXPECT_NE(compute_graph, nullptr);
  gert::SummaryChecker checker(compute_graph);
  const std::map<std::string, size_t> &node_types_to_count = {
      {"Data", 1}, {"Add", 1}, {"phony_1i1o", 1}, {"NetOutput", 1}};
  checker.StrictDirectNodeTypes(node_types_to_count);
  STRICT_DIRECT_NODE_TYPES(compute_graph, node_types_to_count);
  for (const auto &node : compute_graph->GetDirectNode()) {
    if (node->GetType() == "NetOutput") {
      EXPECT_EQ(gert::NodeTopoChecker(node).StrictConnectFrom({{"Add"}}), "success");
    }
  }
}

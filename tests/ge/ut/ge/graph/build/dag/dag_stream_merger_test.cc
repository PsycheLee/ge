/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <memory>
#include "graph/build/dag/dag_graph.h"
#include "graph/build/dag/dag_stream_merger.h"

namespace minidag {

class DagStreamMergerTest : public testing::Test {
 protected:
  void SetUp() override {
    graph_ = std::make_shared<DAGGraph>("test_graph");
  }
  std::shared_ptr<DAGGraph> graph_;
};

// Test 1: Strategy3_BasicMerge - 原 PR #2126 场景
TEST_F(DagStreamMergerTest, Strategy3_BasicMerge) {
  auto n1 = graph_->AddNode("n1", "Conv");
  auto n2 = graph_->AddNode("n2", "Relu");
  auto n3 = graph_->AddNode("n3", "Pool");
  graph_->AddEdge(n1, 0, n2, 0);
  graph_->AddEdge(n2, 0, n3, 0);

  n1->SetTopoId(0);
  n2->SetTopoId(1);
  n3->SetTopoId(2);

  std::vector<std::vector<std::shared_ptr<DAGNode>>> logical_routes;
  logical_routes.push_back({n1});
  logical_routes.push_back({n2});
  logical_routes.push_back({n3});

  DagMergeOptions options;
  options.strategy = DagMergeStrategy::kStrategy3;
  options.physical_stream_limit = 2;

  DagStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  bool success = merger.Merge(*graph_, logical_routes, logical_to_physical);

  EXPECT_TRUE(success);
  EXPECT_EQ(logical_to_physical.size(), 3);
  // 所有物理流 ID 应在有效范围内
  for (int32_t pid : logical_to_physical) {
    EXPECT_GE(pid, 0);
    EXPECT_LT(pid, options.physical_stream_limit);
  }
}

// Test 2: Strategy3_StreamLimit - 物理流上限验证
TEST_F(DagStreamMergerTest, Strategy3_StreamLimit) {
  auto n1 = graph_->AddNode("n1", "Conv");
  auto n2 = graph_->AddNode("n2", "Relu");

  n1->SetTopoId(0);
  n2->SetTopoId(1);

  std::vector<std::vector<std::shared_ptr<DAGNode>>> logical_routes;
  logical_routes.push_back({n1});
  logical_routes.push_back({n2});

  DagMergeOptions options;
  options.strategy = DagMergeStrategy::kStrategy3;
  options.physical_stream_limit = 1;  // 只有 1 个物理流

  DagStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  merger.Merge(*graph_, logical_routes, logical_to_physical);

  // 所有逻辑流应合并到同一个物理流
  for (int32_t pid : logical_to_physical) {
    EXPECT_EQ(pid, 0);
  }
}

// Test 3: Strategy4_MainStream - 主流优先验证
TEST_F(DagStreamMergerTest, Strategy4_MainStream) {
  auto data = graph_->AddNode("Data", "Data");
  auto conv = graph_->AddNode("Conv", "Conv");
  auto output = graph_->AddNode("NetOutput", "NetOutput");
  graph_->AddEdge(data, 0, conv, 0);
  graph_->AddEdge(conv, 0, output, 0);

  data->SetTopoId(0);
  conv->SetTopoId(1);
  output->SetTopoId(2);

  std::vector<std::vector<std::shared_ptr<DAGNode>>> logical_routes;
  logical_routes.push_back({data});
  logical_routes.push_back({conv});
  logical_routes.push_back({output});

  DagMergeOptions options;
  options.strategy = DagMergeStrategy::kStrategy4;
  options.physical_stream_limit = 2;
  options.main_stream = 0;

  DagStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  bool success = merger.Merge(*graph_, logical_routes, logical_to_physical);

  EXPECT_TRUE(success);
  EXPECT_EQ(logical_to_physical.size(), 3);
}

// Test 4: EmptyRoutes - 空逻辑流
TEST_F(DagStreamMergerTest, EmptyRoutes) {
  DagMergeOptions options;
  DagStreamMerger merger(options);
  std::vector<std::vector<std::shared_ptr<DAGNode>>> logical_routes;
  std::vector<int32_t> logical_to_physical;

  bool success = merger.Merge(*graph_, logical_routes, logical_to_physical);
  EXPECT_TRUE(success);
  EXPECT_EQ(logical_to_physical.size(), 0);
}

// Test 5: Strategy3_MultipleRoutes - 多逻辑流合并
TEST_F(DagStreamMergerTest, Strategy3_MultipleRoutes) {
  // 构建 5 个节点的线性图
  auto n1 = graph_->AddNode("n1", "Conv");
  auto n2 = graph_->AddNode("n2", "Relu");
  auto n3 = graph_->AddNode("n3", "Pool");
  auto n4 = graph_->AddNode("n4", "Add");
  auto n5 = graph_->AddNode("n5", "Mul");
  graph_->AddEdge(n1, 0, n2, 0);
  graph_->AddEdge(n2, 0, n3, 0);
  graph_->AddEdge(n3, 0, n4, 0);
  graph_->AddEdge(n4, 0, n5, 0);

  for (int i = 0; i < 5; ++i) {
    graph_->FindNode("n" + std::to_string(i + 1))->SetTopoId(i);
  }

  // 5 条逻辑流（每条包含 1 个节点）
  std::vector<std::vector<std::shared_ptr<DAGNode>>> logical_routes;
  logical_routes.push_back({n1});
  logical_routes.push_back({n2});
  logical_routes.push_back({n3});
  logical_routes.push_back({n4});
  logical_routes.push_back({n5});

  DagMergeOptions options;
  options.strategy = DagMergeStrategy::kStrategy3;
  options.physical_stream_limit = 3;

  DagStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  merger.Merge(*graph_, logical_routes, logical_to_physical);

  EXPECT_EQ(logical_to_physical.size(), 5);
  // 验证所有分配在有效范围
  for (int32_t pid : logical_to_physical) {
    EXPECT_GE(pid, 0);
    EXPECT_LT(pid, 3);
  }
}

// Test 6: Strategy4_LargeLimit - 大物理流上限
TEST_F(DagStreamMergerTest, Strategy4_LargeLimit) {
  auto n1 = graph_->AddNode("n1", "Conv");
  auto n2 = graph_->AddNode("n2", "Relu");
  n1->SetTopoId(0);
  n2->SetTopoId(1);

  std::vector<std::vector<std::shared_ptr<DAGNode>>> logical_routes;
  logical_routes.push_back({n1});
  logical_routes.push_back({n2});

  DagMergeOptions options;
  options.strategy = DagMergeStrategy::kStrategy4;
  options.physical_stream_limit = 10;  // 大上限

  DagStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  merger.Merge(*graph_, logical_routes, logical_to_physical);

  EXPECT_EQ(logical_to_physical.size(), 2);
}

}  // namespace minidag
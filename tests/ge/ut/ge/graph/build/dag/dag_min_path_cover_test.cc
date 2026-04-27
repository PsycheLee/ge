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
#include <unordered_map>
#include <set>
#include "graph/build/dag/dag_min_path_cover.h"
#include "graph/build/dag/dag_stream_allocator.h"
#include "graph/build/dag/dag_hopcroft_karp.h"

namespace minidag {

class DagMinPathCoverTest : public testing::Test {
 protected:
  void SetUp() override {
    graph_ = std::make_shared<DAGGraph>("test_graph");
  }
  std::shared_ptr<DAGGraph> graph_;
};

// Test 1: 基于 PR #2126 简单线性图测试
TEST_F(DagMinPathCoverTest, BalancedMinPathCover_Basic) {
  // 原 PR 场景: Data -> Conv -> Relu -> NetOutput
  auto data = graph_->AddNode("Data", "Data");
  auto conv = graph_->AddNode("Conv", "Conv");
  auto relu = graph_->AddNode("Relu", "Relu");
  auto output = graph_->AddNode("NetOutput", "NetOutput");

  graph_->AddEdge(data, 0, conv, 0);
  graph_->AddEdge(conv, 0, relu, 0);
  graph_->AddEdge(relu, 0, output, 0);

  data->SetTopoId(0);
  conv->SetTopoId(1);
  relu->SetTopoId(2);
  output->SetTopoId(3);

  StreamAllocConfig config{-1, 0};
  BalancedMinPathCover(*graph_, config);

  EXPECT_GE(data->GetStreamId(), 0);
  EXPECT_GE(conv->GetStreamId(), 0);
  EXPECT_GE(relu->GetStreamId(), 0);
  EXPECT_GE(output->GetStreamId(), 0);
  EXPECT_GT(config.required_streams, 0);
}

// Test 2: StreamLimit 验证
TEST_F(DagMinPathCoverTest, BalancedMinPathCover_StreamLimit) {
  auto n1 = graph_->AddNode("n1", "Conv");
  auto n2 = graph_->AddNode("n2", "Relu");
  auto n3 = graph_->AddNode("n3", "Pool");
  graph_->AddEdge(n1, 0, n2, 0);
  graph_->AddEdge(n2, 0, n3, 0);

  n1->SetTopoId(0);
  n2->SetTopoId(1);
  n3->SetTopoId(2);

  StreamAllocConfig config{1, 0};  // max_stream_id = 1
  BalancedMinPathCover(*graph_, config);
  EXPECT_LE(config.required_streams, 2);
}

// Test 3: Apply 调用方式（原 PR Pass 风格）
TEST_F(DagMinPathCoverTest, ApplyWithBalancedMinPathCover) {
  auto n1 = graph_->AddNode("n1", "Conv");
  auto n2 = graph_->AddNode("n2", "Relu");
  graph_->AddEdge(n1, 0, n2, 0);
  n1->SetTopoId(0);
  n2->SetTopoId(1);

  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::Apply(*graph_, BalancedMinPathCover, config);
  EXPECT_GT(config.required_streams, 0);
}

// Test 4: EmptyGraph
TEST_F(DagMinPathCoverTest, EmptyGraph) {
  StreamAllocConfig config{-1, 0};
  BalancedMinPathCover(*graph_, config);
  EXPECT_EQ(config.required_streams, 0);
}

// Test 5: MainStreamPriorityMinPathCover 基本测试
TEST_F(DagMinPathCoverTest, MainStreamPriority_Basic) {
  auto data = graph_->AddNode("Data", "Data");
  auto conv = graph_->AddNode("Conv", "Conv");
  auto relu = graph_->AddNode("Relu", "Relu");
  auto output = graph_->AddNode("NetOutput", "NetOutput");

  graph_->AddEdge(data, 0, conv, 0);
  graph_->AddEdge(conv, 0, relu, 0);
  graph_->AddEdge(relu, 0, output, 0);

  data->SetTopoId(0);
  conv->SetTopoId(1);
  relu->SetTopoId(2);
  output->SetTopoId(3);

  StreamAllocConfig config{-1, 0};
  MainStreamPriorityMinPathCover(*graph_, config);

  EXPECT_GE(data->GetStreamId(), 0);
  EXPECT_GE(conv->GetStreamId(), 0);
  EXPECT_GE(relu->GetStreamId(), 0);
  EXPECT_GE(output->GetStreamId(), 0);
  EXPECT_GT(config.required_streams, 0);
}

// Test 6: ConfigurableMinPathCover 自定义配置测试
TEST_F(DagMinPathCoverTest, ConfigurableMinPathCover_Basic) {
  auto n1 = graph_->AddNode("n1", "Conv");
  auto n2 = graph_->AddNode("n2", "Relu");
  auto n3 = graph_->AddNode("n3", "Pool");
  graph_->AddEdge(n1, 0, n2, 0);
  graph_->AddEdge(n2, 0, n3, 0);

  n1->SetTopoId(0);
  n2->SetTopoId(1);
  n3->SetTopoId(2);

  MinPathCoverConfig config;
  config.max_stream_id = -1;
  config.merge_options.strategy = DagMergeStrategy::kStrategy3;
  config.merge_options.physical_stream_limit = 4;

  ConfigurableMinPathCover(*graph_, config);

  EXPECT_GE(n1->GetStreamId(), 0);
  EXPECT_GE(n2->GetStreamId(), 0);
  EXPECT_GE(n3->GetStreamId(), 0);
  EXPECT_LE(config.required_streams, 4);
}

// Test 7: HopcroftKarp 多分支结构测试
TEST_F(DagMinPathCoverTest, HopcroftKarp_MultiBranch) {
  // 结构: Data -> Conv1, Conv2 -> Add -> NetOutput
  auto data = graph_->AddNode("Data", "Data");
  auto conv1 = graph_->AddNode("Conv1", "Conv");
  auto conv2 = graph_->AddNode("Conv2", "Conv");
  auto add = graph_->AddNode("Add", "Add");
  auto output = graph_->AddNode("NetOutput", "NetOutput");

  graph_->AddEdge(data, 0, conv1, 0);
  graph_->AddEdge(data, 0, conv2, 0);
  graph_->AddEdge(conv1, 0, add, 0);
  graph_->AddEdge(conv2, 0, add, 0);
  graph_->AddEdge(add, 0, output, 0);

  auto all_nodes = graph_->GetAllNodes();
  std::unordered_map<std::string, int32_t> name_to_id;
  int32_t id = 1;
  for (const auto& node : all_nodes) {
    name_to_id[node->GetName()] = id++;
  }

  HopcroftKarp hk(static_cast<int32_t>(all_nodes.size()));
  for (const auto& node : all_nodes) {
    int32_t u = name_to_id[node->GetName()];
    for (const auto& out_node : node->GetOutputNodes()) {
      hk.AddEdge(u, name_to_id[out_node->GetName()]);
    }
  }

  int32_t path_count = hk.MinPathCover();
  const auto& routes = hk.GetRoutes();

  EXPECT_GT(path_count, 0);
  EXPECT_EQ(routes.size(), path_count);

  std::set<int32_t> covered_nodes;
  for (const auto& route : routes) {
    for (int32_t node_id : route) {
      covered_nodes.insert(node_id);
    }
  }
  EXPECT_EQ(covered_nodes.size(), 5);
}

// Test 8: 简化测试 - 单节点路由
TEST_F(DagMinPathCoverTest, MultiBranch_SingleNodeRoutes) {
  // 结构: Data -> Conv1, Conv2 -> Add -> NetOutput
  auto data = graph_->AddNode("Data", "Data");
  auto conv1 = graph_->AddNode("Conv1", "Conv");
  auto conv2 = graph_->AddNode("Conv2", "Conv");
  auto add = graph_->AddNode("Add", "Add");
  auto output = graph_->AddNode("NetOutput", "NetOutput");

  graph_->AddEdge(data, 0, conv1, 0);
  graph_->AddEdge(data, 0, conv2, 0);
  graph_->AddEdge(conv1, 0, add, 0);
  graph_->AddEdge(conv2, 0, add, 0);
  graph_->AddEdge(add, 0, output, 0);

  // 使用单节点路由（与其他通过的测试一致）
  std::vector<std::vector<std::shared_ptr<DAGNode>>> node_routes;
  node_routes.push_back({data});
  node_routes.push_back({conv1});
  node_routes.push_back({conv2});
  node_routes.push_back({add});
  node_routes.push_back({output});

  DagMergeOptions options;
  options.strategy = DagMergeStrategy::kStrategy3;
  options.physical_stream_limit = 8;

  DagStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  EXPECT_TRUE(merger.Merge(*graph_, node_routes, logical_to_physical));
  EXPECT_EQ(logical_to_physical.size(), 5);

  for (int32_t pid : logical_to_physical) {
    EXPECT_GE(pid, 0);
    EXPECT_LT(pid, 8);
  }

  node_routes.clear();
}

// Test 8.0: 最小分支测试
TEST_F(DagMinPathCoverTest, MinimalBranch_TwoOutputs) {
  // 结构: Data -> Conv1, Conv2（最小分支）
  auto data = graph_->AddNode("Data", "Data");
  auto conv1 = graph_->AddNode("Conv1", "Conv");
  auto conv2 = graph_->AddNode("Conv2", "Conv");

  graph_->AddEdge(data, 0, conv1, 0);
  graph_->AddEdge(data, 0, conv2, 0);

  std::vector<std::vector<std::shared_ptr<DAGNode>>> node_routes;
  node_routes.push_back({data});
  node_routes.push_back({conv1});
  node_routes.push_back({conv2});

  DagMergeOptions options;
  options.strategy = DagMergeStrategy::kStrategy3;
  options.physical_stream_limit = 8;

  DagStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  EXPECT_TRUE(merger.Merge(*graph_, node_routes, logical_to_physical));
  EXPECT_EQ(logical_to_physical.size(), 3);

  for (int32_t pid : logical_to_physical) {
    EXPECT_GE(pid, 0);
    EXPECT_LT(pid, 8);
  }

  node_routes.clear();
}

// Test 8.1: 纯分支结构测试
TEST_F(DagMinPathCoverTest, PureBranch_NoMerge) {
  // 结构: Data -> Conv1, Conv2, Conv3 (纯分支，无汇合)
  auto data = graph_->AddNode("Data", "Data");
  auto conv1 = graph_->AddNode("Conv1", "Conv");
  auto conv2 = graph_->AddNode("Conv2", "Conv");
  auto conv3 = graph_->AddNode("Conv3", "Conv");

  graph_->AddEdge(data, 0, conv1, 0);
  graph_->AddEdge(data, 0, conv2, 0);
  graph_->AddEdge(data, 0, conv3, 0);

  std::vector<std::vector<std::shared_ptr<DAGNode>>> node_routes;
  node_routes.push_back({data});
  node_routes.push_back({conv1});
  node_routes.push_back({conv2});
  node_routes.push_back({conv3});

  DagMergeOptions options;
  options.strategy = DagMergeStrategy::kStrategy3;
  options.physical_stream_limit = 8;

  DagStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  EXPECT_TRUE(merger.Merge(*graph_, node_routes, logical_to_physical));
  EXPECT_EQ(logical_to_physical.size(), 4);

  for (int32_t pid : logical_to_physical) {
    EXPECT_GE(pid, 0);
    EXPECT_LT(pid, 8);
  }

  node_routes.clear();
}

// Test 9: 多节点路由测试
TEST_F(DagMinPathCoverTest, MultiBranch_DagStreamMerger) {
  // 结构: Data -> Conv1, Conv2 -> Add -> NetOutput
  auto data = graph_->AddNode("Data", "Data");
  auto conv1 = graph_->AddNode("Conv1", "Conv");
  auto conv2 = graph_->AddNode("Conv2", "Conv");
  auto add = graph_->AddNode("Add", "Add");
  auto output = graph_->AddNode("NetOutput", "NetOutput");

  graph_->AddEdge(data, 0, conv1, 0);
  graph_->AddEdge(data, 0, conv2, 0);
  graph_->AddEdge(conv1, 0, add, 0);
  graph_->AddEdge(conv2, 0, add, 0);
  graph_->AddEdge(add, 0, output, 0);

  // 使用 weak_ptr 避免增加引用计数（与 BalancedMinPathCover 保持一致）
  std::unordered_map<std::string, int32_t> name_to_id;
  name_to_id["Data"] = 1;
  name_to_id["Conv1"] = 2;
  name_to_id["Conv2"] = 3;
  name_to_id["Add"] = 4;
  name_to_id["NetOutput"] = 5;

  std::unordered_map<int32_t, std::weak_ptr<DAGNode>> id_to_node_weak;
  id_to_node_weak[1] = data;
  id_to_node_weak[2] = conv1;
  id_to_node_weak[3] = conv2;
  id_to_node_weak[4] = add;
  id_to_node_weak[5] = output;

  // 手动构建 node_routes（模拟 HopcroftKarp 的结果）
  // 路径1: Data -> Conv1 -> Add -> NetOutput (1,2,4,5)
  // 路径2: Conv2 (3)
  std::vector<std::vector<std::shared_ptr<DAGNode>>> node_routes;
  std::vector<int32_t> path1 = {1, 2, 4, 5};
  std::vector<int32_t> path2 = {3};

  for (int32_t node_id : path1) {
    auto node = id_to_node_weak[node_id].lock();
    if (node) {
      if (node_routes.empty()) {
        node_routes.push_back({});
      }
      node_routes.back().push_back(node);
    }
  }
  for (int32_t node_id : path2) {
    auto node = id_to_node_weak[node_id].lock();
    if (node) {
      node_routes.push_back({});
      node_routes.back().push_back(node);
    }
  }

  DagMergeOptions options;
  options.strategy = DagMergeStrategy::kStrategy3;
  options.physical_stream_limit = 8;

  DagStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  EXPECT_TRUE(merger.Merge(*graph_, node_routes, logical_to_physical));
  EXPECT_EQ(logical_to_physical.size(), 2);

  // 验证 logical_to_physical 映射结果
  for (int32_t pid : logical_to_physical) {
    EXPECT_GE(pid, 0);
    EXPECT_LT(pid, 8);
  }

  // 清理容器以释放节点引用，避免析构顺序问题（与 BalancedMinPathCover 保持一致）
  node_routes.clear();
  id_to_node_weak.clear();
}

// Test 10: 多分支结构完整测试
TEST_F(DagMinPathCoverTest, MultiBranch_FullMerge) {
  // 结构: Data -> Conv1, Conv2 -> Add -> NetOutput
  auto data = graph_->AddNode("Data", "Data");
  auto conv1 = graph_->AddNode("Conv1", "Conv");
  auto conv2 = graph_->AddNode("Conv2", "Conv");
  auto add = graph_->AddNode("Add", "Add");
  auto output = graph_->AddNode("NetOutput", "NetOutput");

  graph_->AddEdge(data, 0, conv1, 0);
  graph_->AddEdge(data, 0, conv2, 0);
  graph_->AddEdge(conv1, 0, add, 0);
  graph_->AddEdge(conv2, 0, add, 0);
  graph_->AddEdge(add, 0, output, 0);

  StreamAllocConfig config{-1, 0};
  BalancedMinPathCover(*graph_, config);

  EXPECT_GE(data->GetStreamId(), 0);
  EXPECT_GE(conv1->GetStreamId(), 0);
  EXPECT_GE(conv2->GetStreamId(), 0);
  EXPECT_GE(add->GetStreamId(), 0);
  EXPECT_GE(output->GetStreamId(), 0);
}

}  // namespace minidag
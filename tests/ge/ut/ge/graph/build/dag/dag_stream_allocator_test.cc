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
#include <string>
#include <vector>

#include "graph/build/dag/dag_graph.h"
#include "graph/build/dag/dag_node.h"
#include "graph/build/dag/dag_edge.h"
#include "graph/build/dag/dag_stream_allocator.h"
#include "graph/build/dag/dag_types.h"

namespace minidag {

class StreamAllocatorTest : public testing::Test {
 protected:
  void SetUp() override {
    graph_ = std::make_shared<DAGGraph>("test_stream_graph");
  }

  void TearDown() override {
    graph_.reset();
  }

  std::shared_ptr<DAGGraph> graph_;
};

// Test 1: ByPathCover_SimpleChain - 简单链式DAG图
TEST_F(StreamAllocatorTest, ByPathCover_SimpleChain) {
  // 创建简单链式图: Data -> Conv -> Relu -> NetOutput
  auto data = graph_->AddNode("Data", "Data");
  auto conv = graph_->AddNode("Conv", "Conv");
  auto relu = graph_->AddNode("Relu", "Relu");
  auto output = graph_->AddNode("NetOutput", "NetOutput");

  ASSERT_NE(data, nullptr);
  ASSERT_NE(conv, nullptr);
  ASSERT_NE(relu, nullptr);
  ASSERT_NE(output, nullptr);

  // 添加边
  graph_->AddEdge(data, 0, conv, 0);
  graph_->AddEdge(conv, 0, relu, 0);
  graph_->AddEdge(relu, 0, output, 0);

  // 设置拓扑ID
  data->SetTopoId(0);
  conv->SetTopoId(1);
  relu->SetTopoId(2);
  output->SetTopoId(3);

  // 执行ByPathCover
  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByPathCover(*graph_, config);

  // 验证结果
  EXPECT_GT(config.required_streams, 0);
  // 对齐pr_2126：所有节点（包括Data/NetOutput）都按算法分配stream_id
  EXPECT_GE(data->GetStreamId(), 0);
  EXPECT_GE(conv->GetStreamId(), 0);
  EXPECT_GE(relu->GetStreamId(), 0);
  EXPECT_GE(output->GetStreamId(), 0);
}

// Test 2: ByPathCover_EmptyGraph - 空图处理
TEST_F(StreamAllocatorTest, ByPathCover_EmptyGraph) {
  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByPathCover(*graph_, config);

  EXPECT_EQ(config.required_streams, 0);
}

// Test 3: ByPathCover_SingleNode - 单节点图
TEST_F(StreamAllocatorTest, ByPathCover_SingleNode) {
  auto node = graph_->AddNode("SingleNode", "Conv");
  ASSERT_NE(node, nullptr);
  node->SetTopoId(0);

  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByPathCover(*graph_, config);

  EXPECT_GT(config.required_streams, 0);
  EXPECT_GE(node->GetStreamId(), 0);
}

// Test 4: ByPathCover_ParallelBranches - 并行分支图
TEST_F(StreamAllocatorTest, ByPathCover_ParallelBranches) {
  // 创建并行分支图:
  // Data -> Conv1 -> Relu1 -> Add
  //      -> Conv2 -> Relu2 -> Add
  //                    Add -> NetOutput
  auto data = graph_->AddNode("Data", "Data");
  auto conv1 = graph_->AddNode("Conv1", "Conv");
  auto relu1 = graph_->AddNode("Relu1", "Relu");
  auto conv2 = graph_->AddNode("Conv2", "Conv");
  auto relu2 = graph_->AddNode("Relu2", "Relu");
  auto add = graph_->AddNode("Add", "Add");
  auto output = graph_->AddNode("NetOutput", "NetOutput");

  ASSERT_NE(data, nullptr);
  ASSERT_NE(conv1, nullptr);
  ASSERT_NE(relu1, nullptr);
  ASSERT_NE(conv2, nullptr);
  ASSERT_NE(relu2, nullptr);
  ASSERT_NE(add, nullptr);
  ASSERT_NE(output, nullptr);

  // 添加边
  graph_->AddEdge(data, 0, conv1, 0);
  graph_->AddEdge(data, 1, conv2, 0);
  graph_->AddEdge(conv1, 0, relu1, 0);
  graph_->AddEdge(conv2, 0, relu2, 0);
  graph_->AddEdge(relu1, 0, add, 0);
  graph_->AddEdge(relu2, 0, add, 1);
  graph_->AddEdge(add, 0, output, 0);

  // 设置拓扑ID
  data->SetTopoId(0);
  conv1->SetTopoId(1);
  conv2->SetTopoId(2);
  relu1->SetTopoId(3);
  relu2->SetTopoId(4);
  add->SetTopoId(5);
  output->SetTopoId(6);

  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByPathCover(*graph_, config);

  // 对齐pr_2126：所有节点（包括Data/NetOutput）都按算法分配stream_id
  EXPECT_GT(config.required_streams, 0);
  EXPECT_GE(data->GetStreamId(), 0);
  EXPECT_GE(conv1->GetStreamId(), 0);
  EXPECT_GE(conv2->GetStreamId(), 0);
  EXPECT_GE(relu1->GetStreamId(), 0);
  EXPECT_GE(relu2->GetStreamId(), 0);
  EXPECT_GE(add->GetStreamId(), 0);
  EXPECT_GE(output->GetStreamId(), 0);
}

// Test 5: ByPathCover_WithStreamLimit - 带流数上限
TEST_F(StreamAllocatorTest, ByPathCover_WithStreamLimit) {
  // 创建简单图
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

  // 设置流数上限为2
  StreamAllocConfig config{2, 0};  // max_stream_id = 2
  DagStreamAllocator::ByPathCover(*graph_, config);

  // 验证所有节点stream_id在限制范围内
  for (auto& node : graph_->GetAllNodes()) {
    EXPECT_LE(node->GetStreamId(), 2);
  }
  EXPECT_LE(config.required_streams, 3);
}

// Test 6: ByPathCover_WithBaseStreamId - 测试base_stream_id叠加
TEST_F(StreamAllocatorTest, ByPathCover_WithBaseStreamId) {
  // 创建简单链式图: Data -> Conv -> Relu -> NetOutput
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

  // 设置base_stream_id=5（注意StreamAllocConfig字段顺序：max_stream_id, required_streams, base_stream_id）
  StreamAllocConfig config{-1, 0, 5};  // max_stream_id=-1, required_streams=0(出参), base_stream_id=5
  DagStreamAllocator::ByPathCover(*graph_, config);

  // 验证required_streams正确
  EXPECT_GT(config.required_streams, 0);

  // 验证所有节点（包括Data/NetOutput）stream_id >= 5（对齐pr_2126：所有节点都按算法分配）
  EXPECT_GE(data->GetStreamId(), 5);
  EXPECT_GE(conv->GetStreamId(), 5);
  EXPECT_GE(relu->GetStreamId(), 5);
  EXPECT_GE(output->GetStreamId(), 5);
}

}  // namespace minidag
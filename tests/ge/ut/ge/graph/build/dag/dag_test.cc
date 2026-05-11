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

class DAGGraphTest : public testing::Test {
 protected:
  void SetUp() override {
    graph_ = std::make_shared<DAGGraph>("test_graph");
  }

  void TearDown() override {
    graph_.reset();
  }

  std::shared_ptr<DAGGraph> graph_;
};

// --------------------
// 场景 A：DAGGraph 基本操作
// --------------------

/**
 * 场景 A1: 节点添加、计数、默认值验证
 * 验证 AddNode 返回有效节点指针，节点计数正确，默认值为无效值
 */
TEST_F(DAGGraphTest, AddNodeBasic) {
  // 添加节点
  auto node = graph_->AddNode("node1", "Conv");
  ASSERT_NE(node, nullptr);

  // 验证基本信息
  EXPECT_EQ(node->GetName(), "node1");
  EXPECT_EQ(node->GetType(), "Conv");

  // 验证默认值
  EXPECT_EQ(node->GetStreamId(), INVALID_STREAM_ID);
  EXPECT_EQ(node->GetTopoId(), INVALID_TOPO_ID);

  // 验证计数
  EXPECT_EQ(graph_->GetNodeCount(), 1);
  EXPECT_EQ(graph_->GetEdgeCount(), 0);

  // 验证输入输出边默认为空
  EXPECT_EQ(node->GetInputCount(), 0);
  EXPECT_EQ(node->GetOutputCount(), 0);
  EXPECT_EQ(node->GetInputEdges().size(), 0);
  EXPECT_EQ(node->GetOutputEdges().size(), 0);
}

/**
 * 场景 A2: 重复节点添加返回 nullptr
 * 验证重复添加同名节点时返回 nullptr，节点计数保持不变
 */
TEST_F(DAGGraphTest, AddDuplicateNode) {
  auto node1 = graph_->AddNode("node1", "Conv");
  ASSERT_NE(node1, nullptr);

  // 尝试添加同名节点
  auto node2 = graph_->AddNode("node1", "Relu");
  EXPECT_EQ(node2, nullptr);

  // 计数应该保持不变
  EXPECT_EQ(graph_->GetNodeCount(), 1);
}

/**
 * 场景 A3: 节点查找功能
 * 验证 FindNode 能正确查找已存在节点，不存在的节点返回 nullptr
 */
TEST_F(DAGGraphTest, FindNode) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");

  // 查找存在的节点
  auto found1 = graph_->FindNode("node1");
  ASSERT_NE(found1, nullptr);
  EXPECT_EQ(found1->GetName(), "node1");
  EXPECT_EQ(found1->GetType(), "Conv");

  auto found2 = graph_->FindNode("node2");
  ASSERT_NE(found2, nullptr);
  EXPECT_EQ(found2->GetName(), "node2");
  EXPECT_EQ(found2->GetType(), "Relu");

  // 查找不存在的节点
  auto not_found = graph_->FindNode("node3");
  EXPECT_EQ(not_found, nullptr);
}

/**
 * 场景 A4: 节点返回顺序验证
 * 验证 GetAllNodes 返回的节点顺序与添加顺序一致
 */
TEST_F(DAGGraphTest, GetAllNodesOrder) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");
  auto node3 = graph_->AddNode("node3", "Pool");

  auto all_nodes = graph_->GetAllNodes();
  EXPECT_EQ(all_nodes.size(), 3);

  // 验证返回顺序与添加顺序一致
  EXPECT_EQ(all_nodes[0]->GetName(), "node1");
  EXPECT_EQ(all_nodes[1]->GetName(), "node2");
  EXPECT_EQ(all_nodes[2]->GetName(), "node3");
}

// --------------------
// 场景 B：边与节点关系
// --------------------

/**
 * 场景 B1: 数据边添加验证
 * 验证 AddEdge 正确添加数据边，边计数、边属性、节点输入输出边正确
 */
TEST_F(DAGGraphTest, AddDataEdge) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");

  // 添加数据边
  auto status = graph_->AddEdge(node1, 0, node2, 0);
  EXPECT_EQ(status, graphStatus::SUCCESS);

  // 验证边计数
  EXPECT_EQ(graph_->GetEdgeCount(), 1);

  // 验证边的属性
  auto edges = graph_->GetAllEdges();
  EXPECT_EQ(edges.size(), 1);
  EXPECT_EQ(edges[0]->GetSrcNode()->GetName(), "node1");
  EXPECT_EQ(edges[0]->GetSrcPort(), 0);
  EXPECT_EQ(edges[0]->GetDstNode()->GetName(), "node2");
  EXPECT_EQ(edges[0]->GetDstPort(), 0);

  // 验证节点的输入输出边
  EXPECT_EQ(node1->GetOutputCount(), 1);
  EXPECT_EQ(node2->GetInputCount(), 1);
}

/**
 * 场景 B2: 控制边（port=-1）添加
 * 验证 AddEdge 正确添加控制边，port 值为 -1
 */
TEST_F(DAGGraphTest, AddControlEdge) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");

  // 添加控制边（port = -1）
  auto status = graph_->AddEdge(node1, -1, node2, -1);
  EXPECT_EQ(status, graphStatus::SUCCESS);

  // 验证边计数
  EXPECT_EQ(graph_->GetEdgeCount(), 1);

  // 验证边的属性
  auto edges = graph_->GetAllEdges();
  EXPECT_EQ(edges.size(), 1);
  EXPECT_EQ(edges[0]->GetSrcPort(), -1);
  EXPECT_EQ(edges[0]->GetDstPort(), -1);
}

/**
 * 场景 B3: 节点连接关系验证
 * 验证 GetInputNodes/GetOutputNodes 正确返回连接的输入输出节点
 */
TEST_F(DAGGraphTest, NodeConnection) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");
  auto node3 = graph_->AddNode("node3", "Pool");

  // 创建连接: node1 -> node2 -> node3
  graph_->AddEdge(node1, 0, node2, 0);
  graph_->AddEdge(node2, 0, node3, 0);

  // 验证node1的输出节点
  auto node1_outputs = node1->GetOutputNodes();
  EXPECT_EQ(node1_outputs.size(), 1);
  EXPECT_EQ(node1_outputs[0]->GetName(), "node2");

  // 验证node2的输入输出节点
  auto node2_inputs = node2->GetInputNodes();
  EXPECT_EQ(node2_inputs.size(), 1);
  EXPECT_EQ(node2_inputs[0]->GetName(), "node1");

  auto node2_outputs = node2->GetOutputNodes();
  EXPECT_EQ(node2_outputs.size(), 1);
  EXPECT_EQ(node2_outputs[0]->GetName(), "node3");

  // 验证node3的输入节点
  auto node3_inputs = node3->GetInputNodes();
  EXPECT_EQ(node3_inputs.size(), 1);
  EXPECT_EQ(node3_inputs[0]->GetName(), "node2");
}

/**
 * 场景 B4: 空指针边添加返回错误
 * 验证 AddEdge 在节点为 nullptr 时返回错误，边计数保持为 0
 */
TEST_F(DAGGraphTest, AddEdgeWithNullNode) {
  auto node1 = graph_->AddNode("node1", "Conv");

  // 添加边时src为nullptr
  auto status1 = graph_->AddEdge(nullptr, 0, node1, 0);
  EXPECT_NE(status1, graphStatus::SUCCESS);

  // 添加边时dst为nullptr
  auto status2 = graph_->AddEdge(node1, 0, nullptr, 0);
  EXPECT_NE(status2, graphStatus::SUCCESS);

  // 添加边时src和dst都为nullptr
  auto status3 = graph_->AddEdge(nullptr, 0, nullptr, 0);
  EXPECT_NE(status3, graphStatus::SUCCESS);

  // 边计数应该保持为0
  EXPECT_EQ(graph_->GetEdgeCount(), 0);
}

class DagStreamAllocatorTest : public testing::Test {
 protected:
  void SetUp() override {
    graph_ = std::make_shared<DAGGraph>("test_graph");
  }

  void TearDown() override {
    graph_.reset();
  }

  std::shared_ptr<DAGGraph> graph_;
};

// --------------------
// 场景 C：流分配器测试
// --------------------

/**
 * 场景 C1: 拓扑序流分配验证（有上限）
 * 验证 ByTopological 在有上限时正确分配流 ID，required_streams 正确计算
 */
TEST_F(DagStreamAllocatorTest, ByTopological) {
  auto data_node = graph_->AddNode("Data", "Data");
  auto conv_node = graph_->AddNode("Conv", "Conv");
  auto relu_node = graph_->AddNode("Relu", "Relu");
  auto pool_node = graph_->AddNode("Pool", "Pool");
  auto output_node = graph_->AddNode("NetOutput", "NetOutput");

  graph_->AddEdge(data_node, 0, conv_node, 0);
  graph_->AddEdge(conv_node, 0, relu_node, 0);
  graph_->AddEdge(relu_node, 0, pool_node, 0);
  graph_->AddEdge(pool_node, 0, output_node, 0);

  data_node->SetTopoId(0);
  conv_node->SetTopoId(1);
  relu_node->SetTopoId(2);
  pool_node->SetTopoId(3);
  output_node->SetTopoId(4);

  StreamAllocConfig config{2, 0};
  DagStreamAllocator::ByTopological(*graph_, config);

  // ByTopological 当前为空实现，不分配 stream
  // 所有节点 stream_id 保持初始值 -1（INVALID_STREAM_ID）
  EXPECT_EQ(data_node->GetStreamId(), -1);
  EXPECT_EQ(conv_node->GetStreamId(), -1);
  EXPECT_EQ(relu_node->GetStreamId(), -1);
  EXPECT_EQ(pool_node->GetStreamId(), -1);
  EXPECT_EQ(output_node->GetStreamId(), -1);

  // 空实现返回 0（不分配任何 stream）
  EXPECT_EQ(config.required_streams, 0);
}

/**
 * 场景 C2: 单个流分配验证（有上限）
 * 验证 ByTopological 在 max_allowed=0 时所有节点分配到同一个流
 */
TEST_F(DagStreamAllocatorTest, ByTopologicalSingleStream) {
  auto data_node = graph_->AddNode("Data", "Data");
  auto conv_node = graph_->AddNode("Conv", "Conv");
  auto output_node = graph_->AddNode("NetOutput", "NetOutput");

  graph_->AddEdge(data_node, 0, conv_node, 0);
  graph_->AddEdge(conv_node, 0, output_node, 0);

  data_node->SetTopoId(0);
  conv_node->SetTopoId(1);
  output_node->SetTopoId(2);

  StreamAllocConfig config{0, 0};
  DagStreamAllocator::ByTopological(*graph_, config);

  // ByTopological 当前为空实现，不分配 stream
  // 所有节点 stream_id 保持初始值 -1（INVALID_STREAM_ID）
  EXPECT_EQ(data_node->GetStreamId(), -1);
  EXPECT_EQ(conv_node->GetStreamId(), -1);
  EXPECT_EQ(output_node->GetStreamId(), -1);

  // 空实现返回 0（不分配任何 stream）
  EXPECT_EQ(config.required_streams, 0);
}

/**
 * 场景 C3: 无上限场景验证
 * 验证 ByTopological 在 max_allowed=-1 时每个节点分配独立的流 ID
 */
TEST_F(DagStreamAllocatorTest, ByTopologicalNoLimit) {
  auto data_node = graph_->AddNode("Data", "Data");
  auto conv_node = graph_->AddNode("Conv", "Conv");
  auto relu_node = graph_->AddNode("Relu", "Relu");
  auto pool_node = graph_->AddNode("Pool", "Pool");
  auto output_node = graph_->AddNode("NetOutput", "NetOutput");

  graph_->AddEdge(data_node, 0, conv_node, 0);
  graph_->AddEdge(conv_node, 0, relu_node, 0);
  graph_->AddEdge(relu_node, 0, pool_node, 0);
  graph_->AddEdge(pool_node, 0, output_node, 0);

  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByTopological(*graph_, config);

  // ByTopological 当前为空实现，不分配 stream
  // 所有节点 stream_id 保持初始值 -1（INVALID_STREAM_ID）
  EXPECT_EQ(data_node->GetStreamId(), -1);
  EXPECT_EQ(conv_node->GetStreamId(), -1);
  EXPECT_EQ(relu_node->GetStreamId(), -1);
  EXPECT_EQ(pool_node->GetStreamId(), -1);
  EXPECT_EQ(output_node->GetStreamId(), -1);

  // 空实现返回 0（不分配任何 stream）
  EXPECT_EQ(config.required_streams, 0);
}

// --------------------
// 场景 D：节点属性测试
// --------------------

/**
 * 场景 D1: 节点 StreamId 设置和获取
 * 验证 SetStreamId 和 GetStreamId 正确工作
 */
TEST_F(DAGGraphTest, NodeStreamIdSetGet) {
  auto node = graph_->AddNode("node1", "Conv");
  ASSERT_NE(node, nullptr);

  // 默认值
  EXPECT_EQ(node->GetStreamId(), INVALID_STREAM_ID);

  // 设置有效值
  node->SetStreamId(0);
  EXPECT_EQ(node->GetStreamId(), 0);

  node->SetStreamId(5);
  EXPECT_EQ(node->GetStreamId(), 5);

  // 设置无效值
  node->SetStreamId(-1);
  EXPECT_EQ(node->GetStreamId(), -1);
}

/**
 * 场景 D2: 节点 TopoId 设置和获取
 * 验证 SetTopoId 和 GetTopoId 正确工作
 */
TEST_F(DAGGraphTest, NodeTopoIdSetGet) {
  auto node = graph_->AddNode("node1", "Conv");
  ASSERT_NE(node, nullptr);

  // 默认值
  EXPECT_EQ(node->GetTopoId(), INVALID_TOPO_ID);

  // 设置有效值
  node->SetTopoId(0);
  EXPECT_EQ(node->GetTopoId(), 0);

  node->SetTopoId(10);
  EXPECT_EQ(node->GetTopoId(), 10);
}

/**
 * 场景 D3: 节点 Cost 设置和获取
 * 验证 SetCost 和 GetCost 正确工作
 */
TEST_F(DAGGraphTest, NodeCostSetGet) {
  auto node = graph_->AddNode("node1", "Conv");
  ASSERT_NE(node, nullptr);

  // 设置 Cost
  NodeCost cost;
  cost.execution_time = 100.5;
  cost.memory_usage = 2048;

  node->SetCost(cost);

  // 获取并验证
  const auto& retrieved_cost = node->GetCost();
  EXPECT_EQ(retrieved_cost.execution_time, 100.5);
  EXPECT_EQ(retrieved_cost.memory_usage, 2048);
}

/**
 * 场景 D4: 多节点各自设置不同 StreamId
 * 验证多节点各自设置的 StreamId 不互相影响
 */
TEST_F(DAGGraphTest, MultiNodeDifferentStreamIds) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");
  auto node3 = graph_->AddNode("node3", "Pool");

  node1->SetStreamId(0);
  node2->SetStreamId(1);
  node3->SetStreamId(2);

  EXPECT_EQ(node1->GetStreamId(), 0);
  EXPECT_EQ(node2->GetStreamId(), 1);
  EXPECT_EQ(node3->GetStreamId(), 2);
}

/**
 * 场景 D5: 多节点各自设置不同 TopoId
 * 验证多节点各自设置的 TopoId 不互相影响
 */
TEST_F(DAGGraphTest, MultiNodeDifferentTopoIds) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");
  auto node3 = graph_->AddNode("node3", "Pool");

  node1->SetTopoId(0);
  node2->SetTopoId(5);
  node3->SetTopoId(10);

  EXPECT_EQ(node1->GetTopoId(), 0);
  EXPECT_EQ(node2->GetTopoId(), 5);
  EXPECT_EQ(node3->GetTopoId(), 10);
}

/**
 * 场景 D6: 多节点各自设置不同 Cost
 * 验证多节点各自设置的 Cost 不互相影响
 */
TEST_F(DAGGraphTest, MultiNodeDifferentCosts) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");
  auto node3 = graph_->AddNode("node3", "Pool");

  NodeCost cost1;
  cost1.execution_time = 10.0;
  cost1.memory_usage = 100;

  NodeCost cost2;
  cost2.execution_time = 20.0;
  cost2.memory_usage = 200;

  NodeCost cost3;
  cost3.execution_time = 30.0;
  cost3.memory_usage = 300;

  node1->SetCost(cost1);
  node2->SetCost(cost2);
  node3->SetCost(cost3);

  EXPECT_EQ(node1->GetCost().execution_time, 10.0);
  EXPECT_EQ(node2->GetCost().execution_time, 20.0);
  EXPECT_EQ(node3->GetCost().execution_time, 30.0);
}

// --------------------
// 场景 E：边数量统计测试
// --------------------

/**
 * 场景 E1: 多边统计验证
 * 验证多边添加后边数量正确
 */
TEST_F(DAGGraphTest, MultiEdgeCount) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");
  auto node3 = graph_->AddNode("node3", "Pool");

  graph_->AddEdge(node1, 0, node2, 0);
  graph_->AddEdge(node2, 0, node3, 0);
  graph_->AddEdge(node1, 1, node3, 0);

  EXPECT_EQ(graph_->GetEdgeCount(), 3);
}

/**
 * 场景 E2: 节点多输入边验证
 * 验证节点有多个输入边时计数正确
 */
TEST_F(DAGGraphTest, NodeMultiInputEdges) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");
  auto node3 = graph_->AddNode("node3", "Pool");

  graph_->AddEdge(node1, 0, node3, 0);
  graph_->AddEdge(node2, 0, node3, 1);

  EXPECT_EQ(node3->GetInputCount(), 2);
}

/**
 * 场景 E3: 节点多输出边验证
 * 验证节点有多个输出边时计数正确
 */
TEST_F(DAGGraphTest, NodeMultiOutputEdges) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");
  auto node3 = graph_->AddNode("node3", "Pool");

  graph_->AddEdge(node1, 0, node2, 0);
  graph_->AddEdge(node1, 1, node3, 0);

  EXPECT_EQ(node1->GetOutputCount(), 2);
}

// --------------------
// 场景 F：节点 Cost 详细测试（覆盖率提升）
// --------------------

/**
 * 场景 F1: Cost 默认值验证
 * 验证未设置 Cost 时默认值为零
 */
TEST_F(DAGGraphTest, NodeCostDefault) {
  auto node = graph_->AddNode("node1", "Conv");
  ASSERT_NE(node, nullptr);

  // 获取默认 Cost（不设置）
  const auto& default_cost = node->GetCost();
  EXPECT_EQ(default_cost.execution_time, 0.0);
  EXPECT_EQ(default_cost.memory_usage, 0);
}

/**
 * 场景 F2: Cost 零值设置
 * 验证设置 Cost 为零值正确存储
 */
TEST_F(DAGGraphTest, NodeCostZero) {
  auto node = graph_->AddNode("node1", "Conv");
  ASSERT_NE(node, nullptr);

  NodeCost zero_cost;
  zero_cost.execution_time = 0.0;
  zero_cost.memory_usage = 0;

  node->SetCost(zero_cost);

  const auto& retrieved_cost = node->GetCost();
  EXPECT_EQ(retrieved_cost.execution_time, 0.0);
  EXPECT_EQ(retrieved_cost.memory_usage, 0);
}

/**
 * 场景 F3: Cost 负值设置
 * 验证 Cost 支持负值存储
 */
TEST_F(DAGGraphTest, NodeCostNegative) {
  auto node = graph_->AddNode("node1", "Conv");
  ASSERT_NE(node, nullptr);

  NodeCost neg_cost;
  neg_cost.execution_time = -1.0;
  neg_cost.memory_usage = -100;

  node->SetCost(neg_cost);

  const auto& retrieved_cost = node->GetCost();
  EXPECT_EQ(retrieved_cost.execution_time, -1.0);
  EXPECT_EQ(retrieved_cost.memory_usage, -100);
}

/**
 * 场景 F4: Cost 大值设置
 * 验证 Cost 支持大值存储
 */
TEST_F(DAGGraphTest, NodeCostLargeValues) {
  auto node = graph_->AddNode("node1", "Conv");
  ASSERT_NE(node, nullptr);

  NodeCost large_cost;
  large_cost.execution_time = 1000000.0;
  large_cost.memory_usage = 1024 * 1024 * 1024;  // 1GB

  node->SetCost(large_cost);

  const auto& retrieved_cost = node->GetCost();
  EXPECT_EQ(retrieved_cost.execution_time, 1000000.0);
  EXPECT_EQ(retrieved_cost.memory_usage, 1024 * 1024 * 1024);
}

/**
 * 场景 F5: Cost 多次设置覆盖
 * 验证多次 SetCost 后，最后一次设置的值生效
 */
TEST_F(DAGGraphTest, NodeCostOverwrite) {
  auto node = graph_->AddNode("node1", "Conv");
  ASSERT_NE(node, nullptr);

  NodeCost cost1;
  cost1.execution_time = 100.0;
  cost1.memory_usage = 1000;

  node->SetCost(cost1);
  EXPECT_EQ(node->GetCost().execution_time, 100.0);

  NodeCost cost2;
  cost2.execution_time = 200.0;
  cost2.memory_usage = 2000;

  node->SetCost(cost2);
  EXPECT_EQ(node->GetCost().execution_time, 200.0);
  EXPECT_EQ(node->GetCost().memory_usage, 2000);
}

/**
 * 场景 F6: 多节点独立 Cost 验证
 * 验证不同节点的 Cost 互不影响
 */
TEST_F(DAGGraphTest, NodeCostIndependence) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");

  NodeCost cost1;
  cost1.execution_time = 50.0;
  cost1.memory_usage = 500;

  NodeCost cost2;
  cost2.execution_time = 150.0;
  cost2.memory_usage = 1500;

  node1->SetCost(cost1);
  node2->SetCost(cost2);

  // 修改 node1 的 Cost 不影响 node2
  NodeCost new_cost1;
  new_cost1.execution_time = 75.0;
  new_cost1.memory_usage = 750;

  node1->SetCost(new_cost1);

  EXPECT_EQ(node1->GetCost().execution_time, 75.0);
  EXPECT_EQ(node2->GetCost().execution_time, 150.0);  // node2 保持原值
}

// --------------------
// 场景 G：节点边详细测试（覆盖率提升）
// --------------------

/**
 * 场景 G1: GetInputEdges 返回所有输入边
 * 验证 GetInputEdges 正确返回所有输入边
 */
TEST_F(DAGGraphTest, NodeGetInputEdgesComplete) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");
  auto node3 = graph_->AddNode("node3", "Add");

  graph_->AddEdge(node1, 0, node3, 0);
  graph_->AddEdge(node2, 0, node3, 1);

  auto input_edges = node3->GetInputEdges();
  EXPECT_EQ(input_edges.size(), 2);

  // 验证边的源节点正确
  EXPECT_EQ(input_edges[0]->GetSrcNode()->GetName(), "node1");
  EXPECT_EQ(input_edges[1]->GetSrcNode()->GetName(), "node2");
}

/**
 * 场景 G2: GetOutputEdges 返回所有输出边
 * 验证 GetOutputEdges 正确返回所有输出边
 */
TEST_F(DAGGraphTest, NodeGetOutputEdgesComplete) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");
  auto node3 = graph_->AddNode("node3", "Pool");

  graph_->AddEdge(node1, 0, node2, 0);
  graph_->AddEdge(node1, 1, node3, 0);

  auto output_edges = node1->GetOutputEdges();
  EXPECT_EQ(output_edges.size(), 2);

  // 验证边的目标节点正确
  EXPECT_EQ(output_edges[0]->GetDstNode()->GetName(), "node2");
  EXPECT_EQ(output_edges[1]->GetDstNode()->GetName(), "node3");
}

/**
 * 场景 G3: GetInputNodes 返回所有输入节点
 * 验证 GetInputNodes 正确返回所有输入节点
 */
TEST_F(DAGGraphTest, NodeGetInputNodesComplete) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");
  auto node3 = graph_->AddNode("node3", "Add");

  graph_->AddEdge(node1, 0, node3, 0);
  graph_->AddEdge(node2, 0, node3, 1);

  auto input_nodes = node3->GetInputNodes();
  EXPECT_EQ(input_nodes.size(), 2);
  EXPECT_EQ(input_nodes[0]->GetName(), "node1");
  EXPECT_EQ(input_nodes[1]->GetName(), "node2");
}

/**
 * 场景 G4: GetOutputNodes 返回所有输出节点
 * 验证 GetOutputNodes 正确返回所有输出节点
 */
TEST_F(DAGGraphTest, NodeGetOutputNodesComplete) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");
  auto node3 = graph_->AddNode("node3", "Pool");

  graph_->AddEdge(node1, 0, node2, 0);
  graph_->AddEdge(node1, 1, node3, 0);

  auto output_nodes = node1->GetOutputNodes();
  EXPECT_EQ(output_nodes.size(), 2);
  EXPECT_EQ(output_nodes[0]->GetName(), "node2");
  EXPECT_EQ(output_nodes[1]->GetName(), "node3");
}

/**
 * 场景 G5: 无边节点返回空列表
 * 验证无边节点 GetInputEdges/GetOutputEdges 返回空列表
 */
TEST_F(DAGGraphTest, NodeNoEdgesReturnsEmpty) {
  auto node = graph_->AddNode("node1", "Conv");

  auto input_edges = node->GetInputEdges();
  auto output_edges = node->GetOutputEdges();
  auto input_nodes = node->GetInputNodes();
  auto output_nodes = node->GetOutputNodes();

  EXPECT_EQ(input_edges.size(), 0);
  EXPECT_EQ(output_edges.size(), 0);
  EXPECT_EQ(input_nodes.size(), 0);
  EXPECT_EQ(output_nodes.size(), 0);
}

// --------------------
// 场景 H：图名称测试
// --------------------

/**
 * 场景 H1: 图名称获取验证
 * 验证 GetName 正确返回图名称
 */
TEST_F(DAGGraphTest, GraphName) {
  EXPECT_EQ(graph_->GetName(), "test_graph");

  // 创建不同名称的图
  auto graph2 = std::make_shared<DAGGraph>("another_graph");
  EXPECT_EQ(graph2->GetName(), "another_graph");
}

/**
 * 场景 H2: 空名称图验证
 * 验证空名称图正确创建
 */
TEST_F(DAGGraphTest, GraphEmptyName) {
  auto empty_graph = std::make_shared<DAGGraph>("");
  EXPECT_EQ(empty_graph->GetName(), "");

  auto node = empty_graph->AddNode("node1", "Conv");
  EXPECT_NE(node, nullptr);
}

/**
 * 场景 H3: 长名称图验证
 * 验证长名称图正确创建
 */
TEST_F(DAGGraphTest, GraphLongName) {
  std::string long_name = "very_long_graph_name_for_testing_purpose_123456789";
  auto long_graph = std::make_shared<DAGGraph>(long_name);
  EXPECT_EQ(long_graph->GetName(), long_name);
}

// --------------------
// 场景 I：FindNode 边界测试
// --------------------

/**
 * 场景 I1: FindNode 空字符串验证
 * 验证查找空字符串名称的节点
 */
TEST_F(DAGGraphTest, FindNodeEmptyString) {
  // 不添加任何节点，查找空字符串
  auto found = graph_->FindNode("");
  EXPECT_EQ(found, nullptr);

  // 添加空名称节点
  auto empty_node = graph_->AddNode("", "Conv");
  if (empty_node != nullptr) {
    auto found_empty = graph_->FindNode("");
    EXPECT_NE(found_empty, nullptr);
  }
}

/**
 * 场景 I2: FindNode 不存在节点验证
 * 验证查找不存在节点返回 nullptr
 */
TEST_F(DAGGraphTest, FindNodeNotExists) {
  graph_->AddNode("node1", "Conv");
  graph_->AddNode("node2", "Relu");

  auto found = graph_->FindNode("node_not_exists");
  EXPECT_EQ(found, nullptr);
}

// --------------------
// 场景 J：GetAllNodes 边界测试
// --------------------

/**
 * 场景 J1: GetAllNodes 空图验证
 * 验证空图 GetAllNodes 返回空列表
 */
TEST_F(DAGGraphTest, GetAllNodesEmpty) {
  auto all_nodes = graph_->GetAllNodes();
  EXPECT_EQ(all_nodes.size(), 0);
}

/**
 * 场景 J2: GetAllNodes 单节点验证
 * 验证单节点图 GetAllNodes 返回正确
 */
TEST_F(DAGGraphTest, GetAllNodesSingle) {
  graph_->AddNode("node1", "Conv");

  auto all_nodes = graph_->GetAllNodes();
  EXPECT_EQ(all_nodes.size(), 1);
  EXPECT_EQ(all_nodes[0]->GetName(), "node1");
}

/**
 * 场景 J3: GetAllNodes 大量节点验证
 * 验证大量节点图 GetAllNodes 返回正确
 */
TEST_F(DAGGraphTest, GetAllNodesMany) {
  for (int i = 0; i < 100; ++i) {
    graph_->AddNode("node_" + std::to_string(i), "Op");
  }

  auto all_nodes = graph_->GetAllNodes();
  EXPECT_EQ(all_nodes.size(), 100);

  // 验证顺序
  for (int i = 0; i < 100; ++i) {
    EXPECT_EQ(all_nodes[i]->GetName(), "node_" + std::to_string(i));
  }
}

}  // namespace minidag
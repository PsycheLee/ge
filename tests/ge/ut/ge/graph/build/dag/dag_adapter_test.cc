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

#include "graph/build/stream/dag_adapter.h"
#include "graph/build/dag/dag_types.h"
#include "framework/common/ge_inner_error_codes.h"
#include "external/graph/graph.h"
#include "external/graph/operator.h"
#include "register/custom_pass_context_impl.h"

namespace minidag {

// 测试辅助：构建简单的 Graph（仅包含节点和控制边）
// 注意：数据边需要算子原型注册，在集成测试中使用 ge_running_env_faker
namespace {
ge::ConstGraphPtr BuildGraphWithNodes() {
  auto graph = std::make_shared<ge::Graph>("test_graph");

  // 创建节点（不带数据边）
  ge::Operator data1_op("data1", "Data");
  ge::Operator add1_op("add1", "Add");
  ge::Operator netoutput_op("NetOutput", "NetOutput");

  (void)graph->AddNodeByOp(data1_op);
  (void)graph->AddNodeByOp(add1_op);
  (void)graph->AddNodeByOp(netoutput_op);

  return graph;
}

ge::ConstGraphPtr BuildGraphWithControlEdge() {
  auto graph = std::make_shared<ge::Graph>("control_edge_graph");

  ge::Operator data1_op("data1", "Data");
  ge::Operator add1_op("add1", "Add");
  ge::Operator relu1_op("relu1", "Relu");
  ge::Operator netoutput_op("NetOutput", "NetOutput");

  auto data1 = graph->AddNodeByOp(data1_op);
  auto add1 = graph->AddNodeByOp(add1_op);
  auto relu1 = graph->AddNodeByOp(relu1_op);
  auto netoutput = graph->AddNodeByOp(netoutput_op);

  // 控制边不需要端口描述，可以直接添加
  graph->AddControlEdge(data1, relu1);
  graph->AddControlEdge(add1, netoutput);

  return graph;
}

ge::ConstGraphPtr BuildEmptyGraph() {
  auto graph = std::make_shared<ge::Graph>("empty_graph");
  return graph;
}

// 构建多节点图用于测试复杂场景
ge::ConstGraphPtr BuildMultiNodeGraph() {
  auto graph = std::make_shared<ge::Graph>("multi_node_graph");

  ge::Operator data1_op("data1", "Data");
  ge::Operator data2_op("data2", "Data");
  ge::Operator add1_op("add1", "Add");
  ge::Operator relu1_op("relu1", "Relu");
  ge::Operator netoutput_op("NetOutput", "NetOutput");

  auto data1 = graph->AddNodeByOp(data1_op);
  auto data2 = graph->AddNodeByOp(data2_op);
  auto add1 = graph->AddNodeByOp(add1_op);
  auto relu1 = graph->AddNodeByOp(relu1_op);
  auto netoutput = graph->AddNodeByOp(netoutput_op);

  // 控制边
  graph->AddControlEdge(data1, add1);
  graph->AddControlEdge(data2, add1);
  graph->AddControlEdge(add1, relu1);
  graph->AddControlEdge(relu1, netoutput);

  return graph;
}
}  // namespace

class DAGAdapterToGEStatusTest : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

// --------------------
// 场景 A：ToGEStatus 状态映射测试
// --------------------

/**
 * 场景 A1: SUCCESS 映射
 * 验证 graphStatus::SUCCESS 正确映射为 ge::GRAPH_SUCCESS
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusSuccess) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::SUCCESS), ge::GRAPH_SUCCESS);
}

/**
 * 场景 A2: FAILED 映射
 * 验证 graphStatus::FAILED 正确映射为 ge::GRAPH_FAILED
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusFailed) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::FAILED), ge::GRAPH_FAILED);
}

/**
 * 场景 A3: INVALID_NODE 映射
 * 验证 graphStatus::INVALID_NODE 正确映射为 ge::GRAPH_FAILED
 * （GE 无专门的"节点无效"错误码，使用通用失败码）
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusInvalidNode) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::INVALID_NODE), ge::GRAPH_FAILED);
}

/**
 * 场景 A4: INVALID_EDGE 映射
 * 验证 graphStatus::INVALID_EDGE 正确映射为 ge::GRAPH_FAILED
 * （GE 无专门的"边无效"错误码，使用通用失败码）
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusInvalidEdge) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::INVALID_EDGE), ge::GRAPH_FAILED);
}

/**
 * 场景 A5: DUPLICATE_NODE 映射
 * 验证 graphStatus::DUPLICATE_NODE 正确映射为 ge::GRAPH_FAILED
 * （GE 无专门的"节点已存在"错误码，使用通用失败码）
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusDuplicateNode) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::DUPLICATE_NODE), ge::GRAPH_FAILED);
}

/**
 * 场景 A6: NODE_NOT_FOUND 映射
 * 验证 graphStatus::NODE_NOT_FOUND 正确映射为 ge::GE_GRAPH_GRAPH_NODE_NULL
 * （表示节点相关失败，语义最接近）
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusNodeNotFound) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::NODE_NOT_FOUND), ge::GE_GRAPH_GRAPH_NODE_NULL);
}

/**
 * 场景 A7: 未知错误码映射
 * 验证未知错误码正确映射为 ge::GRAPH_FAILED
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusUnknown) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(static_cast<graphStatus>(999)), ge::GRAPH_FAILED);
}

// ============================================================================
// DAGAdapter 与 GE 联动测试（单元测试 - 不依赖算子原型注册）
// ============================================================================

class DAGAdapterGEIntegrationTest : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

// --------------------
// 场景 A：FromGEGraph 正确性
// --------------------

// A1: 节点数量正确
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_NodeCount) {
  auto ge_graph = BuildGraphWithNodes();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  EXPECT_EQ(dag->GetNodeCount(), 3);  // data1, add1, NetOutput
}

// A2: 控制边转换正确（数据边需要算子原型，在集成测试中验证）
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_ControlEdgeCount) {
  auto ge_graph = BuildGraphWithControlEdge();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  EXPECT_EQ(dag->GetEdgeCount(), 2);  // 2 控制边
}

// A3: 拓扑序正确（与 GE 拓扑序一致）
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_TopoOrder) {
  auto ge_graph = BuildGraphWithNodes();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  auto nodes = dag->GetAllNodes();
  EXPECT_EQ(nodes.size(), 3);
  // GE 拓扑序：data1 -> add1 -> NetOutput
  EXPECT_EQ(nodes[0]->GetTopoId(), 0);  // data1
  EXPECT_EQ(nodes[1]->GetTopoId(), 1);  // add1
  EXPECT_EQ(nodes[2]->GetTopoId(), 2);  // NetOutput
}

// A4: 节点类型正确
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_NodeTypes) {
  auto ge_graph = BuildGraphWithNodes();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  auto data1 = dag->FindNode("data1");
  ASSERT_NE(data1, nullptr);
  EXPECT_EQ(data1->GetType(), "Data");

  auto add1 = dag->FindNode("add1");
  ASSERT_NE(add1, nullptr);
  EXPECT_EQ(add1->GetType(), "Add");

  auto netoutput = dag->FindNode("NetOutput");
  ASSERT_NE(netoutput, nullptr);
  EXPECT_EQ(netoutput->GetType(), "NetOutput");
}

// --------------------
// 场景 B：多节点图测试
// --------------------

/**
 * 场景 B1: 多节点图节点数量验证
 * 验证多节点图转换正确
 */
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_MultiNodeCount) {
  auto ge_graph = BuildMultiNodeGraph();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  EXPECT_EQ(dag->GetNodeCount(), 5);  // data1, data2, add1, relu1, NetOutput
}

/**
 * 场景 B2: 多节点图边数量验证
 * 验证多节点图控制边转换正确
 */
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_MultiNodeEdgeCount) {
  auto ge_graph = BuildMultiNodeGraph();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  EXPECT_EQ(dag->GetEdgeCount(), 4);  // 4 控制边
}

/**
 * 场景 B3: 多节点图拓扑序验证
 * 验证多节点图拓扑序正确
 */
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_MultiNodeTopoOrder) {
  auto ge_graph = BuildMultiNodeGraph();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  auto nodes = dag->GetAllNodes();
  EXPECT_EQ(nodes.size(), 5);

  // 验证所有节点都有正确的 topo_id
  for (size_t i = 0; i < nodes.size(); ++i) {
    EXPECT_EQ(nodes[i]->GetTopoId(), static_cast<int64_t>(i));
  }
}

// --------------------
// 场景 C：节点查找和边关系测试
// --------------------

/**
 * 场景 C1: 节点输入边数量验证
 * 验证控制边正确设置后，输入边数量正确
 */
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_NodeInputEdgeCount) {
  auto ge_graph = BuildGraphWithControlEdge();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  auto relu1 = dag->FindNode("relu1");
  ASSERT_NE(relu1, nullptr);
  EXPECT_EQ(relu1->GetInputCount(), 1);  // data1 -> relu1

  auto netoutput = dag->FindNode("NetOutput");
  ASSERT_NE(netoutput, nullptr);
  EXPECT_EQ(netoutput->GetInputCount(), 1);  // add1 -> netoutput
}

/**
 * 场景 C2: 节点输出边数量验证
 * 验证控制边正确设置后，输出边数量正确
 */
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_NodeOutputEdgeCount) {
  auto ge_graph = BuildGraphWithControlEdge();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  auto data1 = dag->FindNode("data1");
  ASSERT_NE(data1, nullptr);
  EXPECT_EQ(data1->GetOutputCount(), 1);  // data1 -> relu1

  auto add1 = dag->FindNode("add1");
  ASSERT_NE(add1, nullptr);
  EXPECT_EQ(add1->GetOutputCount(), 1);  // add1 -> netoutput
}

/**
 * 场景 C3: 多节点图节点连接验证
 * 验证多节点图的节点连接关系
 */
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_MultiNodeConnections) {
  auto ge_graph = BuildMultiNodeGraph();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  // add1 有两个输入节点：data1 和 data2
  auto add1 = dag->FindNode("add1");
  ASSERT_NE(add1, nullptr);
  EXPECT_EQ(add1->GetInputCount(), 2);

  auto input_nodes = add1->GetInputNodes();
  EXPECT_EQ(input_nodes.size(), 2);

  // relu1 有一个输入节点：add1
  auto relu1 = dag->FindNode("relu1");
  ASSERT_NE(relu1, nullptr);
  auto relu_input_nodes = relu1->GetInputNodes();
  EXPECT_EQ(relu_input_nodes.size(), 1);
  EXPECT_EQ(relu_input_nodes[0]->GetName(), "add1");
}

// --------------------
// 场景 D：边界/异常场景
// --------------------

// D1: 空图转换
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_EmptyGraph) {
  auto ge_graph = BuildEmptyGraph();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  EXPECT_EQ(dag->GetNodeCount(), 0);
  EXPECT_EQ(dag->GetEdgeCount(), 0);
}

// D2: null 输入
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_NullInput) {
  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(nullptr, dag);
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}

// D3: DAGGraph 同名节点报错（ConvertNodes 严格报错验证）
TEST_F(DAGAdapterGEIntegrationTest, DAGGraph_DuplicateNode) {
  auto dag = std::make_shared<DAGGraph>("test_dag");

  auto node1 = dag->AddNode("node1", "Conv");
  ASSERT_NE(node1, nullptr);

  // 添加同名节点应返回 nullptr
  auto node2 = dag->AddNode("node1", "Relu");
  EXPECT_EQ(node2, nullptr);  // DAGGraph 拒绝同名节点
}

// D4: DAGGraph 边添加失败（nullptr 节点）
TEST_F(DAGAdapterGEIntegrationTest, DAGGraph_AddEdge_NullNode) {
  auto dag = std::make_shared<DAGGraph>("test_dag");

  auto node1 = dag->AddNode("node1", "Conv");
  auto node2 = dag->AddNode("node2", "Relu");

  // 尝试添加 nullptr 节点的边
  graphStatus ret = dag->AddEdge(nullptr, 0, node2, 0);
  EXPECT_EQ(ret, graphStatus::INVALID_NODE);

  ret = dag->AddEdge(node1, 0, nullptr, 0);
  EXPECT_EQ(ret, graphStatus::INVALID_NODE);
}

// --------------------
// 场景 E：边属性验证
// --------------------

/**
 * 场景 E1: 控制边端口验证
 * 验证控制边的端口值都为 -1
 */
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_ControlEdgePortValues) {
  auto ge_graph = BuildGraphWithControlEdge();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  auto edges = dag->GetAllEdges();
  EXPECT_EQ(edges.size(), 2);

  // 控制边的端口值应为 -1
  for (const auto& edge : edges) {
    EXPECT_EQ(edge->GetSrcPort(), -1);
    EXPECT_EQ(edge->GetDstPort(), -1);
  }
}

/**
 * 场景 E2: 边源节点和目标节点验证
 * 验证边的源节点和目标节点正确
 */
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_EdgeNodes) {
  auto ge_graph = BuildGraphWithControlEdge();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  auto edges = dag->GetAllEdges();
  EXPECT_EQ(edges.size(), 2);

  // 检查边的源节点和目标节点
  for (const auto& edge : edges) {
    auto src = edge->GetSrcNode();
    auto dst = edge->GetDstNode();
    ASSERT_NE(src, nullptr);
    ASSERT_NE(dst, nullptr);
    EXPECT_NE(src->GetName(), dst->GetName());
  }
}

/**
 * 场景 E3: 多节点图边属性验证
 * 验证多节点图边属性正确
 */
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_MultiNodeEdgeAttributes) {
  auto ge_graph = BuildMultiNodeGraph();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  auto edges = dag->GetAllEdges();
  EXPECT_EQ(edges.size(), 4);

  // 所有边都是控制边，端口为 -1
  for (const auto& edge : edges) {
    EXPECT_EQ(edge->GetSrcPort(), -1);
    EXPECT_EQ(edge->GetDstPort(), -1);
    EXPECT_NE(edge->GetSrcNode(), nullptr);
    EXPECT_NE(edge->GetDstNode(), nullptr);
  }
}

// --------------------
// 场景 F：节点属性验证
// --------------------

/**
 * 场景 F1: 节点 StreamId 默认值验证
 * 验证从 GE 图转换后节点 StreamId 为默认值 -1
 */
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_NodeStreamIdDefault) {
  auto ge_graph = BuildGraphWithNodes();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  auto nodes = dag->GetAllNodes();
  for (const auto& node : nodes) {
    EXPECT_EQ(node->GetStreamId(), INVALID_STREAM_ID);  // 默认值 -1
  }
}

/**
 * 场景 F2: 节点 StreamId 设置验证
 * 验证节点 StreamId 可以正确设置和读取
 */
TEST_F(DAGAdapterGEIntegrationTest, NodeStreamIdSetGet) {
  auto dag = std::make_shared<DAGGraph>("test_dag");
  auto node = dag->AddNode("node1", "Conv");
  ASSERT_NE(node, nullptr);

  EXPECT_EQ(node->GetStreamId(), INVALID_STREAM_ID);

  node->SetStreamId(5);
  EXPECT_EQ(node->GetStreamId(), 5);

  node->SetStreamId(0);
  EXPECT_EQ(node->GetStreamId(), 0);

  node->SetStreamId(-1);
  EXPECT_EQ(node->GetStreamId(), -1);
}

/**
 * 场景 F3: 节点 Cost 属性测试
 * 验证节点 Cost 属性可以正确设置和读取
 */
TEST_F(DAGAdapterGEIntegrationTest, NodeCostSetGet) {
  auto dag = std::make_shared<DAGGraph>("test_dag");
  auto node = dag->AddNode("node1", "Conv");
  ASSERT_NE(node, nullptr);

  NodeCost cost;
  cost.execution_time = 100.0;
  cost.memory_usage = 1024;

  node->SetCost(cost);
  const auto& retrieved_cost = node->GetCost();

  EXPECT_EQ(retrieved_cost.execution_time, 100.0);
  EXPECT_EQ(retrieved_cost.memory_usage, 1024);
}

// --------------------
// 场景 G：覆盖率补充测试
// --------------------

/**
 * 场景 G1: ToGEStatus 所有状态映射完整性
 * 验证所有 graphStatus 值都能正确映射到 ge::graphStatus
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusAllMappings) {
  // 测试所有已定义的 graphStatus 值
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::SUCCESS), ge::GRAPH_SUCCESS);
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::FAILED), ge::GRAPH_FAILED);
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::INVALID_NODE), ge::GRAPH_FAILED);
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::INVALID_EDGE), ge::GRAPH_FAILED);
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::NODE_NOT_FOUND), ge::GE_GRAPH_GRAPH_NODE_NULL);
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::DUPLICATE_NODE), ge::GRAPH_FAILED);
}

/**
 * 场景 G2: ToGEStatus 边界值测试
 * 验证超出范围的 graphStatus 值映射为 GRAPH_FAILED
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusBoundaryValues) {
  // 测试边界值和超出范围的值
  EXPECT_EQ(DAGAdapter::ToGEStatus(static_cast<graphStatus>(-1)), ge::GRAPH_FAILED);
  EXPECT_EQ(DAGAdapter::ToGEStatus(static_cast<graphStatus>(100)), ge::GRAPH_FAILED);
  EXPECT_EQ(DAGAdapter::ToGEStatus(static_cast<graphStatus>(255)), ge::GRAPH_FAILED);
}

/**
 * 场景 G3: FromGEGraph 多种节点类型测试
 * 验证不同节点类型的图转换正确
 */
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_VariousNodeTypes) {
  auto ge_graph = BuildMultiNodeGraph();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  // 验证各节点类型正确
  auto data1 = dag->FindNode("data1");
  ASSERT_NE(data1, nullptr);
  EXPECT_EQ(data1->GetType(), "Data");

  auto add1 = dag->FindNode("add1");
  ASSERT_NE(add1, nullptr);
  EXPECT_EQ(add1->GetType(), "Add");

  auto relu1 = dag->FindNode("relu1");
  ASSERT_NE(relu1, nullptr);
  EXPECT_EQ(relu1->GetType(), "Relu");
}

/**
 * 场景 G4: FromGEGraph 节点拓扑 ID 连续性验证
 * 验证节点按拓扑顺序分配 ID，从 0 开始连续递增
 */
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_TopoIdContinuity) {
  auto ge_graph = BuildGraphWithControlEdge();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  auto nodes = dag->GetAllNodes();
  // 验证拓扑 ID 连续
  for (size_t i = 0; i < nodes.size(); ++i) {
    EXPECT_EQ(nodes[i]->GetTopoId(), static_cast<int64_t>(i));
  }
}

/**
 * 场景 G5: DAGGraph 边查找验证
 * 验证 GetAllEdges 返回所有添加的边
 */
TEST_F(DAGAdapterGEIntegrationTest, DAGGraph_GetAllEdges) {
  auto dag = std::make_shared<DAGGraph>("test_dag");
  auto node1 = dag->AddNode("node1", "Conv");
  auto node2 = dag->AddNode("node2", "Relu");
  auto node3 = dag->AddNode("node3", "Pool");

  dag->AddEdge(node1, 0, node2, 0);
  dag->AddEdge(node2, 0, node3, 0);

  auto edges = dag->GetAllEdges();
  EXPECT_EQ(edges.size(), 2);

  // 验证边的源和目标节点
  EXPECT_EQ(edges[0]->GetSrcNode()->GetName(), "node1");
  EXPECT_EQ(edges[0]->GetDstNode()->GetName(), "node2");
  EXPECT_EQ(edges[1]->GetSrcNode()->GetName(), "node2");
  EXPECT_EQ(edges[1]->GetDstNode()->GetName(), "node3");
}

/**
 * 场景 G6: DAGGraph 节点删除场景验证（节点不存在）
 * 验证 FindNode 对不存在节点的处理
 */
TEST_F(DAGAdapterGEIntegrationTest, DAGGraph_FindNonExistentNode) {
  auto dag = std::make_shared<DAGGraph>("test_dag");
  dag->AddNode("node1", "Conv");

  auto found = dag->FindNode("nonexistent_node");
  EXPECT_EQ(found, nullptr);
}

/**
 * 场景 G7: DAGGraph 边端口值验证
 * 验证数据边和控制边的端口值正确
 */
TEST_F(DAGAdapterGEIntegrationTest, DAGGraph_EdgePortValues) {
  auto dag = std::make_shared<DAGGraph>("test_dag");
  auto node1 = dag->AddNode("node1", "Conv");
  auto node2 = dag->AddNode("node2", "Relu");

  // 数据边（正端口值）
  dag->AddEdge(node1, 0, node2, 1);
  auto edges = dag->GetAllEdges();
  EXPECT_EQ(edges.size(), 1);
  EXPECT_EQ(edges[0]->GetSrcPort(), 0);
  EXPECT_EQ(edges[0]->GetDstPort(), 1);

  // 控制边（负端口值）
  dag->AddEdge(node2, -1, node1, -1);
  edges = dag->GetAllEdges();
  EXPECT_EQ(edges.size(), 2);
  EXPECT_EQ(edges[1]->GetSrcPort(), -1);
  EXPECT_EQ(edges[1]->GetDstPort(), -1);
}

/**
 * 场景 G8: FromGEGraph 空节点列表图
 * 验证空图转换正确
 */
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_EmptyNodeList) {
  auto ge_graph = BuildEmptyGraph();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);
  EXPECT_EQ(dag->GetNodeCount(), 0);
  EXPECT_EQ(dag->GetEdgeCount(), 0);
}

/**
 * 场景 G9: DAGGraph 重复边添加验证
 * 验证添加多条相同边的处理
 */
TEST_F(DAGAdapterGEIntegrationTest, DAGGraph_MultipleEdgesSameNodes) {
  auto dag = std::make_shared<DAGGraph>("test_dag");
  auto node1 = dag->AddNode("node1", "Conv");
  auto node2 = dag->AddNode("node2", "Relu");

  // 添加多条边（不同端口）
  auto ret1 = dag->AddEdge(node1, 0, node2, 0);
  EXPECT_EQ(ret1, graphStatus::SUCCESS);

  auto ret2 = dag->AddEdge(node1, 1, node2, 1);
  EXPECT_EQ(ret2, graphStatus::SUCCESS);

  EXPECT_EQ(dag->GetEdgeCount(), 2);
}

/**
 * 场景 G10: FromGEGraph 多次转换一致性
 * 验证多次转换同一图结果一致
 */
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_MultipleConversions) {
  auto ge_graph = BuildGraphWithNodes();
  ASSERT_NE(ge_graph, nullptr);

  // 第一次转换
  std::shared_ptr<DAGGraph> dag1;
  auto ret1 = DAGAdapter::FromGEGraph(ge_graph, dag1);
  ASSERT_EQ(ret1, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag1, nullptr);

  // 第二次转换
  std::shared_ptr<DAGGraph> dag2;
  auto ret2 = DAGAdapter::FromGEGraph(ge_graph, dag2);
  ASSERT_EQ(ret2, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag2, nullptr);

  // 验证结果一致
  EXPECT_EQ(dag1->GetNodeCount(), dag2->GetNodeCount());
  EXPECT_EQ(dag1->GetEdgeCount(), dag2->GetEdgeCount());
}

// --------------------
// 场景 H：异常分支覆盖率测试
// --------------------

/**
 * 场景 H1: DAGGraph AddNode 重复节点
 * 验证添加同名节点返回 nullptr
 */
TEST_F(DAGAdapterGEIntegrationTest, DAGGraph_AddDuplicateNode) {
  auto dag = std::make_shared<DAGGraph>("test_dag");

  // 第一次添加成功
  auto node1 = dag->AddNode("node1", "Conv");
  EXPECT_NE(node1, nullptr);

  // 第二次添加同名节点失败
  auto node2 = dag->AddNode("node1", "Relu");
  EXPECT_EQ(node2, nullptr);  // 重复节点返回 nullptr

  // 验证只有一个节点
  EXPECT_EQ(dag->GetNodeCount(), 1);
}

/**
 * 场景 H2: DAGGraph AddEdge null 源节点
 * 验证 AddEdge 时源节点为 null 返回 INVALID_NODE
 */
TEST_F(DAGAdapterGEIntegrationTest, DAGGraph_AddEdgeNullSrc) {
  auto dag = std::make_shared<DAGGraph>("test_dag");
  auto dst = dag->AddNode("dst", "Relu");
  ASSERT_NE(dst, nullptr);

  // 源节点为 null
  auto ret = dag->AddEdge(nullptr, 0, dst, 0);
  EXPECT_EQ(ret, graphStatus::INVALID_NODE);

  // 验证没有边
  EXPECT_EQ(dag->GetEdgeCount(), 0);
}

/**
 * 场景 H3: DAGGraph AddEdge null 目标节点
 * 验证 AddEdge 时目标节点为 null 返回 INVALID_NODE
 */
TEST_F(DAGAdapterGEIntegrationTest, DAGGraph_AddEdgeNullDst) {
  auto dag = std::make_shared<DAGGraph>("test_dag");
  auto src = dag->AddNode("src", "Conv");
  ASSERT_NE(src, nullptr);

  // 目标节点为 null
  auto ret = dag->AddEdge(src, 0, nullptr, 0);
  EXPECT_EQ(ret, graphStatus::INVALID_NODE);

  // 验证没有边
  EXPECT_EQ(dag->GetEdgeCount(), 0);
}

/**
 * 场景 H4: DAGGraph AddEdge 两端都为 null
 * 验证 AddEdge 时两端节点都为 null 返回 INVALID_NODE
 */
TEST_F(DAGAdapterGEIntegrationTest, DAGGraph_AddEdgeBothNull) {
  auto dag = std::make_shared<DAGGraph>("test_dag");

  // 两端都为 null
  auto ret = dag->AddEdge(nullptr, 0, nullptr, 0);
  EXPECT_EQ(ret, graphStatus::INVALID_NODE);

  // 验证没有边
  EXPECT_EQ(dag->GetEdgeCount(), 0);
}

/**
 * 场景 H5: DAGGraph FindNode 不存在的节点
 * 验证 FindNode 对不存在节点返回 nullptr
 */
TEST_F(DAGAdapterGEIntegrationTest, DAGGraph_FindNonexistentNode_ReturnsNull) {
  auto dag = std::make_shared<DAGGraph>("test_dag");
  dag->AddNode("existing_node", "Conv");

  // 查找不存在的节点
  auto found = dag->FindNode("nonexistent_node");
  EXPECT_EQ(found, nullptr);
}

/**
 * 场景 H6: DAGGraph GetAllEdges 空 DAG
 * 验证空 DAG 的 GetAllEdges 返回空列表
 */
TEST_F(DAGAdapterGEIntegrationTest, DAGGraph_GetAllEdgesEmpty) {
  auto dag = std::make_shared<DAGGraph>("empty_dag");

  auto edges = dag->GetAllEdges();
  EXPECT_EQ(edges.size(), 0);
}

/**
 * 场景 H7: DAGGraph 控制边端口值验证
 * 验证控制边使用负端口值
 */
TEST_F(DAGAdapterGEIntegrationTest, DAGGraph_ControlEdgePortValues) {
  auto dag = std::make_shared<DAGGraph>("test_dag");
  auto node1 = dag->AddNode("node1", "Conv");
  auto node2 = dag->AddNode("node2", "Relu");

  // 添加控制边（负端口值表示控制边）
  auto ret = dag->AddEdge(node1, -1, node2, -1);
  EXPECT_EQ(ret, graphStatus::SUCCESS);

  auto edges = dag->GetAllEdges();
  EXPECT_EQ(edges.size(), 1);
  EXPECT_EQ(edges[0]->GetSrcPort(), -1);
  EXPECT_EQ(edges[0]->GetDstPort(), -1);
}

/**
 * 场景 H8: DAGNode 边属性验证
 * 验证 DAGNode 的 GetInputEdges/GetOutputEdges 返回正确
 */
TEST_F(DAGAdapterGEIntegrationTest, DAGNode_EdgeProperties) {
  auto dag = std::make_shared<DAGGraph>("test_dag");
  auto src = dag->AddNode("src", "Conv");
  auto dst = dag->AddNode("dst", "Relu");

  dag->AddEdge(src, 0, dst, 1);

  // 验证源节点的输出边
  auto src_outputs = src->GetOutputEdges();
  EXPECT_EQ(src_outputs.size(), 1);
  EXPECT_EQ(src_outputs[0]->GetSrcPort(), 0);
  EXPECT_EQ(src_outputs[0]->GetDstPort(), 1);

  // 验证目标节点的输入边
  auto dst_inputs = dst->GetInputEdges();
  EXPECT_EQ(dst_inputs.size(), 1);
}

/**
 * 场景 H9: DAGNode Count 方法验证
 * 验证 GetInputCount/GetOutputCount 返回正确数量
 */
TEST_F(DAGAdapterGEIntegrationTest, DAGNode_CountMethods) {
  auto dag = std::make_shared<DAGGraph>("test_dag");
  auto node1 = dag->AddNode("node1", "Conv");
  auto node2 = dag->AddNode("node2", "Relu");
  auto node3 = dag->AddNode("node3", "Pool");

  // node1 -> node2, node1 -> node3
  dag->AddEdge(node1, 0, node2, 0);
  dag->AddEdge(node1, 1, node3, 0);

  // node2 有 1 个输入，node3 有 1 个输入
  EXPECT_EQ(node2->GetInputCount(), 1);
  EXPECT_EQ(node3->GetInputCount(), 1);

  // node1 有 2 个输出
  EXPECT_EQ(node1->GetOutputCount(), 2);
}

// --------------------
// 场景 I：RefreshStreamIdsToGE 覆盖率测试
// --------------------

/**
 * 场景 I1: RefreshStreamIdsToGE null graph
 * 验证 null graph 时返回失败
 */
TEST_F(DAGAdapterGEIntegrationTest, RefreshStreamIdsToGE_NullGraph) {
  auto dag = std::make_shared<DAGGraph>("test_dag");
  dag->AddNode("node1", "Conv");

  ge::StreamPassContext context(10);
  auto ret = DAGAdapter::RefreshStreamIdsToGE(*dag, nullptr, context);
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}

/**
 * 场景 I2: RefreshStreamIdsToGE 空 DAG
 * 验证空 DAG 时返回成功
 */
TEST_F(DAGAdapterGEIntegrationTest, RefreshStreamIdsToGE_EmptyDAG) {
  auto ge_graph = BuildGraphWithNodes();
  ASSERT_NE(ge_graph, nullptr);

  auto empty_dag = std::make_shared<DAGGraph>("empty_dag");

  ge::StreamPassContext context(10);
  auto ret = DAGAdapter::RefreshStreamIdsToGE(*empty_dag, ge_graph, context);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}

/**
 * 场景 I3: RefreshStreamIdsToGE 正常流程
 * 验证正常 DAG 和 graph 时成功
 */
TEST_F(DAGAdapterGEIntegrationTest, RefreshStreamIdsToGE_NormalFlow) {
  auto ge_graph = BuildGraphWithNodes();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  // 设置有效的 stream_id
  auto nodes = dag->GetAllNodes();
  for (auto& node : nodes) {
    node->SetStreamId(0);  // 使用有效的 stream_id
  }

  ge::StreamPassContext context(0);
  ret = DAGAdapter::RefreshStreamIdsToGE(*dag, ge_graph, context);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}

/**
 * 场景 I4: RefreshStreamIdsToGE 节点不匹配
 * 验证 DAG 中有节点不在 GE graph 中时跳过
 */
TEST_F(DAGAdapterGEIntegrationTest, RefreshStreamIdsToGE_NodeNotInGE) {
  auto ge_graph = BuildGraphWithNodes();
  ASSERT_NE(ge_graph, nullptr);

  // 创建包含不匹配节点的 DAG
  auto dag = std::make_shared<DAGGraph>("test_dag");
  auto node = dag->AddNode("nonexistent_node", "Conv");
  node->SetStreamId(0);

  ge::StreamPassContext context(0);
  auto ret = DAGAdapter::RefreshStreamIdsToGE(*dag, ge_graph, context);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);  // 跳过不匹配节点
}

/**
 * 场景 I5: RefreshStreamIdsToGE INVALID_STREAM_ID
 * 验证节点有 INVALID_STREAM_ID 时跳过
 */
TEST_F(DAGAdapterGEIntegrationTest, RefreshStreamIdsToGE_InvalidStreamId) {
  auto ge_graph = BuildGraphWithNodes();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  // 设置 INVALID_STREAM_ID
  auto nodes = dag->GetAllNodes();
  for (auto& node : nodes) {
    node->SetStreamId(INVALID_STREAM_ID);
  }

  ge::StreamPassContext context(10);
  ret = DAGAdapter::RefreshStreamIdsToGE(*dag, ge_graph, context);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);  // 跳过所有节点
}

/**
 * 场景 I6: RefreshStreamIdsToGE stream_id 超出范围
 * 验证 stream_id 超出 context 范围时返回失败
 */
TEST_F(DAGAdapterGEIntegrationTest, RefreshStreamIdsToGE_StreamIdOutOfRange) {
  auto ge_graph = BuildGraphWithNodes();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  // 设置超出范围的 stream_id
  auto nodes = dag->GetAllNodes();
  for (auto& node : nodes) {
    node->SetStreamId(100);  // 超出 context 的 current_max_stream_id
  }

  ge::StreamPassContext context(0);  // current_max_stream_id = 0
  ret = DAGAdapter::RefreshStreamIdsToGE(*dag, ge_graph, context);
  // SetStreamId 会失败因为 stream_id > current_max_stream_id
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}

}  // namespace minidag
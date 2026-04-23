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
#include <ge_running_env/ge_running_env_faker.h>
#include <ge_running_env/fake_op.h>
#include <common/share_graph.h>
#include "api/gelib/gelib.h"
#include "graph/build/stream/dag_adapter.h"
#include "graph/build/dag/dag_stream_allocator.h"
#include "graph/build/dag/dag_types.h"
#include "engines/manager/engine_manager/dnnengine_manager.h"
#include <graph_utils_ex.h>

namespace minidag {

class DAGAdapterIntegrationTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    std::map<std::string, std::string> options;
    EXPECT_EQ(ge::GELib::Initialize(options), ge::SUCCESS);
    ge::GELib::GetInstance()->OpsKernelManagerObj().ops_kernel_store_.clear();

    ge::GeRunningEnvFaker().Reset()
      .Install(ge::FakeEngine("DNN_VM_GE_LOCAL").KernelInfoStore("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(ge::FakeEngine("AIcoreEngine").KernelInfoStore("AIcoreEngine"))
      .Install(ge::FakeOp(ge::DATA).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(ge::FakeOp(ge::NETOUTPUT).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(ge::FakeOp("Add").InfoStoreAndBuilder("AIcoreEngine"))
      .Install(ge::FakeOp("Conv").InfoStoreAndBuilder("AIcoreEngine"))
      .Install(ge::FakeOp("Relu").InfoStoreAndBuilder("AIcoreEngine"))
      .Install(ge::FakeOp("Pool").InfoStoreAndBuilder("AIcoreEngine"))
      .Install(ge::FakeOp("Abs").InfoStoreAndBuilder("AIcoreEngine"));

    // Engine config
    ge::EngineConfPtr conf1 = std::make_shared<ge::EngineConf>();
    conf1->id = "AIcoreEngine";
    conf1->scheduler_id = "scheduler";

    ge::EngineConfPtr conf2 = std::make_shared<ge::EngineConf>();
    conf2->id = "DNN_VM_GE_LOCAL";
    conf2->scheduler_id = "scheduler";
    conf2->skip_assign_stream = true;
    conf2->attach = true;

    ge::SchedulerConf scheduler_conf;
    scheduler_conf.cal_engines[conf1->id] = conf1;
    scheduler_conf.cal_engines[conf2->id] = conf2;

    auto instance_ptr = ge::GELib::GetInstance();
    instance_ptr->DNNEngineManagerObj().schedulers_["scheduler"] = scheduler_conf;
  }

  static void TearDownTestSuite() {
    ge::GeRunningEnvFaker().Reset();
    ge::GELib::GetInstance()->Finalize();
  }

  // 辅助方法：从 ComputeGraphPtr 转换为 ConstGraphPtr
  static ge::ConstGraphPtr ToConstGraphPtr(const ge::ComputeGraphPtr& compute_graph) {
    auto graph_ptr = ge::GraphUtilsEx::CreateGraphPtrFromComputeGraph(compute_graph);
    return graph_ptr;  // GraphPtr 可隐式转换为 ConstGraphPtr
  }
};

// --------------------
// 场景 C：端到端流程测试（使用 ShareGraph）
// --------------------

// C1: 简单图端到端流程（Data→Add→NetOutput）
TEST_F(DAGAdapterIntegrationTest, EndToEnd_SimpleGraph) {
  // 1. 使用 ShareGraph 构建 GE ComputeGraph
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  // 2. 转换为 ConstGraphPtr
  auto ge_graph = ToConstGraphPtr(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  // 3. 转换为 DAGGraph
  auto dag = DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  // 4. 调用 ByTopological 分配 stream
  StreamAllocConfig config{-1, 0};  // 无上限
  DagStreamAllocator::ByTopological(*dag, config);

  // 5. 验证分配结果
  EXPECT_GT(config.required_streams, 0);
  for (auto& node : dag->GetAllNodes()) {
    EXPECT_GE(node->GetStreamId(), 0);
  }
}

// C2: 多节点图端到端流程
TEST_F(DAGAdapterIntegrationTest, EndToEnd_MultiNodeGraph) {
  auto compute_graph = gert::ShareGraph::BuildStaticAbsReluExpAddNodeGraph();
  ASSERT_NE(compute_graph, nullptr);

  auto ge_graph = ToConstGraphPtr(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  auto dag = DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByTopological(*dag, config);

  EXPECT_GT(config.required_streams, 0);
}

// --------------------
// 场景 E：ByTopological 算法测试
// --------------------

// E1: ByTopological 无上限场景
TEST_F(DAGAdapterIntegrationTest, ByTopological_NoLimit) {
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  auto ge_graph = ToConstGraphPtr(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  auto dag = DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  StreamAllocConfig config{-1, 0};  // max_stream_id = -1（无上限）
  DagStreamAllocator::ByTopological(*dag, config);

  // 验证各节点 stream_id >= 0
  for (auto& node : dag->GetAllNodes()) {
    EXPECT_GE(node->GetStreamId(), 0);
  }

  // 验证 required_streams = 实际使用数量
  EXPECT_GT(config.required_streams, 0);
}

// E2: ByTopological 有上限场景
TEST_F(DAGAdapterIntegrationTest, ByTopological_WithLimit) {
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  auto ge_graph = ToConstGraphPtr(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  auto dag = DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  StreamAllocConfig config{2, 0};  // max_stream_id = 2
  DagStreamAllocator::ByTopological(*dag, config);

  // 验证 stream_id 循环分配在 [0, 1, 2] 范围内
  for (auto& node : dag->GetAllNodes()) {
    EXPECT_GE(node->GetStreamId(), 0);
    EXPECT_LE(node->GetStreamId(), 2);
  }

  EXPECT_LE(config.required_streams, 3);
}

// E3: Data/NetOutput 固定 stream 0
TEST_F(DAGAdapterIntegrationTest, ByTopological_DataNetOutputFixedStream0) {
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  auto ge_graph = ToConstGraphPtr(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  auto dag = DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  StreamAllocConfig config{1, 0};  // 上限为 1
  DagStreamAllocator::ByTopological(*dag, config);

  // 验证 Data 和 NetOutput 节点始终分配 stream 0
  auto data_nodes = dag->GetInputNodes();
  for (auto& node : data_nodes) {
    EXPECT_EQ(node->GetStreamId(), 0);
  }

  auto output_nodes = dag->GetOutputNodes();
  for (auto& node : output_nodes) {
    EXPECT_EQ(node->GetStreamId(), 0);
  }
}

// E4: required_streams 计算正确
TEST_F(DAGAdapterIntegrationTest, ByTopological_RequiredStreamsCorrect) {
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  auto ge_graph = ToConstGraphPtr(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  auto dag = DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByTopological(*dag, config);

  // 找到实际最大 stream_id
  int64_t max_stream_id = 0;
  for (auto& node : dag->GetAllNodes()) {
    max_stream_id = std::max(max_stream_id, node->GetStreamId());
  }

  // 验证 required_streams = max_stream_id + 1
  EXPECT_EQ(config.required_streams, max_stream_id + 1);
}

}  // namespace minidag
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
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
#include "graph/build/stream/dag_stream_allocator_pass.h"
#include "graph_utils_ex.h"
#include "api/gelib/gelib.h"

namespace {

class DagStreamAllocatorPassUTTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    std::map<std::string, std::string> options;
    EXPECT_EQ(ge::GELib::Initialize(options), ge::SUCCESS);
    ge::GELib::GetInstance()->OpsKernelManagerObj().ops_kernel_store_.clear();

    GeRunningEnvFaker().Reset()
      .Install(FakeEngine("DNN_VM_GE_LOCAL").KernelInfoStore("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(FakeEngine("AIcoreEngine").KernelInfoStore("AIcoreEngine"))
      .Install(FakeOp(ge::DATA).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(FakeOp(ge::NETOUTPUT).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(FakeOp(ge::ADD).InfoStoreAndBuilder("AIcoreEngine"));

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
    GeRunningEnvFaker().Reset();
    ge::GELib::GetInstance()->Finalize();
  }
};

/**
 * 测试 RunMiniDAGStreamPass 正常执行
 */
TEST_F(DagStreamAllocatorPassUTTest, RunPass_Success) {
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  auto ge_graph = ge::GraphUtilsEx::CreateGraphPtrFromComputeGraph(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  ge::StreamPassContext context;
  auto ret = minidag::RunMiniDAGStreamPass(ge_graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);
}

/**
 * 测试 RunMiniDAGStreamPass 空图处理
 */
TEST_F(DagStreamAllocatorPassUTTest, RunPass_NullGraph) {
  ge::StreamPassContext context;
  auto ret = minidag::RunMiniDAGStreamPass(nullptr, context);
  EXPECT_EQ(ret, ge::FAILED);
}

/**
 * 测试 RunMiniDAGStreamPass 多次执行
 */
TEST_F(DagStreamAllocatorPassUTTest, RunPass_MultipleExecution) {
  auto compute_graph1 = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph1, nullptr);
  auto ge_graph1 = ge::GraphUtilsEx::CreateGraphPtrFromComputeGraph(compute_graph1);

  auto compute_graph2 = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph2, nullptr);
  auto ge_graph2 = ge::GraphUtilsEx::CreateGraphPtrFromComputeGraph(compute_graph2);

  ge::StreamPassContext context1, context2;

  auto ret1 = minidag::RunMiniDAGStreamPass(ge_graph1, context1);
  auto ret2 = minidag::RunMiniDAGStreamPass(ge_graph2, context2);

  EXPECT_EQ(ret1, ge::SUCCESS);
  EXPECT_EQ(ret2, ge::SUCCESS);
}

}  // namespace
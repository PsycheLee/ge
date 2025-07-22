/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>

#include "macro_utils/dt_public_scope.h"

#include "ge_graph_dsl/graph_dsl.h"
#include "macro_utils/dt_public_scope.h"
#include "dflow/inc/data_flow/pne/process_node_engine.h"
#include "dflow/compiler/ps/ps_process_node_engine.h"
#include "dflow/compiler/npu/npu_process_node_engine_impl.h"
#include "exec_runtime/execution_runtime.h"
#include "dflow/compiler/partition/parallel_partition/parallel_option_parser.h"
#include "macro_utils/dt_public_unscope.h"

using namespace testing;

namespace ge {
const std::string ATTR_NAME_SERVING_WORKER_LIST = "_serving_worker_list";
class PsProcessNodeEngineTest : public testing::Test {
 protected:
  void SetUp() {}
  void TearDown() {}
};

namespace {
class MockNpuEngineImpl : public NpuProcessNodeEngineImpl {
 public:
  explicit MockNpuEngineImpl(GraphManager *graph_manager) : NpuProcessNodeEngineImpl(graph_manager) {}

  Status BuildGraph(ComputeGraphPtr &compute_graph, PneModelPtr &model) override {
    auto ge_root_model = MakeShared<GeRootModel>();
    EXPECT_EQ(ge_root_model->Initialize(compute_graph), SUCCESS);
    ge_root_model->SetModelName(compute_graph->GetName());
    ge_root_model->subgraph_instance_name_to_model_[compute_graph->GetName()] = std::make_shared<GeModel>();
    model = ge_root_model;
    return SUCCESS;
  }
};
}  // namespace

TEST_F(PsProcessNodeEngineTest, BuildGraph_Success_PsNodeEngine) {
  DEF_GRAPH(dynamic_graph) {
    auto data_0 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG(EMBEDDING_TABLE_FIND).InCnt(1).OutCnt(1)
                              .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS").Attr(ATTR_NAME_TAG_ID, 0)
                              .Attr(ATTR_NAME_MAX_KEY_NUM, 100).Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                              .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("Node_Output", net_output));
  };
  std::vector<int32_t> serving_worker_list = {0, 1};
  auto root_graph = ToComputeGraph(dynamic_graph);
  for (const auto &node : root_graph->GetDirectNode()) {
    if (node->GetType() == EMBEDDING_TABLE_FIND) {
      auto op_desc = node->GetOpDesc();
      (void)AttrUtils::SetListInt(op_desc, ATTR_NAME_SERVING_WORKER_LIST, serving_worker_list);
    }
  }
  auto root_model = MakeShared<GeRootModel>();
  EXPECT_EQ(root_model->Initialize(root_graph), SUCCESS);
  root_model->SetModelName(root_graph->GetName());
  root_model->subgraph_instance_name_to_model_[root_graph->GetName()] = std::make_shared<GeModel>();
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  uint32_t graph_id = 1U;
  root_graph->SetGraphID(graph_id);

  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  EXPECT_EQ(graph_manager.AddGraphForBuild(graph_id, root_graph, {}), SUCCESS);

  std::map<std::string, std::string> graph_option = GetThreadLocalContext().GetAllGraphOptions();
  graph_option[OPTION_MAX_KEY_NUM] = "100";
  graph_option[OPTION_EMBEDDING_DIM] = "4";
  GetThreadLocalContext().SetGraphOption(graph_option);

  auto npu_engine = std::make_shared<PsProcessNodeEngine>();
  npu_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  PneModelPtr pneModel;
  NodePtr nodePtr;
  string engineName = npu_engine->GetEngineName(nodePtr);
  auto ret = npu_engine->BuildGraph(root_graph, pneModel);
  EXPECT_EQ(ret, SUCCESS);
  graph_option[OPTION_MAX_KEY_NUM] = "";
  graph_option[OPTION_EMBEDDING_DIM] = "";
}

TEST_F(PsProcessNodeEngineTest, BuildGraph_Success_PsNodeEngine1) {
  std::vector<int32_t> serving_worker_list = {0, 1};
  DEF_GRAPH(dynamic_graph) {
    auto data_0 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG(EMBEDDING_TABLE_FIND_AND_INIT).InCnt(1).OutCnt(1)
                              .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS").Attr(ATTR_NAME_TAG_ID, 0)
                              .Attr(ATTR_NAME_MAX_KEY_NUM, 100).Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                              .Attr(ATTR_NAME_SERVING_WORKER_LIST, serving_worker_list)
                              .Attr(ATTR_NAME_USE_COUNTER_FILTER, 1)
                              .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(dynamic_graph);
  for (const auto &node : root_graph->GetDirectNode()) {
    if (node->GetType() == EMBEDDING_TABLE_FIND_AND_INIT) {
      auto op_desc = node->GetOpDesc();
      (void)AttrUtils::SetListInt(op_desc, ATTR_NAME_SERVING_WORKER_LIST, serving_worker_list);
    }
  }
  auto root_model = MakeShared<GeRootModel>();
  EXPECT_EQ(root_model->Initialize(root_graph), SUCCESS);
  root_model->SetModelName(root_graph->GetName());
  root_model->subgraph_instance_name_to_model_[root_graph->GetName()] = std::make_shared<GeModel>();
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  uint32_t graph_id = 1U;
  root_graph->SetGraphID(graph_id);

  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  EXPECT_EQ(graph_manager.AddGraphForBuild(graph_id, root_graph, {}), SUCCESS);

  std::map<std::string, std::string> graph_option = GetThreadLocalContext().GetAllGraphOptions();
  graph_option[OPTION_MAX_KEY_NUM] = "100";
  graph_option[OPTION_EMBEDDING_DIM] = "4";
  GetThreadLocalContext().SetGraphOption(graph_option);

  auto npu_engine = std::make_shared<PsProcessNodeEngine>();
  npu_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  PneModelPtr pneModel;
  NodePtr nodePtr;
  string engineName = npu_engine->GetEngineName(nodePtr);
  auto ret = npu_engine->BuildGraph(root_graph, pneModel);
  EXPECT_EQ(ret, SUCCESS);
  graph_option[OPTION_MAX_KEY_NUM] = "";
  graph_option[OPTION_EMBEDDING_DIM] = "";
}

TEST_F(PsProcessNodeEngineTest, BuildGraph_Success_NotEmbeddingNode) {
  DEF_GRAPH(dynamic_graph) {
    auto data_0 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("fake_op").InCnt(1).OutCnt(1)
                                 .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU").Attr(ATTR_NAME_TAG_ID, 0)
                                 .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(dynamic_graph);
  auto root_model = MakeShared<GeRootModel>();
  EXPECT_EQ(root_model->Initialize(root_graph), SUCCESS);
  root_model->SetModelName(root_graph->GetName());
  root_model->subgraph_instance_name_to_model_[root_graph->GetName()] = std::make_shared<GeModel>();
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  uint32_t graph_id = 1U;
  root_graph->SetGraphID(graph_id);

  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  EXPECT_EQ(graph_manager.AddGraphForBuild(graph_id, root_graph, {}), SUCCESS);

  std::map<std::string, std::string> graph_option = GetThreadLocalContext().GetAllGraphOptions();
  graph_option[OPTION_MAX_KEY_NUM] = "100";
  graph_option[OPTION_EMBEDDING_DIM] = "4";
  GetThreadLocalContext().SetGraphOption(graph_option);

  auto npu_engine = std::make_shared<PsProcessNodeEngine>();
  npu_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  PneModelPtr pneModel;
  NodePtr nodePtr;
  string engineName = npu_engine->GetEngineName(nodePtr);
  auto ret = npu_engine->BuildGraph(root_graph, pneModel);
  EXPECT_EQ(ret, SUCCESS);
  graph_option[OPTION_MAX_KEY_NUM] = "";
  graph_option[OPTION_EMBEDDING_DIM] = "";
}

TEST_F(PsProcessNodeEngineTest, BuildGraph_EmbeddingTableExport_Success) {
  DEF_GRAPH(dynamic_graph) {
    auto embedding_save_op = OP_CFG(EMBEDDING_TABLE_EXPORT).InCnt(0).OutCnt(1)
                                 .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    auto netoutput_op = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_INT32, {-1});
    CHAIN(NODE("Node_save", embedding_save_op)->NODE("Node_output", netoutput_op));
  };
  auto root_graph = ToComputeGraph(dynamic_graph);
  auto root_model = MakeShared<GeRootModel>();
  EXPECT_EQ(root_model->Initialize(root_graph), SUCCESS);
  root_model->SetModelName(root_graph->GetName());
  root_model->subgraph_instance_name_to_model_[root_graph->GetName()] = std::make_shared<GeModel>();
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  uint32_t graph_id = 1U;
  root_graph->SetGraphID(graph_id);

  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  EXPECT_EQ(graph_manager.AddGraphForBuild(graph_id, root_graph, {}), SUCCESS);
  auto ps_engine = std::make_shared<PsProcessNodeEngine>();
  ps_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));

  PneModelPtr pneModel;
  auto ret = ps_engine->BuildGraph(root_graph, pneModel);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(PsProcessNodeEngineTest, BuildGraph_EmbeddingTableEvict_Success) {
  DEF_GRAPH(dynamic_graph) {
    auto embedding_evict_op = OP_CFG(EMBEDDING_TABLE_EVICT).InCnt(0).OutCnt(1)
                                 .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS");
    auto netoutput_op = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_INT32, {-1});
    CHAIN(NODE("Node_evict", embedding_evict_op)->NODE("Node_output", netoutput_op));
  };
  auto root_graph = ToComputeGraph(dynamic_graph);
  auto root_model = MakeShared<GeRootModel>();
  EXPECT_EQ(root_model->Initialize(root_graph), SUCCESS);
  root_model->SetModelName(root_graph->GetName());
  root_model->subgraph_instance_name_to_model_[root_graph->GetName()] = std::make_shared<GeModel>();
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  uint32_t graph_id = 1U;
  root_graph->SetGraphID(graph_id);

  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  EXPECT_EQ(graph_manager.AddGraphForBuild(graph_id, root_graph, {}), SUCCESS);
  auto ps_engine = std::make_shared<PsProcessNodeEngine>();
  ps_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));

  PneModelPtr pneModel;
  auto ret = ps_engine->BuildGraph(root_graph, pneModel);
  EXPECT_EQ(ret, SUCCESS);
}


TEST_F(PsProcessNodeEngineTest, BuildGraph_EmbeddingApplyAdam_Success) {
  DEF_GRAPH(dynamic_graph) {
    auto data_op = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto embedding_apply_adam_op = OP_CFG(EMBEDDING_APPLY_ADAM).InCnt(1).OutCnt(1)
                                       .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS").Attr(ATTR_NAME_TAG_ID, 0)
                                       .Attr(ATTR_NAME_MAX_KEY_NUM, 100).Attr(ATTR_NAME_EMBEDDING_DIM, 4)
                                       .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto output_op = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_INT32, {-1});
    CHAIN(NODE("_arg_0", data_op)->NODE("Node_apply_adam", embedding_apply_adam_op)->NODE("Node_output", output_op));
  };
  auto root_graph = ToComputeGraph(dynamic_graph);
  auto root_model = MakeShared<GeRootModel>();
  EXPECT_EQ(root_model->Initialize(root_graph), SUCCESS);
  root_model->SetModelName(root_graph->GetName());
  root_model->subgraph_instance_name_to_model_[root_graph->GetName()] = std::make_shared<GeModel>();
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  uint32_t graph_id = 100U;
  root_graph->SetGraphID(graph_id);
  std::map<std::string, std::string> graph_option = GetThreadLocalContext().GetAllGraphOptions();
  graph_option[OPTION_MAX_KEY_NUM] = "100";
  graph_option[OPTION_EMBEDDING_DIM] = "4";
  graph_option[OPTION_USE_COUNTER_FILTER] = "1";
  GetThreadLocalContext().SetGraphOption(graph_option);

  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  EXPECT_EQ(graph_manager.AddGraphForBuild(graph_id, root_graph, {}), SUCCESS);
  auto ps_engine = std::make_shared<PsProcessNodeEngine>();
  ps_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  PneModelPtr pneModel;
  auto ret = ps_engine->BuildGraph(root_graph, pneModel);
  EXPECT_EQ(ret, SUCCESS);

  graph_option.erase(OPTION_MAX_KEY_NUM);
  graph_option.erase(OPTION_EMBEDDING_DIM);
  GetThreadLocalContext().SetGraphOption(graph_option);
}
}  // namespace ge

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
#include "dflow/compiler/partition/parallel_partition/parallel_partitioner.h"
#include "dflow/compiler/partition/parallel_partition/parallel_strategy_parser.h"
#include "dflow/compiler/partition/parallel_partition/parallel_option_parser.h"
#include "dflow/base/manager/process_node_engine_manager.h"
#include "dflow/compiler/udf/udf_process_node_engine.h"
#include "common/path_utils.h"
#include "common/env_path.h"
#include "graph/partition/base_partitioner.h"
#include "framework/common/types.h"
#include "local_engine/engine/host_cpu_engine.h"
#include "hybrid/common/npu_memory_allocator.h"
#include "graph/normal_graph/compute_graph_impl.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/manager/graph_manager.h"
#include "graph/ge_context.h"
#include "graph/utils/graph_utils_ex.h"
#include "exec_runtime/execution_runtime.h"
#include "depends/mmpa/src/mmpa_stub.h"

namespace ge {
namespace {
// version="1": first version for parallel strategy
constexpr int32_t kParallelStrategyVersion = 1;
// defined for parallel option
const char_t *const kGraphParallelOption = "graph_parallel_option";
const char_t *const kGraphParallelGraphId = "graph_id";  // option
const char_t *const kGraphParallelVersion = "version";   // option
const char_t *const kPipelineParallelOption = "pipeline_parallel_option";
const char_t *const kScheduleOptVirtualStageNum = "schedule_opt_virtual_stage_num";  // option
const char_t *const kAutoPipeline = "auto";
const char_t *const kGraphParallelStrategy = "graph_parallel_strategy";  // option by auto
const char_t *const kPipeStageNum = "pipe_stage_num";
// defined for pipe stages
const char_t *const kPipeStages = "pipe_stages";
const char_t *const kStageName = "stage_name";
const char_t *const kStageOrder = "stage_order";
const char_t *const kMappingLogicDevice = "mapping_device";
void *mock_handle = nullptr;
void *mock_method = nullptr;
}

GeTensorDescPtr CreateTensorDesc(std::initializer_list<int64_t> shape, Format format = FORMAT_NCHW,
                                 DataType data_type = DT_FLOAT) {
  GeShape ge_shape{vector<int64_t>(shape)};
  GeTensorDescPtr tensor_desc = std::make_shared<GeTensorDesc>();
  tensor_desc->SetShape(ge_shape);
  tensor_desc->SetFormat(format);
  tensor_desc->SetDataType(data_type);
  return tensor_desc;
}

class NodeBuilder {
 public:
  NodeBuilder(const std::string &name, const std::string &type) { op_desc_ = std::make_shared<OpDesc>(name, type); }

  NodeBuilder &AddInputDesc(std::initializer_list<int64_t> shape = {1, 1, 224, 224}, Format format = FORMAT_NCHW,
                            DataType data_type = DT_FLOAT) {
    op_desc_->AddInputDesc(CreateTensorDesc(shape, format, data_type)->Clone());
    return *this;
  }

  NodeBuilder &AddOutputDesc(std::initializer_list<int64_t> shape = {1, 1, 224, 224}, Format format = FORMAT_NCHW,
                             DataType data_type = DT_FLOAT) {
    op_desc_->AddOutputDesc(CreateTensorDesc(shape, format, data_type)->Clone());
    return *this;
  }

  NodeBuilder &AddOutputDesc(GeTensorDescPtr tensor_desc) {
    op_desc_->AddOutputDesc(tensor_desc->Clone());
    return *this;
  }

  NodePtr Build(const ComputeGraphPtr &graph) {
    NodePtr node = graph->AddNode(op_desc_);
    return node;
  }

 private:
  OpDescPtr op_desc_;
};

class MockMmpa : public MmpaStubApiGe {
 public:
  void *DlOpen(const char *file_name, int32_t mode) override {
    return mock_handle;
  }
  void *DlSym(void *handle, const char *func_name) override {
    return mock_method;
  }

  int32_t DlClose(void *handle) override {
    return 0;
  }
};

class UtestParallelPartition : public testing::Test {
 protected:
  const string json_path_ = PathUtils::Join({EnvPath().GetAirBasePath(), "/tests/ut/ge/partition/data/"});
  void SetUp() {
    ExecutionRuntime::handle_ = (void*)0x12345678;
    MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  }

  void TearDown() {
    ExecutionRuntime::handle_ = nullptr;
    mock_handle = nullptr;
    mock_method = nullptr;
  }
};

/*
 * auto mode etc.
"graph_parallel_option":[
  "graph_id":"1", // reserved
  "version":1,    // reserved
  "pipeline_parallel_option":
  {
    "pipe_stage_num":10,
    "schedule_opt_virtual_stage_num":20, // reserved
    "auto":false,
    "graph_parallel_strategy":{ // user defined strategy
      "micro_num":1,
      "pipe_stage_num":10,
      "pipe_stages":[
        {
          "stage_name":"1",
          "stage_order":1,
          "mapping_device":"0:0:0",
        },
        {
          "stage_name":"2",
          "stage_order":1,
          "mapping_device":"0:0:1",
        }
        {
          "stage_name":"3",
          "stage_order":1,
          "mapping_device":"0:0:0",
        }
        {
          "stage_name":"4",
          "stage_order":1,
          "mapping_device":"0:0:1",
        }
      ]
    ]
  }
]
 * manual mode etc.
"graph_parallel_option":[
  "graph_id":"1", // reserved
  "version":1, // reserved
  "pipeline_parallel_option":
  {
    "pipe_stage_num":10,
    "schedule_opt_virtual_stage_num":20, // reserved
    "auto":true,
  }
]
 */
std::string MockParallelOption(bool auto_partition = false,
                               bool is_config_graph_id = true,
                               bool is_config_version = true,
                               bool is_config_schedule_opt_virtual_stage_num = true) {
  nlohmann::json graph_parallel_option;
  if (is_config_graph_id) {
    graph_parallel_option[kGraphParallelGraphId] = "1";
  }
  if (is_config_version) {
    graph_parallel_option[kGraphParallelVersion] = 1;
  }
  nlohmann::json pipeline_parallel_option;
  pipeline_parallel_option[kPipeStageNum] = 10;
  if (is_config_schedule_opt_virtual_stage_num) {
    pipeline_parallel_option[kScheduleOptVirtualStageNum] = 20;
  }
  if (auto_partition) {
    pipeline_parallel_option[kAutoPipeline] = true;
  } else {
    pipeline_parallel_option[kAutoPipeline] = false;
  }
  nlohmann::json graph_parallel_strategy;
  graph_parallel_strategy["micro_num"] = 1;
  if (auto_partition) {
    graph_parallel_strategy[kPipeStageNum] = 10;
  }
  auto pipe_stage_array = nlohmann::json::array();
  for (int32_t pipe_stage_num = 0; pipe_stage_num < 4; pipe_stage_num++) {
    nlohmann::json pipe_stage;
    pipe_stage[kStageName] = std::to_string(pipe_stage_num + 1);
    pipe_stage[kStageOrder] = 1;
    pipe_stage[kMappingLogicDevice] = "0:0:" + to_string(pipe_stage_num % 2);
    pipe_stage_array.emplace_back(pipe_stage);
  }
  graph_parallel_strategy[kPipeStages] = pipe_stage_array;
  pipeline_parallel_option[kGraphParallelStrategy] = graph_parallel_strategy;
  graph_parallel_option[kPipelineParallelOption] = pipeline_parallel_option;
  nlohmann::json out;
  out[kGraphParallelOption] = graph_parallel_option;
  return out.dump();
}

// data->op1->op2->op3->op4->netoutput, manual mode
TEST_F(UtestParallelPartition, Parallel_partition_test1) {
  std::vector<std::string> stage1{"1"};
  std::vector<std::string> stage2{"2"};
  std::vector<std::string> stage3{"3"};
  std::vector<std::string> stage4{"4"};
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage2)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage3)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op4 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage4)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage4)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)
              ->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)
              ->NODE("fused_op4", fake_type2_op4)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  char path[200];
  ASSERT_TRUE(realpath((json_path_ + "graph_parallel_option_manual_config.json").c_str(), path) != nullptr);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  std::map<std::string, std::string> options_map;
  options_map.emplace(std::string(ENABLE_GRAPH_PARALLEL), "1");
  options_map.emplace(std::string(GRAPH_PARALLEL_OPTION_PATH), std::string(path));
  GetThreadLocalContext().SetGraphOption(options_map);
  ParallelPartitioner parallel_partitioner(root_graph);
  EXPECT_EQ(ParallelOptionParser::Instance().ParseFromOption(), SUCCESS);
  EXPECT_EQ(parallel_partitioner.Partition(), SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 4);
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(0)->GetDirectNode().size(), 3);
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(1)->GetDirectNode().size(), 3);
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(2)->GetDirectNode().size(), 3);
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(3)->GetDirectNode().size(), 3);
}

// data(s1)->op1(s1)->op2(flow,s1)->op3(s2,pipeline1)->op4(s2)->netoutput(s2), manual mode
// first parallel pipeline partition
// second pipeline partition
// third flow graph partition
TEST_F(UtestParallelPartition, Parallel_partition_test3) {
  std::vector<std::string> stage1{"1"};
  std::vector<std::string> stage2{"2"};
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage2)
        .Attr(ATTR_NAME_OUTPUT_PIPELINE, "pipeline1")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op4 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage2)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage2)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)
              ->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)
              ->NODE("fused_op4", fake_type2_op4)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  char path[200];
  ASSERT_TRUE(realpath((json_path_ + "graph_parallel_option_manual_config.json").c_str(), path) != nullptr);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  std::map<std::string, std::string> options_map;
  options_map.emplace(std::string(ENABLE_GRAPH_PARALLEL), "1");
  options_map.emplace(std::string(GRAPH_PARALLEL_OPTION_PATH), std::string(path));
  GetThreadLocalContext().SetGraphOption(options_map);
  ParallelPartitioner parallel_partitioner(root_graph);
  EXPECT_EQ(ParallelOptionParser::Instance().ParseFromOption(), SUCCESS);
  EXPECT_EQ(parallel_partitioner.Partition(), SUCCESS);
  // DATA->FLOW1->FLOW2->PIPELINED1->PIPELINED2->NETOUTPUT
  // DATA->FLOW1->FLOW2:STAGE1
  // PIPELINED1->PIPELINED2->NETOUTPUT:STAGE2
  EXPECT_EQ(root_graph->GetDirectNodesSize(), 6);
  std::string logic_dev_id;
  AttrUtils::GetStr(root_graph->GetDirectNode().at(0)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id);
  EXPECT_EQ(logic_dev_id.empty(), true);
  logic_dev_id.clear();
  AttrUtils::GetStr(root_graph->GetDirectNode().at(1)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id);
  EXPECT_EQ(logic_dev_id == "0:0:0", true);
  logic_dev_id.clear();
  AttrUtils::GetStr(root_graph->GetDirectNode().at(2)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id);
  EXPECT_EQ(logic_dev_id == "0:0:0", true);
  logic_dev_id.clear();
  AttrUtils::GetStr(root_graph->GetDirectNode().at(3)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id);
  EXPECT_EQ(logic_dev_id == "0:0:1", true);
  logic_dev_id.clear();
  AttrUtils::GetStr(root_graph->GetDirectNode().at(4)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id);
  EXPECT_EQ(logic_dev_id == "0:0:1", true);
  logic_dev_id.clear();
  AttrUtils::GetStr(root_graph->GetDirectNode().at(5)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id);
  // netoutput do not has attr
  EXPECT_EQ(logic_dev_id.empty(), true);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 4);
  // DATA->OP1->NETOUTPUT
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(0)->GetDirectNode().size(), 3);
  // DATA->OP2->NETOUTPUT
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(1)->GetDirectNode().size(), 3);
  // DATA->OP3->NETOUTPUT
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(2)->GetDirectNode().size(), 3);
  // DATA->OP4->NETOUTPUT
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(3)->GetDirectNode().size(), 3);
}

// data->op1->op2(flow)->op3(pipeline1)->op4->netoutput, manual mode
// first pipeline partition
// second flow graph partition
TEST_F(UtestParallelPartition, Parallel_partition_test4) {
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_OUTPUT_PIPELINE, "pipeline1")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op4 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)
              ->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)
              ->NODE("fused_op4", fake_type2_op4)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  char path[200];
  ASSERT_TRUE(realpath((json_path_ + "graph_parallel_option_manual_config.json").c_str(), path) != nullptr);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  std::map<std::string, std::string> options_map;
  options_map.emplace(std::string(ENABLE_GRAPH_PARALLEL), "1");
  options_map.emplace(std::string(GRAPH_PARALLEL_OPTION_PATH), std::string(path));
  GetThreadLocalContext().SetGraphOption(options_map);
  ParallelPartitioner parallel_partitioner(root_graph);
  EXPECT_EQ(ParallelOptionParser::Instance().ParseFromOption(), SUCCESS);
  EXPECT_EQ(parallel_partitioner.Partition(), SUCCESS);
  EXPECT_EQ(root_graph->GetDirectNodesSize(), 6);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 4);
  // DATA->OP1->NETOUTPUT
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(0)->GetDirectNode().size(), 3);
  // DATA->OP2->NETOUTPUT
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(1)->GetDirectNode().size(), 3);
  // DATA->OP3->NETOUTPUT
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(2)->GetDirectNode().size(), 3);
  // DATA->OP4->NETOUTPUT
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(3)->GetDirectNode().size(), 3);
}

// data(s1)->op1(s1)->op2(flow,s1)->op3(s2)->op4(s2)->netoutput(s2), manual mode
// first parallel pipeline partition
// second flow graph partition
TEST_F(UtestParallelPartition, Parallel_partition_test5) {
  std::vector<std::string> stage1{"1"};
  std::vector<std::string> stage2{"2"};
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage2)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op4 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage2)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage2)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)
              ->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)
              ->NODE("fused_op4", fake_type2_op4)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  char path[200];
  ASSERT_TRUE(realpath((json_path_ + "graph_parallel_option_manual_config.json").c_str(), path) != nullptr);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  std::map<std::string, std::string> options_map;
  options_map.emplace(std::string(ENABLE_GRAPH_PARALLEL), "1");
  options_map.emplace(std::string(GRAPH_PARALLEL_OPTION_PATH), std::string(path));
  GetThreadLocalContext().SetGraphOption(options_map);
  ParallelPartitioner parallel_partitioner(root_graph);
  EXPECT_EQ(ParallelOptionParser::Instance().ParseFromOption(), SUCCESS);
  EXPECT_EQ(parallel_partitioner.Partition(), SUCCESS);
  // DATA->FLOW1->FLOW2->STAGE2->NETOUTPUT
  // DATA->FLOW1->FLOW2:STAGE1
  // STAGE2
  EXPECT_EQ(root_graph->GetDirectNodesSize(), 5);
  std::string logic_dev_id;
  AttrUtils::GetStr(root_graph->GetDirectNode().at(0)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id);
  EXPECT_EQ(logic_dev_id.empty(), true);
  logic_dev_id.clear();
  AttrUtils::GetStr(root_graph->GetDirectNode().at(1)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id);
  EXPECT_EQ(logic_dev_id == "0:0:0", true);
  logic_dev_id.clear();
  AttrUtils::GetStr(root_graph->GetDirectNode().at(2)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id);
  EXPECT_EQ(logic_dev_id == "0:0:0", true);
  logic_dev_id.clear();
  AttrUtils::GetStr(root_graph->GetDirectNode().at(3)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id);
  EXPECT_EQ(logic_dev_id == "0:0:1", true);
  logic_dev_id.clear();
  AttrUtils::GetStr(root_graph->GetDirectNode().at(4)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id);
  // netoutput do not has attr
  EXPECT_EQ(logic_dev_id.empty(), true);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 3);
  // DATA->OP1->NETOUTPUT
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(0)->GetDirectNode().size(), 3);
  // DATA->OP2->NETOUTPUT
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(1)->GetDirectNode().size(), 3);
  // DATA->OP3->OP4->NETOUTPUT
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(2)->GetDirectNode().size(), 4);
}

// data->op2(UDF, flow)->op3(UDF, flow)->netoutput
// first hete partition
// second flow graph partition
TEST_F(UtestParallelPartition, Parallel_partition_test6) {
  auto udf_engine = std::make_shared<UdfProcessNodeEngine>();
  EXPECT_NE(udf_engine, nullptr);
  ProcessNodeEngineManager::GetInstance().init_flag_ = false;
  auto fn_udf = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("UDF", udf_engine, fn_udf), SUCCESS);

  std::string name = "func_name";
  std::vector<std::vector<int64_t>> shapes = {{1, 2, 3}};
  std::vector<DataType> types = {DT_FLOAT};
  std::string cattr = "cust_attr";
  std::string engine_type = "UDF";
  int64_t i_attr = 0;
  float f_attr = 0;
  bool b_attr = false;
  std::vector<std::string> list_s_attr = {""};
  std::vector<int64_t> list_i_attr = {0};
  std::vector<float> list_f_attr = {0};
  std::vector<bool> list_b_attr = {false};
  std::string path = "./bin_path";
  {
    std::ofstream bin(path);
    bin << path;
  }
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FlowFunc")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_UDF)
        .Attr(ATTR_NAME_FLOW_ATTR, true)
        .Attr("bin_path", path)
        .Attr("func_name", name)
        .Attr("output_shapes", shapes)
        .Attr("output_types", types)
        .Attr("cust_attr", cattr)
        .Attr("i_attr", i_attr)
        .Attr("f_attr", f_attr)
        .Attr("b_attr", b_attr)
        .Attr("list_s_attr", list_s_attr)
        .Attr("list_i_attr", list_i_attr)
        .Attr("list_f_attr", list_f_attr)
        .Attr("list_b_attr", list_b_attr)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FlowFunc")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_UDF)
        .Attr("bin_path", path)
        .Attr("func_name", name)
        .Attr("output_shapes", shapes)
        .Attr("output_types", types)
        .Attr("cust_attr", cattr)
        .Attr("i_attr", i_attr)
        .Attr("f_attr", f_attr)
        .Attr("b_attr", b_attr)
        .Attr("list_s_attr", list_s_attr)
        .Attr("list_i_attr", list_i_attr)
        .Attr("list_f_attr", list_f_attr)
        .Attr("list_b_attr", list_b_attr)
        .Attr(ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)
              ->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  char path1[200];
  ASSERT_TRUE(realpath((json_path_ + "graph_parallel_option_manual_config.json").c_str(), path1) != nullptr);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  std::map<std::string, std::string> options_map;
  options_map.emplace(std::string(ENABLE_GRAPH_PARALLEL), "1");
  options_map.emplace(std::string(GRAPH_PARALLEL_OPTION_PATH), std::string(path1));
  GetThreadLocalContext().SetGraphOption(options_map);
  ParallelPartitioner parallel_partitioner(root_graph);
  EXPECT_EQ(ParallelOptionParser::Instance().ParseFromOption(), SUCCESS);
  EXPECT_EQ(parallel_partitioner.Partition(), SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 2);
  // DATA->OP1->NETOUTPUT
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(0)->GetDirectNode().size(), 3);
  // DATA->OP2->NETOUTPUT
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(1)->GetDirectNode().size(), 3);
}

// data->op2(UDF, flow)->netoutput
// no flow graph partition
TEST_F(UtestParallelPartition, Parallel_partition_test7) {
  auto udf_engine = std::make_shared<UdfProcessNodeEngine>();
  EXPECT_NE(udf_engine, nullptr);

  std::string name = "func_name";
  std::vector<std::vector<int64_t>> shapes = {{1, 2, 3}};
  std::vector<DataType> types = {DT_FLOAT};
  std::string cattr = "cust_attr";
  std::string engine_type = "UDF";
  int64_t i_attr = 0;
  float f_attr = 0;
  bool b_attr = false;
  std::vector<std::string> list_s_attr = {""};
  std::vector<int64_t> list_i_attr = {0};
  std::vector<float> list_f_attr = {0};
  std::vector<bool> list_b_attr = {false};
  std::string path = "./bin_path";
  {
    std::ofstream bin(path);
    bin << path;
  }
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FlowFunc")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_UDF)
        .Attr("bin_path", path)
        .Attr("func_name", name)
        .Attr("output_shapes", shapes)
        .Attr("output_types", types)
        .Attr("cust_attr", cattr)
        .Attr("i_attr", i_attr)
        .Attr("f_attr", f_attr)
        .Attr("b_attr", b_attr)
        .Attr("list_s_attr", list_s_attr)
        .Attr("list_i_attr", list_i_attr)
        .Attr("list_f_attr", list_f_attr)
        .Attr("list_b_attr", list_b_attr)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)
              ->NODE("fused_op2", fake_type2_op2)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  EXPECT_EQ(udf_engine->ParallelPartition(root_graph), NOT_CHANGED);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 0);
}
} // namespace ge

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <vector>
#include <cstdlib>
#include <gtest/gtest.h>

#define private public
#include "common/llm_ge_api.h"
#undef private
#include "ge/ge_api_types.h"
#include "ge/ge_api.h"
#include "framework/common/ge_types.h"
#include "dflow/inc/data_flow/model/flow_model.h"
#include "easy_graph/include/easy_graph/graph/graph.h"
#include "ge_graph_dsl/include/ge_graph_dsl/op_desc/op_desc_cfg_box.h"
#include "ge_graph_dsl/include/ge_graph_dsl/graph_dsl.h"
#include "common/llm_utils.h"
#include "common/llm_notification.h"
#include "common/util/mem_utils.h"
#include "common/opskernel/ops_kernel_builder.h"
#include "dflow/base/model/flow_model_om_saver.h"
#include "register/ops_kernel_builder_registry.h"
#include "slog/toolchain/slog.h"
#include "ge_running_env/ge_running_env_faker.h"
#include "base/common/fp16_t.h"

#define protected public
#define private public
#include "llm_datadist/llm_engine.h"
#include "common/llm_engine_impl.h"
#include "macro_utils/dt_public_scope.h"
#include "graph/manager/graph_manager.h"
#include "graph/manager/graph_manager_utils.h"

#include "common/llm_ge_api.h"
#include "priority_schedule/priority_schedule_manager.h"
#include "tests/ut/ge/graph/passes/graph_builder_utils.h"
#include "macro_utils/dt_public_unscope.h"

using namespace std;
using namespace ::testing;

namespace ge {
namespace {
void ConstructOptions(std::map<ge::AscendString, ge::AscendString> &options, bool pa_flag = false, bool is_dynamic_batch = false) {
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "PrioritySchedule"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "3;3;3 | 3;3;3"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(
      llm::LLM_OPTION_GRAPH_PATH, "./test_tmp/test_graph.txt;./test_tmp/test_graph.txt"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_PADDING, "0;0;4"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "16,1;16,1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "3;3"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;0"));

  if (is_dynamic_batch) {
    options.insert(
        pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "4,1;4,1;4,1 | -1,1;-1,1;-1,1"));
  } else {
    options.insert(
        pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "4,1;4,1;4,1 | 4,1;4,1;4,1"));
  }

  if (pa_flag) {
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_ENABLE_PAGED_ATTENTION, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_BLOCK_SIZE, "16"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_BLOCKS_NUM, "4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQ_LEN, "64"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQS_NUM, "4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_PROMPT_LEN, "32"));

  }
  return;
}

static std::string SrcNodeDeploymentAttr() {
  const std::string &tensor_deployment_attr =
      R"(
{
  "devices": [
    {"engine_type": "NPU", "index": [0, 0, 0, 0]},
    {"engine_type": "NPU", "index": [0, 0, 1, 0]}
  ]
}
)";
  return tensor_deployment_attr;
}

static std::string TensorDeploymentAttr() {
  const std::string &tensor_deployment_attr =
      R"(
{
  "shard_deployment": {
    "device_indices_each_slice": [
      [{"engine_type": "NPU", "index": [0, 0, 0, 0]}],
      [{"engine_type": "NPU", "index": [0, 0, 1, 0]}]
    ],
    "axis_slices": [
      [[0, 8], [8, 16]],
      [[0, 1]]
    ]
  }
}
)";
  return tensor_deployment_attr;
}

static std::string GraphShardAttr() {
  const std::string &shard_graph_ext_attr =
      R"(
{
  "dev_index_to_logic_dev_id": [
    [{"engine_type":"NPU","index":[0,0,0,0]},[0,0,0,0]],
    [{"engine_type":"NPU","index":[0,0,1,0]},[0,0,1,0]]
  ],
  "graph_name_to_endpoints":
  {},
  "group_name_to_dev_ids":
  {}
}
)";
  return shard_graph_ext_attr;
}

ge::ComputeGraphPtr CreateGraphWithRefdata() {
  ge::ut::GraphBuilder builder("graph");
  auto refdata1 = builder.AddNode("refdata_1", "RefData", 1, 1);
  auto refdata2 = builder.AddNode("refdata_2", "RefData", 1, 1);
  const auto &node_deployment_json = SrcNodeDeploymentAttr();
  const auto &tensor_deployment_json = TensorDeploymentAttr();

  AttrUtils::SetStr(refdata1->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, node_deployment_json);
  AttrUtils::SetStr(refdata1->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_json);
  AttrUtils::SetStr(refdata1->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_json);
  AttrUtils::SetStr(refdata2->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, node_deployment_json);
  AttrUtils::SetStr(refdata2->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_json);
  AttrUtils::SetStr(refdata2->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_json);

  auto netoutput = builder.AddNode("Node_Output", "NetOutput", 2, 0);
  builder.AddDataEdge(refdata1, 0, netoutput, 0);
  builder.AddDataEdge(refdata2, 0, netoutput, 1);
  return builder.GetGraph();
}

void CreateSummaryCompiledModel(GraphNodePtr &graph_node, GeModelPtr &ge_model) {
  auto compute_graph = CreateGraphWithRefdata();
  GeRootModelPtr ge_root_model = MakeShared<GeRootModel>();
  EXPECT_EQ(ge_root_model->Initialize(compute_graph), SUCCESS);
  auto flow_root_compute_graph = MakeShared<ComputeGraph>("test_graph");
  flow_root_compute_graph->SetAllSubgraphs({compute_graph});
  auto flow_root_model = MakeShared<FlowModel>(flow_root_compute_graph);
  flow_root_model->AddSubModel(ge_root_model, "pne_npu");
  std::string json_string = GraphShardAttr();
  AttrUtils::SetStr(compute_graph, ATTR_NAME_SHARD_GRAPH_EXT_ATTRS, json_string);

  ge_model = MakeShared<GeModel>();
  ge_model->SetGraph(compute_graph);
  ge_root_model->SetSubgraphInstanceNameToModel(compute_graph->GetName(), ge_model);
  ge_root_model->SetModelId(1U);

  uint32_t graph_id = 1;
  graph_node = MakeShared<ge::GraphNode>(graph_id);
  graph_node->SetFlowModel(flow_root_model);
  graph_node->SetComputeGraph(compute_graph);

  AttrUtils::SetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, 512);
  AttrUtils::SetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, 1024);
  AttrUtils::SetInt(ge_model, ATTR_MODEL_ZERO_COPY_MEMORY_SIZE, 0);
  AttrUtils::SetInt(ge_model, ATTR_MODEL_STREAM_NUM, 1);
  AttrUtils::SetInt(ge_model, ATTR_MODEL_EVENT_NUM, 2);

  std::map<std::string, std::string> graph_options;
  graph_options.emplace(ge::OPTION_FEATURE_BASE_REFRESHABLE, "1");
  GetThreadLocalContext().SetGraphOption(graph_options);
}

class GeApiStub : public llm::GeApi {
 public:
  ge::Status Initialize(const std::map<ge::AscendString, ge::AscendString> &options) override {
    GELOGI("Stub Initialize");
    return ge::SUCCESS;
  }
  ge::Status Finalize() override {
    GELOGI("Stub Finalize");
    return ge::SUCCESS;
  }
  ge::Status AddGraph(uint32_t graph_id, const ge::Graph &graph,
                      const std::map<ge::AscendString, ge::AscendString> &options) override {
    GELOGI("Stub AddGraph");
    return ge::SUCCESS;
  }
  ge::Status BuildGraph(uint32_t graph_id, const std::vector<ge::Tensor> &inputs) override {
    GELOGI("Stub BuildGraph");
    return ge::SUCCESS;
  }
  ge::Status RunGraph(uint32_t graph_id, const std::vector<ge::Tensor> &inputs,
                      std::vector<ge::Tensor> &outputs) override {
    GELOGI("Stub RunGraph");
    ge::Tensor output_tensor;
    llm::LLMUtils::BuildInput(output_tensor, {8192, 8192}, 8192 * 8192);
    outputs.push_back(output_tensor);
    return ge::SUCCESS;
  }
  ge::CompiledGraphSummaryPtr GetCompiledGraphSummary(uint32_t graph_id) override {
    GELOGI("Stub RunGraph");
    GraphManager graph_manager;
    GeModelPtr ge_model;
    GraphNodePtr graph_node;
    CreateSummaryCompiledModel(graph_node, ge_model);
    graph_manager.AddGraphNode(graph_id, graph_node);
    graph_node->SetBuildFlag(true);
    graph_node->SetCompiledFlag(true);

    ge::CompiledGraphSummaryPtr summary = nullptr;
    graph_manager.GetCompiledGraphSummary(graph_id, summary);

    return summary;
  }
  ge::Status RunGraphDistribute(uint32_t graph_id,
                                const std::map<int32_t, std::vector<ge::Tensor>> &device_to_inputs,
                                std::map<int32_t, std::vector<ge::Tensor>> &device_to_outputs) override {
    GELOGI("Stub RunGraphDistribute");
    ge::Tensor output_tensor;
    llm::LLMUtils::BuildInput(output_tensor, {8192, 8192}, 8192 * 8192);
    device_to_outputs[-1].push_back(output_tensor);
    return ge::SUCCESS;
  }
  ge::Status LoadGraph(const uint32_t graph_id, const std::map<ge::AscendString, ge::AscendString> &options,
                       const std::string &om_file_path) override {
    GELOGI("Stub LoadGraph");
    return ge::SUCCESS;
  }
};
}  // namespace
class PriorityScheduleManagerUTest : public ::testing::Test {
 protected:
  void SetUp() override {
    llm::GeApi::instance_.reset(new GeApiStub());
  }

  void TearDown() override {
    llm::GeApi::instance_->Finalize();
  }

  eg::Graph BuildSimpleGraph(const std::string &graph_name, const std::vector<int64_t> &dim,
                             const ge::DataType &dtype) {
    DEF_GRAPH(eg_graph) {
      auto data0 =
          OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_NCHW, dtype, dim).Attr(ATTR_NAME_INDEX, 0).Build("data0");
      auto data1 =
          OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_NCHW, dtype, dim).Attr(ATTR_NAME_INDEX, 1).Build("data1");

      auto matmul0 = OP_CFG(MATMUL).InCnt(2).OutCnt(1).TensorDesc(FORMAT_NCHW, dtype, dim).Build("matmul0");
      CHAIN(NODE(data0)->EDGE(0, 0)->NODE(matmul0));
      CHAIN(NODE(data1)->EDGE(0, 1)->NODE(matmul0));

      auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).Build("net_output");
      CHAIN(NODE(matmul0)->NODE(net_output));
    };
    return eg_graph;
  }
};

TEST_F(PriorityScheduleManagerUTest, PagedAttentionRunSucess) {
  auto eg_graph = BuildSimpleGraph("test_graph", {1, 4}, ge::DT_INT32);
  ge::Graph ge_graph = ToGeGraph(eg_graph);
  std::string tmp_file_path = "./test_tmp/test_graph.txt";
  ge_graph.SaveToFile(tmp_file_path.c_str());

  std::map<ge::AscendString, ge::AscendString> options;
  ConstructOptions(options, true);
  llm::GeApi::instance_.reset(new GeApiStub());
  llm::LLMEngine llm_engine(0);
  EXPECT_EQ(llm_engine.LLMEngineInitialize(std::vector<ModelBufferData>{}, options), ge::SUCCESS);

  std::vector<ge::Tensor> inputs;
  std::vector<ge::Tensor> output;
  std::vector<int32_t> data = {static_cast<int32_t>(1)};
  ge::Tensor input_tensor(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_INT32),
                          reinterpret_cast<const uint8_t *>(data.data()), data.size() * sizeof(int32_t));
  inputs.emplace_back(input_tensor);
  inputs.emplace_back(input_tensor);
  inputs.emplace_back(input_tensor);

  EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 4);
  llm::LLMReq req;
  {
    // 静态图req正常申请到Block
    uint64_t req_id = 0UL;
    uint64_t seq_len = 17UL;
    req.SetReqId(req_id);
    req.SetSequenceLen(seq_len);
    EXPECT_EQ(llm_engine.RunPrompt(req, inputs, output), ge::SUCCESS);
    EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 2);
    seq_len++;

    req.SetSequenceLen(seq_len);
    EXPECT_EQ(llm_engine.RunDecoder(req, inputs, output), ge::SUCCESS);
    EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 2);
  }

  llm::LLMReq req1;
  llm::LLMReq req2;
  {
    // 静态图req1全量申请Block不足，返回失败
    uint64_t req_id = 1UL;
    uint64_t seq_len = 33UL;
    req1.SetReqId(req_id);
    req1.SetSequenceLen(seq_len);
    EXPECT_NE(llm_engine.RunPrompt(req1, inputs, output), ge::SUCCESS);
    EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 2);

    // 静态图req2增量申请Block不足，释放最后申请的req2，Decoder执行失败
    req_id = 2UL;
    seq_len = 32UL;
    req2.SetReqId(req_id);
    req2.SetSequenceLen(seq_len);
    EXPECT_EQ(llm_engine.RunPrompt(req2, inputs, output), ge::SUCCESS);
    EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 0);
    seq_len++;

    req2.SetSequenceLen(seq_len);
    EXPECT_EQ(llm_engine.RunDecoder(req2, inputs, output), ge::LLM_NO_FREE_BLOCK);
    EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 2);
    EXPECT_EQ(llm_engine.LLMReqComplete(req1), ge::SUCCESS);
  }

  {
    // 超出block最大值
    uint64_t req_id = 4UL;
    uint64_t seq_len = 128UL;
    req.SetReqId(req_id);
    req.SetSequenceLen(seq_len);
    EXPECT_NE(llm_engine.RunPrompt(req, inputs, output), ge::SUCCESS);
  }

  req.SetReqId(0UL);
  EXPECT_EQ(llm_engine.LLMReqComplete(req), ge::SUCCESS);
  Status status = llm_engine.LLMEngineFinalize();
  EXPECT_EQ(status, ge::SUCCESS);

  system(("rm -f " + tmp_file_path).c_str());
}

TEST_F(PriorityScheduleManagerUTest, PagedAttentionRunDynamicBatchSucess) {
  auto eg_graph = BuildSimpleGraph("test_graph", {1, 4}, ge::DT_INT32);
  ge::Graph ge_graph = ToGeGraph(eg_graph);
  std::string tmp_file_path = "./test_tmp/test_graph.txt";
  ge_graph.SaveToFile(tmp_file_path.c_str());

  std::map<ge::AscendString, ge::AscendString> options;
  ConstructOptions(options, true, true);
  llm::GeApi::instance_.reset(new GeApiStub());
  llm::LLMEngine llm_engine(0);
  EXPECT_EQ(llm_engine.LLMEngineInitialize(std::vector<ModelBufferData>{}, options), ge::SUCCESS);

  std::vector<ge::Tensor> inputs;
  std::vector<ge::Tensor> output;
  std::vector<int32_t> data = {static_cast<int32_t>(1)};
  ge::Tensor input_tensor(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_INT32),
                          reinterpret_cast<const uint8_t *>(data.data()), data.size() * sizeof(int32_t));
  inputs.emplace_back(input_tensor);
  inputs.emplace_back(input_tensor);
  inputs.emplace_back(input_tensor);

  EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 4);
  llm::LLMReq req;
  {
    // 动态图req正常申请到Block
    uint64_t req_id = 0UL;
    uint64_t seq_len = 17UL;
    req.SetReqId(req_id);
    req.SetSequenceLen(seq_len);
    EXPECT_EQ(llm_engine.RunPrompt(req, inputs, output), ge::SUCCESS);
    EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 2);
    seq_len++;

    req.SetSequenceLen(seq_len);
    EXPECT_EQ(llm_engine.RunDecoder(req, inputs, output), ge::SUCCESS);
    EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 2);
  }

  EXPECT_EQ(llm_engine.LLMReqComplete(req), ge::SUCCESS);
  Status status = llm_engine.LLMEngineFinalize();
  EXPECT_EQ(status, ge::SUCCESS);

  system(("rm -f " + tmp_file_path).c_str());
}

TEST_F(PriorityScheduleManagerUTest, PagedAttentionRunForReq) {
  dlog_setlevel(0,0,0);
  auto eg_graph = BuildSimpleGraph("test_graph", {1, 4}, ge::DT_INT32);
  ge::Graph ge_graph = ToGeGraph(eg_graph);
  std::string tmp_file_path = "./test_tmp/test_graph.txt";
  ge_graph.SaveToFile(tmp_file_path.c_str());

  std::map<ge::AscendString, ge::AscendString> options;
  ConstructOptions(options, true);
  llm::GeApi::instance_.reset(new GeApiStub());
  llm::LLMEngine llm_engine(0);
  EXPECT_EQ(llm_engine.LLMEngineInitialize(std::vector<ModelBufferData>{}, options), ge::SUCCESS);

  std::vector<ge::Tensor> inputs;
  std::vector<ge::Tensor> output;
  std::vector<int32_t> data = {static_cast<int32_t>(1)};
  ge::Tensor input_tensor(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_INT32),
                          reinterpret_cast<const uint8_t *>(data.data()), data.size() * sizeof(int32_t));
  inputs.emplace_back(input_tensor);
  inputs.emplace_back(input_tensor);
  inputs.emplace_back(input_tensor);

  EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 4);

  {
    // 异步重计算
    llm::LLMReq req0;
    llm::LLMReq req1;
    uint64_t seq_len = 32UL;

    req0.SetReqId(0UL);
    req0.SetSequenceLen(seq_len);
    req1.SetReqId(1UL);
    req1.SetSequenceLen(seq_len);

    size_t succ_done = 0;
    size_t time_out = 0;
    auto callback = [&succ_done] (ge::Status, std::vector<ge::Tensor> outputs) -> void {
      succ_done++;
      std::cout << "call back success times "<< succ_done << std::endl;
    };

    llm_engine.RunPromptAsync(req0, inputs, callback);
    llm_engine.RunPromptAsync(req1, inputs, callback);

    for (size_t i = 0UL; i < 4UL; ++i) {
      seq_len++;
      req0.SetSequenceLen(seq_len);
      llm_engine.RunDecoderAsync(req0, inputs, callback);
    }

    while(succ_done < 6) {
      sleep(1);
      time_out++;
      if (time_out > 5) {
        std::cout << "call back success timeout for " << succ_done << std::endl;
        break;
      }
    }

    EXPECT_EQ(llm_engine.LLMReqComplete(req0), ge::SUCCESS);
  }
}

TEST_F(PriorityScheduleManagerUTest, PagedAttentionmaxCeilCalc) {
  auto eg_graph = BuildSimpleGraph("test_graph", {1, 4}, ge::DT_INT32);
  ge::Graph ge_graph = ToGeGraph(eg_graph);
  std::string tmp_file_path = "./test_tmp/test_graph.txt";
  ge_graph.SaveToFile(tmp_file_path.c_str());

  std::map<ge::AscendString, ge::AscendString> options;

  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "PrioritySchedule"));
  options.insert(
        pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "4,1;4,1;4,1 | 4,1;4,1;4,1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "3;3;3 | 3;3;3"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(
      llm::LLM_OPTION_GRAPH_PATH, "./test_tmp/test_graph.txt;./test_tmp/test_graph.txt"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_PADDING, "0;0;4"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "16,1;16,1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "3;3"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;0"));

  // page attention
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_ENABLE_PAGED_ATTENTION, "1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_BLOCK_SIZE, "16"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_BLOCKS_NUM, "4"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQ_LEN, "37"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQS_NUM, "4"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_PROMPT_LEN, "32"));

  llm::GeApi::instance_.reset(new GeApiStub());
  llm::LLMEngine llm_engine(0);
  EXPECT_EQ(llm_engine.LLMEngineInitialize(std::vector<ModelBufferData>{}, options), ge::SUCCESS);

  EXPECT_EQ(llm_engine.impl_->priority_schedule_manager_->max_block_num_per_seq_, 3);
}
}  // namespace ge

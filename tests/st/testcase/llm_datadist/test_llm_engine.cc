/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <memory>
#include <vector>
#include <cstdlib>
#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include "macro_utils/dt_public_scope.h"
#include "common/llm_ge_api.h"
#include "graph/manager/graph_manager.h"
#include "graph/manager/graph_manager_utils.h"
#include "compiler/init/gelib.h"
#include "graph/manager/graph_manager.h"
#include "graph/ge_local_context.h"
#include "decoder/decoder_scheduler.h"
#include "macro_utils/dt_public_unscope.h"

#include "common/llm_utils.h"
#include "common/llm_notification.h"
#include "dflow/inc/data_flow/model/flow_model_helper.h"

#include "compiler/inc/kernel_factory.h"
#include "external/graph/operator_factory.h"
#include "external/ge/ge_ir_build.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/operator_factory_impl.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_adapter.h"
#include "graph/utils/tensor_utils.h"
#include "dflow/inc/data_flow/model/flow_model.h"

#include "dflow/base/model/flow_model_om_saver.h"
#include "slog/toolchain/slog.h"
#include "tests/depends/faker/space_registry_faker.h"
#include "depends/mmpa/src/mmpa_stub.h"
#include "hccl/external/hccl/hccl_types.h"
#define protected public
#define private public
#include "llm_engine_test_helper.h"
#include "inc/external/llm_datadist/llm_engine.h"
#include "common/llm_engine_impl.h"
#include "decoder/decoder_manager.h"
#include "prompt/prompt_manager.h"

using namespace std;
using namespace ::testing;
using ::testing::_;
using ::testing::Invoke;
using ::testing::Mock;
namespace ge {
namespace {
bool graph_shard_flag = true;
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

static void NodeAddDefaultTensor(NodePtr node, int in_cnt, int out_cnt) {
  const auto &op_desc = node->GetOpDesc();
  auto tensor_desc = std::make_shared<GeTensorDesc>();
  std::vector<int64_t> shape = {16, 1};
  tensor_desc->SetShape(GeShape(shape));
  tensor_desc->SetFormat(FORMAT_NCHW);
  tensor_desc->SetDataType(DT_FLOAT);
  tensor_desc->SetOriginFormat(FORMAT_NCHW);
  tensor_desc->SetOriginShape(GeShape(shape));
  tensor_desc->SetOriginDataType(DT_FLOAT);

  int64_t tensor_size = 0;
  TensorUtils::CalcTensorMemSize(tensor_desc->GetShape(), FORMAT_NCHW, DT_FLOAT, tensor_size);
  TensorUtils::SetSize(*tensor_desc, tensor_size);

  for (int i = 0; i < in_cnt; ++i) {
    op_desc->AddInputDesc(tensor_desc->Clone());
  }
  for (int i = 0; i < out_cnt; ++i) {
    op_desc->AddOutputDesc(tensor_desc->Clone());
  }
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
  ge::Status FeedRawData(uint32_t graph_id, const uint32_t &index, const std::vector<ge::Tensor> &inputs,
                         const ge::DataFlowInfo &info, int32_t timeout) override {
    GELOGI("Stub FeedRawData");
    return ge::SUCCESS;
  }
  ge::Status FeedDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                               const std::vector<ge::Tensor> &inputs, const ge::DataFlowInfo &info,
                               const int32_t timeout) override {
    if (inputs.size() != indexes.size()) {
      return ge::FAILED;
    }
    if (indexes[0] == UINT32_MAX) {
      return ge::FAILED;
    }
    GELOGI("Stub FeedDataFlowGraph");
    return ge::SUCCESS;
  }
  ge::Status FetchDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                std::vector<ge::Tensor> &outputs, ge::DataFlowInfo &info, int32_t timeout) override {
    if (indexes.empty()) {
      return ge::SUCCESS;
    }
    if (indexes[0] == UINT32_MAX) {
      return ge::FAILED;
    }
    for (size_t i = 0UL; i < indexes.size(); i++) {
      ge::Tensor output_tensor;
      llm::LLMUtils::BuildInput(output_tensor, {batch_size_, 8192}, batch_size_ * 8192);
      outputs.emplace_back(output_tensor);
    }
    GELOGI("Stub FetchDataFlowGraph");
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
    auto add_1 = OP_CFG(ADD);
    auto data1 = OP_CFG(REFDATA).Attr(ATTR_NAME_INDEX, 0);
    auto data2 = OP_CFG(REFDATA).Attr(ATTR_NAME_INDEX, 1);
    DEF_GRAPH(g1) {
      CHAIN(NODE("data_1", data1)->EDGE(0, 0)->NODE("add_1", ADD)->EDGE(0, 0)->NODE("Node_Output", NETOUTPUT));
      CHAIN(NODE("data_2", data2)->EDGE(0, 1)->NODE("add_1"));
    };

    ComputeGraphPtr graph = ToComputeGraph(g1);
    AttrUtils::SetBool(graph, ATTR_NAME_PARALLEL_SHARDED, true);
    if (graph_shard_flag) {
      std::string json_string = GraphShardAttr();
      AttrUtils::SetStr(graph, ATTR_NAME_SHARD_GRAPH_EXT_ATTRS, json_string);
    }
    auto refdata1 = graph->FindNode("data_1");
    auto refdata2 = graph->FindNode("data_2");
    NodeAddDefaultTensor(refdata1, 1, 1);
    NodeAddDefaultTensor(refdata2, 1, 1);
    const auto &node_deployment_json = SrcNodeDeploymentAttr();
    const auto &tensor_deployment_json = TensorDeploymentAttr();
    AttrUtils::SetStr(refdata1->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, node_deployment_json);
    AttrUtils::SetStr(refdata1->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_json);
    AttrUtils::SetStr(refdata1->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_json);
    AttrUtils::SetStr(refdata2->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, node_deployment_json);
    AttrUtils::SetStr(refdata2->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_json);
    AttrUtils::SetStr(refdata2->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_json);

    auto flow_model = MakeShared<FlowModel>(graph);
    const auto ge_root_model = MakeShared<GeRootModel>();
    EXPECT_EQ(ge_root_model->Initialize(graph), SUCCESS);
    ge_root_model->SetModelName("g1");
    auto ge_model = MakeShared<GeModel>();
    ge_model->SetGraph(graph);
    AttrUtils::SetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, 512);
    AttrUtils::SetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, 1024);
    AttrUtils::SetInt(ge_model, ATTR_MODEL_ZERO_COPY_MEMORY_SIZE, 0);
    AttrUtils::SetInt(ge_model, ATTR_MODEL_STREAM_NUM, 1);
    AttrUtils::SetInt(ge_model, ATTR_MODEL_EVENT_NUM, 2);
    ge_root_model->SetSubgraphInstanceNameToModel(graph->GetName(), ge_model);
    flow_model->AddSubModel(ge_root_model);

    GraphManager graph_manager;
    GraphNodePtr graph_node;
    graph_node = MakeShared<ge::GraphNode>(graph_id);
    graph_node->SetFlowModel(flow_model);
    graph_node->SetComputeGraph(graph);

    graph_manager.AddGraphNode(graph_id, graph_node);
    graph_node->SetBuildFlag(true);
    graph_node->SetCompiledFlag(true);

    ge::CompiledGraphSummaryPtr summary = nullptr;
    graph_manager.GetCompiledGraphSummary(graph_id, summary);

    return summary;
  }
  ge::Status RunGraphDistribute(uint32_t graph_id,
                                const std::map<int32_t, std::vector<ge::Tensor>> &device_to_inputs,
                                std::map<int32_t, std::vector<ge::Tensor>> &device_to_outputs) {
    ge::Tensor output_tensor;
    llm::LLMUtils::BuildInput(output_tensor, {8192, 8192}, 8192 * 8192);
    device_to_outputs[-1].push_back(output_tensor);
    return ge::SUCCESS;
  }
  ge::Status LoadGraph(const uint32_t graph_id, const std::map<ge::AscendString, ge::AscendString> &options,
                       const std::string &om_file_path) {
    return ge::SUCCESS;
  }

  static int64_t batch_size_;
};

int64_t GeApiStub::batch_size_ = 2;

class GeApiStub1 : public GeApiStub {
 public:
  ge::Status FetchDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                std::vector<ge::Tensor> &outputs, ge::DataFlowInfo &info, int32_t timeout) override {
    if (indexes.empty()) {
      return ge::SUCCESS;
    }
    if (indexes[0] == UINT32_MAX) {
      return ge::FAILED;
    }
    if (indexes.size() == 1U && indexes[0] == 3) {  // out_token_index: 0
      ge::Tensor output_tensor;
      llm::LLMUtils::BuildInput(output_tensor, {batch_size_, 8192}, batch_size_ * 8192);
      outputs.emplace_back(output_tensor);
    } else if (indexes == std::vector<uint32_t>{3, 4}) {  // Postprocess NN output
      ge::Tensor output_tensor;
      llm::LLMUtils::BuildInput(output_tensor, {2, 100}, 2 * 100);
      outputs.emplace_back(output_tensor);

      ge::Tensor output_tensor_1;
      llm::LLMUtils::BuildInput(output_tensor_1, {2, 100}, 2 * 100);
      outputs.emplace_back(output_tensor_1);
    } else if (indexes == std::vector<uint32_t>{2}) {  // link unlink output index
      for (size_t i = 0; i < indexes.size(); i++) {
        ge::Tensor output_tensor;
        int32_t input_tensor_data = 0;
        ge::TensorDesc desc(ge::Shape(std::vector<int64_t>{1}), ge::FORMAT_ND, ge::DT_INT32);
        output_tensor.SetTensorDesc(desc);
        output_tensor.SetData(reinterpret_cast<uint8_t *>(&input_tensor_data), sizeof(int32_t));
        outputs.push_back(output_tensor);
      }
    } else {
      for (size_t i = 0; i < indexes.size(); i++) {
        ge::Tensor output_tensor;
        int32_t input_tensor_data = 0;
        ge::TensorDesc desc(ge::Shape(std::vector<int64_t>{1}), ge::FORMAT_ND, ge::DT_INT32);
        output_tensor.SetTensorDesc(desc);
        output_tensor.SetData(reinterpret_cast<uint8_t *>(&input_tensor_data), sizeof(int32_t));
        outputs.push_back(output_tensor);
      }
    }
    GELOGI("Stub FetchDataFlowGraph");
    return ge::SUCCESS;
  }
};

class GeApiStubPa : public GeApiStub {
 public:
  ge::Status FetchDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                std::vector<ge::Tensor> &outputs, ge::DataFlowInfo &info, int32_t timeout) override {
    if (indexes.empty()) {
      return ge::SUCCESS;
    }
    if (indexes[0] == UINT32_MAX) {
      return ge::FAILED;
    }
    if (indexes.size() == 1U && indexes[0] == 3) {  // out_token_index: 0
      ge::Tensor output_tensor;
      llm::LLMUtils::BuildInput(output_tensor, {1, 8192}, 1 * 8192);
      outputs.emplace_back(output_tensor);
    } else if (indexes == std::vector<uint32_t>{3, 4}) {  // Postprocess NN output
      ge::Tensor output_tensor;
      llm::LLMUtils::BuildInput(output_tensor, {1, 100}, 1 * 100);
      outputs.emplace_back(output_tensor);

      ge::Tensor output_tensor_1;
      llm::LLMUtils::BuildInput(output_tensor_1, {1, 100}, 1 * 100);
      outputs.emplace_back(output_tensor_1);
    } else if (indexes == std::vector<uint32_t>{2}) {  // link unlink output index
      for (size_t i = 0; i < indexes.size(); i++) {
        ge::Tensor output_tensor;
        int32_t input_tensor_data = 0;
        ge::TensorDesc desc(ge::Shape(std::vector<int64_t>{1}), ge::FORMAT_ND, ge::DT_INT32);
        output_tensor.SetTensorDesc(desc);
        output_tensor.SetData(reinterpret_cast<uint8_t *>(&input_tensor_data), sizeof(int32_t));
        outputs.push_back(output_tensor);
      }
    } else {
      for (size_t i = 0; i < indexes.size(); i++) {
        ge::Tensor output_tensor;
        int32_t input_tensor_data = 0;
        ge::TensorDesc desc(ge::Shape(std::vector<int64_t>{1}), ge::FORMAT_ND, ge::DT_INT32);
        output_tensor.SetTensorDesc(desc);
        output_tensor.SetData(reinterpret_cast<uint8_t *>(&input_tensor_data), sizeof(int32_t));
        outputs.push_back(output_tensor);
      }
    }
    GELOGI("Stub FetchDataFlowGraph");
    return ge::SUCCESS;
  }
};
class GeApiStubLinkTimeout : public GeApiStub {
 public:
  ge::Status FetchDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                std::vector<ge::Tensor> &outputs, ge::DataFlowInfo &info, int32_t timeout) override {
    return ge::FAILED;
  }
};
class GeApiStubLinkFailed : public GeApiStub {
 public:
  ge::Status FetchDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                std::vector<ge::Tensor> &outputs, ge::DataFlowInfo &info, int32_t timeout) override {
    for (size_t i = 0; i < indexes.size(); i++) {
      ge::Tensor output_tensor;
      int32_t input_tensor_data = 9;
      ge::TensorDesc desc(ge::Shape(std::vector<int64_t>{1}), ge::FORMAT_ND, ge::DT_INT32);
      output_tensor.SetTensorDesc(desc);
      output_tensor.SetData(reinterpret_cast<uint8_t *>(&input_tensor_data), sizeof(int32_t));
      outputs.push_back(output_tensor);
    }
    return ge::SUCCESS;
  }
};
class PipelineStageModelTestRunner {
 public:
  static std::unique_ptr<PipelineStageModelTestRunner> CreateForPrompt(int32_t num_stages) {
    auto ret = MakeUnique<PipelineStageModelTestRunner>(num_stages, false, false);
    ret->role_ = "Prompt";
    return ret;
  }

  static std::unique_ptr<PipelineStageModelTestRunner> CreateForDecoder(int32_t num_stages,
                                                                        bool enable_post_process,
                                                                        bool enable_pipeline_execution,
                                                                        bool auto_batch = true) {
    auto ret = MakeUnique<PipelineStageModelTestRunner>(num_stages, enable_post_process, enable_pipeline_execution);
    ret->role_ = "Decoder";
    if (!auto_batch) {
      ret->batch_model_ = "manual";
    }
    return ret;
  }

  PipelineStageModelTestRunner(int32_t num_stages, bool enable_post_process, bool enable_pipeline_execution)
      : llm_engine_(1),
        num_stages_(num_stages),
        enable_post_process_(enable_post_process),
        enable_pipeline_execution_(enable_pipeline_execution) {
  }
  ~PipelineStageModelTestRunner() {
    unsetenv("LLM_ENGINE_WORKSPACE");
    llm_engine_.LLMEngineFinalize();
  }

  Status RunInitialize() {
    std::map<ge::AscendString, ge::AscendString> llm_options;
    std::map<ge::AscendString, std::vector<ge::ModelBufferData>> model_type_to_model_buffer_datas;
    InitForPipelineExecution(llm_options, model_type_to_model_buffer_datas);

    char_t flow_func_workspace[4096];
    (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
    setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
    return llm_engine_.LLMEngineInitializeV2(model_type_to_model_buffer_datas,  llm_options);
  }

  Status RunPrompt() {
    llm::LLMReq req;
    req.SetReqId(req_id_.fetch_add(1));
    req.SetPromptLength(4096);
    req.SetPromptClusterId(1);

    ge::Tensor input_tensor;
    llm::LLMUtils::BuildInput(input_tensor, {2, 8192}, 2 * 8192);
    std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
    std::vector<ge::Tensor> result_tensor;
    std::vector<ge::Tensor> outputs;
    // 执行 Prompt 计算 断言 Prompt 计算是否成功
    // start the thread to get req
    return llm_engine_.RunPrompt(req, inputs, outputs);
  }

  std::vector<ge::Tensor> BuildInputs() {
    int64_t bs = (batch_model_ == "auto") ? 1 : 2;
    ge::Tensor input_tensor;
    llm::LLMUtils::BuildInput(input_tensor, {bs, 8192}, bs * 8192);
    std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
    if (enable_post_process_) {
      ge::Tensor pp_input;
      llm::LLMUtils::BuildInput(pp_input, {bs, 1}, bs * 1);
      inputs.emplace_back(pp_input);
    }
    return inputs;
  }

  Status SyncKv(const llm::LLMReq &req, int32_t batch_id, int32_t batch_index) {
    GE_CHK_STATUS_RET(llm_engine_.PullKv(req));
    return llm_engine_.MergeKv(req.GetReqId(), batch_index, batch_id);
  }

  void TestRunDecoderMultiThread() {
    std::vector<llm::LLMReq> llm_reqs(4);
    for (uint64_t i = 0; i < 4; ++i) {
      auto &req = llm_reqs[i];
      req.SetReqId(i);
      req.SetPromptLength(4096);
      req.SetDecoderClusterId(1);
    }

    ASSERT_EQ(SyncKv(llm_reqs[0], 0, 0), SUCCESS);
    ASSERT_EQ(SyncKv(llm_reqs[1], 0, 1), SUCCESS);
    ASSERT_EQ(SyncKv(llm_reqs[2], 1, 0), SUCCESS);
    ASSERT_EQ(SyncKv(llm_reqs[3], 1, 1), SUCCESS);

    std::vector<std::thread> threads(2);
    threads[0] = std::thread([this]() {
      std::vector<uint64_t> req_ids{0, 1};
      auto inputs = BuildInputs();
      for (int32_t i = 0; i < 8; ++i) {
        std::vector<Tensor> outputs;
        EXPECT_EQ(RunDecoder(req_ids, inputs, outputs), SUCCESS);
      }
    });

    threads[1] = std::thread([this]() {
      std::vector<uint64_t> req_ids{2, 3};
      auto inputs = BuildInputs();
      for (int32_t i = 0; i < 8; ++i) {
        std::vector<Tensor> outputs;
        EXPECT_EQ(RunDecoder(req_ids, inputs, outputs), SUCCESS);
      }
    });

    threads[0].join();
    threads[1].join();
  }

  Status RunDecoder(const std::vector<uint64_t> &req_ids, const std::vector<ge::Tensor> &inputs,
                    std::vector<ge::Tensor> &outputs) {
    outputs.clear();
    GE_CHK_STATUS_RET(llm_engine_.RunDecoder(req_ids, inputs, outputs),
                      "Request %s Failed to run decoder model",
                      ge::ToString(req_ids).c_str());
    return SUCCESS;
  }

  Status RunDecoder() {
    llm::LLMReq req;
    req.SetReqId(req_id_.fetch_add(1));
    req.SetPromptLength(4096);
    req.SetDecoderClusterId(1);

    auto inputs = BuildInputs();
    std::vector<ge::Tensor> result_tensor;
    std::vector<ge::Tensor> outputs;
    if (batch_model_ == "auto") {
      return llm_engine_.RunDecoder(req, inputs, outputs);
    } else {  // manual batch
      llm_engine_.PullKv(req);
      llm_engine_.MergeKv(req.GetReqId(), 1);
      std::vector<uint64_t> req_ids {UINT64_MAX, req.GetReqId()};
      return llm_engine_.RunDecoder(req_ids, inputs, outputs);
    }
  }

 private:
  void InitForPipelineExecution(
      std::map<ge::AscendString, ge::AscendString> &options,
      std::map<ge::AscendString, std::vector<ge::ModelBufferData>> &model_type_to_model_buffer_datas) const {
    LlmEngineOptionBuilder option_builder;
    options = option_builder.PipelineExecution(enable_pipeline_execution_)
        .PostProcess(enable_post_process_)
        .Role(role_ == "Prompt" ? llm::RoleType::PROMPT : llm::RoleType::DECODER)
        .BatchMode(batch_model_)
        .NumStages(num_stages_)
        .Build();
    model_type_to_model_buffer_datas = option_builder.GetModelTypeToModelBufferDatas();
  }

 private:
  llm::LLMEngine llm_engine_;
  int32_t num_stages_;
  bool enable_post_process_ = true;
  bool enable_pipeline_execution_ = true;
  std::string role_;
  std::string batch_model_ = "auto";
  std::atomic_uint64_t req_id_{0UL};
};
}  // namespace

class LLMEngineTest : public ::testing::Test {
 protected:
  // 在测试类中设置一些准备工作，如果需要的话
  void SetUp() override {
    GeApiStub::batch_size_ = 2;
    backup_operator_creators_v2_ = OperatorFactoryImpl::operator_creators_v2_;
    llm::GeApi::instance_.reset(new GeApiStub());
    RegisterOpCreatorV2("FlowSend", {"x"}, {"y"}, {"tag_names"});
    RegisterOpCreatorV2("FlowRecv", {"x"}, {"y"}, {"tag_names"});
    RegisterOpCreatorV2("FlowNode", {"x"}, {"y"}, {});
    RegisterOpCreatorV2("MatMul", {"x"}, {"y"}, {});
    RegisterOpCreatorV2("Data", {"x"}, {"y"}, {});
  }
  static std::shared_ptr<std::map<std::string, OpCreatorV2>> backup_operator_creators_v2_;
  static void RegisterOpCreatorV2(const std::string &op_type, const std::vector<std::string> &input_names,
                                  const std::vector<std::string> &output_names,
                                  const std::vector<std::string> &tag_names) {
    OpCreatorV2 op_creator_v2 = [op_type, input_names, output_names,
                                 tag_names](const ge::AscendString &name) -> Operator {
      auto op_desc = std::make_shared<OpDesc>(name.GetString(), op_type);
      for (const auto &tensor_name : input_names) {
        op_desc->AppendIrInput(tensor_name, {});
      }
      for (const auto &tensor_name : output_names) {
        op_desc->AppendIrOutput(tensor_name, {});
      }
      for (const auto &tag_name : tag_names) {
        op_desc->AppendIrAttrName(tag_name);
      }
      op_desc->SetOpEngineName(PNE_ID_NPU);
      return OpDescUtils::CreateOperatorFromOpDesc(op_desc);
    };
    OperatorFactoryImpl::RegisterOperatorCreator(op_type, op_creator_v2);
  }

  // 在测试类中进行清理工作，如果需要的话
  void TearDown() override {
    OperatorFactoryImpl::operator_creators_v2_ = std::move(backup_operator_creators_v2_);
  }

  eg::Graph BuildLLMFlowGraph(const std::string &graph_name, const std::vector<int64_t> &dim,
                              const ge::DataType &dtype) {
    DEF_GRAPH(eg_graph) {
      auto data0 =
          OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_NCHW, dtype, dim).Attr(ATTR_NAME_INDEX, 0).Build("data0");
      auto data1 =
          OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_NCHW, dtype, dim).Attr(ATTR_NAME_INDEX, 1).Build("data1");
      auto data2 =
          OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_NCHW, dtype, dim).Attr(ATTR_NAME_INDEX, 2).Build("data2");
      auto data3 =
          OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_NCHW, dtype, dim).Attr(ATTR_NAME_INDEX, 3).Build("data3");

      auto matmul00 = OP_CFG(MATMUL)
                          .InCnt(2)
                          .OutCnt(1)
                          .Attr(ATTR_NAME_OUTPUT_PIPELINE, "pipeline-0")
                          .TensorDesc(FORMAT_NCHW, dtype, dim)
                          .Build("matmul00");

      auto matmul01 = OP_CFG(MATMUL)
                          .InCnt(2)
                          .OutCnt(1)
                          .Attr(ATTR_NAME_OUTPUT_PIPELINE, "pipeline-0")
                          .TensorDesc(FORMAT_NCHW, dtype, dim)
                          .Build("matmul01");

      auto matmul10 = OP_CFG(MATMUL)
                          .InCnt(2)
                          .OutCnt(1)
                          .Attr(ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_NPU)
                          .Attr(ATTR_NAME_OUTPUT_PIPELINE, "pipeline-1")
                          .TensorDesc(FORMAT_NCHW, dtype, dim)
                          .Build("matmul10");

      auto refdata0 = OP_CFG(REFDATA)
                          .InCnt(1)
                          .OutCnt(1)
                          .Attr(ATTR_NAME_OUTPUT_PIPELINE, "pipeline-2")
                          .TensorDesc(FORMAT_NCHW, dtype, dim)
                          .Attr(ATTR_NAME_INDEX, 4)
                          .Build("refdata0");

      auto refdata1 = OP_CFG(REFDATA)
                          .InCnt(1)
                          .OutCnt(1)
                          .Attr(ATTR_NAME_OUTPUT_PIPELINE, "pipeline-2")
                          .TensorDesc(FORMAT_NCHW, dtype, dim)
                          .Attr(ATTR_NAME_INDEX, 5)
                          .Build("refdata1");

      CHAIN(NODE(data0)->EDGE(0, 0)->NODE(matmul00));
      CHAIN(NODE(data1)->EDGE(0, 1)->NODE(matmul00));
      CHAIN(NODE(data2)->EDGE(0, 0)->NODE(matmul01));
      CHAIN(NODE(data3)->EDGE(0, 1)->NODE(matmul01));
      CHAIN(NODE(matmul00)->EDGE(0, 0)->NODE(matmul10));
      CHAIN(NODE(matmul01)->EDGE(0, 1)->NODE(matmul10));

      CHAIN(NODE(matmul00)->EDGE(0, 1)->NODE(refdata0));
      CHAIN(NODE(matmul01)->EDGE(0, 1)->NODE(refdata1));

      auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).Build("net_output");
      CHAIN(NODE(matmul10)->NODE(net_output));
    };
    return eg_graph;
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

  static void GenPriorityScheduleManagerOptions(std::map<ge::AscendString, ge::AscendString> &options) {
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "PrioritySchedule"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "1,1;1,1;1,1 | 4,1;4,1;4,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "3;3;3 | 3;3;3"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_GRAPH_PATH, "./test_tmp/test_graph.txt;./test_tmp/test_graph.txt"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_GRAPH_KEYS, "promot_graph_key;decoder_graph_key"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "3;3"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_PADDING, "0;1;4"));
    return;
  }

  static std::map<ge::AscendString, ge::AscendString> GetOptions(const std::string &role,
                                                                 const std::string &deploy_cluster_info) {
    char_t numa_config_path[4096];
    if (role == "Prompt") {
      (void)mmRealPath("../tests/st/testcase/llm_datadist/json_file/numa_config_prompt.json", numa_config_path, 4096);
    } else {
      (void)mmRealPath("../tests/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path, 4096);
    }

    GELOGI("numa_config_path:%s", numa_config_path);
    // 构建选项参数
    const uint32_t kv_size = 2;
    std::string ref_shapes;
    std::string ref_dtype;
    for (uint32_t i = 0U; i < kv_size; i++) {
      if (i < kv_size - 1U) {
        ref_shapes.append("8192,8192;");
        ref_dtype.append("1;");
      } else {
        ref_shapes.append("8192,8192");
        ref_dtype.append("1");
      }
    }
    std::string input_shapes = "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192";
    if (role == "Prompt") {
      input_shapes = "8192,8192;8192,8192;8192,8192;8192,8192";
    }
    std::map<ge::AscendString, ge::AscendString> options = {
        {"ge.exec.deviceId", "0"},
        {"ge.socVersion", "Ascend910B1"},
        {"ge.graphRunMode", "0"},
        {llm::LLM_OPTION_ROLE, role.c_str()},
        {llm::LLM_OPTION_OM_CACHE_PATH, "./"},
        {llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_info.c_str()},
        {llm::LLM_OPTION_MODEL_INPUTS_SHAPES, input_shapes.c_str()},
        {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"},
        {llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, ref_shapes.c_str()},
        {llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, ref_dtype.c_str()},
        {llm::LLM_OPTION_OUTPUT_NUM, "1"},
        {"ge.distributed_cluster_build", "1"},
        {"RESOURCE_CONFIG_PATH", numa_config_path},
        {llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;0;0"},
        {llm::LLM_OPTION_INPUT_WAIT_TIME, "1"},
        {llm::LLM_OPTION_OUTPUT_MAX_SIZE, "1024;1024;1024;1024"}
    };
    if (role == "Prompt") {
      options.erase(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX);
    }
    return options;
  }
};
std::shared_ptr<std::map<std::string, OpCreatorV2>> LLMEngineTest::backup_operator_creators_v2_;

TEST_F(LLMEngineTest, InitializePromptWithOmSuccessTest) {
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;

  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\", "
      "\"0:0:1:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000},{\"ip\":176163329,\"port\":6000}]}";
  auto llm_options = GetOptions("Prompt", deploy_cluster_path);
  // for dynamic shape test
  llm_options[llm::LLM_OPTION_MODEL_INPUTS_SHAPES] = "8192,8192;8192,8192;8192,8192;8192,-1";

  ModelBufferData model_buffer_data;
  char_t om_path[4096];
  (void)mmRealPath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path, 4096);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  std::string om_path_str;
  om_path_str.append(om_path).append(";").append(om_path);
  llm_options[llm::LLM_OPTION_OM_CACHE_PATH] = om_path_str.c_str();

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine prompt_engine(prompt_cluster_id);
  EXPECT_EQ(prompt_engine.LLMEngineInitialize(model_buffer_datas, llm_options), ge::SUCCESS);

  // 构建 LLMReq 和输入数据
  llm::LLMReq req;
  req.SetReqId(1);
  req.SetPromptLength(4096);
  req.SetPromptClusterId(prompt_cluster_id);
  req.SetDecoderClusterId(decoder_cluster_id);

  // 输入tensor shape 适配
  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {8192, 8192}, 8192 * 8192);
  auto str_test = llm::LLMUtils::DimsToStr(input_tensor.GetTensorDesc().GetShape().GetDims());
  GELOGD("input_tensor:%s.", str_test.c_str());
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> result_tensor;
  std::vector<ge::Tensor> outputs;
  // 执行 Prompt 计算 断言 Prompt 计算是否成功

  // 输入tensor shape 不适配
  EXPECT_EQ(prompt_engine.RunPrompt(req, inputs, outputs), ge::SUCCESS);
  // 测试可重入性质，直接返回刚刚的执行结果
  EXPECT_EQ(prompt_engine.RunPrompt(req, inputs, outputs), ge::SUCCESS);
  ge::Tensor input_tensor1;
  llm::LLMUtils::BuildInput(input_tensor1, {4096, 8192}, 4096 * 8192);
  std::vector<ge::Tensor> inputs1{input_tensor1, input_tensor1, input_tensor1, input_tensor1};
  std::vector<ge::Tensor> inputs2{input_tensor1, input_tensor1, input_tensor1};
  EXPECT_EQ(prompt_engine.RunPrompt(req, inputs1, outputs), ge::FAILED);

  outputs.clear();
  std::vector<ge::Tensor> results;
  llm::Notification notification;
  ge::Status ret = ge::SUCCESS;
  auto done = [&ret, &notification](ge::Status s) {
    ret = s;
    notification.Notify();
  };
  ge::RunAsyncCallback callback = [done, &results](ge::Status ge_status, std::vector<ge::Tensor> &outputs) {
    if (ge_status != ge::SUCCESS) {
      GELOGE(ge::FAILED, "Failed to do callback");
      done(ge_status);
      return;
    }
    for (const auto &output : outputs) {
      results.emplace_back(output);
    }
    done(ge::SUCCESS);
    GELOGI("call back success");
  };
  EXPECT_EQ(prompt_engine.RunPromptAsync(req, inputs, callback), ge::SUCCESS);
  EXPECT_EQ(prompt_engine.LLMReqComplete(req), ge::SUCCESS);
  EXPECT_EQ(prompt_engine.LLMEngineFinalize(), ge::SUCCESS);
}

TEST_F(LLMEngineTest, InitializePromptClusterInfoLogicalIdInvalid) {
  uint64_t prompt_cluster_id = 0U;
  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\", "
      "\"0:0:1:0\"],\"listen_ip_info\":[{\"ip\":\"176163329\",\"port\":6000},{\"ip\":176163329,\"port\":6000}]}";
  auto llm_options = GetOptions("Prompt", deploy_cluster_path);

  // 初始化之前设置
  ModelBufferData model_buffer_data;
  char_t om_path[4096];
  (void)mmRealPath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path, 4096);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  std::string om_path_str;
  om_path_str.append(om_path).append(";").append(om_path);
  llm_options[llm::LLM_OPTION_OM_CACHE_PATH] = om_path_str.c_str();

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine prompt_engine(prompt_cluster_id);
  EXPECT_EQ(prompt_engine.LLMEngineInitialize(model_buffer_datas, llm_options), ge::LLM_PARAM_INVALID);
  EXPECT_EQ(prompt_engine.LLMEngineFinalize(), ge::SUCCESS);
}

TEST_F(LLMEngineTest, InitializePromptClusterIdInfoInvalid) {
  std::map<ge::AscendString, ge::AscendString> options;
  options.insert(pair<ge::AscendString, ge::AscendString>("ge.exec.opWaitTimeout", "1"));
  options.insert(pair<ge::AscendString, ge::AscendString>("ge.exec.opExecuteTimeout", "1"));
  options.insert(pair<ge::AscendString, ge::AscendString>("ge.exec.graphExecTimeout", "600000"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_ROLE, "Prompt"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "8192,8192;8192,8192;8192,8192;8192,8192"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "8192,8192;8192,8192"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "1;1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OM_CACHE_PATH, "./"));

  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\", "
      "\"0:0:1:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":\"6000\"},{\"ip\":176163329,\"port\":6000}]}";
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path.c_str()));

  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;
  llm::LLMEngine llmEngine(0);  // 创建 LLMEngine 实例，传入 cluster_id
  ModelBufferData model_buffer_data{};
  std::string model_name = "model_" + std::to_string(0);
  char_t om_path[4096]{};
  (void)realpath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path);
  ASSERT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  ASSERT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);
  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);

  EXPECT_EQ(llmEngine.LLMEngineInitialize(model_buffer_datas, options), ge::LLM_PARAM_INVALID);
}

TEST_F(LLMEngineTest, InitializePromptWithModelDataSuccessTest) {
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;

  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  auto llm_options = GetOptions("Prompt", deploy_cluster_path);

  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)mmRealPath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path, 4096);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine prompt_engine(prompt_cluster_id);
  EXPECT_EQ(prompt_engine.LLMEngineInitialize(model_buffer_datas, llm_options), ge::SUCCESS);

  // 构建 LLMReq 和输入数据
  llm::LLMReq req;
  req.SetReqId(1);
  req.SetPromptLength(4096);
  req.SetPromptClusterId(prompt_cluster_id);
  req.SetDecoderClusterId(decoder_cluster_id);
  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> result_tensor;
  std::vector<ge::Tensor> outputs;
  // 执行 Prompt 计算 断言 Prompt 计算是否成功
  // start the thread to get req
  EXPECT_EQ(prompt_engine.RunPrompt(req, inputs, outputs), ge::SUCCESS);

  std::vector<ge::Tensor> results;
  llm::Notification notification;
  ge::Status ret = ge::SUCCESS;
  auto done = [&ret, &notification](ge::Status s) {
    ret = s;
    notification.Notify();
  };
  ge::RunAsyncCallback callback = [done, &results](ge::Status ge_status, std::vector<ge::Tensor> &outputs) {
    if (ge_status != ge::SUCCESS) {
      GELOGE(ge::FAILED, "Failed to do callback");
      done(ge_status);
      return;
    }
    for (const auto &output : outputs) {
      results.emplace_back(output);
    }
    done(ge::SUCCESS);
    GELOGI("call back success");
  };
  EXPECT_EQ(prompt_engine.RunPromptAsync(req, inputs, callback), ge::SUCCESS);
  EXPECT_EQ(prompt_engine.LLMReqComplete(req), ge::SUCCESS);

  EXPECT_EQ(prompt_engine.LLMEngineFinalize(), ge::SUCCESS);
}

TEST_F(LLMEngineTest, RunPromptWithModelDataFailed) {
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;

  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  auto llm_options = GetOptions("Prompt", deploy_cluster_path);

  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)mmRealPath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path, 4096);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine prompt_engine(prompt_cluster_id);
  EXPECT_EQ(prompt_engine.LLMEngineInitialize(model_buffer_datas, llm_options), ge::SUCCESS);

  // 构建 LLMReq 和输入数据
  llm::LLMReq req;
  req.SetReqId(1);
  req.SetPromptLength(4096);
  req.SetPromptClusterId(prompt_cluster_id);
  req.SetDecoderClusterId(decoder_cluster_id);
  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> result_tensor;
  std::vector<ge::Tensor> outputs;
  // 执行 Prompt 计算 断言 Prompt 计算是否成功
  // start the thread to get req
  EXPECT_EQ(prompt_engine.RunPrompt(req, inputs, outputs), ge::SUCCESS);
  outputs.clear();
  // 测试异常场景
  req.SetReqId(0);
//  prompt_engine.impl_->prompt_manager_->flow_graph_io_info_.nn_inputs_indices_ = {0};
  prompt_engine.impl_->prompt_manager_->prompt_models_[0].nn_input_indices_ = {0};
  EXPECT_EQ(prompt_engine.RunPrompt(req, inputs, outputs), ge::FAILED);
  EXPECT_EQ(prompt_engine.LLMEngineFinalize(), ge::SUCCESS);
}

TEST_F(LLMEngineTest, InitializeDecoderWithoutInputBatchDimIndexOpt) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);

  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  auto llm_options = GetOptions("Decoder", deploy_cluster_path);
  llm_options.erase(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX);
  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)mmRealPath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path, 4096);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  EXPECT_EQ(decoder_engine.LLMEngineInitialize(model_buffer_datas, llm_options), ge::SUCCESS);

  GeApiStub::batch_size_ = 1;

  llm::LLMReq req;
  req.SetReqId(1);
  req.SetPromptLength(4096);
  req.SetPromptClusterId(prompt_cluster_id);
  req.SetDecoderClusterId(decoder_cluster_id);
  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {1, 8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> result_tensor;
  std::vector<ge::Tensor> outputs;
  EXPECT_EQ(decoder_engine.RunDecoder(req, inputs, outputs), ge::SUCCESS);
  EXPECT_EQ(decoder_engine.LLMReqComplete(req), ge::SUCCESS);
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

// 测试 LLMEngine 类的 Decoder 计算
TEST_F(LLMEngineTest, RunDecoderSuccesssTest) {
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);

  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  auto llm_options = GetOptions("Decoder", deploy_cluster_path);

  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)mmRealPath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path, 4096);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  EXPECT_EQ(decoder_engine.LLMEngineInitialize(model_buffer_datas, llm_options), ge::SUCCESS);
  std::vector<ge::Status> rets;
  std::vector<llm::ClusterInfo> clusters;
  llm::ClusterInfo cluster_info;
  llm::IpInfo ip_info;
  cluster_info.local_ip_infos = {ip_info};
  cluster_info.remote_ip_infos = {ip_info};
  clusters.emplace_back(cluster_info);
  // test link failed
  llm::GeApi::instance_.reset(new GeApiStubLinkTimeout());
  EXPECT_EQ(decoder_engine.LinkClusters(clusters, rets, -1), ge::FAILED);
  EXPECT_EQ(rets[0], ge::FAILED);

  llm::GeApi::instance_.reset(new GeApiStubLinkFailed());
  EXPECT_EQ(decoder_engine.LinkClusters(clusters, rets, -1), ge::LLM_UNLINK_FAILED);
  EXPECT_EQ(rets[0], LLM_LINK_FAILED);
  llm::GeApi::instance_.reset(new GeApiStub1());
  EXPECT_EQ(decoder_engine.LinkClusters(clusters, rets, -1), ge::SUCCESS);
  EXPECT_EQ(decoder_engine.UnlinkClusters(clusters, rets, -1), ge::SUCCESS);

  llm::LLMReq req;
  req.SetReqId(1);
  req.SetPromptLength(4096);
  req.SetPromptClusterId(prompt_cluster_id);
  req.SetDecoderClusterId(decoder_cluster_id);
  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {1, 8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> result_tensor;
  std::vector<ge::Tensor> outputs;
  // 执行 Prompt 计算 断言 Prompt 计算是否成功
  // start the thrllm_decoder_engineead to get req
  decoder_engine.impl_->decoder_manager_->batch_sizes_ = {1U};
  EXPECT_EQ(decoder_engine.RunDecoder(req, inputs, outputs), ge::SUCCESS);
  std::vector<int32_t> data1(8192 * 8192, 0);
  ge::Tensor input_tensor1(ge::TensorDesc(ge::Shape({1, 8192, 8192}), ge::FORMAT_ND, ge::DT_INT32),
                           reinterpret_cast<const uint8_t *>(data1.data()), data1.size() * sizeof(int32_t));
  inputs = {input_tensor1, input_tensor, input_tensor, input_tensor};
  EXPECT_EQ(decoder_engine.RunDecoder(req, inputs, outputs), ge::FAILED);
  EXPECT_EQ(decoder_engine.LLMReqComplete(req), ge::SUCCESS);
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

TEST_F(LLMEngineTest, RunDecoderSyncKvFeedDataFailed) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  char_t numa_config_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path);

  GELOGI("numa_config_path:%s", numa_config_path);
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  // 构建选项参数
  const uint32_t kv_size = 2;
  std::string ref_shapes;
  std::string ref_dtype;
  for (uint32_t i = 0U; i < kv_size; i++) {
    if (i < kv_size - 1U) {
      ref_shapes.append("8192,8192;");
      ref_dtype.append("1;");
    } else {
      ref_shapes.append("8192,8192");
      ref_dtype.append("1");
    }
  }
  std::map<ge::AscendString, ge::AscendString> llm_options = {
      {"ge.exec.deviceId", "0"},
      {"ge.socVersion", "Ascend910B1"},
      {"ge.graphRunMode", "0"},
      {llm::LLM_OPTION_ROLE, "Decoder"},
      {llm::LLM_OPTION_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path.c_str()},
      {llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"},
      {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"},
      {llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, ref_shapes.c_str()},
      {llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, ref_dtype.c_str()},
      {llm::LLM_OPTION_OUTPUT_NUM, "1"},
      {"ge.distributed_cluster_build", "1"},
      {"RESOURCE_CONFIG_PATH", numa_config_path},
      {llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;0;0"},
      {llm::LLM_OPTION_INPUT_WAIT_TIME, "1"},
  };
  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  EXPECT_EQ(decoder_engine.LLMEngineInitialize(model_buffer_datas, llm_options), ge::SUCCESS);

  llm::LLMReq req;
  req.SetReqId(1);
  req.SetPromptLength(4096);
  req.SetPromptClusterId(prompt_cluster_id);
  req.SetDecoderClusterId(decoder_cluster_id);
  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {1, 8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> result_tensor;
  std::vector<ge::Tensor> outputs;
  // start the thrllm_decoder_engineead to get req
  decoder_engine.impl_->decoder_manager_->batch_sizes_ = {1U};
  decoder_engine.impl_->decoder_manager_->decoder_scheduler_.kv_cache_manager_.batch_indices_ = {1, 2};
  EXPECT_EQ(decoder_engine.RunDecoder(req, inputs, outputs), ge::FAILED);
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

TEST_F(LLMEngineTest, RunDecoderSyncKvFetchDataFailed) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  char_t numa_config_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path);

  GELOGI("numa_config_path:%s", numa_config_path);
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  // 构建选项参数
  const uint32_t kv_size = 2;
  std::string ref_shapes;
  std::string ref_dtype;
  for (uint32_t i = 0U; i < kv_size; i++) {
    if (i < kv_size - 1U) {
      ref_shapes.append("8192,8192;");
      ref_dtype.append("1;");
    } else {
      ref_shapes.append("8192,8192");
      ref_dtype.append("1");
    }
  }
  std::map<ge::AscendString, ge::AscendString> llm_options = {
      {"ge.exec.deviceId", "0"},
      {"ge.socVersion", "Ascend910B1"},
      {"ge.graphRunMode", "0"},
      {llm::LLM_OPTION_ROLE, "Decoder"},
      {llm::LLM_OPTION_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path.c_str()},
      {llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"},
      {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"},
      {llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, ref_shapes.c_str()},
      {llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, ref_dtype.c_str()},
      {llm::LLM_OPTION_OUTPUT_NUM, "1"},
      {"ge.distributed_cluster_build", "1"},
      {"RESOURCE_CONFIG_PATH", numa_config_path},
      {llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;0;0"},
      {llm::LLM_OPTION_INPUT_WAIT_TIME, "1"},
  };
  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  EXPECT_EQ(decoder_engine.LLMEngineInitialize(model_buffer_datas, llm_options), ge::SUCCESS);

  llm::LLMReq req;
  req.SetReqId(1);
  req.SetPromptLength(4096);
  req.SetPromptClusterId(prompt_cluster_id);
  req.SetDecoderClusterId(decoder_cluster_id);
  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {1, 8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> result_tensor;
  std::vector<ge::Tensor> outputs;
  // start the thrllm_decoder_engineead to get req
  decoder_engine.impl_->decoder_manager_->batch_sizes_ = {1U};
  decoder_engine.impl_->decoder_manager_->decoder_scheduler_.kv_cache_manager_.merge_kv_out_indices_ = {UINT32_MAX};
  EXPECT_EQ(decoder_engine.RunDecoder(req, inputs, outputs), ge::FAILED);
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

TEST_F(LLMEngineTest, RunDecoderExecuteGraphFeedDataFailed) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  char_t numa_config_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path);

  GELOGI("numa_config_path:%s", numa_config_path);
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  // 构建选项参数
  const uint32_t kv_size = 2;
  std::string ref_shapes;
  std::string ref_dtype;
  for (uint32_t i = 0U; i < kv_size; i++) {
    if (i < kv_size - 1U) {
      ref_shapes.append("8192,8192;");
      ref_dtype.append("1;");
    } else {
      ref_shapes.append("8192,8192");
      ref_dtype.append("1");
    }
  }
  std::map<ge::AscendString, ge::AscendString> llm_options = {
      {"ge.exec.deviceId", "0"},
      {"ge.socVersion", "Ascend910B1"},
      {"ge.graphRunMode", "0"},
      {llm::LLM_OPTION_ROLE, "Decoder"},
      {llm::LLM_OPTION_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path.c_str()},
      {llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"},
      {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"},
      {llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, ref_shapes.c_str()},
      {llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, ref_dtype.c_str()},
      {llm::LLM_OPTION_OUTPUT_NUM, "1"},
      {"ge.distributed_cluster_build", "1"},
      {"RESOURCE_CONFIG_PATH", numa_config_path},
      {llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;0;0"},
      {llm::LLM_OPTION_INPUT_WAIT_TIME, "1"},
  };
  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  EXPECT_EQ(decoder_engine.LLMEngineInitialize(model_buffer_datas, llm_options), ge::SUCCESS);

  llm::LLMReq req;
  req.SetReqId(1);
  req.SetPromptLength(4096);
  req.SetPromptClusterId(prompt_cluster_id);
  req.SetDecoderClusterId(decoder_cluster_id);
  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {1, 8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> result_tensor;
  std::vector<ge::Tensor> outputs;
  // start the thrllm_decoder_engineead to get req
  decoder_engine.impl_->decoder_manager_->batch_sizes_ = {1U};
  decoder_engine.impl_->decoder_manager_->decoder_scheduler_.model_executor_.decoder_inputs_token_indices_ = {{UINT32_MAX}};
  EXPECT_EQ(decoder_engine.RunDecoder(req, inputs, outputs), ge::FAILED);
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

TEST_F(LLMEngineTest, RunDecoderExecuteGraphFetchDataFailed) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  char_t numa_config_path[4096];
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  (void)realpath("../tests/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path);

  GELOGI("numa_config_path:%s", numa_config_path);
  // 构建选项参数
  const uint32_t kv_size = 2;
  std::string ref_shapes;
  std::string ref_dtype;
  for (uint32_t i = 0U; i < kv_size; i++) {
    if (i < kv_size - 1U) {
      ref_shapes.append("8192,8192;");
      ref_dtype.append("1;");
    } else {
      ref_shapes.append("8192,8192");
      ref_dtype.append("1");
    }
  }
  std::map<ge::AscendString, ge::AscendString> llm_options = {
      {"ge.exec.deviceId", "0"},
      {"ge.socVersion", "Ascend910B1"},
      {"ge.graphRunMode", "0"},
      {llm::LLM_OPTION_ROLE, "Decoder"},
      {llm::LLM_OPTION_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path.c_str()},
      {llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"},
      {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"},
      {llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, ref_shapes.c_str()},
      {llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, ref_dtype.c_str()},
      {llm::LLM_OPTION_OUTPUT_NUM, "1"},
      {"ge.distributed_cluster_build", "1"},
      {"RESOURCE_CONFIG_PATH", numa_config_path},
      {llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;0;0"},
      {llm::LLM_OPTION_INPUT_WAIT_TIME, "1"},
  };
  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  EXPECT_EQ(decoder_engine.LLMEngineInitialize(model_buffer_datas, llm_options), ge::SUCCESS);

  llm::LLMReq req;
  req.SetReqId(1);
  req.SetPromptLength(4096);
  req.SetPromptClusterId(prompt_cluster_id);
  req.SetDecoderClusterId(decoder_cluster_id);
  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {1, 8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> result_tensor;
  std::vector<ge::Tensor> outputs;
  // start the thrllm_decoder_engineead to get req
  decoder_engine.impl_->decoder_manager_->batch_sizes_ = {1U};
  decoder_engine.impl_->decoder_manager_->decoder_scheduler_.model_executor_.decoder_out_token_indices_ = {{UINT32_MAX}};
  EXPECT_EQ(decoder_engine.RunDecoder(req, inputs, outputs), ge::FAILED);
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

// 测试 LLMEngine 类的 Decoder 计算
TEST_F(LLMEngineTest, RunDecoderAsynInitTest) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  auto llm_options = GetOptions("Decoder", deploy_cluster_path);

  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)mmRealPath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path, 4096);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  EXPECT_EQ(decoder_engine.LLMEngineInitialize(model_buffer_datas, llm_options), ge::SUCCESS);

  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {1, 8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> inputs1{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> result_tensor;
  std::vector<ge::Tensor> outputs;
  // 执行 Prompt 计算 断言 Prompt 计算是否成功
  decoder_engine.impl_->decoder_manager_->batch_sizes_ = {1U};
  std::vector<ge::Tensor> results;
  llm::Notification notification;
  ge::Status ret = ge::SUCCESS;
  auto done = [&ret, &notification](ge::Status s) {
    ret = s;
    notification.Notify();
  };
  ge::RunAsyncCallback callback = [done, &results](ge::Status ge_status, std::vector<ge::Tensor> &outputs) {
    if (ge_status != ge::SUCCESS) {
      GELOGE(ge::FAILED, "Failed to do callback");
      done(ge_status);
      return;
    }
    for (const auto &output : outputs) {
      results.emplace_back(output);
      GELOGI("get output success.");
    }
    done(ge::SUCCESS);
    GELOGI("call back success");
  };
  std::vector<llm::LLMReq> llm_reqs;
  for (uint32_t i = 0U; i < 10U; i++) {
    llm::LLMReq req{};
    req.SetReqId(i);
    req.SetPromptLength(4096);
    req.SetPromptClusterId(prompt_cluster_id);
    req.SetDecoderClusterId(decoder_cluster_id);
    llm_reqs.push_back(req);
  }
  for (uint32_t i = 0U; i < 10U; i++) {
    EXPECT_EQ(decoder_engine.RunDecoderAsync(llm_reqs[i], inputs, callback), ge::SUCCESS);
  }
  for (uint32_t i = 0U; i < 10U; i++) {
    EXPECT_EQ(decoder_engine.LLMReqComplete(llm_reqs[i]), ge::SUCCESS);
  }

  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

TEST_F(LLMEngineTest, RunDecoderMultiAsyncInitSuccess) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  char_t numa_config_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path);

  GELOGI("numa_config_path:%s", numa_config_path);
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  // 构建选项参数
  const uint32_t kv_size = 2;
  std::string ref_shapes;
  std::string ref_dtype;
  for (uint32_t i = 0U; i < kv_size; i++) {
    if (i < kv_size - 1U) {
      ref_shapes.append("8192,8192;");
      ref_dtype.append("1;");
    } else {
      ref_shapes.append("8192,8192");
      ref_dtype.append("1");
    }
  }
  std::map<ge::AscendString, ge::AscendString> llm_options = {
      {"ge.exec.deviceId", "0"},
      {"ge.socVersion", "Ascend910B1"},
      {"ge.graphRunMode", "0"},
      {llm::LLM_OPTION_ROLE, "Decoder"},
      {llm::LLM_OPTION_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path.c_str()},
      {llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"},
      {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"},
      {llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, ref_shapes.c_str()},
      {llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, ref_dtype.c_str()},
      {llm::LLM_OPTION_OUTPUT_NUM, "1"},
      {"ge.distributed_cluster_build", "1"},
      {"RESOURCE_CONFIG_PATH", numa_config_path},
      {llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;0;0"},
      {llm::LLM_OPTION_INPUT_WAIT_TIME, "1"},
      {llm::LLM_OPTION_PROCESS_REQUEST_WAIT_TIME, "1000"},
      {llm::LLM_OPTION_SYNC_KV_CACHE_WAIT_TIME, "20"},
      {llm::LLM_OPTION_NN_EXECUTE_WAIT_TIME, "100"},
  };

  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  EXPECT_EQ(decoder_engine.LLMEngineInitialize(model_buffer_datas,  llm_options), ge::SUCCESS);

  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {1, 8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> inputs1{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> inputs2{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> result_tensor;
  std::vector<ge::Tensor> outputs;
  //  decoder_engine.impl_->decoder_manager_->batch_sizes_ = {1U};
  std::vector<ge::Tensor> results0;
  std::vector<ge::Tensor> results1;
  std::vector<ge::Tensor> results2;
  // 创建通知对象
  llm::Notification notification0;
  llm::Notification notification1;
  llm::Notification notification2;
  // 创建结果状态变量
  ge::Status ret0 = ge::SUCCESS;
  ge::Status ret1 = ge::SUCCESS;
  ge::Status ret2 = ge::SUCCESS;
  // 创建回调函数向量
  llm::LLMReq req0{};
  req0.SetReqId(0);
  req0.SetPromptLength(4096);
  req0.SetPromptClusterId(prompt_cluster_id);
  req0.SetDecoderClusterId(decoder_cluster_id);
  // 创建独立的回调函数
  ge::RunAsyncCallback callback0 = [&ret0, &notification0, &results0](ge::Status ge_status,
                                                                      std::vector<ge::Tensor> &outputs) {
    if (ge_status != ge::SUCCESS) {
      GELOGE(ge::FAILED, "Failed to do callback");
    } else {
      for (const auto &output : outputs) {
        results0.emplace_back(output);
        GELOGI("get output success.");
      }
      GELOGI("call back success");
    }
    // 设置结果状态并通知
    ret0 = ge_status;
    notification0.Notify();
  };
  // 将回调函数添加到 容器中
  EXPECT_EQ(decoder_engine.RunDecoderAsync(req0, inputs, callback0), ge::SUCCESS);

  llm::LLMReq req1{};
  req1.SetReqId(1);
  req1.SetPromptLength(4096);
  req1.SetPromptClusterId(prompt_cluster_id);
  req1.SetDecoderClusterId(decoder_cluster_id);
  // 创建独立的回调函数
  ge::RunAsyncCallback callback1 = [&ret1, &notification1, &results1](ge::Status ge_status,
                                                                      std::vector<ge::Tensor> &outputs) {
    if (ge_status != ge::SUCCESS) {
      GELOGE(ge::FAILED, "Failed to do callback");
    } else {
      for (const auto &output : outputs) {
        results1.emplace_back(output);
        GELOGI("get output success.");
      }
      GELOGI("call back success");
    }
    // 设置结果状态并通知
    ret1 = ge_status;
    notification1.Notify();
  };
  // 将回调函数添加到 容器中
  EXPECT_EQ(decoder_engine.RunDecoderAsync(req1, inputs1, callback1), ge::SUCCESS);

  llm::LLMReq req2{};
  req2.SetReqId(2);
  req2.SetPromptLength(4096);
  req2.SetPromptClusterId(prompt_cluster_id);
  req2.SetDecoderClusterId(decoder_cluster_id);
  // 创建独立的回调函数
  ge::RunAsyncCallback callback2 = [&ret2, &notification2, &results2](ge::Status ge_status,
                                                                      std::vector<ge::Tensor> &outputs) {
    if (ge_status != ge::SUCCESS) {
      GELOGE(ge::FAILED, "Failed to do callback");
    } else {
      for (const auto &output : outputs) {
        results2.emplace_back(output);
        GELOGI("get output success.");
      }
      GELOGI("call back success");
    }
    // 设置结果状态并通知
    ret2 = ge_status;
    notification2.Notify();
  };
  // 将回调函数添加到 容器中
  EXPECT_EQ(decoder_engine.RunDecoderAsync(req2, inputs2, callback2), ge::SUCCESS);

  std::vector<ge::Tensor> results3;
  llm::Notification notification3;
  ge::Status ret3 = ge::SUCCESS;
  llm::LLMReq req3{};
  req3.SetReqId(3);
  req3.SetPromptLength(4096);
  req3.SetPromptClusterId(prompt_cluster_id);
  req3.SetDecoderClusterId(decoder_cluster_id);
  // 创建独立的回调函数
  ge::RunAsyncCallback callback3 = [&ret3, &notification3, &results3](ge::Status ge_status,
                                                                      std::vector<ge::Tensor> &outputs) {
    if (ge_status != ge::SUCCESS) {
      GELOGE(ge::FAILED, "Failed to do callback");
    } else {
      for (const auto &output : outputs) {
        results3.emplace_back(output);
        GELOGI("get output success.");
      }
      GELOGI("call back success");
    }
    // 设置结果状态并通知
    ret3 = ge_status;
    notification3.Notify();
  };
  // 将回调函数添加到 容器中
  EXPECT_EQ(decoder_engine.RunDecoderAsync(req3, inputs, callback3), ge::SUCCESS);

  // batch_size是2，需要等待执行完了以后，第三个请求才可以执行
  notification0.WaitForNotification();
  decoder_engine.LLMReqComplete(req0);

  notification1.WaitForNotification();
  EXPECT_EQ(decoder_engine.RunDecoderAsync(req1, inputs1, callback1), ge::SUCCESS);
  notification2.WaitForNotification();
  notification1.WaitForNotification();

  decoder_engine.LLMReqComplete(req1);
  notification3.WaitForNotification();
  decoder_engine.LLMReqComplete(req2);
  decoder_engine.LLMReqComplete(req3);

  EXPECT_EQ(ret0, ge::SUCCESS);
  EXPECT_EQ(ret1, ge::SUCCESS);
  EXPECT_EQ(ret2, ge::SUCCESS);
  EXPECT_EQ(ret3, ge::LLM_WAIT_PROC_TIMEOUT);
  // 保证资源得到释放
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

TEST_F(LLMEngineTest, RunLlmEngine) {
  llm::LLMEngine decoder_engine(1);  // 创建 LLMEngine 实例，传入 cluster_id
  // 构建 LLMReq 和输入数据
  llm::LLMReq req;
  std::vector<ge::Tensor> inputs;
  std::vector<ge::Tensor> outputs;
  // 执行 Decoder 计算
  ge::Status status = decoder_engine.RunDecoder(req, inputs, outputs);
  // 断言 Decoder 计算是否成功
  EXPECT_EQ(status, ge::FAILED);
}

TEST_F(LLMEngineTest, RunLlmEngineFailed) {
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  llm::LLMReq req;
  req.SetReqId(1);
  req.SetPromptLength(4096);
  req.SetPromptClusterId(prompt_cluster_id);
  req.SetDecoderClusterId(decoder_cluster_id);
  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> result_tensor;
  std::vector<ge::Tensor> outputs;

  // create decoder manager
  auto decoder_engine = llm::LLMEngine(prompt_cluster_id);
  decoder_engine.impl_->decoder_manager_ = MakeShared<llm::DecoderManager>(prompt_cluster_id);
  decoder_engine.impl_->decoder_manager_->batch_sizes_ = {1U};
  decoder_engine.impl_->role_ = "Prompt";

  // is_initialized_ failed
  RunAsyncCallback callback;
  EXPECT_EQ(decoder_engine.RunDecoder(req, inputs, outputs), ge::FAILED);
  EXPECT_EQ(decoder_engine.RunDecoderAsync(req, inputs, callback), ge::FAILED);
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  EXPECT_EQ(decoder_engine.LLMReqComplete(req), ge::FAILED);

  // role_ failed
  decoder_engine.impl_->is_initialized_ = true;
  EXPECT_EQ(decoder_engine.RunDecoder(req, inputs, outputs), ge::FAILED);
  EXPECT_EQ(decoder_engine.RunDecoderAsync(req, inputs, callback), ge::FAILED);

  // CheckValidityOfRequest failed
  decoder_engine.impl_->role_ = "Decoder";
  EXPECT_EQ(decoder_engine.RunDecoder(req, inputs, outputs), LLM_PARAM_INVALID);
  EXPECT_EQ(decoder_engine.impl_->decoder_manager_->Finalize(), ge::SUCCESS);
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
}

TEST_F(LLMEngineTest, RunPromptEngineFailed) {
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  llm::LLMReq req;
  req.SetReqId(1);
  req.SetPromptLength(4096);
  req.SetPromptClusterId(prompt_cluster_id);
  req.SetDecoderClusterId(decoder_cluster_id);
  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> result_tensor;
  std::vector<ge::Tensor> outputs;

  ge::RunAsyncCallback callback;
  std::map<ge::AscendString, ge::AscendString> options;
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  options[llm::LLM_OPTION_CLUSTER_INFO] = deploy_cluster_path.c_str();

  std::vector<ge::ModelBufferData> model_buffer_datas;
  auto prompt_engine = llm::LLMEngine(prompt_cluster_id);
  options[llm::LLM_OPTION_ROLE] = "OTHER";
  prompt_engine.impl_->prompt_manager_ = MakeShared<llm::PromptManager>(prompt_cluster_id);
  prompt_engine.FetchLLMEngineStatus();
  // init role PARAM_INVALID
  EXPECT_EQ(prompt_engine.LLMEngineInitialize(model_buffer_datas, options), ge::LLM_PARAM_INVALID);
  options[llm::LLM_OPTION_ROLE] = "Prompt";
  // init failed
  prompt_engine.impl_->is_initialized_ = false;
  EXPECT_EQ(prompt_engine.LLMEngineInitialize(model_buffer_datas, options), ge::LLM_PARAM_INVALID);
  // RunAsync init failed
  prompt_engine.impl_->role_ = "OTHER";
  prompt_engine.impl_->is_initialized_ = false;
  EXPECT_EQ(prompt_engine.RunPromptAsync(req, inputs, callback), ge::FAILED);
  EXPECT_EQ(prompt_engine.RunPrompt(req, inputs, outputs), ge::FAILED);

  prompt_engine.impl_->is_initialized_ = true;
  // RunAsync role invalid
  EXPECT_EQ(prompt_engine.RunPromptAsync(req, inputs, callback), ge::FAILED);
  EXPECT_EQ(prompt_engine.RunPrompt(req, inputs, outputs), ge::FAILED);
  prompt_engine.impl_->role_ = "Prompt";
  EXPECT_EQ(prompt_engine.LLMEngineFinalize(), ge::SUCCESS);
}

TEST_F(LLMEngineTest, RunDecoderBatchSizeDimIndexInvalid) {
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  char_t numa_config_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path);

  GELOGI("numa_config_path:%s", numa_config_path);
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  // 构建选项参数
  const uint32_t kv_size = 2;
  std::string ref_shapes;
  std::string ref_dtype;
  for (uint32_t i = 0U; i < kv_size; i++) {
    if (i < kv_size - 1U) {
      ref_shapes.append("8192,8192;");
      ref_dtype.append("1;");
    } else {
      ref_shapes.append("8192,8192");
      ref_dtype.append("1");
    }
  }
  std::map<ge::AscendString, ge::AscendString> llm_options = {
      {"ge.exec.deviceId", "0"},
      {"ge.socVersion", "Ascend910B1"},
      {"ge.graphRunMode", "0"},
      {llm::LLM_OPTION_ROLE, "Decoder"},
      {llm::LLM_OPTION_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path.c_str()},
      {llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"},
      {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"},
      {llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, ref_shapes.c_str()},
      {llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, ref_dtype.c_str()},
      {llm::LLM_OPTION_OUTPUT_NUM, "1"},
      {"ge.distributed_cluster_build", "1"},
      {"RESOURCE_CONFIG_PATH", numa_config_path},
      {llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0HDHUU;din"},
      {llm::LLM_OPTION_INPUT_WAIT_TIME, "1"},
  };

  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  EXPECT_EQ(decoder_engine.LLMEngineInitialize(model_buffer_datas, llm_options), ge::LLM_PARAM_INVALID);
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
}

TEST_F(LLMEngineTest, LlmGeApiTest) {
  auto eg_graph = BuildLLMFlowGraph("test_graph", {16, 16}, ge::DT_FLOAT);
  ge::Graph ge_graph = ToGeGraph(eg_graph);
  ge::ComputeGraphPtr compute_graph = ToComputeGraph(eg_graph);

  llm::GeApi::instance_.reset(new llm::GeApi());
  std::map<ge::AscendString, ge::AscendString> options;
  EXPECT_EQ(llm::GeApi::GetInstance().Initialize(options), ge::SUCCESS);
  EXPECT_EQ(llm::GeApi::GetInstance().AddGraph(1, ge_graph, options), ge::SUCCESS);

  DataFlowInfo data_flow_info;
  EXPECT_NE(llm::GeApi::GetInstance().BuildGraph(1, std::vector<ge::Tensor>{}), ge::SUCCESS);
  EXPECT_NE(llm::GeApi::GetInstance().FeedDataFlowGraph(1, std::vector<uint32_t>{}, std::vector<ge::Tensor>{},
                                                        data_flow_info, 300),
            ge::SUCCESS);
  std::vector<ge::Tensor> outputs;
  EXPECT_NE(llm::GeApi::GetInstance().FetchDataFlowGraph(1, std::vector<uint32_t>{}, outputs, data_flow_info, 300),
            ge::SUCCESS);

  EXPECT_EQ(llm::GeApi::GetInstance().Finalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

TEST_F(LLMEngineTest, TestReleasePromptPrefix_PrefixNotExist) {
  llm::LLMEngine llm_engine(0);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  std::map<ge::AscendString, ge::AscendString> llm_options;
  llm_options[llm::LLM_OPTION_ROLE] = "Prompt";
  ge::ModelBufferData model_buffer_data{};
  model_buffer_datas.emplace_back(model_buffer_data);
  llm::LLMReq req;
  req.SetPrefixId(2);
  req.SetReqId(llm::kInvalidReqId);
  ge::Status status = llm_engine.ReleasePromptPrefix(req);
  EXPECT_EQ(status, ge::FAILED);

  llm_engine.impl_->is_initialized_.store(true);
  llm_engine.impl_->role_ = "Prompt";
  llm_engine.impl_->model_defines_.resize(1);
  llm_engine.impl_->prompt_manager_ = std::make_shared<llm::PromptManager>(0);
  status = llm_engine.ReleasePromptPrefix(req);
  EXPECT_EQ(status, ge::SUCCESS);
}

TEST_F(LLMEngineTest, TestPromptPrefix) {
  llm::LLMEngine llm_engine(0);
  llm_engine.impl_->is_initialized_.store(true);
  llm_engine.impl_->role_ = "Prompt";
  llm_engine.impl_->prompt_manager_ = std::make_shared<llm::PromptManager>(0);
  llm_engine.impl_->prompt_manager_->flow_graph_manager_.deploy_info_.logical_device_ids_ = {"0:0:0:0","0:0:1:0"};
  llm_engine.impl_->prompt_manager_->input_shapes_ = {{{8192, 8192}, {8192, 8192}, {8192, 8192}, {8192, 8192}}};
  ge::DataType data_type = static_cast<ge::DataType>(0);
  llm_engine.impl_->prompt_manager_->input_dtypes_ = {{data_type, data_type, data_type, data_type}};
  llm_engine.impl_->prompt_manager_->batch_sizes_ = {1U};
  llm_engine.impl_->prompt_manager_->flow_graph_io_info_.nn_inputs_indices_ = {{0, 1, 2, 3, 4}};
  llm_engine.impl_->prompt_manager_->flow_graph_io_info_.req_input_indices_ = {{4}};
  llm_engine.impl_->prompt_manager_->flow_graph_io_info_.check_nn_output_indices_ = {{0}};
  llm_engine.impl_->prompt_manager_->flow_graph_io_info_.nn_outputs_indices_ = {{1}};
  llm_engine.impl_->prompt_manager_->flow_graph_io_info_.prompt_clean_kv_indices_ = {5};
  llm_engine.impl_->prompt_manager_->flow_graph_io_info_.finished_clean_kv_indices_ = {2, 3};
  llm_engine.impl_->prompt_manager_->flow_graph_io_info_.prefix_result_output_indices_ = {{4}};

  const std::vector<std::map<ge::AscendString, std::vector<ge::ModelBufferData>>> model_defines(1);
  const std::vector<std::map<ge::AscendString, ge::AscendString>> model_options;
  const std::map<ge::AscendString, ge::AscendString> options;
  llm_engine.impl_->prompt_manager_->flow_graph_manager_.PrepareFlowGraphInfo(model_defines, model_options, options);
  llm_engine.impl_->model_defines_.resize(1);
  llm_engine.impl_->prompt_manager_->model_num_ = 1;

  llm_engine.impl_->prompt_manager_->InitModelExecutor();
  llm_engine.impl_->prompt_manager_->InitializeTaskQueue({});
  llm_engine.impl_->prompt_manager_->InitThread();
  // 1. test preload prefix with invalid input tensor shape
  llm::LLMReq req;
  req.SetReqId(llm::kInvalidReqId);
  req.SetPrefixId(1);
  ge::Tensor invalid_input_tensor;
  llm::LLMUtils::BuildInput(invalid_input_tensor, {4096, 8192}, 4096 * 8192);
  std::vector<ge::Tensor> invalid_inputs {invalid_input_tensor, invalid_input_tensor, invalid_input_tensor, invalid_input_tensor};
  ASSERT_EQ(llm_engine.PreloadPromptPrefix(req, invalid_inputs), ge::FAILED);
  // 2. test preload prefix with invalid input tensors count
  llm::LLMUtils::BuildInput(invalid_input_tensor, {8192, 8192}, 8192 * 8192);
  invalid_inputs = {invalid_input_tensor, invalid_input_tensor};
  ASSERT_NE(llm_engine.PreloadPromptPrefix(req, invalid_inputs), ge::SUCCESS);
  // 3. test preload prefix with valid input tensors
  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs {input_tensor, input_tensor, input_tensor, input_tensor};
  ASSERT_EQ(llm_engine.PreloadPromptPrefix(req, inputs), ge::SUCCESS);
  // 4. test preload repetitive prefix
  EXPECT_EQ(llm_engine.PreloadPromptPrefix(req, inputs), ge::LLM_PREFIX_ALREADY_EXIST);
  // 5. test release prefix
  EXPECT_EQ(llm_engine.ReleasePromptPrefix(req), ge::SUCCESS);
  // 6. test run prompt with non-exist prefix
  req.SetReqId(1);
  std::vector<ge::Tensor> outputs;
  EXPECT_EQ(llm_engine.RunPrompt(req, inputs, outputs), ge::LLM_PREFIX_NOT_EXIST);
  // 7. test preload prefix when feed data error
  req.SetReqId(llm::kInvalidReqId);
  llm_engine.impl_->prompt_manager_->prompt_models_[0].nn_input_indices_ = {{UINT32_MAX, 1, 2, 3, 4, 5}};
  ASSERT_EQ(llm_engine.PreloadPromptPrefix(req, inputs), ge::FAILED);
  // finalize llm engine
  EXPECT_EQ(llm_engine.LLMEngineFinalize(), ge::SUCCESS);
}

TEST_F(LLMEngineTest, PriorityScheduleSuccessTest) {
  auto eg_graph = BuildSimpleGraph("test_graph", {4, 1}, ge::DT_INT32);
  ge::Graph ge_graph = ToGeGraph(eg_graph);
  std::string tmp_file_path = "./test_tmp/test_graph.txt";
  ge_graph.SaveToFile(tmp_file_path.c_str());

  std::map<ge::AscendString, ge::AscendString> options;
  GenPriorityScheduleManagerOptions(options);
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PROMPT_AND_DOCODER_INTERLEAVED_STEP, "1,4"));

  llm::GeApi::instance_.reset(new GeApiStub());
  llm::LLMEngine llm_engine(0);
  EXPECT_EQ(llm_engine.LLMEngineInitialize({}, options), ge::SUCCESS);

  for (size_t i = 0UL; i < 5UL; ++i) {
    llm::LLMReq req;
    req.SetReqId(i);
    auto callback = [i] (ge::Status, std::vector<ge::Tensor> outputs) -> void {
      std::cout << "call back success for" << i << std::endl;
    };

    std::vector<ge::Tensor> inputs;
    std::vector<int32_t> data = {static_cast<int32_t>(i+1)};
    ge::Tensor input_tensor(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_INT32),
                            reinterpret_cast<const uint8_t *>(data.data()), data.size() * sizeof(int32_t));
    inputs.emplace_back(input_tensor);
    inputs.emplace_back(input_tensor);

    llm_engine.RunPromptAsync(req, inputs, callback);

    for (size_t j = 0UL; j < 4UL; ++j) {
      llm_engine.RunDecoderAsync(req, inputs, callback);
    }
  }

  sleep(2);
  Status status = llm_engine.LLMEngineFinalize();
  EXPECT_EQ(status, ge::SUCCESS);
  system(("rm -f " + tmp_file_path).c_str());
}

TEST_F(LLMEngineTest, PriorityScheduleSuccessTestNoShard) {
  graph_shard_flag = false;
  auto eg_graph = BuildSimpleGraph("test_graph", {4, 1}, ge::DT_INT32);
  ge::Graph ge_graph = ToGeGraph(eg_graph);
  std::string tmp_file_path = "./test_tmp/test_graph.txt";
  ge_graph.SaveToFile(tmp_file_path.c_str());

  std::map<ge::AscendString, ge::AscendString> options;
  GenPriorityScheduleManagerOptions(options);
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PROMPT_AND_DOCODER_INTERLEAVED_STEP, "1,4"));

  llm::GeApi::instance_.reset(new GeApiStub());
  llm::LLMEngine llm_engine(0);
  EXPECT_EQ(llm_engine.LLMEngineInitialize({}, options), ge::SUCCESS);

  llm::LLMReq req;
  req.SetReqId(0);
  auto callback = [] (ge::Status, std::vector<ge::Tensor> outputs) -> void {
    std::cout << "call back success" << std::endl;
  };

  std::vector<ge::Tensor> inputs;
  std::vector<int32_t> data = {static_cast<int32_t>(1)};
  ge::Tensor input_tensor(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_INT32),
                          reinterpret_cast<const uint8_t *>(data.data()), data.size() * sizeof(int32_t));
  inputs.emplace_back(input_tensor);
  inputs.emplace_back(input_tensor);

  llm_engine.RunPromptAsync(req, inputs, callback);

  for (size_t i = 0UL; i < 4UL; ++i) {
    llm_engine.RunDecoderAsync(req, inputs, callback);
  }

  sleep(2);
  Status status = llm_engine.LLMEngineFinalize();
  EXPECT_EQ(status, ge::SUCCESS);
  graph_shard_flag = true;
  system(("rm -f " + tmp_file_path).c_str());
}

TEST_F(LLMEngineTest, PriorityScheduleManagerFailTest) {
  auto eg_graph = BuildSimpleGraph("test_graph", {4, 1}, ge::DT_INT32);
  ge::Graph ge_graph = ToGeGraph(eg_graph);
  std::string tmp_file_path = "./test_tmp/test_graph.txt";
  ge_graph.SaveToFile(tmp_file_path.c_str());

  std::map<ge::AscendString, ge::AscendString> options;
  GenPriorityScheduleManagerOptions(options);
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUT_WAIT_TIME, "1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "-1;-1;0"));

  llm::GeApi::instance_.reset(new GeApiStub());
  llm::LLMEngine llm_engine(0);
  EXPECT_EQ(llm_engine.LLMEngineInitialize({}, options), ge::SUCCESS);

  llm::LLMReq req;
  req.SetReqId(0);
  llm::LLMReq req1;
  req1.SetReqId(1);
  auto callback = [] (ge::Status, std::vector<ge::Tensor> outputs) -> void {
    std::cout << "call back success" << std::endl;
  };

  std::vector<ge::Tensor> inputs;
  std::vector<int32_t> data = {static_cast<int32_t>(1)};
  ge::Tensor input_tensor(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_INT32),
                          reinterpret_cast<const uint8_t *>(data.data()), data.size() * sizeof(int32_t));

  {
    inputs.emplace_back(input_tensor);
    inputs.emplace_back(input_tensor);
    inputs.emplace_back(input_tensor);
    llm_engine.RunPromptAsync(req, inputs, callback);
    llm_engine.RunPromptAsync(req1, inputs, callback);
    llm_engine.RunDecoderAsync(req, inputs, callback);
  }

  {
    llm::LLMUtils::BuildInput(input_tensor, {1, 8192, 8192}, 8192 * 8192);
    std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
    inputs.emplace_back(input_tensor);
    inputs.emplace_back(input_tensor);
    inputs.emplace_back(input_tensor);
    llm_engine.RunPromptAsync(req, inputs, callback);
    llm_engine.RunDecoderAsync(req, inputs, callback);
  }

  sleep(2);
  EXPECT_EQ(llm_engine.LLMReqComplete(req), ge::SUCCESS);
  Status status = llm_engine.LLMEngineFinalize();
  EXPECT_EQ(status, ge::SUCCESS);

  system(("rm -f " + tmp_file_path).c_str());
}

TEST_F(LLMEngineTest, PriorityScheduleManagerInputTypeTest) {
  auto eg_graph = BuildSimpleGraph("test_graph", {1, 16}, ge::DT_FLOAT);
  ge::Graph ge_graph = ToGeGraph(eg_graph);
  std::string tmp_file_path = "./test_tmp/test_graph.txt";
  ge_graph.SaveToFile(tmp_file_path.c_str());

  llm::GeApi::instance_.reset(new llm::GeApi());
  std::map<ge::AscendString, ge::AscendString> options;

  {
    options.clear();
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "PrioritySchedule"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "4,1;4,1;1,1 | 32,1;16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "11;2;6 | 11;2;6"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "0;0"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "-1;-1;0"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PROMPT_AND_DOCODER_INTERLEAVED_STEP, "a,4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_PADDING, "0;1;4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_OM_CACHE_PATH, "./test_tmp/test_graph.txt;./test_tmp/test_graph.txt"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_GRAPH_KEYS, "promot_graph_key;decoder_graph_key"));

    llm::LLMEngine llm_engine(0);
    Status status = llm_engine.LLMEngineInitialize({}, options);
    EXPECT_EQ(status, ge::LLM_PARAM_INVALID);
  }

  {
    options.clear();
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "PrioritySchedule"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "4,1;4,1;1,1 | 32,1;16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "1;0;9 | 1;0;9"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "0;0"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "-1;-1;0"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PROMPT_AND_DOCODER_INTERLEAVED_STEP, "a,4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_PADDING, "0;1;4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_OM_CACHE_PATH, "./test_tmp/test_graph.txt;./test_tmp/test_graph.txt"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_GRAPH_KEYS, "promot_graph_key;decoder_graph_key"));

    llm::LLMEngine llm_engine(0);
    Status status = llm_engine.LLMEngineInitialize({}, options);
    EXPECT_EQ(status, ge::LLM_PARAM_INVALID);
  }

  {
    options.clear();
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "PrioritySchedule"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "4,1;4,1;1,1 | 32,1;16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "10;20;3 | 10;20;3"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "0;0"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "-1;-1;0"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PROMPT_AND_DOCODER_INTERLEAVED_STEP, "a,4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_PADDING, "0;1;4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_OM_CACHE_PATH, "./test_tmp/test_graph.txt;./test_tmp/test_graph.txt"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_GRAPH_KEYS, "promot_graph_key;decoder_graph_key"));

    llm::LLMEngine llm_engine(0);
    Status status = llm_engine.LLMEngineInitialize({}, options);
    EXPECT_EQ(status, ge::LLM_PARAM_INVALID);
  }

  {
    options.clear();
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "PrioritySchedule"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "4,1;4,1;1,1 | 32,1;16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "4;7;8 | 4;7;8"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "0;0"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "-1;-1;0"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PROMPT_AND_DOCODER_INTERLEAVED_STEP, "a,4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_PADDING, "0;1;4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_OM_CACHE_PATH, "./test_tmp/test_graph.txt;./test_tmp/test_graph.txt"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_GRAPH_KEYS, "promot_graph_key;decoder_graph_key"));

    llm::LLMEngine llm_engine(0);
    Status status = llm_engine.LLMEngineInitialize({}, options);
    EXPECT_EQ(status, ge::LLM_PARAM_INVALID);
  }
}

TEST_F(LLMEngineTest, PriorityScheduleManagerPrintTypeTest) {
  auto eg_graph = BuildSimpleGraph("test_graph", {1, 16}, ge::DT_FLOAT);
  ge::Graph ge_graph = ToGeGraph(eg_graph);
  std::string tmp_file_path = "./test_tmp/test_graph.txt";
  ge_graph.SaveToFile(tmp_file_path.c_str());

  llm::GeApi::instance_.reset(new llm::GeApi());
  std::map<ge::AscendString, ge::AscendString> options;
  {
    options.clear();
    GenPriorityScheduleManagerOptions(options);
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUT_WAIT_TIME, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "-1;-1;0"));

    llm::GeApi::instance_.reset(new GeApiStub());
    llm::LLMEngine llm_engine(0);
    EXPECT_EQ(llm_engine.LLMEngineInitialize({}, options), ge::SUCCESS);

    llm::LLMReq req;
    req.SetReqId(0);
    auto callback = [] (ge::Status, std::vector<ge::Tensor> outputs) -> void {
      std::cout << "call back success" << std::endl;
    };

    std::vector<ge::Tensor> inputs;
    std::vector<int16_t> data1 = {static_cast<int16_t>(1)};
    ge::Tensor input_tensor1(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_INT16),
                            reinterpret_cast<const uint8_t *>(data1.data()), data1.size() * sizeof(int16_t));
    inputs.emplace_back(input_tensor1);
    std::vector<int8_t> data2 = {static_cast<int8_t>(1)};
    ge::Tensor input_tensor2(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_INT8),
                            reinterpret_cast<const uint8_t *>(data2.data()), data2.size() * sizeof(int8_t));
    inputs.emplace_back(input_tensor2);
    std::vector<double_t> data3 = {static_cast<double_t>(1)};
    ge::Tensor input_tensor3(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_DOUBLE),
                            reinterpret_cast<const uint8_t *>(data3.data()), data3.size() * sizeof(double_t));
    inputs.emplace_back(input_tensor3);
    llm_engine.RunPromptAsync(req, inputs, callback);
    llm_engine.RunDecoderAsync(req, inputs, callback);
  }

  {
    options.clear();
    GenPriorityScheduleManagerOptions(options);
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUT_WAIT_TIME, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "-1;-1;0"));

    llm::GeApi::instance_.reset(new GeApiStub());
    llm::LLMEngine llm_engine(0);
    EXPECT_EQ(llm_engine.LLMEngineInitialize({}, options), ge::SUCCESS);

    llm::LLMReq req;
    req.SetReqId(0);
    auto callback = [] (ge::Status, std::vector<ge::Tensor> outputs) -> void {
      std::cout << "call back success" << std::endl;
    };

    std::vector<ge::Tensor> inputs;
    std::vector<float_t> data1 = {static_cast<float_t>(1)};
    ge::Tensor input_tensor1(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_FLOAT),
                            reinterpret_cast<const uint8_t *>(data1.data()), data1.size() * sizeof(float_t));
    inputs.emplace_back(input_tensor1);
    ge::Tensor input_tensor2(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_QINT16),
                            reinterpret_cast<const uint8_t *>(data1.data()), data1.size() * sizeof(int16_t));
    inputs.emplace_back(input_tensor2);
    ge::Tensor input_tensor3(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_FLOAT16),
                            reinterpret_cast<const uint8_t *>(data1.data()), data1.size() * sizeof(float_t));
    inputs.emplace_back(input_tensor3);
    llm_engine.RunPromptAsync(req, inputs, callback);
    llm_engine.RunDecoderAsync(req, inputs, callback);
    EXPECT_EQ(llm_engine.LLMReqComplete(req), ge::SUCCESS);
    llm_engine.LLMEngineFinalize();
  }
  system(("rm -f " + tmp_file_path).c_str());
}

TEST_F(LLMEngineTest, PriorityScheduleManagerRunPromptSuccess) {
  auto eg_graph = BuildSimpleGraph("test_graph", {16, 1}, ge::DT_INT32);
  ge::Graph ge_graph = ToGeGraph(eg_graph);
  std::string tmp_file_path = "./test_tmp/test_graph.txt";
  ge_graph.SaveToFile(tmp_file_path.c_str());

  std::map<ge::AscendString, ge::AscendString> options;
  GenPriorityScheduleManagerOptions(options);
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;1;1"));

  llm::GeApi::instance_.reset(new GeApiStub());
  llm::LLMEngine llm_engine(0);
  EXPECT_EQ(llm_engine.LLMEngineInitialize({}, options), ge::SUCCESS);

  llm::LLMReq req;
  req.SetReqId(1);
  req.SetPromptLength(4096);
  req.SetPromptClusterId(0);
  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {4096, 8192}, 4096 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> result_tensor;
  std::vector<ge::Tensor> outputs;
  ASSERT_EQ(llm_engine.RunPrompt(req, inputs, outputs), ge::SUCCESS);

  EXPECT_EQ(llm_engine.LLMReqComplete(req), ge::SUCCESS);
  // 非PA场景调用接口正常，返回0
  EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 0);
  Status status = llm_engine.LLMEngineFinalize();
  EXPECT_EQ(status, ge::SUCCESS);

  system(("rm -f " + tmp_file_path).c_str());
}

TEST_F(LLMEngineTest, PriorityScheduleManagerOptionTest) {
  auto eg_graph = BuildSimpleGraph("test_graph", {1, 16}, ge::DT_FLOAT);
  ge::Graph ge_graph = ToGeGraph(eg_graph);
  std::string tmp_file_path = "./test_tmp/test_graph.txt";
  ge_graph.SaveToFile(tmp_file_path.c_str());

  llm::GeApi::instance_.reset(new llm::GeApi());
  std::map<ge::AscendString, ge::AscendString> options;

  // LLM_OPTION_OM_CACHE_PATH data error
  {
    options.clear();
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "PrioritySchedule"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "4,1;4,1;1,1 | 32,1;16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "11;2;6 | 11;2;6"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "0;0"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "-1;-1;0"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PROMPT_AND_DOCODER_INTERLEAVED_STEP, "1,4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_PADDING, "0;1;4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_OM_CACHE_PATH, "./test_tmp/error.txt;./test_tmp/error.txt"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_GRAPH_KEYS, "promot_graph_key;decoder_graph_key"));

    llm::LLMEngine llm_engine(0);
    Status status = llm_engine.LLMEngineInitialize({}, options);
    EXPECT_EQ(status, ge::LLM_PARAM_INVALID);
  }

  // LLM_OPTION_INPUTS_BATCH_DIM_INDEX data error
  {
    options.clear();
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "PrioritySchedule"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "4,1;4,1;1,1 | 32,1;16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "11;2;6 | 11;2;6"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "0;0"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "a;b;c"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PROMPT_AND_DOCODER_INTERLEAVED_STEP, "1,4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_PADDING, "0;1;4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_OM_CACHE_PATH, "./test_tmp/test_graph.txt;./test_tmp/test_graph.txt"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_GRAPH_KEYS, "promot_graph_key;decoder_graph_key"));

    llm::LLMEngine llm_engine(0);
    Status status = llm_engine.LLMEngineInitialize({}, options);
    EXPECT_EQ(status, ge::LLM_PARAM_INVALID);
  }

  // LLM_OPTION_PROMPT_AND_DOCODER_INTERLEAVED_STEP size error
  {
    options.clear();
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "PrioritySchedule"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "4,1;4,1;1,1 | 32,1;16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "11;2;6 | 11;2;6"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "0;0"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "-1;-1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PROMPT_AND_DOCODER_INTERLEAVED_STEP, "1,4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_PADDING, "0;1;4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_OM_CACHE_PATH, "./test_tmp/test_graph.txt;./test_tmp/test_graph.txt"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_GRAPH_KEYS, "promot_graph_key;decoder_graph_key"));

    llm::LLMEngine llm_engine(0);
    Status status = llm_engine.LLMEngineInitialize({}, options);
    EXPECT_EQ(status, ge::LLM_PARAM_INVALID);
  }

  // LLM_OPTION_INPUTS_BATCH_PADDING size error
  {
    options.clear();
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "PrioritySchedule"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "4,1;4,1;1,1 | 32,1;16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "11;2;6 | 11;2;6"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "0;0"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PROMPT_AND_DOCODER_INTERLEAVED_STEP, "1,4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_PADDING, "0;1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_OM_CACHE_PATH, "./test_tmp/test_graph.txt;./test_tmp/test_graph.txt"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_GRAPH_KEYS, "promot_graph_key;decoder_graph_key"));

    llm::LLMEngine llm_engine(0);
    Status status = llm_engine.LLMEngineInitialize({}, options);
    EXPECT_EQ(status, ge::LLM_PARAM_INVALID);
  }

  // LLM_OPTION_RUN_MODE error
  {
    options.clear();
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "ErrorTestMode"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "4,1;4,1;1,1 | 32,1;16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "11;2;6 | 11;2;6"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "0;0"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PROMPT_AND_DOCODER_INTERLEAVED_STEP, "1,4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_PADDING, "0;1;4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_OM_CACHE_PATH, "./test_tmp/test_graph.txt;./test_tmp/test_graph.txt"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_GRAPH_KEYS, "promot_graph_key;decoder_graph_key"));

    llm::LLMEngine llm_engine(0);
    Status status = llm_engine.LLMEngineInitialize({}, options);
    EXPECT_EQ(status, ge::LLM_PARAM_INVALID);
  }

  // PageAttention LLM_OPTION_PAGED_ATTENTION_BLOCKS_NUM error
  {
    options.clear();
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "PrioritySchedule"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "4,1;4,1;1,1 | 32,1;16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "11;2;6 | 11;2;6"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "0;0"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PROMPT_AND_DOCODER_INTERLEAVED_STEP, "1,4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_PADDING, "0;1;4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_OM_CACHE_PATH, "./test_tmp/test_graph.txt;./test_tmp/test_graph.txt"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_GRAPH_KEYS, "promot_graph_key;decoder_graph_key"));
    // page attention
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_ENABLE_PAGED_ATTENTION, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_BLOCK_SIZE, "32"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_BLOCKS_NUM, "aa"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQ_LEN, "1024"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQS_NUM, "10"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_PROMPT_LEN, "1024"));

    llm::LLMEngine llm_engine(0);
    Status status = llm_engine.LLMEngineInitialize({}, options);
    EXPECT_EQ(status, ge::LLM_PARAM_INVALID);
  }

  // PageAttention LLM_OPTION_PAGED_ATTENTION_BLOCKS_NUM negative
  {
    options.clear();
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "PrioritySchedule"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "4,1;4,1;1,1 | 32,1;16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "11;2;6 | 11;2;6"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "16,1;16,1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "0;0"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PROMPT_AND_DOCODER_INTERLEAVED_STEP, "1,4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_PADDING, "0;1;4"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_OM_CACHE_PATH, "./test_tmp/test_graph.txt;./test_tmp/test_graph.txt"));
    options.insert(pair<ge::AscendString, ge::AscendString>(
        llm::LLM_OPTION_GRAPH_KEYS, "promot_graph_key;decoder_graph_key"));
    // page attention
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_ENABLE_PAGED_ATTENTION, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_BLOCK_SIZE, "32"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_BLOCKS_NUM, "-1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQ_LEN, "1024"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQS_NUM, "10"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_PROMPT_LEN, "1024"));

    llm::LLMEngine llm_engine(0);
    Status status = llm_engine.LLMEngineInitialize({}, options);
    EXPECT_EQ(status, ge::LLM_PARAM_INVALID);
  }

  system(("rm -f " + tmp_file_path).c_str());
}

TEST_F(LLMEngineTest, PriorityScheduleManagerPrintInputType) {
  auto eg_graph = BuildSimpleGraph("test_graph", {1, 16}, ge::DT_FLOAT);
  ge::Graph ge_graph = ToGeGraph(eg_graph);
  std::string tmp_file_path = "./test_tmp/test_graph.txt";
  ge_graph.SaveToFile(tmp_file_path.c_str());

  llm::GeApi::instance_.reset(new llm::GeApi());
  std::map<ge::AscendString, ge::AscendString> options;
  size_t succ_done = 0;
  size_t time_out = 0;
  auto callback = [&succ_done] (ge::Status, std::vector<ge::Tensor> outputs) -> void {
    succ_done++;
    std::cout << "call back success times "<< (uint8_t)succ_done << std::endl;
  };

  {
    options.clear();
    GenPriorityScheduleManagerOptions(options);
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUT_WAIT_TIME, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "-1;-1;0"));

    llm::GeApi::instance_.reset(new GeApiStub());
    llm::LLMEngine llm_engine(0);
    EXPECT_EQ(llm_engine.LLMEngineInitialize({}, options), ge::SUCCESS);

    llm::LLMReq req;
    req.SetReqId(0);
    succ_done = 0;

    std::vector<ge::Tensor> inputs;
    std::vector<int16_t> data1 = {static_cast<int16_t>(1)};
    ge::Tensor input_tensor1(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_INT16),
                            reinterpret_cast<const uint8_t *>(data1.data()), data1.size() * sizeof(int16_t));
    inputs.emplace_back(input_tensor1);
    std::vector<int8_t> data2 = {static_cast<int8_t>(1)};
    ge::Tensor input_tensor2(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_INT8),
                            reinterpret_cast<const uint8_t *>(data2.data()), data2.size() * sizeof(int8_t));
    inputs.emplace_back(input_tensor2);
    std::vector<double_t> data3 = {static_cast<double_t>(1)};
    ge::Tensor input_tensor3(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_DOUBLE),
                            reinterpret_cast<const uint8_t *>(data3.data()), data3.size() * sizeof(double_t));
    inputs.emplace_back(input_tensor3);
    llm_engine.RunPromptAsync(req, inputs, callback);
    time_out = 0;
    while(succ_done < 1) {
      sleep(1);
      time_out++;
      if (time_out > 5) {
        std::cout << "call back success timeout" << std::endl;
        break;
      }
    }
    llm_engine.RunDecoderAsync(req, inputs, callback);
    time_out = 0;
    while(succ_done < 2) {
      sleep(1);
      time_out++;
      if (time_out > 5) {
        std::cout << "call back success timeout" << std::endl;
        break;
      }
    }
    EXPECT_EQ(llm_engine.LLMReqComplete(req), ge::SUCCESS);
    llm_engine.LLMEngineFinalize();
  }

  {
    options.clear();
    GenPriorityScheduleManagerOptions(options);
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUT_WAIT_TIME, "1"));
    options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "-1;-1;0"));

    llm::GeApi::instance_.reset(new GeApiStub());
    llm::LLMEngine llm_engine(0);
    EXPECT_EQ(llm_engine.LLMEngineInitialize({}, options), ge::SUCCESS);

    llm::LLMReq req;
    req.SetReqId(0);
    succ_done = 0;

    std::vector<ge::Tensor> inputs;
    std::vector<float_t> data1 = {static_cast<float_t>(1)};
    ge::Tensor input_tensor1(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_FLOAT),
                            reinterpret_cast<const uint8_t *>(data1.data()), data1.size() * sizeof(float_t));
    inputs.emplace_back(input_tensor1);
    ge::Tensor input_tensor2(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_QINT16),
                            reinterpret_cast<const uint8_t *>(data1.data()), data1.size() * sizeof(int16_t));
    inputs.emplace_back(input_tensor2);
    ge::Tensor input_tensor3(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_FLOAT16),
                            reinterpret_cast<const uint8_t *>(data1.data()), data1.size() * sizeof(float_t));
    inputs.emplace_back(input_tensor3);
    llm_engine.RunPromptAsync(req, inputs, callback);
    time_out = 0;
    while(succ_done < 1) {
      sleep(1);
      time_out++;
      if (time_out > 5) {
        std::cout << "call back success timeout" << std::endl;
        break;
      }
    }
    llm_engine.RunDecoderAsync(req, inputs, callback);
    time_out = 0;
    while(succ_done < 1) {
      sleep(1);
      time_out++;
      if (time_out > 5) {
        std::cout << "call back success timeout" << std::endl;
        break;
      }
    }
    EXPECT_EQ(llm_engine.LLMReqComplete(req), ge::SUCCESS);
    llm_engine.LLMEngineFinalize();
  }
  system(("rm -f " + tmp_file_path).c_str());
}

TEST_F(LLMEngineTest, PriorityScheduleFrontShardTest) {
  char_t om_path[4096];
  (void)mmRealPath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path, 4096);
  std::string om_str = std::string(om_path) + ";" + std::string(om_path);
  std::map<ge::AscendString, ge::AscendString> options;
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "PrioritySchedule"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "1,1;1,1;1,1 | 4,1;4,1;4,1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "3;3;3 | 3;3;3"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OM_CACHE_PATH, om_str.c_str()));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "16,1;16,1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "3;3"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_PADDING, "0;1;4"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;1;1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUT_NODE_DEPLOYMENT, "0;1"));

  {
    llm::GeApi::instance_.reset(new llm::GeApi());
    llm::LLMEngine llm_engine(0);
    EXPECT_NE(llm_engine.LLMEngineInitialize(std::vector<ModelBufferData>{}, options), ge::SUCCESS);
  }
  
  {
    llm::GeApi::instance_.reset(new GeApiStub());
    llm::LLMEngine llm_engine(0);
    EXPECT_EQ(llm_engine.LLMEngineInitialize(std::vector<ModelBufferData>{}, options), ge::SUCCESS);
  }
}

TEST_F(LLMEngineTest, PriorityScheduleFrontShardTestNoShard) {
  char_t om_path[4096];
  (void)mmRealPath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path, 4096);
  std::string om_str = std::string(om_path) + ";" + std::string(om_path);
  std::map<ge::AscendString, ge::AscendString> options;
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "PrioritySchedule"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "1,1;1,1;1,1 | 4,1;4,1;4,1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "3;3;3 | 3;3;3"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OM_CACHE_PATH, om_str.c_str()));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "16,1;16,1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "3;3"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_PADDING, "0;1;4"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;1;1"));

  llm::GeApi::instance_.reset(new GeApiStub());
  llm::LLMEngine llm_engine(0);
  EXPECT_EQ(llm_engine.LLMEngineInitialize(std::vector<ModelBufferData>{}, options), ge::SUCCESS);
}

TEST_F(LLMEngineTest, ManualBatching) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);

  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  auto llm_options = GetOptions("Decoder", deploy_cluster_path);
  llm_options[llm::LLM_OPTION_BATCH_MODE] = llm::LLM_BATCH_MODE_MANUAL;

  // 初始化之前设置
  char_t om_path[4096];
  (void)mmRealPath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path, 4096);
  FlowModelPtr flow_model = nullptr;
  EXPECT_EQ(FlowModelHelper().LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);

  ModelBufferData model_buffer_data;
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  EXPECT_EQ(decoder_engine.LLMEngineInitialize(model_buffer_datas, llm_options), ge::SUCCESS);

  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {2, 8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> outputs;

  llm::LLMReq req0{};
  req0.SetReqId(0);
  req0.SetPromptLength(4096);
  req0.SetPromptClusterId(prompt_cluster_id);
  req0.SetDecoderClusterId(decoder_cluster_id);

  llm::LLMReq req1 = req0;
  req1.SetReqId(1);

  llm::LLMReq req2 = req0;
  req2.SetReqId(2);

  llm::LLMReq req3 = req0;
  req2.SetReqId(3);

  EXPECT_EQ(decoder_engine.PullKv(req0), SUCCESS);
  EXPECT_EQ(decoder_engine.PullKv(req0), SUCCESS);  // 支持覆盖自己，只要能从prompt拉取到的话
  EXPECT_EQ(decoder_engine.PullKv(req1), SUCCESS);  // 覆盖req0的cache
  EXPECT_EQ(decoder_engine.MergeKv(req0.GetReqId(), 0), LLM_KV_CACHE_NOT_EXIST);  // 被req1覆盖，cache已经没有了
  EXPECT_EQ(decoder_engine.MergeKv(req1.GetReqId(), 0), SUCCESS);  // merge, and release cache
  EXPECT_EQ(decoder_engine.PullKv(req2), SUCCESS);
  EXPECT_EQ(decoder_engine.MergeKv(req2.GetReqId(), 1), SUCCESS);
  EXPECT_EQ(decoder_engine.PullKv(req3), SUCCESS);
  EXPECT_EQ(decoder_engine.MergeKv(req3.GetReqId(), 0), SUCCESS);  // 覆盖batch 0
  EXPECT_EQ(decoder_engine.MergeKv(req3.GetReqId(), 0), LLM_KV_CACHE_NOT_EXIST);  // Merge后, cache被释放, 无法重复merge

  std::vector<uint64_t> req_ids {req3.GetReqId()};
  EXPECT_EQ(decoder_engine.RunDecoder(req_ids, inputs, outputs), LLM_PARAM_INVALID);

  req_ids = {req2.GetReqId(), req3.GetReqId()};
  EXPECT_EQ(decoder_engine.RunDecoder(req_ids, inputs, outputs), LLM_PARAM_INVALID);

  req_ids = {req3.GetReqId(), UINT64_MAX};
  EXPECT_EQ(decoder_engine.RunDecoder(req_ids, inputs, outputs), SUCCESS);

  req_ids = {req3.GetReqId(), req2.GetReqId()};
  EXPECT_EQ(decoder_engine.RunDecoder(req_ids, inputs, outputs), SUCCESS);

  req_ids = {UINT64_MAX, req2.GetReqId()};
  EXPECT_EQ(decoder_engine.RunDecoder(req_ids, inputs, outputs), SUCCESS);

  // 保证资源得到释放
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

TEST_F(LLMEngineTest, TestAddModelFail1) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  char_t numa_config_path[4096];
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  (void)realpath("../tests/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path);

  GELOGI("numa_config_path:%s", numa_config_path);
  // 构建选项参数
  const uint32_t kv_size = 2;
  std::string ref_shapes;
  std::string ref_dtype;
  for (uint32_t i = 0U; i < kv_size; i++) {
    if (i < kv_size - 1U) {
      ref_shapes.append("8192,8192;");
      ref_dtype.append("1;");
    } else {
      ref_shapes.append("8192,8192");
      ref_dtype.append("1");
    }
  }
  std::map<ge::AscendString, ge::AscendString> llm_options = {
      {"ge.exec.deviceId", "0"},
      {"ge.socVersion", "Ascend910B1"},
      {"ge.graphRunMode", "0"},
      {llm::LLM_OPTION_ROLE, "Decoder"},
      {llm::LLM_OPTION_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path.c_str()},
      {llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"},
      {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"},
      {llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, ref_shapes.c_str()},
      {llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, ref_dtype.c_str()},
      {llm::LLM_OPTION_OUTPUT_NUM, "1"},
      {"ge.distributed_cluster_build", "1"},
      {"RESOURCE_CONFIG_PATH", numa_config_path},
      {llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;0;0"},
      {llm::LLM_OPTION_INPUT_WAIT_TIME, "1"},
      {llm::LLM_OPTION_PROCESS_REQUEST_WAIT_TIME, "1000"},
      {llm::LLM_OPTION_SYNC_KV_CACHE_WAIT_TIME, "20"},
      {llm::LLM_OPTION_NN_EXECUTE_WAIT_TIME, "100"},
      {llm::LLM_OPTION_BATCH_MODE, llm::LLM_BATCH_MODE_MANUAL},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_SHAPES, "2,8192;2,1"},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_DTYPES, "0;0"},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_POSTPROCESS_OUTPUT_NUM, "3"},
      {llm::LLM_OPTION_OUTPUT_MAPPING, "postprocess:1;postprocess:2"}, // 取1,2输出作为整网输出
  };

  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);

  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> model_type_to_model_buffer_datas;
  model_type_to_model_buffer_datas[llm::LLM_MODEL_TYPE_INFERENCE].emplace_back(model_buffer_data);
  model_type_to_model_buffer_datas[llm::LLM_MODEL_TYPE_POSTPROCESS].emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  ASSERT_EQ(decoder_engine.LLMEngineInitializeV2(model_type_to_model_buffer_datas,  llm_options), ge::SUCCESS);
  uint64_t model_id;
  ASSERT_EQ(decoder_engine.AddLLMModel(model_type_to_model_buffer_datas, llm_options, model_id), ge::FAILED);
  // 保证资源得到释放
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

TEST_F(LLMEngineTest, TestAddModelFail2) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  char_t numa_config_path[4096];
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  (void)realpath("../tests/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path);

  GELOGI("numa_config_path:%s", numa_config_path);
  // 构建选项参数
  const uint32_t kv_size = 2;
  std::string ref_shapes;
  std::string ref_dtype;
  for (uint32_t i = 0U; i < kv_size; i++) {
    if (i < kv_size - 1U) {
      ref_shapes.append("8192,8192;");
      ref_dtype.append("1;");
    } else {
      ref_shapes.append("8192,8192");
      ref_dtype.append("1");
    }
  }
  std::map<ge::AscendString, ge::AscendString> llm_options = {
      {"ge.exec.deviceId", "0"},
      {"ge.socVersion", "Ascend910B1"},
      {"ge.graphRunMode", "0"},
      {llm::LLM_OPTION_ROLE, "Decoder"},
      {llm::LLM_OPTION_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path.c_str()},
      {llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"},
      {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"},
      {llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, ref_shapes.c_str()},
      {llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, ref_dtype.c_str()},
      {llm::LLM_OPTION_OUTPUT_NUM, "1"},
      {"ge.distributed_cluster_build", "1"},
      {"RESOURCE_CONFIG_PATH", numa_config_path},
      {llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;0;0"},
      {llm::LLM_OPTION_INPUT_WAIT_TIME, "1"},
      {llm::LLM_OPTION_PROCESS_REQUEST_WAIT_TIME, "1000"},
      {llm::LLM_OPTION_SYNC_KV_CACHE_WAIT_TIME, "20"},
      {llm::LLM_OPTION_NN_EXECUTE_WAIT_TIME, "100"},
      {llm::LLM_OPTION_BATCH_MODE, llm::LLM_BATCH_MODE_MANUAL},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_SHAPES, "2,8192;2,1"},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_DTYPES, "0;0"},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_POSTPROCESS_OUTPUT_NUM, "3"},
      {llm::LLM_OPTION_OUTPUT_MAPPING, "postprocess:1;postprocess:2"}, // 取1,2输出作为整网输出
  };

  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);

  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> model_type_to_model_buffer_datas;
  model_type_to_model_buffer_datas[llm::LLM_MODEL_TYPE_INFERENCE].emplace_back(model_buffer_data);
  model_type_to_model_buffer_datas[llm::LLM_MODEL_TYPE_POSTPROCESS].emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  uint64_t model_id;
  ASSERT_EQ(decoder_engine.AddLLMModel(model_type_to_model_buffer_datas, llm_options, model_id), ge::SUCCESS);
  ASSERT_EQ(decoder_engine.AddLLMModel(model_type_to_model_buffer_datas, llm_options, model_id), ge::SUCCESS);
  ASSERT_EQ(decoder_engine.AddLLMModel(model_type_to_model_buffer_datas, llm_options, model_id), ge::LLM_PARAM_INVALID);
  // 保证资源得到释放
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

TEST_F(LLMEngineTest, TestAddModelFail3) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  char_t numa_config_path[4096];
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  (void)realpath("../tests/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path);

  GELOGI("numa_config_path:%s", numa_config_path);
  // 构建选项参数
  const uint32_t kv_size = 2;
  std::string ref_shapes;
  std::string ref_dtype;
  for (uint32_t i = 0U; i < kv_size; i++) {
    if (i < kv_size - 1U) {
      ref_shapes.append("8192,8192;");
      ref_dtype.append("1;");
    } else {
      ref_shapes.append("8192,8192");
      ref_dtype.append("1");
    }
  }
  std::map<ge::AscendString, ge::AscendString> llm_options = {
      {"ge.exec.deviceId", "0"},
      {"ge.socVersion", "Ascend910B1"},
      {"ge.graphRunMode", "0"},
      {llm::LLM_OPTION_ROLE, "Decoder"},
      {llm::LLM_OPTION_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path.c_str()},
      {llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"},
      {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"},
      {llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, ref_shapes.c_str()},
      {llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, ref_dtype.c_str()},
      {llm::LLM_OPTION_OUTPUT_NUM, "1"},
      {"ge.distributed_cluster_build", "1"},
      {"RESOURCE_CONFIG_PATH", numa_config_path},
      {llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;0;0"},
      {llm::LLM_OPTION_INPUT_WAIT_TIME, "1"},
      {llm::LLM_OPTION_PROCESS_REQUEST_WAIT_TIME, "1000"},
      {llm::LLM_OPTION_SYNC_KV_CACHE_WAIT_TIME, "20"},
      {llm::LLM_OPTION_NN_EXECUTE_WAIT_TIME, "100"},
      {llm::LLM_OPTION_BATCH_MODE, llm::LLM_BATCH_MODE_MANUAL},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_SHAPES, "2,8192;2,1"},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_DTYPES, "0;0"},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_POSTPROCESS_OUTPUT_NUM, "3"},
      {llm::LLM_OPTION_OUTPUT_MAPPING, "postprocess:1;postprocess:2"}, // 取1,2输出作为整网输出
  };

  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);

  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> model_type_to_model_buffer_datas;
  model_type_to_model_buffer_datas[llm::LLM_MODEL_TYPE_INFERENCE].emplace_back(model_buffer_data);
  model_type_to_model_buffer_datas[llm::LLM_MODEL_TYPE_POSTPROCESS].emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  uint64_t model_id;
  ASSERT_EQ(decoder_engine.AddLLMModel(model_type_to_model_buffer_datas, llm_options, model_id), ge::SUCCESS);
  ASSERT_EQ(decoder_engine.AddLLMModel(model_type_to_model_buffer_datas, llm_options, model_id), ge::SUCCESS);
  ASSERT_EQ(decoder_engine.LLMEngineInitializeV2(model_type_to_model_buffer_datas, llm_options), ge::LLM_PARAM_INVALID);
  // 保证资源得到释放
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::LLM_PARAM_INVALID);
  llm::GeApi::instance_.reset(new GeApiStub());
}

TEST_F(LLMEngineTest, ModelWithPostprocess_ManualBatching) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  char_t numa_config_path[4096];
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  (void)realpath("../tests/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path);

  GELOGI("numa_config_path:%s", numa_config_path);
  // 构建选项参数
  const uint32_t kv_size = 2;
  std::string ref_shapes;
  std::string ref_dtype;
  for (uint32_t i = 0U; i < kv_size; i++) {
    if (i < kv_size - 1U) {
      ref_shapes.append("8192,8192;");
      ref_dtype.append("1;");
    } else {
      ref_shapes.append("8192,8192");
      ref_dtype.append("1");
    }
  }
  std::map<ge::AscendString, ge::AscendString> llm_options = {
      {"ge.exec.deviceId", "0"},
      {"ge.socVersion", "Ascend910B1"},
      {"ge.graphRunMode", "0"},
      {llm::LLM_OPTION_ROLE, "Decoder"},
      {llm::LLM_OPTION_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path.c_str()},
      {llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"},
      {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"},
      {llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, ref_shapes.c_str()},
      {llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, ref_dtype.c_str()},
      {llm::LLM_OPTION_OUTPUT_NUM, "1"},
      {"ge.distributed_cluster_build", "1"},
      {"RESOURCE_CONFIG_PATH", numa_config_path},
      {llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;0;0"},
      {llm::LLM_OPTION_INPUT_WAIT_TIME, "1"},
      {llm::LLM_OPTION_PROCESS_REQUEST_WAIT_TIME, "1000"},
      {llm::LLM_OPTION_SYNC_KV_CACHE_WAIT_TIME, "20"},
      {llm::LLM_OPTION_NN_EXECUTE_WAIT_TIME, "100"},
      {llm::LLM_OPTION_BATCH_MODE, llm::LLM_BATCH_MODE_MANUAL},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_SHAPES, "2,8192;2,1"},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_DTYPES, "0;0"},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_POSTPROCESS_OUTPUT_NUM, "3"},
      {llm::LLM_OPTION_OUTPUT_MAPPING, "postprocess:1;postprocess:2"}, // 取1,2输出作为整网输出
  };

  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);

  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> model_type_to_model_buffer_datas;
  model_type_to_model_buffer_datas[llm::LLM_MODEL_TYPE_INFERENCE].emplace_back(model_buffer_data);
  model_type_to_model_buffer_datas[llm::LLM_MODEL_TYPE_POSTPROCESS].emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  ASSERT_EQ(decoder_engine.LLMEngineInitializeV2(model_type_to_model_buffer_datas,  llm_options), ge::SUCCESS);

  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {2, 8192, 8192}, 8192 * 8192);
  ge::Tensor pp_input_tensor;
  llm::LLMUtils::BuildInput(pp_input_tensor, {2, 1}, 2);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor, pp_input_tensor};
  std::vector<ge::Tensor> outputs;

  llm::LLMReq req0{};
  req0.SetReqId(0);
  req0.SetPromptLength(4096);
  req0.SetPromptClusterId(prompt_cluster_id);
  req0.SetDecoderClusterId(decoder_cluster_id);

  llm::LLMReq req1 = req0;
  req1.SetReqId(1);

  llm::LLMReq req2 = req0;
  req2.SetReqId(2);

  llm::LLMReq req3 = req0;
  req2.SetReqId(3);

  EXPECT_EQ(decoder_engine.PullKv(req0), SUCCESS);
  EXPECT_EQ(decoder_engine.PullKv(req0), SUCCESS);  // 支持覆盖自己，只要能从prompt拉取到的话
  EXPECT_EQ(decoder_engine.PullKv(req1), SUCCESS);  // 覆盖req0的cache
  EXPECT_EQ(decoder_engine.MergeKv(req0.GetReqId(), 0), LLM_KV_CACHE_NOT_EXIST);  // 被req1覆盖，cache已经没有了
  EXPECT_EQ(decoder_engine.MergeKv(req1.GetReqId(), 0), SUCCESS);  // merge, and release cache
  EXPECT_EQ(decoder_engine.PullKv(req2), SUCCESS);
  EXPECT_EQ(decoder_engine.MergeKv(req2.GetReqId(), 1), SUCCESS);
  EXPECT_EQ(decoder_engine.PullKv(req3), SUCCESS);
  EXPECT_EQ(decoder_engine.MergeKv(req3.GetReqId(), 0), SUCCESS);  // 覆盖batch 0
  EXPECT_EQ(decoder_engine.MergeKv(req3.GetReqId(), 0), LLM_KV_CACHE_NOT_EXIST);  // Merge后, cache被释放, 无法重复merge

  std::vector<uint64_t> req_ids {req3.GetReqId()};
  EXPECT_EQ(decoder_engine.RunDecoder(req_ids, inputs, outputs), LLM_PARAM_INVALID);

  req_ids = {req2.GetReqId(), req3.GetReqId()};
  EXPECT_EQ(decoder_engine.RunDecoder(req_ids, inputs, outputs), LLM_PARAM_INVALID);

  req_ids = {req3.GetReqId(), UINT64_MAX};
  EXPECT_EQ(decoder_engine.RunDecoder(req_ids, inputs, outputs), SUCCESS);

  req_ids = {req3.GetReqId(), req2.GetReqId()};
  EXPECT_EQ(decoder_engine.RunDecoder(req_ids, inputs, outputs), SUCCESS);

  req_ids = {UINT64_MAX, req2.GetReqId()};
  EXPECT_EQ(decoder_engine.RunDecoder(req_ids, inputs, outputs), SUCCESS);

  // 非PA场景调用接口正常，返回为0
  EXPECT_EQ(decoder_engine.FetchLLMEngineStatus().num_free_blocks, 0);

  // 保证资源得到释放
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

TEST_F(LLMEngineTest, ModelWithPostprocess_AutoBatching) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  char_t numa_config_path[4096];
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  (void)realpath("../tests/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path);

  GELOGI("numa_config_path:%s", numa_config_path);
  // 构建选项参数
  const uint32_t kv_size = 2;
  std::string ref_shapes;
  std::string ref_dtype;
  for (uint32_t i = 0U; i < kv_size; i++) {
    if (i < kv_size - 1U) {
      ref_shapes.append("8192,8192;");
      ref_dtype.append("1;");
    } else {
      ref_shapes.append("8192,8192");
      ref_dtype.append("1");
    }
  }
  std::map<ge::AscendString, ge::AscendString> llm_options = {
      {"ge.exec.deviceId", "0"},
      {"ge.socVersion", "Ascend910B1"},
      {"ge.graphRunMode", "0"},
      {llm::LLM_OPTION_ROLE, "Decoder"},
      {llm::LLM_OPTION_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path.c_str()},
      {llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"},
      {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"},
      {llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, ref_shapes.c_str()},
      {llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, ref_dtype.c_str()},
      {llm::LLM_OPTION_OUTPUT_NUM, "1"},
      {"ge.distributed_cluster_build", "1"},
      {"RESOURCE_CONFIG_PATH", numa_config_path},
      {llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;0;0"},
      {llm::LLM_OPTION_INPUT_WAIT_TIME, "1"},
      {llm::LLM_OPTION_PROCESS_REQUEST_WAIT_TIME, "1000"},
      {llm::LLM_OPTION_SYNC_KV_CACHE_WAIT_TIME, "20"},
      {llm::LLM_OPTION_NN_EXECUTE_WAIT_TIME, "100"},
      {llm::LLM_OPTION_BATCH_MODE, llm::LLM_BATCH_MODE_AUTO},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_SHAPES, "2,8192;2,1"},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_DTYPES, "0;0"},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_POSTPROCESS_OUTPUT_NUM, "3"},
      {llm::LLM_OPTION_OUTPUT_MAPPING, "postprocess:1;postprocess:2"}, // 取1,2输出作为整网输出
  };

  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);

  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> model_type_to_model_buffer_datas;
  model_type_to_model_buffer_datas[llm::LLM_MODEL_TYPE_INFERENCE].emplace_back(model_buffer_data);
  model_type_to_model_buffer_datas[llm::LLM_MODEL_TYPE_POSTPROCESS].emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  ASSERT_EQ(decoder_engine.LLMEngineInitializeV2(model_type_to_model_buffer_datas,  llm_options), ge::SUCCESS);

  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {1, 8192, 8192}, 8192 * 8192);
  ge::Tensor pp_input_tensor;
  llm::LLMUtils::BuildInput(pp_input_tensor, {1, 1}, 1);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor, pp_input_tensor};
  std::vector<ge::Tensor> inputs1{input_tensor, input_tensor, input_tensor, input_tensor, pp_input_tensor};
  std::vector<ge::Tensor> inputs2{input_tensor, input_tensor, input_tensor, input_tensor, pp_input_tensor};
  std::vector<ge::Tensor> result_tensor;
  std::vector<ge::Tensor> outputs;
  //  decoder_engine.impl_->decoder_manager_->batch_sizes_ = {1U};
  std::vector<ge::Tensor> results0;
  std::vector<ge::Tensor> results1;
  std::vector<ge::Tensor> results2;
  // 创建通知对象
  llm::Notification notification0;
  llm::Notification notification1;
  llm::Notification notification2;
  // 创建结果状态变量
  ge::Status ret0 = ge::SUCCESS;
  ge::Status ret1 = ge::SUCCESS;
  ge::Status ret2 = ge::SUCCESS;
  // 创建回调函数向量
  llm::LLMReq req0{};
  req0.SetReqId(0);
  req0.SetPromptLength(4096);
  req0.SetPromptClusterId(prompt_cluster_id);
  req0.SetDecoderClusterId(decoder_cluster_id);
  // 创建独立的回调函数
  ge::RunAsyncCallback callback0 = [&ret0, &notification0, &results0](ge::Status ge_status,
                                                                      std::vector<ge::Tensor> &outputs) {
    if (ge_status != ge::SUCCESS) {
      GELOGE(ge::FAILED, "Failed to do callback");
    } else {
      for (const auto &output : outputs) {
        results0.emplace_back(output);
        GELOGI("get output success.");
      }
      GELOGI("call back success");
    }
    // 设置结果状态并通知
    ret0 = ge_status;
    notification0.Notify();
  };
  // 将回调函数添加到 容器中
  EXPECT_EQ(decoder_engine.RunDecoderAsync(req0, inputs, callback0), ge::SUCCESS);

  llm::LLMReq req1{};
  req1.SetReqId(1);
  req1.SetPromptLength(4096);
  req1.SetPromptClusterId(prompt_cluster_id);
  req1.SetDecoderClusterId(decoder_cluster_id);
  // 创建独立的回调函数
  ge::RunAsyncCallback callback1 = [&ret1, &notification1, &results1](ge::Status ge_status,
                                                                      std::vector<ge::Tensor> &outputs) {
    if (ge_status != ge::SUCCESS) {
      GELOGE(ge::FAILED, "Failed to do callback");
    } else {
      for (const auto &output : outputs) {
        results1.emplace_back(output);
        GELOGI("get output success.");
      }
      GELOGI("call back success");
    }
    // 设置结果状态并通知
    ret1 = ge_status;
    notification1.Notify();
  };
  // 将回调函数添加到 容器中
  EXPECT_EQ(decoder_engine.RunDecoderAsync(req1, inputs1, callback1), ge::SUCCESS);

  llm::LLMReq req2{};
  req2.SetReqId(2);
  req2.SetPromptLength(4096);
  req2.SetPromptClusterId(prompt_cluster_id);
  req2.SetDecoderClusterId(decoder_cluster_id);
  // 创建独立的回调函数
  ge::RunAsyncCallback callback2 = [&ret2, &notification2, &results2](ge::Status ge_status,
                                                                      std::vector<ge::Tensor> &outputs) {
    if (ge_status != ge::SUCCESS) {
      GELOGE(ge::FAILED, "Failed to do callback");
    } else {
      for (const auto &output : outputs) {
        results2.emplace_back(output);
        GELOGI("get output success.");
      }
      GELOGI("call back success");
    }
    // 设置结果状态并通知
    ret2 = ge_status;
    notification2.Notify();
  };
  // 将回调函数添加到 容器中
  EXPECT_EQ(decoder_engine.RunDecoderAsync(req2, inputs2, callback2), ge::SUCCESS);

  std::vector<ge::Tensor> results3;
  llm::Notification notification3;
  ge::Status ret3 = ge::SUCCESS;
  llm::LLMReq req3{};
  req3.SetReqId(3);
  req3.SetPromptLength(4096);
  req3.SetPromptClusterId(prompt_cluster_id);
  req3.SetDecoderClusterId(decoder_cluster_id);
  // 创建独立的回调函数
  ge::RunAsyncCallback callback3 = [&ret3, &notification3, &results3](ge::Status ge_status,
                                                                      std::vector<ge::Tensor> &outputs) {
    if (ge_status != ge::SUCCESS) {
      GELOGE(ge::FAILED, "Failed to do callback");
    } else {
      for (const auto &output : outputs) {
        results3.emplace_back(output);
        GELOGI("get output success.");
      }
      GELOGI("call back success");
    }
    // 设置结果状态并通知
    ret3 = ge_status;
    notification3.Notify();
  };
  // 将回调函数添加到 容器中
  ASSERT_EQ(decoder_engine.RunDecoderAsync(req3, inputs, callback3), ge::SUCCESS);

  // batch_size是2，需要等待执行完了以后，第三个请求才可以执行
  notification0.WaitForNotification();
  decoder_engine.LLMReqComplete(req0);

  notification1.WaitForNotification();
  ASSERT_EQ(decoder_engine.RunDecoderAsync(req1, inputs1, callback1), ge::SUCCESS);
  notification2.WaitForNotification();
  notification1.WaitForNotification();

  decoder_engine.LLMReqComplete(req1);
  notification3.WaitForNotification();
  decoder_engine.LLMReqComplete(req2);
  decoder_engine.LLMReqComplete(req3);

  EXPECT_EQ(ret0, ge::SUCCESS);
  EXPECT_EQ(ret1, ge::SUCCESS);
  EXPECT_EQ(ret2, ge::SUCCESS);
  EXPECT_EQ(ret3, ge::LLM_WAIT_PROC_TIMEOUT);

  // 保证资源得到释放
  ASSERT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

TEST_F(LLMEngineTest, PromptPipelineStage_MultiThread) {
  auto test_runner = PipelineStageModelTestRunner::CreateForPrompt(2);
  EXPECT_EQ(test_runner->RunInitialize(), ge::SUCCESS);

  std::vector<std::thread> threads(16);
  for (int32_t i = 0; i < 16; ++i) {
    threads[i] = std::thread([&test_runner]() {
      EXPECT_EQ(test_runner->RunPrompt(), ge::SUCCESS);
    });
  }
  for (int32_t i = 0; i < 16; ++i) {
    if (threads[i].joinable()) {
      threads[i].join();
    }
  }
}

TEST_F(LLMEngineTest, DecoderPipelineStage_2Stage_EnablePostProcess_EnablePipelineExecution) {
  auto test_runner = PipelineStageModelTestRunner::CreateForDecoder(2, true, true);
  EXPECT_EQ(test_runner->RunInitialize(), ge::SUCCESS);
  EXPECT_EQ(test_runner->RunDecoder(), ge::SUCCESS);
}

TEST_F(LLMEngineTest, DecoderPipelineStage_2Stage_EnablePostProcess_DisablePipelineExecution) {
  auto test_runner = PipelineStageModelTestRunner::CreateForDecoder(2, true, false);
  EXPECT_EQ(test_runner->RunInitialize(), ge::SUCCESS);
  EXPECT_EQ(test_runner->RunDecoder(), ge::SUCCESS);
}

TEST_F(LLMEngineTest, DecoderPipelineStage_2Stage_DisablePostProcess_EnablePipelineExecution) {
  auto test_runner = PipelineStageModelTestRunner::CreateForDecoder(2, false, true);
  EXPECT_EQ(test_runner->RunInitialize(), ge::SUCCESS);
  EXPECT_EQ(test_runner->RunDecoder(), ge::SUCCESS);
}

TEST_F(LLMEngineTest, DecoderPipelineStage_2Stage_DisablePostProcess_DisablePipelineExecution) {
  auto test_runner = PipelineStageModelTestRunner::CreateForDecoder(2, false, false);
  EXPECT_EQ(test_runner->RunInitialize(), ge::SUCCESS);
  EXPECT_EQ(test_runner->RunDecoder(), ge::SUCCESS);
}

TEST_F(LLMEngineTest, DecoderPipelineStage_3Stage_EnablePostProcess_EnablePipelineExecution) {
  auto test_runner = PipelineStageModelTestRunner::CreateForDecoder(3, true, true);
  EXPECT_EQ(test_runner->RunInitialize(), ge::SUCCESS);
  EXPECT_EQ(test_runner->RunDecoder(), ge::SUCCESS);
}

// 验证中间stage NN有control输入, 尾Stage有后处理，无control
TEST_F(LLMEngineTest, DecoderPipelineStage_3Stage_EnablePostProcess_DisablePipelineExecution) {
  auto test_runner = PipelineStageModelTestRunner::CreateForDecoder(3, true, false);
  EXPECT_EQ(test_runner->RunInitialize(), ge::SUCCESS);
  EXPECT_EQ(test_runner->RunDecoder(), ge::SUCCESS);
}

TEST_F(LLMEngineTest, DecoderPipelineStage_3Stage_DisablePostProcess_EnablePipelineExecution) {
  auto test_runner = PipelineStageModelTestRunner::CreateForDecoder(3, false, true);
  EXPECT_EQ(test_runner->RunInitialize(), ge::SUCCESS);
  EXPECT_EQ(test_runner->RunDecoder(), ge::SUCCESS);
}

// 验证非首stage NN有control输入
TEST_F(LLMEngineTest, DecoderPipelineStage_3Stage_DisablePostProcess_DisablePipelineExecution) {
  auto test_runner = PipelineStageModelTestRunner::CreateForDecoder(3, false, false);
  EXPECT_EQ(test_runner->RunInitialize(), ge::SUCCESS);
  EXPECT_EQ(test_runner->RunDecoder(), ge::SUCCESS);
}

TEST_F(LLMEngineTest, DecoderPipelineStage_2Stage_EnablePostProcess_EnablePipelineExecution_ManualBatching) {
  auto test_runner = PipelineStageModelTestRunner::CreateForDecoder(2, true, true, false);
  EXPECT_EQ(test_runner->RunInitialize(), ge::SUCCESS);
  test_runner->TestRunDecoderMultiThread();
}

TEST_F(LLMEngineTest, DecoderPipelineStage_2Stage_EnablePostProcess_DisablePipelineExecution_ManualBatching) {
  auto test_runner = PipelineStageModelTestRunner::CreateForDecoder(2, true, false, false);
  EXPECT_EQ(test_runner->RunInitialize(), ge::SUCCESS);
  EXPECT_EQ(test_runner->RunDecoder(), ge::SUCCESS);
}

TEST_F(LLMEngineTest, DecoderPipelineStage_2Stage_DisablePostProcess_EnablePipelineExecution_ManualBatching) {
  auto test_runner = PipelineStageModelTestRunner::CreateForDecoder(2, false, true, false);
  EXPECT_EQ(test_runner->RunInitialize(), ge::SUCCESS);
  test_runner->TestRunDecoderMultiThread();
}

TEST_F(LLMEngineTest, DecoderPipelineStage_2Stage_DisablePostProcess_DisablePipelineExecution_ManualBatching) {
  auto test_runner = PipelineStageModelTestRunner::CreateForDecoder(2, false, false, false);
  EXPECT_EQ(test_runner->RunInitialize(), ge::SUCCESS);
  EXPECT_EQ(test_runner->RunDecoder(), ge::SUCCESS);
}

TEST_F(LLMEngineTest, PrioritySchedulePageAttentionTest) {
  auto eg_graph = BuildSimpleGraph("test_graph", {4, 1}, ge::DT_INT32);
  ge::Graph ge_graph = ToGeGraph(eg_graph);
  std::string tmp_file_path = "./test_tmp/test_graph.txt";
  ge_graph.SaveToFile(tmp_file_path.c_str());

  std::map<ge::AscendString, ge::AscendString> options;
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "PrioritySchedule"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "1,1;1,1;1,1 | 4,1;4,1;4,1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "3;3;3 | 3;3;3"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(
      llm::LLM_OPTION_GRAPH_PATH, "./test_tmp/test_graph.txt;./test_tmp/test_graph.txt"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_PADDING, "0;0;4"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "16,1;16,1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "3;3"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;1"));
  // page attention
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_ENABLE_PAGED_ATTENTION, "1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_BLOCK_SIZE, "16"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_BLOCKS_NUM, "4"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQ_LEN, "64"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQS_NUM, "4"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_PROMPT_LEN, "60"));

  llm::GeApi::instance_.reset(new GeApiStub());
  llm::LLMEngine llm_engine(0);
  EXPECT_EQ(llm_engine.LLMEngineInitialize({}, options), ge::SUCCESS);

  std::vector<ge::Tensor> inputs;
  std::vector<ge::Tensor> output;
  std::vector<int32_t> data = {static_cast<int32_t>(1)};
  ge::Tensor input_tensor(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_INT32),
                          reinterpret_cast<const uint8_t *>(data.data()), data.size() * sizeof(int32_t));
  inputs.emplace_back(input_tensor);
  inputs.emplace_back(input_tensor);
  inputs.emplace_back(input_tensor);

  {
    // 满block异步
    llm::LLMReq req;
    uint64_t req_id = 0UL;
    uint64_t seq_len = 60UL;
    size_t succ_done = 0;
    size_t time_out = 0;
    auto callback = [&succ_done] (ge::Status, std::vector<ge::Tensor> outputs) -> void {
      succ_done++;
      std::cout << "call back success times "<< succ_done << std::endl;
    };
    req.SetReqId(req_id);
    req.SetSequenceLen(seq_len);
    llm_engine.RunPromptAsync(req, inputs, callback);

    for (size_t i = 0UL; i < 4UL; ++i) {
      seq_len++;
      req.SetSequenceLen(seq_len);
      llm_engine.RunDecoderAsync(req, inputs, callback);
    }

    while(succ_done < 5) {
      sleep(1);
      time_out++;
      if (time_out > 5) {
        std::cout << "call back success timeout for " << succ_done << std::endl;
        break;
      }
    }

    EXPECT_EQ(llm_engine.LLMReqComplete(req), ge::SUCCESS);
  }

  {
    // 满block同步
    llm::LLMReq req;
    uint64_t req_id = 1UL;
    uint64_t seq_len = 60UL;
    req.SetReqId(req_id);
    req.SetSequenceLen(seq_len);
    EXPECT_EQ(llm_engine.RunPrompt(req, inputs, output), ge::SUCCESS);
    EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 0);

    for (size_t i = 0UL; i < 4UL; ++i) {
      seq_len++;
      req.SetSequenceLen(seq_len);
      EXPECT_EQ(llm_engine.RunDecoder(req, inputs, output), ge::SUCCESS);
    }
    EXPECT_EQ(llm_engine.LLMReqComplete(req), ge::SUCCESS);
  }
  Status status = llm_engine.LLMEngineFinalize();
  EXPECT_EQ(status, ge::SUCCESS);

  system(("rm -f " + tmp_file_path).c_str());
}

TEST_F(LLMEngineTest, PrioritySchedulePageAttentionTest2) {
  auto eg_graph = BuildSimpleGraph("test_graph", {4, 1}, ge::DT_INT32);
  ge::Graph ge_graph = ToGeGraph(eg_graph);
  std::string tmp_file_path = "./test_tmp/test_graph.txt";
  ge_graph.SaveToFile(tmp_file_path.c_str());

  std::map<ge::AscendString, ge::AscendString> options;
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "PrioritySchedule"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "1,1;1,1;1,1 | 4,1;4,1;4,1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "3;3;3 | 3;3;3"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(
      llm::LLM_OPTION_GRAPH_PATH, "./test_tmp/test_graph.txt;./test_tmp/test_graph.txt"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_PADDING, "0;0;4"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "16,1;16,1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "3;3"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;1"));
  // page attention
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_ENABLE_PAGED_ATTENTION, "1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_BLOCK_SIZE, "16"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_BLOCKS_NUM, "4"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQ_LEN, "60"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQS_NUM, "4"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_PROMPT_LEN, "32"));

  llm::GeApi::instance_.reset(new GeApiStub());
  llm::LLMEngine llm_engine(0);
  EXPECT_EQ(llm_engine.LLMEngineInitialize({}, options), ge::SUCCESS);

  std::vector<ge::Tensor> inputs;
  std::vector<ge::Tensor> output;
  std::vector<int32_t> data = {static_cast<int32_t>(1)};
  ge::Tensor input_tensor(ge::TensorDesc(ge::Shape({1, 1}), ge::FORMAT_ND, ge::DT_INT32),
                          reinterpret_cast<const uint8_t *>(data.data()), data.size() * sizeof(int32_t));
  inputs.emplace_back(input_tensor);
  inputs.emplace_back(input_tensor);
  inputs.emplace_back(input_tensor);
  {
    llm::LLMReq req2;
    llm::LLMReq req3;
    uint64_t req_id = 2UL;
    uint64_t seq_len = 32UL;
    req2.SetReqId(req_id);
    req2.SetSequenceLen(seq_len);
    EXPECT_EQ(llm_engine.RunPrompt(req2, inputs, output), ge::SUCCESS);
    EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 2);

    // 静态图req3增量申请Block不足，释放最后申请的req3，Decoder执行失败
    req_id = 3UL;
    seq_len = 32UL;
    req3.SetReqId(req_id);
    req3.SetSequenceLen(seq_len);
    EXPECT_EQ(llm_engine.RunPrompt(req3, inputs, output), ge::SUCCESS);
    EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 0);
    seq_len++;

    req3.SetSequenceLen(seq_len);
    EXPECT_EQ(llm_engine.RunDecoder(req3, inputs, output), ge::LLM_NO_FREE_BLOCK);
    EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 2);
    // req3释放后 req2可以執行decoder
    req2.SetSequenceLen(seq_len);
    EXPECT_EQ(llm_engine.RunDecoder(req2, inputs, output), ge::SUCCESS);
    EXPECT_EQ(llm_engine.LLMReqComplete(req2), ge::SUCCESS);
  }

  {
    llm::LLMReq req2;
    llm::LLMReq req3;
    uint64_t req_id = 2UL;
    uint64_t seq_len = 32UL;
    req2.SetReqId(req_id);
    req2.SetSequenceLen(seq_len);
    EXPECT_EQ(llm_engine.RunPrompt(req2, inputs, output), ge::SUCCESS);
    EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 2);

    // 静态图req2增量申请Block不足，释放最后申请的req3，重新計算成功
    req_id = 3UL;
    seq_len = 32UL;
    req3.SetReqId(req_id);
    req3.SetSequenceLen(seq_len);
    EXPECT_EQ(llm_engine.RunPrompt(req3, inputs, output), ge::SUCCESS);
    EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 0);
    seq_len++;

    req2.SetSequenceLen(seq_len);
    EXPECT_EQ(llm_engine.RunDecoder(req2, inputs, output), ge::SUCCESS);
    EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 1);

    EXPECT_EQ(llm_engine.LLMReqComplete(req2), ge::SUCCESS);
  }

  {
    // 超出block最大值
    llm::LLMReq req;
    uint64_t req_id = 4UL;
    uint64_t seq_len = 80UL;
    req.SetReqId(req_id);
    req.SetSequenceLen(seq_len);
    EXPECT_NE(llm_engine.RunPrompt(req, inputs, output), ge::SUCCESS);
  }
  
  Status status = llm_engine.LLMEngineFinalize();
  EXPECT_EQ(status, ge::SUCCESS);

  system(("rm -f " + tmp_file_path).c_str());
}

TEST_F(LLMEngineTest, PrioritySchedulePageAttentionDynamicTest) {
  auto eg_graph = BuildSimpleGraph("test_graph", {4, 1}, ge::DT_INT32);
  ge::Graph ge_graph = ToGeGraph(eg_graph);
  std::string tmp_file_path = "./test_tmp/test_graph.txt";
  ge_graph.SaveToFile(tmp_file_path.c_str());

  std::map<ge::AscendString, ge::AscendString> options;
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_RUN_MODE, "PrioritySchedule"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "4,1;4,1;4,1 | -1,1;-1,1;-1,1"));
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
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQ_LEN, "64"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQS_NUM, "4"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_PAGED_ATTENTION_MAX_PROMPT_LEN, "32"));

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
    // 动态图shape
    uint64_t req_id = 0UL;
    uint64_t seq_len = 28UL;
    req.SetReqId(req_id);
    req.SetSequenceLen(seq_len);
    EXPECT_EQ(llm_engine.RunPrompt(req, inputs, output), ge::SUCCESS);
    EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 2);

    for (size_t i = 0UL; i < 4UL; ++i) {
      seq_len++;
      req.SetSequenceLen(seq_len);
      EXPECT_EQ(llm_engine.RunDecoder(req, inputs, output), ge::SUCCESS);
      EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 2);
    }
    seq_len++;
    req.SetSequenceLen(seq_len);
    
    EXPECT_EQ(llm_engine.RunDecoder(req, inputs, output), ge::SUCCESS);
    EXPECT_EQ(llm_engine.FetchLLMEngineStatus().num_free_blocks, 1);
  }

  EXPECT_EQ(llm_engine.LLMReqComplete(req), ge::SUCCESS);
  Status status = llm_engine.LLMEngineFinalize();
  EXPECT_EQ(status, ge::SUCCESS);

  system(("rm -f " + tmp_file_path).c_str());
}

TEST_F(LLMEngineTest, ManualBatchingWithPA) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);

  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  auto llm_options = GetOptions("Decoder", deploy_cluster_path);
  llm_options[llm::LLM_OPTION_BATCH_MODE] = llm::LLM_BATCH_MODE_MANUAL;
  llm_options[llm::LLM_OPTION_ENABLE_PAGED_ATTENTION] = "1";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_BLOCK_SIZE] = "16";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_BLOCKS_NUM] = "20";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQ_LEN] = "8";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQS_NUM] = "10";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_MAX_PROMPT_LEN] = "1024";
  llm_options[llm::LLM_OPTION_MODEL_INPUTS_SHAPES] = "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192;2,1";
  llm_options[llm::LLM_OPTION_MODEL_INPUTS_DTYPES] = "0;0;0;0;3";
  llm_options[llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX] = "0;0;0;0;0";

  // 初始化之前设置
  char_t om_path[4096];
  (void)mmRealPath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path, 4096);
  FlowModelPtr flow_model = nullptr;
  EXPECT_EQ(FlowModelHelper().LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);

  ModelBufferData model_buffer_data;
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  EXPECT_EQ(decoder_engine.LLMEngineInitialize(model_buffer_datas, llm_options), ge::SUCCESS);

  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {2, 8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> outputs;

  llm::LLMReq req0{};
  req0.SetReqId(0);
  req0.SetPromptLength(7);
  req0.SetPromptClusterId(prompt_cluster_id);
  req0.SetDecoderClusterId(decoder_cluster_id);
  req0.SetSequenceLen(7);

  llm::LLMReq req1 = req0;
  req1.SetReqId(1);

  EXPECT_EQ(decoder_engine.PullKv(req0), SUCCESS);
  EXPECT_EQ(decoder_engine.MergeKv(req0.GetReqId(), 0), SUCCESS);
  EXPECT_EQ(decoder_engine.PullKv(req1), SUCCESS);
  EXPECT_EQ(decoder_engine.MergeKv(req1.GetReqId(), 1), SUCCESS);

  std::vector<llm::LLMReq> reqs;
  req0.SetSequenceLen(req0.GetSequenceLen() + 1);
  req1.SetSequenceLen(req1.GetSequenceLen() + 1);
  reqs = {req0, req1};

  EXPECT_EQ(decoder_engine.RunDecoder(reqs, inputs, outputs), SUCCESS);
  EXPECT_EQ(decoder_engine.FetchLLMEngineStatus().num_free_blocks, 18);
  EXPECT_EQ(decoder_engine.LLMReqComplete(req0), ge::SUCCESS);
  EXPECT_EQ(decoder_engine.LLMReqComplete(req1), ge::SUCCESS);
  // 保证资源得到释放
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

TEST_F(LLMEngineTest, ManualBatchingWithPAWithSpecInfer) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  auto llm_options = GetOptions("Decoder", deploy_cluster_path);
  llm_options[llm::LLM_OPTION_BATCH_MODE] = llm::LLM_BATCH_MODE_MANUAL;
  llm_options[llm::LLM_OPTION_ENABLE_PAGED_ATTENTION] = "1";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_BLOCK_SIZE] = "16";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_BLOCKS_NUM] = "20";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQ_LEN] = "8";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQS_NUM] = "10";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_MAX_PROMPT_LEN] = "1024";
  llm_options[llm::LLM_OPTION_MODEL_INPUTS_SHAPES] = "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192;2,1";
  llm_options[llm::LLM_OPTION_MODEL_INPUTS_DTYPES] = "0;0;0;0;3";
  llm_options[llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX] = "0;0;0;0;0";

  // 初始化之前设置
  char_t om_path[4096];
  (void)mmRealPath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path, 4096);
  FlowModelPtr flow_model = nullptr;
  EXPECT_EQ(FlowModelHelper().LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  ModelBufferData model_buffer_data;
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);
  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  uint64_t model_id;
  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> model_type_to_model_buffer_datas;
  model_type_to_model_buffer_datas[llm::LLM_MODEL_TYPE_INFERENCE].emplace_back(model_buffer_data);
  decoder_engine.AddLLMModel(model_type_to_model_buffer_datas, llm_options, model_id);
  decoder_engine.AddLLMModel(model_type_to_model_buffer_datas, llm_options, model_id);
  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> empty_model;
  EXPECT_EQ(decoder_engine.LLMEngineInitializeV2(empty_model, llm_options), ge::SUCCESS);

  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {2, 8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> outputs;
  llm::LLMReq req0{};
  req0.SetReqId(0);
  req0.SetPromptLength(7);
  req0.SetPromptClusterId(prompt_cluster_id);
  req0.SetDecoderClusterId(decoder_cluster_id);
  req0.SetSequenceLen(7);
  llm::LLMReq req1 = req0;
  req1.SetReqId(1);
  EXPECT_EQ(decoder_engine.PullKv(req0), SUCCESS);
  EXPECT_EQ(decoder_engine.MergeKv(req0.GetReqId(), 0), SUCCESS);
  EXPECT_EQ(decoder_engine.PullKv(req1), SUCCESS);
  EXPECT_EQ(decoder_engine.MergeKv(req1.GetReqId(), 1), SUCCESS);
  std::vector<llm::LLMReq> reqs;
  req0.SetSequenceLen(req0.GetSequenceLen() + 1);
  req1.SetSequenceLen(req1.GetSequenceLen() + 1);
  reqs = {req0, req1};
  EXPECT_EQ(decoder_engine.RunDecoder(reqs, inputs, outputs), SUCCESS);
  EXPECT_EQ(decoder_engine.FetchLLMModelStatus(0).num_free_blocks, 18);
  EXPECT_EQ(decoder_engine.FetchLLMModelStatus(1).num_free_blocks, 20);
  EXPECT_EQ(decoder_engine.LLMReqComplete(req0), ge::SUCCESS);
  EXPECT_EQ(decoder_engine.LLMReqComplete(req1), ge::SUCCESS);
  // 保证资源得到释放
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

TEST_F(LLMEngineTest, ManualBatchingSeqLenInvalid) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);

  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  auto llm_options = GetOptions("Decoder", deploy_cluster_path);
  llm_options[llm::LLM_OPTION_BATCH_MODE] = llm::LLM_BATCH_MODE_MANUAL;
  llm_options[llm::LLM_OPTION_ENABLE_PAGED_ATTENTION] = "1";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_BLOCK_SIZE] = "16";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_BLOCKS_NUM] = "20";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQ_LEN] = "8";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQS_NUM] = "10";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_MAX_PROMPT_LEN] = "1024";
  llm_options[llm::LLM_OPTION_MODEL_INPUTS_SHAPES] = "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192;2,1";
  llm_options[llm::LLM_OPTION_MODEL_INPUTS_DTYPES] = "0;0;0;0;3";
  llm_options[llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX] = "0;0;0;0;0";

  // 初始化之前设置
  char_t om_path[4096];
  (void)mmRealPath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path, 4096);
  FlowModelPtr flow_model = nullptr;
  EXPECT_EQ(FlowModelHelper().LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);

  ModelBufferData model_buffer_data;
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  EXPECT_EQ(decoder_engine.LLMEngineInitialize(model_buffer_datas, llm_options), ge::SUCCESS);

  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {2, 8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> outputs;

  llm::LLMReq req0{};
  req0.SetReqId(0);
  req0.SetPromptLength(11);
  req0.SetPromptClusterId(prompt_cluster_id);
  req0.SetDecoderClusterId(decoder_cluster_id);
  req0.SetSequenceLen(11);

  EXPECT_EQ(decoder_engine.PullKv(req0), LLM_PARAM_INVALID);

  // 保证资源得到释放
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

// 测试 LLMEngine 类的 Decoder 计算(PA)
TEST_F(LLMEngineTest, RunDecoderSuccesssTestWithPA) {
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);

  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  auto llm_options = GetOptions("Decoder", deploy_cluster_path);
  llm_options[llm::LLM_OPTION_ENABLE_PAGED_ATTENTION] = "1";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_BLOCK_SIZE] = "16";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_BLOCKS_NUM] = "20";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQ_LEN] = "8";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_MAX_SEQS_NUM] = "10";
  llm_options[llm::LLM_OPTION_PAGED_ATTENTION_MAX_PROMPT_LEN] = "1024";
  llm_options[llm::LLM_OPTION_MODEL_INPUTS_SHAPES] = "1,8192,8192;1,8192,8192;1,8192,8192;1,8192,8192;1,1";
  llm_options[llm::LLM_OPTION_MODEL_INPUTS_DTYPES] = "0;0;0;0;3";
  llm_options[llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX] = "0;0;0;0;0";

  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)mmRealPath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path, 4096);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  EXPECT_EQ(decoder_engine.LLMEngineInitialize(model_buffer_datas, llm_options), ge::SUCCESS);
  std::vector<ge::Status> rets;
  std::vector<llm::ClusterInfo> clusters;
  llm::ClusterInfo cluster_info;
  llm::IpInfo ip_info;
  cluster_info.local_ip_infos = {ip_info};
  cluster_info.remote_ip_infos = {ip_info};
  clusters.emplace_back(cluster_info);
  // test link failed
  llm::GeApi::instance_.reset(new GeApiStubLinkFailed());
  EXPECT_EQ(decoder_engine.LinkClusters(clusters, rets, -1), ge::LLM_UNLINK_FAILED);
  EXPECT_EQ(rets[0], LLM_LINK_FAILED);
  llm::GeApi::instance_.reset(new GeApiStubPa());
  EXPECT_EQ(decoder_engine.LinkClusters(clusters, rets, -1), ge::SUCCESS);
  EXPECT_EQ(decoder_engine.UnlinkClusters(clusters, rets, -1), ge::SUCCESS);

  llm::LLMReq req;
  req.SetReqId(1);
  req.SetPromptLength(7);
  req.SetPromptClusterId(prompt_cluster_id);
  req.SetDecoderClusterId(decoder_cluster_id);
  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {1, 8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> result_tensor;
  std::vector<ge::Tensor> outputs;
  // start the thrllm_decoder_engineead to get req
  decoder_engine.impl_->decoder_manager_->batch_sizes_ = {1U};
  req.SetSequenceLen(req.GetPromptLength() + 1);
  EXPECT_EQ(decoder_engine.RunDecoder(req, inputs, outputs), ge::SUCCESS);
  EXPECT_EQ(decoder_engine.LLMReqComplete(req), ge::SUCCESS);
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

TEST_F(LLMEngineTest, RunPrompt_MultiBatch_AutoBatching) {
  auto bs = 2;
  auto seq_len = -1;
  // input_ids: bs, -1
  // expert_ids: 8, bs, -1
  // mask: bs, -1, -1
  // position_ids: bs, -1
  // init_reset: 1
  // batch_valid_len: -1
  std::vector<std::vector<int64_t>>
      input_shapes{{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  std::vector<DataType> input_dtypes{DT_INT32, DT_INT32, DT_FLOAT, DT_INT32, DT_BOOL, DT_INT32};
  LlmEngineOptionBuilder builder;
  auto options = builder.InputShapes(input_shapes)
      .InputDataTypes(input_dtypes)
      .InputBatchDimIndices({0, 1, 0, 0, -1, 0})
      .Role(llm::RoleType::PROMPT).Build();
  llm::LLMEngine llm_engine(1);
  ASSERT_EQ(llm_engine.LLMEngineInitializeV2(builder.GetModelTypeToModelBufferDatas(), options), SUCCESS);

  std::vector<int64_t> seq_len_list{100, 128, 136, 140, 100, 128, 136, 140};
  std::vector<std::thread> threads(8);
  for (size_t k = 0; k < threads.size(); ++k) {
    threads[k] = std::thread([k, &seq_len_list, &input_dtypes, &llm_engine]() {
      auto bs = 1;
      auto seq_len = seq_len_list[k];
      std::vector<std::vector<int64_t>>
          input_shapes{{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
      std::vector<ge::Tensor> inputs = LlmEngineRequestBuilder::BuildInputTensors(input_shapes,
                                                                                  input_dtypes);
      auto req = LlmEngineRequestBuilder::BuildLlmReq(k, seq_len_list[k]);
      std::vector<Tensor> outputs;
      EXPECT_EQ(llm_engine.RunPrompt(req, inputs, outputs), ge::SUCCESS);
    });
  }
  for (auto &th : threads) {
    th.join();
  }
}

TEST_F(LLMEngineTest, RunPrompt_MultiBatch_ManualBatching) {
  auto bs = 2;
  auto seq_len = -1;
  std::vector<std::vector<int64_t>>
      input_shapes{{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  std::vector<DataType> input_dtypes{DT_INT32, DT_INT32, DT_FLOAT, DT_INT32, DT_BOOL, DT_INT32};

  LlmEngineOptionBuilder builder;
  auto options = builder.InputShapes(input_shapes)
      .InputDataTypes(input_dtypes)
      .InputBatchDimIndices({0, 1, 0, 0, -1, 0})
      .BatchMode("manual").Role(llm::RoleType::PROMPT).Build();
  llm::LLMEngine llm_engine(1);
  ASSERT_EQ(llm_engine.LLMEngineInitializeV2(builder.GetModelTypeToModelBufferDatas(), options), SUCCESS);

  seq_len = 200;
  input_shapes = {{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  auto inputs = LlmEngineRequestBuilder::BuildInputTensors(input_shapes, input_dtypes);
  auto llm_reqs = LlmEngineRequestBuilder::BuildLlmReqs({1, 2}, {100, 200});
  std::vector<ge::Tensor> outputs;
  EXPECT_EQ(llm_engine.RunPrompt(llm_reqs, inputs, outputs), ge::SUCCESS);
}

TEST_F(LLMEngineTest, RunPrompt_MultiBatch_ManualBatching_DynamicBatch) {
  auto bs = -1;
  auto seq_len = -1;
  std::vector<std::vector<int64_t>>
      input_shapes{{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  std::vector<DataType> input_dtypes{DT_INT32, DT_INT32, DT_FLOAT, DT_INT32, DT_BOOL, DT_INT32};

  LlmEngineOptionBuilder builder;
  auto options = builder.InputShapes(input_shapes)
      .InputDataTypes(input_dtypes)
      .InputBatchDimIndices({0, 1, 0, 0, -1, 0})
      .BatchMode("manual").Role(llm::RoleType::PROMPT).Build();
  llm::LLMEngine llm_engine(1);
  ASSERT_EQ(llm_engine.LLMEngineInitializeV2(builder.GetModelTypeToModelBufferDatas(), options), SUCCESS);

  bs = 2;
  seq_len = 200;
  input_shapes = {{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  auto inputs = LlmEngineRequestBuilder::BuildInputTensors(input_shapes, input_dtypes);
  auto llm_reqs = LlmEngineRequestBuilder::BuildLlmReqs({1, 2}, {100, 200});
  std::vector<ge::Tensor> outputs;
  EXPECT_EQ(llm_engine.RunPrompt(llm_reqs, inputs, outputs), ge::SUCCESS);
}

TEST_F(LLMEngineTest, RunPrompt_Check_Dtype) {
  auto bs = -1;
  auto seq_len = -1;
  std::vector<std::vector<int64_t>> input_shapes{
      {bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  std::vector<DataType> input_dtypes{DT_INT32, DT_INT32, DT_FLOAT, DT_INT32, DT_BOOL, DT_INT32};

  LlmEngineOptionBuilder builder;
  auto options = builder.InputShapes(input_shapes)
                     .InputDataTypes(input_dtypes)
                     .InputBatchDimIndices({0, 1, 0, 0, -1, 0})
                     .BatchMode("manual")
                     .Role(llm::RoleType::PROMPT)
                     .Build();
  llm::LLMEngine llm_engine(1);
  ASSERT_EQ(llm_engine.LLMEngineInitializeV2(builder.GetModelTypeToModelBufferDatas(), options), SUCCESS);

  bs = 2;
  seq_len = 200;
  input_shapes = {{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  input_dtypes = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_INT32, DT_BOOL, DT_INT32};
  auto inputs = LlmEngineRequestBuilder::BuildInputTensors(input_shapes, input_dtypes);
  auto llm_reqs = LlmEngineRequestBuilder::BuildLlmReqs({1, 2}, {100, 200});
  std::vector<ge::Tensor> outputs;
  EXPECT_EQ(llm_engine.RunPrompt(llm_reqs, inputs, outputs), ge::FAILED);
}

TEST_F(LLMEngineTest, InitializeDecoderWithFlowModelOmSuccessTest) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;

  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\", "
      "\"0:0:1:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000},{\"ip\":176163329,\"port\":6000}]}";
  const uint32_t kv_size = 2;
  std::string ref_shapes;
  std::string ref_dtype;
  for (uint32_t i = 0U; i < kv_size; i++) {
    if (i < kv_size - 1U) {
      ref_shapes.append("8192,8192;");
      ref_dtype.append("1;");
    } else {
      ref_shapes.append("8192,8192");
      ref_dtype.append("1");
    }
  }
  char_t numa_config_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path);
  char_t om_path[4096];
  (void)mmRealPath("../tests/st/st_run_data/origin_model/flow_model.om", om_path, 4096);

  std::string om_path_str;
  om_path_str.append(om_path);
  std::map<ge::AscendString, ge::AscendString> llm_options = {
      {"ge.exec.deviceId", "0"},
      {"ge.socVersion", "Ascend910B1"},
      {"ge.graphRunMode", "0"},
      {llm::LLM_OPTION_ROLE, "Decoder"},
      {llm::LLM_OPTION_LOAD_TYPE_FLOWMODEL, "1"},
      {llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path.c_str()},
      {"ge.distributed_cluster_build", "1"},
      {"RESOURCE_CONFIG_PATH", numa_config_path},
      {llm::LLM_OPTION_INPUT_WAIT_TIME, "1"}
  };
  std::map<ge::AscendString, ge::AscendString> llm_model_options = {
      {llm::LLM_OPTION_LOAD_TYPE_FLOWMODEL, "1"},
      {llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"},
      {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"},
      {llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;0;0"},
      {llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, ref_shapes.c_str()},
      {llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, ref_dtype.c_str()},
      {llm::LLM_OPTION_OUTPUT_NUM, "1"},
      {llm::LLM_OPTION_OM_CACHE_PATH, om_path_str.c_str()},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_OM_CACHE_PATH, om_path_str.c_str()},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_SHAPES, "2,8192;1,2,1"},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_DTYPES, "0;0"},
      {llm::LLM_OPTION_POSTPROCESS_OUTPUT_NUM, "1"},
  };

  ModelBufferData model_buffer_data;
  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> model_type_to_model_buffer_datas {
      {llm::LLM_MODEL_TYPE_INFERENCE, {}},
      {llm::LLM_MODEL_TYPE_POSTPROCESS, {}},
  };
  uint64_t model_id = 0UL;
  std::vector<ge::ModelBufferData> model_buffer_datas;
  EXPECT_EQ(decoder_engine.AddLLMModel(model_type_to_model_buffer_datas,
                                       llm_model_options, model_id),
            ge::SUCCESS);
  EXPECT_EQ(decoder_engine.AddLLMModel(model_type_to_model_buffer_datas,
                                       llm_model_options, model_id),
            ge::SUCCESS);

  GEEVENT("model_buffer_datas size:%zu", model_buffer_datas.size());
  EXPECT_EQ(decoder_engine.LLMEngineInitializeV2({}, llm_options), ge::SUCCESS);

  // 构建 LLMReq 和输入数据
  llm::LLMReq req;
  req.SetReqId(1);
  req.SetPromptLength(4096);
  req.SetPromptClusterId(prompt_cluster_id);
  req.SetDecoderClusterId(decoder_cluster_id);

  // 输入tensor shape 适配
  ge::Tensor input_tensor;
  ge::Tensor pp_input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {1, 8192, 8192}, 1*8192 * 8192);
  llm::LLMUtils::BuildInput(pp_input_tensor, {1, 2, 1}, 2);
  auto str_test = llm::LLMUtils::DimsToStr(input_tensor.GetTensorDesc().GetShape().GetDims());
  GELOGD("input_tensor:%s.", str_test.c_str());
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor, pp_input_tensor};
  std::vector<ge::Tensor> result_tensor;
  std::vector<ge::Tensor> outputs;
  GELOGI("before rundecoder");

  // 输入tensor shape 不适配
  EXPECT_EQ(decoder_engine.RunDecoder(req, inputs, outputs), ge::SUCCESS);
  GELOGI("after first rundecoder");
  // 测试可重入性质，直接返回刚刚的执行结果
  EXPECT_EQ(decoder_engine.RunDecoder(req, inputs, outputs), ge::SUCCESS);
  GELOGI("after second rundecoder");
  llm::GeApi::instance_.reset(new GeApiStub());
  EXPECT_EQ(decoder_engine.LLMReqComplete(req), ge::SUCCESS);
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
}
TEST_F(LLMEngineTest, DecoderInputFusionTest) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  char_t numa_config_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path);
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  GELOGI("numa_config_path:%s", numa_config_path);
  // 构建选项参数
  const uint32_t kv_size = 2;
  std::string ref_shapes;
  std::string ref_dtype;
  for (uint32_t i = 0U; i < kv_size; i++) {
    if (i < kv_size - 1U) {
      ref_shapes.append("8192,8192;");
      ref_dtype.append("1;");
    } else {
      ref_shapes.append("8192,8192");
      ref_dtype.append("1");
    }
  }
  std::map<ge::AscendString, ge::AscendString> llm_options = {
      {"ge.exec.deviceId", "0"},
      {"ge.socVersion", "Ascend910B1"},
      {"ge.graphRunMode", "0"},
      {llm::LLM_OPTION_ROLE, "Decoder"},
      {llm::LLM_OPTION_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path.c_str()},
      {llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"},
      {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"},
      {llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, ref_shapes.c_str()},
      {llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, ref_dtype.c_str()},
      {llm::LLM_OPTION_OUTPUT_NUM, "1"},
      {"ge.distributed_cluster_build", "1"},
      {"RESOURCE_CONFIG_PATH", numa_config_path},
      {llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;0;0"},
      {llm::LLM_OPTION_INPUT_WAIT_TIME, "1"},
      {llm::LLM_OPTION_PROCESS_REQUEST_WAIT_TIME, "1000"},
      {llm::LLM_OPTION_SYNC_KV_CACHE_WAIT_TIME, "20"},
      {llm::LLM_OPTION_NN_EXECUTE_WAIT_TIME, "100"},
      {llm::LLM_OPTION_BATCH_MODE, llm::LLM_BATCH_MODE_MANUAL},
      {llm::LLM_OPTION_ENABLE_NN_INPUT_FUSION, "1"},
      {llm::LLM_OPTION_ENABLE_BUF_CFG, "1"},
      {llm::LLM_OPTION_MAX_PROMPT_LEN, "4096"}};
  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);
  llm::LLMEngine decoder_engine(decoder_cluster_id);
  uint64_t model_id;
  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> model_type_to_model_buffer_datas;
  model_type_to_model_buffer_datas[llm::LLM_MODEL_TYPE_INFERENCE].emplace_back(model_buffer_data);
  decoder_engine.AddLLMModel(model_type_to_model_buffer_datas, llm_options, model_id);
  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> empty_model;
  EXPECT_EQ(decoder_engine.LLMEngineInitializeV2(empty_model, llm_options), ge::SUCCESS);

  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {2, 8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> outputs;
  llm::LLMReq req0{};
  req0.SetReqId(0);
  req0.SetPromptLength(7);
  req0.SetPromptClusterId(prompt_cluster_id);
  req0.SetDecoderClusterId(decoder_cluster_id);
  req0.SetSequenceLen(7);
  llm::LLMReq req1 = req0;
  req1.SetReqId(1);
  EXPECT_EQ(decoder_engine.PullKv(req0), SUCCESS);
  EXPECT_EQ(decoder_engine.MergeKv(req0.GetReqId(), 0), SUCCESS);
  EXPECT_EQ(decoder_engine.PullKv(req1), SUCCESS);
  EXPECT_EQ(decoder_engine.MergeKv(req1.GetReqId(), 1), SUCCESS);
  std::vector<llm::LLMReq> reqs;
  req0.SetSequenceLen(req0.GetSequenceLen() + 1);
  req1.SetSequenceLen(req1.GetSequenceLen() + 1);
  reqs = {req0, req1};
  EXPECT_EQ(decoder_engine.RunDecoder(reqs, inputs, outputs), SUCCESS);
  EXPECT_EQ(decoder_engine.LLMReqComplete(req0), ge::SUCCESS);
  EXPECT_EQ(decoder_engine.LLMReqComplete(req1), ge::SUCCESS);
  // 保证资源得到释放
  EXPECT_EQ(decoder_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

TEST_F(LLMEngineTest, PromptInputFusionTest) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  uint64_t prompt_cluster_id = 0U;
  uint64_t decoder_cluster_id = 1U;
  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMEngine 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  char_t numa_config_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path);
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  GELOGI("numa_config_path:%s", numa_config_path);
  // 构建选项参数
  const uint32_t kv_size = 2;
  std::string ref_shapes;
  std::string ref_dtype;
  for (uint32_t i = 0U; i < kv_size; i++) {
    if (i < kv_size - 1U) {
      ref_shapes.append("8192,8192;");
      ref_dtype.append("1;");
    } else {
      ref_shapes.append("8192,8192");
      ref_dtype.append("1");
    }
  }
  std::map<ge::AscendString, ge::AscendString> llm_options = {
      {"ge.exec.deviceId", "0"},
      {"ge.socVersion", "Ascend910B1"},
      {"ge.graphRunMode", "0"},
      {llm::LLM_OPTION_ROLE, "Prompt"},
      {llm::LLM_OPTION_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path.c_str()},
      {llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"},
      {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"},
      {llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, ref_shapes.c_str()},
      {llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, ref_dtype.c_str()},
      {llm::LLM_OPTION_OUTPUT_NUM, "1"},
      {"ge.distributed_cluster_build", "1"},
      {"RESOURCE_CONFIG_PATH", numa_config_path},
      {llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;0;0"},
      {llm::LLM_OPTION_INPUT_WAIT_TIME, "1"},
      {llm::LLM_OPTION_PROCESS_REQUEST_WAIT_TIME, "1000"},
      {llm::LLM_OPTION_SYNC_KV_CACHE_WAIT_TIME, "20"},
      {llm::LLM_OPTION_NN_EXECUTE_WAIT_TIME, "100"},
      {llm::LLM_OPTION_ENABLE_BUF_CFG, "1"},
      {llm::LLM_OPTION_BATCH_MODE, llm::LLM_BATCH_MODE_MANUAL},
      {llm::LLM_OPTION_ENABLE_NN_INPUT_FUSION, "1"}};

  // 初始化之前设置
  ModelBufferData model_buffer_data;
  FlowModelPtr flow_model = nullptr;
  FlowModelHelper flow_model_helper;

  char_t om_path[4096];
  (void)realpath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path);
  EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
  FlowModelOmSaver flow_saver(flow_model);
  EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  std::vector<ge::ModelBufferData> model_buffer_datas;
  model_buffer_datas.emplace_back(model_buffer_data);
  llm::LLMEngine prompt_engine(prompt_cluster_id);
  uint64_t model_id;
  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> model_type_to_model_buffer_datas;
  model_type_to_model_buffer_datas[llm::LLM_MODEL_TYPE_INFERENCE].emplace_back(model_buffer_data);
  prompt_engine.AddLLMModel(model_type_to_model_buffer_datas, llm_options, model_id);
  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> empty_model;
  EXPECT_EQ(prompt_engine.LLMEngineInitializeV2(empty_model, llm_options), ge::SUCCESS);

  ge::Tensor input_tensor;
  llm::LLMUtils::BuildInput(input_tensor, {2, 8192, 8192}, 8192 * 8192);
  std::vector<ge::Tensor> inputs{input_tensor, input_tensor, input_tensor, input_tensor};
  std::vector<ge::Tensor> outputs;
  llm::LLMReq req0{};
  req0.SetReqId(0);
  req0.SetPromptLength(7);
  req0.SetPromptClusterId(prompt_cluster_id);
  req0.SetDecoderClusterId(decoder_cluster_id);
  req0.SetSequenceLen(7);
  llm::LLMReq req1 = req0;
  req1.SetReqId(1);
  std::vector<llm::LLMReq> reqs;
  req0.SetSequenceLen(req0.GetSequenceLen() + 1);
  req1.SetSequenceLen(req1.GetSequenceLen() + 1);
  reqs = {req0, req1};
  EXPECT_EQ(prompt_engine.RunPrompt(reqs, inputs, outputs), SUCCESS);
  EXPECT_EQ(prompt_engine.LLMReqComplete(req0), ge::SUCCESS);
  EXPECT_EQ(prompt_engine.LLMReqComplete(req1), ge::SUCCESS);
  // 保证资源得到释放
  EXPECT_EQ(prompt_engine.LLMEngineFinalize(), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}
}  // namespace ge

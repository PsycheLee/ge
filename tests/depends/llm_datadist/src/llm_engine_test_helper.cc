/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "llm_engine_test_helper.h"
#include "llm_test_helper.h"

namespace ge {
namespace {
std::set<int64_t> g_sessions;
std::mutex g_session_mu_;
}  // namespace

void LlmEngineOptionBuilder::SetModelIoOptions() {
  std::vector<std::string> input_shape_strs;
  input_shape_strs.reserve(input_shapes_.size());
  for (const auto &input_shape : input_shapes_) {
    input_shape_strs.emplace_back(StringUtils::Join(input_shape.cbegin(), input_shape.cend(), ","));
  }
  const auto input_shapes_option_val = StringUtils::Join(input_shape_strs.cbegin(), input_shape_strs.cend(), ";");
  llm_options_[llm::LLM_OPTION_MODEL_INPUTS_SHAPES] = input_shapes_option_val.c_str();
  const auto input_types_option_val = StringUtils::Join(input_dtypes_.cbegin(), input_dtypes_.cend(), ";");
  llm_options_[llm::LLM_OPTION_MODEL_INPUTS_DTYPES] = input_types_option_val.c_str();

  if (!batch_dim_indices_.empty()) {
    const auto option_val = StringUtils::Join(batch_dim_indices_.cbegin(), batch_dim_indices_.cend(), ";");
    llm_options_[llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX] = option_val.c_str();
  }
  llm_options_.emplace(llm::LLM_OPTION_OUTPUT_NUM, "1");
}
void LlmEngineOptionBuilder::SetPostProcessOptions() {
  if (enable_post_process_) {
    llm_options_.emplace(llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_SHAPES, "2,8192;2,1");
    llm_options_.emplace(llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_DTYPES, "0;0");
    llm_options_.emplace(llm::LLM_OPTION_POSTPROCESS_MODEL_OM_CACHE_PATH, "./");
    llm_options_.emplace(llm::LLM_OPTION_POSTPROCESS_OUTPUT_NUM, "3");
  }
}
void LlmEngineOptionBuilder::SetPipelineOptions() {
  if (num_stages_ > 1) {
    std::vector<std::string> kv_count_list(num_stages_, "1");
    const auto &kv_counts = StringUtils::Join(kv_count_list.cbegin(), kv_count_list.cend(), ";");
    llm_options_.emplace(llm::LLM_OPTION_KV_CACHE_COUNTS, kv_counts.c_str());
  }

  if (!enable_pipeline_execution_) {
    llm_options_[llm::LLM_OPTION_PIPELINE_EXECUTION] = "disable";
  }
}
void LlmEngineOptionBuilder::SetKvCacheOptions() {
  const uint32_t kv_size = num_stages_;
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
  llm_options_[llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES] = ref_shapes.c_str();
  llm_options_[llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES] = ref_dtype.c_str();
}

void LlmEngineOptionBuilder::SetDeployInfoOptions() {
  std::vector<std::string> logic_device_id_list;
  std::vector<std::string> listen_ip_info_list;
  for (int32_t i = 0; i < num_stages_; ++i) {
    logic_device_id_list.emplace_back(std::string("\"0:") + std::to_string(i) + ":" + "0:0\"");
    logic_device_id_list.emplace_back(std::string("\"0:") + std::to_string(i) + ":" + "1:0\"");
    listen_ip_info_list.emplace_back(R"({"ip":176163329,"port":6000})");
    listen_ip_info_list.emplace_back(R"({"ip":176163330,"port":6000})");
  }
  const auto &logic_device_ids = StringUtils::Join(logic_device_id_list.cbegin(), logic_device_id_list.cend(), ",");
  const auto &listen_ip_infos = StringUtils::Join(listen_ip_info_list.cbegin(), listen_ip_info_list.cend(), ",");
  std::string
      deploy_cluster_path = std::string(R"({"cluster_id":0,"logic_device_id":[)") + logic_device_ids + "]";
  deploy_cluster_path += (",\"listen_ip_info\":[" + listen_ip_infos + "]}");
  llm_options_[llm::LLM_OPTION_CLUSTER_INFO] = deploy_cluster_path.c_str();
}

void LlmEngineOptionBuilder::InitModels() {

  FlowModelHelper flow_model_helper;
  char_t om_path[4096];
  (void) realpath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path);
  ModelBufferData model_buffer_data;
  {
    FlowModelPtr flow_model = nullptr;
    EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
    FlowModelOmSaver flow_saver(flow_model);
    EXPECT_EQ(flow_saver.SaveToModelData(model_buffer_data), ge::SUCCESS);
  }
  if (enable_post_process_) {
    model_type_to_model_buffer_datas_[llm::LLM_MODEL_TYPE_POSTPROCESS].emplace_back(model_buffer_data);
  }
  for (int32_t i = 0; i < num_stages_; ++i) {
    {
      FlowModelPtr flow_model = nullptr;
      EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
      auto submodel = flow_model->GetSubmodels().begin()->second;
      submodel->SetModelName(submodel->GetModelName() + "_0");
      ModelBufferData model_buffer_data_0;
      FlowModelOmSaver(flow_model).SaveToModelData(model_buffer_data_0);
      model_type_to_model_buffer_datas_[llm::LLM_MODEL_TYPE_INFERENCE].emplace_back(model_buffer_data_0);
    }
    {
      FlowModelPtr flow_model = nullptr;
      EXPECT_EQ(flow_model_helper.LoadToFlowModel(std::string(om_path), flow_model), ge::SUCCESS);
      auto submodel = flow_model->GetSubmodels().begin()->second;
      submodel->SetModelName(submodel->GetModelName() + "_1");
      ModelBufferData model_buffer_data_0;
      FlowModelOmSaver(flow_model).SaveToModelData(model_buffer_data_0);
      model_type_to_model_buffer_datas_[llm::LLM_MODEL_TYPE_INFERENCE].emplace_back(model_buffer_data_0);
    }
  }
}

std::map<ge::AscendString, ge::AscendString> &LlmEngineOptionBuilder::Build() {
  std::vector<std::string> om_cache_path_list(num_stages_ * 2, "./");
  const auto &om_cache_paths = StringUtils::Join(om_cache_path_list.cbegin(), om_cache_path_list.cend(), ";");
  std::string hcom_cluster_config =
      R"({"comm_group":[{"group_name": "tp_group_0", "group_rank_list" : "[0, 1]"}, {"group_name": "tp_group_1", "group_rank_list" : "[2, 3]"}], "rank_table": "rank_table"})";
  char_t numa_config_path[4096];
  (void) realpath("../tests/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path);
  // 构建选项参数
  llm_options_ = {
      {"ge.socVersion", "Ascend910B1"},
      {"ge.graphRunMode", "0"},
      {llm::LLM_OPTION_ROLE, role_.c_str()},
      {llm::LLM_OPTION_OM_CACHE_PATH, om_cache_paths.c_str()},
      {"ge.distributed_cluster_build", "1"},
      {"RESOURCE_CONFIG_PATH", numa_config_path},
      {llm::LLM_OPTION_INPUT_WAIT_TIME, "1"},
      {llm::LLM_OPTION_PROCESS_REQUEST_WAIT_TIME, "1000"},
      {llm::LLM_OPTION_SYNC_KV_CACHE_WAIT_TIME, "20"},
      {llm::LLM_OPTION_NN_EXECUTE_WAIT_TIME, "100"},
      {llm::LLM_OPTION_ENABLE_BUF_CFG, "1"},
      {llm::LLM_OPTION_HCOM_CLUSTER_CONFIG, hcom_cluster_config.c_str()},
  };

  if (!batch_model_.empty()) {
    llm_options_.emplace(llm::LLM_OPTION_BATCH_MODE, batch_model_.c_str());
  }
  if (role_ == "Decoder" && batch_dim_indices_.empty()) {
    batch_dim_indices_ = default_batch_dim_indices_;
  }

  SetDeployInfoOptions();
  SetKvCacheOptions();
  SetModelIoOptions();
  SetPostProcessOptions();
  SetPipelineOptions();

  InitModels();
  return llm_options_;
}
const vector<std::vector<int64_t>> &LlmEngineOptionBuilder::GetInputShapes() const {
  return input_shapes_;
}

const vector<DataType> &LlmEngineOptionBuilder::GetInputDtypes() const {
  return input_dtypes_;
}

LlmEngineOptionBuilder &LlmEngineOptionBuilder::Role(llm::RoleType role_type) {
  role_ = role_type == llm::RoleType::PROMPT ? "Prompt" : "Decoder";
  return *this;
}

LlmEngineOptionBuilder &LlmEngineOptionBuilder::BatchMode(const string &batch_mode) {
  batch_model_ = batch_mode;
  return *this;
}

LlmEngineOptionBuilder &LlmEngineOptionBuilder::PipelineExecution(bool enabled) {
  enable_pipeline_execution_ = enabled;
  return *this;
}

LlmEngineOptionBuilder &LlmEngineOptionBuilder::PostProcess(bool enabled) {
  enable_post_process_ = enabled;
  return *this;
}

LlmEngineOptionBuilder &LlmEngineOptionBuilder::NumStages(int32_t num_stages) {
  num_stages_ = num_stages;
  return *this;
}

LlmEngineOptionBuilder &LlmEngineOptionBuilder::InputShapes(const vector<std::vector<int64_t>> &input_shapes) {
  input_shapes_ = input_shapes;
  return *this;
}

LlmEngineOptionBuilder &LlmEngineOptionBuilder::InputDataTypes(const vector<DataType> &input_dtypes) {
  input_dtypes_ = input_dtypes;
  return *this;
}

LlmEngineOptionBuilder &LlmEngineOptionBuilder::InputBatchDimIndices(const vector<int64_t> &batch_dim_indices) {
  batch_dim_indices_ = batch_dim_indices;
  return *this;
}

const std::map<ge::AscendString, std::vector<ge::ModelBufferData>> &LlmEngineOptionBuilder::GetModelTypeToModelBufferDatas() const {
  return model_type_to_model_buffer_datas_;
}

ge::Status DefaultGeApiStub::Initialize(const map<ge::AscendString, ge::AscendString> &options) {
  GELOGI("Stub Initialize");
  g_sessions.clear();
  g_sessions.emplace(session_id_);
  return ge::SUCCESS;
}

ge::Status DefaultGeApiStub::Finalize() {
  GELOGI("Stub Finalize");
  g_sessions.erase(session_id_);
  return ge::SUCCESS;
}

ge::Status DefaultGeApiStub::AddGraph(uint32_t graph_id,
                                      const Graph &graph,
                                      const map<ge::AscendString, ge::AscendString> &options) {
  GELOGI("Stub AddGraph");
  return ge::SUCCESS;
}

ge::Status DefaultGeApiStub::BuildGraph(uint32_t graph_id, const vector<ge::Tensor> &inputs) {
  GELOGI("Stub BuildGraph");
  return ge::SUCCESS;
}

ge::Status DefaultGeApiStub::FeedDataFlowGraph(uint32_t graph_id,
                                               const vector<uint32_t> &indices,
                                               const vector<ge::Tensor> &inputs,
                                               const DataFlowInfo &info,
                                               int32_t timeout) {
  GEEVENT("Stub FeedDataFlowGraph, indices = %s", ge::ToString(indices).c_str());
  if (inputs.size() != indices.size()) {
    GELOGE(FAILED, "num_inputs (%zu) mismatches that of indices (%zu)", inputs.size(), indices.size());
    return ge::FAILED;
  }
  if (indices[0] == UINT32_MAX) {
    return ge::FAILED;
  }
  GELOGI("Stub FeedDataFlowGraph");
  return ge::SUCCESS;
}

ge::Status DefaultGeApiStub::FeedRawData(uint32_t graph_id, const uint32_t &index, const std::vector<ge::Tensor> &inputs,
                                         const ge::DataFlowInfo &info, int32_t timeout) {
  GELOGI("Stub FeedRawData");
  return ge::SUCCESS;
}

ge::Status DefaultGeApiStub::FetchDataFlowGraph(uint32_t graph_id,
                                                const vector<uint32_t> &indexes,
                                                vector<ge::Tensor> &outputs,
                                                DataFlowInfo &info,
                                                int32_t timeout) {
  if (indexes.empty()) {
    return ge::SUCCESS;
  }
  if (indexes[0] == UINT32_MAX) {
    return ge::FAILED;
  }
  for (size_t i = 0; i < indexes.size(); i++) {
    ge::Tensor output_tensor;
    llm::LLMTestUtils::BuildInput(output_tensor, {2, 8192}, 2 * 8192);
    outputs.push_back(output_tensor);
  }
  GELOGI("Stub FetchDataFlowGraph");
  return ge::SUCCESS;
}

ge::Status DefaultGeApiStub::RunGraph(uint32_t graph_id, const vector<ge::Tensor> &inputs, vector<ge::Tensor> &outputs) {
  GELOGI("Stub RunGraph");
  ge::Tensor output_tensor;
  llm::LLMTestUtils::BuildInput(output_tensor, {8192, 8192}, 8192 * 8192);
  outputs.push_back(output_tensor);
  return ge::SUCCESS;
}

ge::CompiledGraphSummaryPtr DefaultGeApiStub::GetCompiledGraphSummary(uint32_t graph_id) {
  GELOGI("Stub RunGraph");
  ge::CompiledGraphSummaryPtr summary = nullptr;
  return summary;
}

ge::Status DefaultGeApiStub::RunGraphDistribute(uint32_t graph_id,
                                                const map<int32_t, std::vector<ge::Tensor>> &device_to_inputs,
                                                map<int32_t, std::vector<ge::Tensor>> &device_to_outputs) {
  ge::Tensor output_tensor;
  llm::LLMTestUtils::BuildInput(output_tensor, {8192, 8192}, 8192 * 8192);
  device_to_outputs[-1].push_back(output_tensor);
  return ge::SUCCESS;
}

ge::Status DefaultGeApiStub::LoadGraph(const uint32_t graph_id,
                                       const map<ge::AscendString, ge::AscendString> &options,
                                       const string &om_file_path) {
  return ge::SUCCESS;
}

std::unique_ptr<llm::GeApi> DefaultGeApiStub::NewSession(const map<ge::AscendString, ge::AscendString> &options) {
  auto session_id = ++session_id_gen_;
  return MakeUnique<DefaultGeApiStub>(session_id);
}

DefaultGeApiStub::DefaultGeApiStub(int64_t session_id) : session_id_(session_id) {
  std::lock_guard<std::mutex> lk(g_session_mu_);
  g_sessions.emplace(session_id);
}

DefaultGeApiStub::~DefaultGeApiStub() {
//  std::lock_guard<std::mutex> lk(g_session_mu_);
//  g_sessions.erase(session_id_);
}

void DefaultGeApiStub::DestroySession() {
  std::lock_guard<std::mutex> lk(g_session_mu_);
  g_sessions.erase(session_id_);
  GeApi::DestroySession();
}

size_t DefaultGeApiStub::NumSessions() const {
  std::lock_guard<std::mutex> lk(g_session_mu_);
  return g_sessions.size();
}
}  // namespace ge

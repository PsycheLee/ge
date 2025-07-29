/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "prompt_manager.h"

#include <utility>
#include "ge/ge_api.h"
#include "ge/ge_api_types.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/tensor_adapter.h"
#include "graph/utils/type_utils.h"
#include "dflow/inc/data_flow/model/flow_model.h"
#include "common/helper/model_helper.h"
#include "common/llm_ge_api.h"
#include "common/llm_notification.h"
#include "common/checker.h"

namespace llm {
namespace {
constexpr uint32_t kDefaultGraphId = 0U;
constexpr size_t kExceptNnOutputTypeNum = 2UL;
constexpr const char kNnFlowDataPrefix[] = "NnFlowData_";
constexpr const char kReqFlowDataPrefix[] = "ReqFlowData_";
constexpr const char kCleanFlowDataPrefix[] = "CleanFlowData_";
constexpr const char kUnlinkFlowDataPrefix[] = "UnlinkFlowData_";
void SetFunctionPpInitParam(const FlowGraphManager &flow_graph_manager, const int32_t device_id,
                            const int64_t cluster_id, const PromptFlowFuncsInfo &prompt_flow_funcs_info,
                            ge::dflow::FunctionPp &pp) {
  const auto &nn_model_io_infos = flow_graph_manager.GetNnModelIoInfos();
  std::vector<std::vector<int64_t>> all_model_data_shapes;
  std::vector<ge::DataType> all_model_data_types;
  std::vector<ge::AscendString> depend_keys;
  std::vector<int64_t> kv_sizes;
  std::vector<bool> enable_input_fusions(nn_model_io_infos.size());
  for (size_t i = 0; i < nn_model_io_infos.size(); i++) {
    const auto &nn_model_io_info = nn_model_io_infos[i];
    all_model_data_shapes.emplace_back(nn_model_io_info.GetInputsRefDataShape()[0UL]);
    all_model_data_types.emplace_back(nn_model_io_info.GetInputsRefDataDtypes()[0UL]);
    const std::string &modelpp_depend_key =
        llm::LLMUtils::AddModelPpClosure(flow_graph_manager, i, device_id, cluster_id, pp);
    depend_keys.emplace_back(modelpp_depend_key.c_str());
    kv_sizes.emplace_back(nn_model_io_info.GetInputRefDataNum(prompt_flow_funcs_info.pipeline_stage_ids[i]));
    enable_input_fusions[i] = nn_model_io_info.EnableInputFusion();
  }
  std::vector<std::vector<int64_t>> all_nn_output_indices;
  for (const auto &nn_execute_indices : prompt_flow_funcs_info.nn_execute_output_indices) {
    all_nn_output_indices.emplace_back(nn_execute_indices.begin(), nn_execute_indices.end());
  }
  std::vector<std::vector<int64_t>> all_check_nn_output_indices;
  for (const auto &check_nn_output_indices : prompt_flow_funcs_info.check_nn_func_outputs_indices) {
    all_check_nn_output_indices.emplace_back(check_nn_output_indices.begin(), check_nn_output_indices.end());
  }
  const std::vector<int64_t> clean_output_indices(prompt_flow_funcs_info.clean_func_outputs_indices.begin(),
                                                  prompt_flow_funcs_info.clean_func_outputs_indices.end());
  const std::vector<int64_t> unlink_output_indices(prompt_flow_funcs_info.unlink_func_outputs_indices.begin(),
                                                   prompt_flow_funcs_info.unlink_func_outputs_indices.end());
  const auto &ip_and_port = flow_graph_manager.GetListenIpsInfo()[device_id];
  pp.SetInitParam("depend_key", depend_keys);
  pp.SetInitParam("nn_need_set_output", prompt_flow_funcs_info.need_outputs);
  pp.SetInitParam("kv_in_data_shape", all_model_data_shapes);
  pp.SetInitParam("kv_in_data_type", all_model_data_types);
  pp.SetInitParam("kv_size", kv_sizes);
  pp.SetInitParam("nn_output_indices", all_nn_output_indices);
  pp.SetInitParam("check_nn_output_indices", all_check_nn_output_indices);
  pp.SetInitParam("clean_func_output_indices", clean_output_indices);
  pp.SetInitParam("unlink_func_output_indices", unlink_output_indices);
  pp.SetInitParam("ip", ip_and_port.first);
  pp.SetInitParam("port", ip_and_port.second);
  pp.SetInitParam("cluster_id", cluster_id);
  pp.SetInitParam("device_index", static_cast<int64_t>(device_id));
  pp.SetInitParam("enable_input_fusion", enable_input_fusions);
}

}  // namespace

void PromptFlowGraphIoInfo::PrepareIoIndices(const std::vector<NnModelIoInfo> &nn_model_io_infos,
                                             const PromptFlowGraphIoNum &flow_graph_io_num,
                                             size_t device_num,
                                             const std::vector<std::vector<bool>> &device_need_outputs) {
  nn_inputs_indices_.resize(nn_model_io_infos.size());
  prompt_clean_kv_indices_.resize(flow_graph_io_num.clean_kv_input_num);
  prompt_unlink_input_indices_.resize(flow_graph_io_num.unlink_input_num);
  std::vector<std::vector<uint32_t> *> targets = {};
  for (size_t i = 0U; i < nn_inputs_indices_.size(); i++) {
    nn_inputs_indices_[i].resize(nn_model_io_infos[i].GetInferenceInputNum() + kDefaultInputNum);
    (void)targets.emplace_back(&nn_inputs_indices_[i]);
  }
  (void)targets.insert(targets.end(), {&prompt_clean_kv_indices_, &prompt_unlink_input_indices_});
  LLMUtils::GenerateIndices(targets);
  GELOGI("Prompt nn_inputs_indices_:%s, clean_kv_indices_:%s, unlink_input_indices:%s",
         ToString(nn_inputs_indices_).c_str(), ToString(prompt_clean_kv_indices_).c_str(),
         ToString(prompt_unlink_input_indices_).c_str());

  size_t output_index = 0UL;
  nn_outputs_indices_.resize(nn_model_io_infos.size());
  prefix_result_output_indices_.resize(nn_model_io_infos.size());
  check_nn_output_indices_.resize(nn_model_io_infos.size());
  for (size_t device_id = 0UL; device_id < device_num; device_id++) {
    (void)finished_clean_kv_indices_.emplace_back(output_index++);
    (void)unlink_output_indices_.emplace_back(output_index++);
    for (size_t i = 0U; i < nn_model_io_infos.size(); ++i) {
      (void)check_nn_output_indices_[i].emplace_back(output_index++);
      if (!device_need_outputs[device_id][i]) {
        continue;
      }
      for (size_t j = 0U; j < nn_model_io_infos[i].GetInferenceOutputNum(); ++j) {
        (void)nn_outputs_indices_[i].emplace_back(output_index++);
      }
      for (size_t j = 0U; j < flow_graph_io_num.prefix_result_output_num; ++j) {
        (void)prefix_result_output_indices_[i].emplace_back(output_index++);
      }
    }
  }
  GELOGI("Prompt out clean_kv_indices:%s, unlink_indices:%s, check_nn_indices:%s, nn_indices:%s, prefix_indices:%s",
         ToString(finished_clean_kv_indices_).c_str(), ToString(unlink_output_indices_).c_str(),
         ToString(check_nn_output_indices_).c_str(), ToString(nn_outputs_indices_).c_str(),
         ToString(prefix_result_output_indices_).c_str());
}

size_t PromptFlowGraphIoInfo::NnFlowFuncInputNum(const size_t model_id, const size_t stage_id) const {
  return nn_inputs_indices_per_stages_[model_id][stage_id].size();
}

size_t PromptFlowGraphIoInfo::NonNnFlowFuncInputNum() const {
  return prompt_clean_kv_indices_.size() + prompt_unlink_input_indices_.size();
}

size_t PromptFlowGraphIoInfo::NnFlowFuncOutputNum(const size_t model_id) const {
  return nn_outputs_indices_[model_id].size() + prefix_result_output_indices_[model_id].size();
}

void PromptManager::PrepareIoIndices() {
  PromptFlowGraphIoNum prompt_flow_graph_io_num{};
  const auto device_num = flow_graph_manager_.GetDeployedDeviceNum();
  std::vector<std::vector<bool>> device_need_outputs(device_num);
  for (size_t device_id = 0UL; device_id < device_num; device_id++) {
    std::vector<uint32_t> flow_data_indexes;
    for (size_t i = 0; i < flow_graph_manager_.GetNnModelIoInfos().size(); ++i) {
      const auto num_pipeline_stages = flow_graph_manager_.GetPipelineStageNum(i);
      const auto device_num_per_stage = flow_graph_manager_.GetDeployedDeviceNum() / num_pipeline_stages;
      const auto stage_id = device_id / device_num_per_stage;
      const auto index_in_stage = device_id % device_num_per_stage;
      device_need_outputs[device_id].emplace_back(flow_graph_manager_.NeedOutput(i, stage_id, index_in_stage));
    }
  }
  flow_graph_io_info_.PrepareIoIndices(flow_graph_manager_.GetNnModelIoInfos(), prompt_flow_graph_io_num, device_num,
                                       device_need_outputs);
}

void PromptManager::PrepareFlowDataInfo(std::vector<FlowDataInfo> &flow_data_infos) {
  // prompt flow data info
  auto nn_model_io_infos = flow_graph_manager_.GetNnModelIoInfos();
  // nn flow data info
  for (size_t i = 0U; i < nn_model_io_infos.size(); i++) {
    const auto nn_model_io_info = nn_model_io_infos[i];
    std::vector<uint32_t> input_indices(flow_graph_io_info_.nn_inputs_indices_[i].begin(),
                                        flow_graph_io_info_.nn_inputs_indices_[i].end() - kDefaultInputNum);
    flow_graph_manager_.CreateFlowDataInfo(kNnFlowDataPrefix, input_indices, nn_model_io_info.GetInputsDataShape(),
                                           nn_model_io_info.GetInputsDataDtypes(), flow_data_infos);
    const auto &req_input_indices = flow_graph_io_info_.nn_inputs_indices_[i];
    flow_graph_manager_.CreateFlowDataInfo(kReqFlowDataPrefix,
                                           {req_input_indices[req_input_indices.size() - kDefaultInputNum]},
                                           {}, {}, flow_data_infos);
  }
  flow_graph_manager_.CreateFlowDataInfo(kCleanFlowDataPrefix, flow_graph_io_info_.prompt_clean_kv_indices_, {}, {},
                                         flow_data_infos);
  flow_graph_manager_.CreateFlowDataInfo(kUnlinkFlowDataPrefix, flow_graph_io_info_.prompt_unlink_input_indices_, {},
                                         {}, flow_data_infos);
}

ge::Status PromptManager::BuildUdfFlowFuncs(const std::string &compile_config_file,
                                            PromptFlowFuncsInfo &flow_func_info) {
  size_t nn_input_num = 0UL;
  std::vector<std::vector<uint32_t>> all_nn_func_inputs_indices(model_num_);
  std::vector<std::vector<uint32_t> *> targets;
  for (size_t i = 0; i < model_num_; ++i) {
    all_nn_func_inputs_indices[i].resize(
        flow_graph_io_info_.NnFlowFuncInputNum(i, flow_func_info.pipeline_stage_ids[i]));
    nn_input_num += all_nn_func_inputs_indices[i].size();
    targets.emplace_back(&all_nn_func_inputs_indices[i]);
  }
  std::vector<uint32_t> clean_func_inputs_indices(flow_graph_io_info_.prompt_clean_kv_indices_.size());
  std::vector<uint32_t> unlink_func_inputs_indices(flow_graph_io_info_.prompt_unlink_input_indices_.size());
  targets.insert(targets.end(), {&clean_func_inputs_indices, &unlink_func_inputs_indices});
  LLMUtils::GenerateIndices(targets);
  const size_t flow_node_inputs_num = nn_input_num + flow_graph_io_info_.NonNnFlowFuncInputNum();
  flow_func_info.flow_node_input_num = static_cast<uint32_t>(flow_node_inputs_num);
  targets.clear();
  flow_func_info.flow_node_output_num = flow_func_info.node_finished_clean_outputs_num +
      flow_func_info.unlink_func_outputs_num + model_num_ * flow_func_info.check_nn_func_outputs_num;
  flow_func_info.clean_func_outputs_indices.resize(flow_func_info.node_finished_clean_outputs_num);
  flow_func_info.unlink_func_outputs_indices.resize(flow_func_info.unlink_func_outputs_num);
  targets.insert(targets.end(), {&flow_func_info.clean_func_outputs_indices,
                                 &flow_func_info.unlink_func_outputs_indices});
  flow_func_info.check_nn_func_outputs_indices.resize(model_num_);
  flow_func_info.nn_execute_output_indices.resize(model_num_);
  for (size_t i = 0; i < model_num_; ++i) {
    flow_func_info.check_nn_func_outputs_indices[i].resize(flow_func_info.check_nn_func_outputs_num);
    targets.emplace_back(&flow_func_info.check_nn_func_outputs_indices[i]);
    if (flow_func_info.need_outputs[i]) {
      const auto nn_output_num = flow_graph_io_info_.NnFlowFuncOutputNum(i);
      flow_func_info.nn_execute_output_indices[i].resize(nn_output_num);
      targets.emplace_back(&flow_func_info.nn_execute_output_indices[i]);
      flow_func_info.flow_node_output_num += static_cast<uint32_t>(nn_output_num);
    }
  }
  LLMUtils::GenerateIndices(targets);

  ProcessPointCompileConfig process_point_compile_config = ProcessPointCompileConfig(
      flow_func_info.flow_node_input_num, flow_func_info.flow_node_output_num);
  CreateNnFuncOfCompileConfig(process_point_compile_config, flow_func_info, all_nn_func_inputs_indices);
  process_point_compile_config.AddUdfFuncInfo("_BuiltIn_prompt_kv_data_sync_func", {}, {});
  process_point_compile_config.AddUdfFuncInfo("_BuiltIn_prompt_kv_data_clean_func", clean_func_inputs_indices,
                                              flow_func_info.clean_func_outputs_indices);
  process_point_compile_config.AddUdfFuncInfo("_BuiltIn_prompt_unlink_func", unlink_func_inputs_indices,
                                              flow_func_info.unlink_func_outputs_indices);
  if (flow_graph_manager_.GetEnableBufCfg()) {
    std::set<uint32_t> kv_tensor_sizes;
    GE_CHK_STATUS_RET(flow_graph_manager_.GetKvTensorSizes(kv_tensor_sizes) , "Get kv tensor size failed.");
    process_point_compile_config.ConstructBufCfg(kv_tensor_sizes);
  }
  const auto ret = process_point_compile_config.CreateFuncPpCompileConfig(compile_config_file);
  GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "create func pp compile config failed");
  return ge::SUCCESS;
}

void PromptManager::CreateNnFuncOfCompileConfig(ProcessPointCompileConfig &process_point_compile_config,
                                                PromptFlowFuncsInfo &flow_func_info,
                                                std::vector<std::vector<uint32_t>> &all_nn_func_inputs_indices) const {
  for (size_t i = 0UL; i < model_num_; ++i) {
    std::ostringstream oss;
    if (i == 0UL) {
      oss << "_BuiltIn_prompt_execute_nn_func";
    } else {
      oss << "_BuiltIn_prompt_execute_ssm" << i << "_func";
    }
    std::vector<uint32_t> nn_func_output_indices(flow_func_info.check_nn_func_outputs_indices[i].cbegin(),
                                                 flow_func_info.check_nn_func_outputs_indices[i].cend());
    nn_func_output_indices.insert(nn_func_output_indices.end(), flow_func_info.nn_execute_output_indices[i].cbegin(),
                                  flow_func_info.nn_execute_output_indices[i].cend());
    process_point_compile_config.AddUdfFuncInfo(oss.str(), all_nn_func_inputs_indices[i], nn_func_output_indices);
  }
}

ge::Status PromptManager::PrepareExecuteNodeInfo(const std::vector<FlowDataInfo> &flow_data_infos,
                                                 std::vector<FlowNodeInfo> &flow_node_infos) {
  GELOGI("[PromptManager] CreatePromptFlowNodes begin.");
  const auto device_num = flow_graph_manager_.GetDeployedDeviceNum();
  for (size_t device_id = 0UL; device_id < device_num; device_id++) {
    const std::string &compile_config_file =
        "./invoke_prompt_func_" + std::to_string(cluster_id_) + "_" + to_string(device_id) + ".json";
    PromptFlowFuncsInfo prompt_flow_funcs_info{};
    prompt_flow_funcs_info.pipeline_stage_ids.resize(model_num_, 0UL);
    prompt_flow_funcs_info.need_outputs.resize(model_num_, false);
    std::vector<uint32_t> flow_data_indexes;
    for (size_t i = 0; i < model_num_; ++i) {
      const auto num_pipeline_stages = flow_graph_manager_.GetPipelineStageNum(i);
      const auto device_num_per_stage = flow_graph_manager_.GetDeployedDeviceNum() / num_pipeline_stages;
      const auto stage_id = device_id / device_num_per_stage;
      const auto index_in_stage = device_id % device_num_per_stage;
      prompt_flow_funcs_info.pipeline_stage_ids[i] = stage_id;
      prompt_flow_funcs_info.need_outputs[i] = flow_graph_manager_.NeedOutput(i, stage_id, index_in_stage);
      flow_data_indexes.insert(flow_data_indexes.end(),
                               flow_graph_io_info_.nn_inputs_indices_per_stages_[i][stage_id].cbegin(),
                               flow_graph_io_info_.nn_inputs_indices_per_stages_[i][stage_id].cend());
    }
    flow_data_indexes.insert(flow_data_indexes.cend(), flow_graph_io_info_.prompt_clean_kv_indices_.cbegin(),
                             flow_graph_io_info_.prompt_clean_kv_indices_.cend());
    flow_data_indexes.insert(flow_data_indexes.cend(), flow_graph_io_info_.prompt_unlink_input_indices_.cbegin(),
                             flow_graph_io_info_.prompt_unlink_input_indices_.cend());
    const auto ret = BuildUdfFlowFuncs(compile_config_file, prompt_flow_funcs_info);
    GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "build udf flow funcs failed");
    const std::string flow_node_name = "PromptExecute_" + std::to_string(cluster_id_) + "_" + std::to_string(device_id);
    const auto pp_setter = [device_id, prompt_flow_funcs_info, this](ge::dflow::FunctionPp pp) {
      SetFunctionPpInitParam(flow_graph_manager_, static_cast<int32_t>(device_id), static_cast<int64_t>(cluster_id_),
                             prompt_flow_funcs_info, pp);
      return pp;
    };
    std::vector<uint32_t> dst_indices;
    std::vector<std::string> src_names;
    uint32_t dst_index = 0U;
    for (const auto &index : flow_data_indexes) {
      const auto &flow_data_info = flow_data_infos[index];
      src_names.emplace_back(flow_data_info.name);
      dst_indices.emplace_back(dst_index++);
    }
    const std::vector<uint32_t> src_indices(src_names.size(), 0U); // data 只有一个输出
    flow_node_infos.emplace_back(FlowNodeInfo{
        flow_node_name, prompt_flow_funcs_info.flow_node_input_num, prompt_flow_funcs_info.flow_node_output_num,
        compile_config_file, pp_setter, static_cast<int32_t>(device_id), src_names, src_indices, dst_indices, true});
  }
  return ge::SUCCESS;
}

ge::Status PromptManager::Initialize(
    const std::vector<std::map<ge::AscendString, std::vector<ge::ModelBufferData>>> &model_defines,
    const std::vector<std::map<ge::AscendString, ge::AscendString>> &model_options,
    const std::map<ge::AscendString, ge::AscendString> &options) {
  GEEVENT("[PromptManager] cluster: %lu begin initialize, model_defines size: %zu", cluster_id_, model_defines.size());
  const auto start = std::chrono::steady_clock::now();
  model_num_ = model_defines.size();
  ge::Status ret = LLMUtils::ParserWaitTimeInfo(options, wait_time_info_);
  GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "parser wait time info failed");
  ret = flow_graph_manager_.PrepareFlowGraphInfo(model_defines, model_options, options);
  GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "parser flow graph info failed");
  PrepareIoIndices();
  GE_CHK_STATUS_RET(PrepareIoIndicesForStages(model_options), "prepare IO indices for stages failed");
  std::vector<FlowDataInfo> flow_data_infos;
  PrepareFlowDataInfo(flow_data_infos);
  std::vector<FlowNodeInfo> flow_node_infos;
  ret = PrepareExecuteNodeInfo(flow_data_infos, flow_node_infos);
  GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "prepare execute node failed");
  ret = flow_graph_manager_.ConstructFlowGraph(flow_data_infos, flow_node_infos);
  GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "construct flow graph failed");
  GE_CHK_STATUS_RET(flow_graph_manager_.BuildFlowGraph(options), "build flow graph failed");
  input_shapes_.resize(model_num_);
  input_dtypes_.resize(model_num_);
  batch_sizes_.resize(model_num_, 1);
  inputs_batch_dim_indexs_.resize(model_num_);
  for (size_t i = 0; i < model_num_; ++i) {
    input_shapes_[i] = flow_graph_manager_.GetNnModelIoInfos()[i].GetInputsDataShape();
    input_dtypes_[i] = flow_graph_manager_.GetNnModelIoInfos()[i].GetInputsDataDtypes();
    batch_sizes_[i] = static_cast<int32_t>(flow_graph_manager_.GetNnModelIoInfos()[i].GetBatchSize());
    inputs_batch_dim_indexs_[i] = flow_graph_manager_.GetNnModelIoInfos()[i].GetInputBatchDimIndex();
    GELOGI("input_shapes size: %zu. indices_size: %zu", input_shapes_[i].size(),
           flow_graph_manager_.GetNnModelIoInfos()[i].GetInputBatchDimIndex().size());
  }
  link_manager_.Initialize(flow_graph_io_info_.prompt_unlink_input_indices_, flow_graph_io_info_.unlink_output_indices_,
                           flow_graph_manager_.GetDeployedDeviceNum(), cluster_id_);
  GE_CHK_STATUS_RET(LLMUtils::ParseBatchMode(options, auto_batching_), "[PromptManager] parse batch mode failed.");
  GE_CHK_STATUS_RET(InitializeTaskQueue(options), "Failed to initialize task queue");
  InitModelExecutor();
  InitThread();
  const auto end = std::chrono::steady_clock::now();
  GEEVENT("[PromptManager] cluster:%lu end initialize, cost time:%ld.", cluster_id_,
          std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
  return ge::SUCCESS;
}

ge::Status PromptManager::InitializeTaskQueue(const std::map<ge::AscendString, ge::AscendString> &options) {
  for (size_t i = 0; i < model_num_; ++i) {
    semaphore_.emplace_back(ge::MakeUnique<ge::BlockingQueue<int32_t>>());
    fetch_output_queues_.emplace_back(ge::MakeUnique<ge::BlockingQueue<std::unique_ptr<InferenceTask>>>());
    if (auto_batching_ && (batch_sizes_[i] != 1U)) {
      ModelIoDesc model_io_desc;
      model_io_desc.input_shapes = input_shapes_[i];
      model_io_desc.input_dtypes = input_dtypes_[i];
      model_io_desc.inputs_batch_dim_index = inputs_batch_dim_indexs_[i];
      model_io_desc.batch_size = batch_sizes_[i];
      const auto it = options.find(LLM_OPTION_MODEL_INPUTS_PADDING);
      model_io_desc.input_paddings = it != options.cend() ? it->second.GetString() : "";
      auto task_queue = ge::MakeUnique<BatchingPromptTaskQueue>();
      GE_CHECK_NOTNULL(task_queue);
      GE_CHK_STATUS_RET(task_queue->Initialize(model_io_desc), "Failed to initialize BatchingPromptTaskQueue");
      task_queues_.emplace_back(std::move(task_queue));
      GELOGI("BatchingPromptTaskQueue created successfully");
    } else {
      task_queues_.emplace_back(ge::MakeUnique<PromptTaskQueue>());
      GE_CHECK_NOTNULL(task_queues_.back());
      GELOGI("PromptTaskQueue created successfully");
    }
  }
  return ge::SUCCESS;
}

void PromptManager::InitModelExecutor() {
  prompt_models_.resize(model_num_);
  for (size_t i = 0U; i < model_num_; ++i) {
    auto nn_input_indices = flow_graph_io_info_.nn_inputs_indices_[i];
    prompt_models_[i].SetNnInputIndices(nn_input_indices);
    prompt_models_[i].SetCheckNnOutputIndices(flow_graph_io_info_.check_nn_output_indices_[i]);
    prompt_models_[i].SetNnOutputsIndices(flow_graph_io_info_.nn_outputs_indices_[i]);
    prompt_models_[i].SetPrefixResultOutputIndices(flow_graph_io_info_.prefix_result_output_indices_[i]);
    prompt_models_[i].SetWaitTimeInfo(wait_time_info_);
    prompt_models_[i].SetEnableInputFusionInfo(flow_graph_manager_.GetNnModelIoInfos()[i].EnableInputFusion());
  }
}

void PromptManager::InitThread() {
  prompt_thread_run_flag_.store(true);
  for (size_t i = 0; i < model_num_; ++i) {
    if (flow_graph_manager_.GetPipelineStageNum(i) > 1) {
      prompt_threads_.emplace_back(&PromptManager::LlmPromptInputThreadForMultiStages, this, i);
      prompt_fetch_output_threads_.emplace_back(&PromptManager::LlmPromptOutputThread, this, i);
    } else {
      prompt_threads_.emplace_back(&PromptManager::LlmPromptInputThread, this, i);
    }
  }
}

void PromptManager::StopQueue() {
  prompt_thread_run_flag_.store(false);
  for (auto &task_q : task_queues_) {
    if (task_q != nullptr) {
      task_q->Finalize();
    }
  }
  for (auto &fetch_queue : fetch_output_queues_) {
    fetch_queue->Stop();
  }
}

PromptManager::~PromptManager() {
  Finalize();
}

ge::Status PromptManager::RunPrompt(const LLMReq &req, const std::vector<ge::Tensor> &inputs,
                                    std::vector<ge::Tensor> &outputs, uint64_t model_id) {
  GELOGI("[PromptManager] RunPrompt begin, model id:%lu.", model_id);
  Notification notification;
  ge::Status ret = ge::SUCCESS;
  auto done = [&ret, &notification](ge::Status s) {
    ret = s;
    notification.Notify();
  };
  auto callback = [done, &outputs](ge::Status s, std::vector<ge::Tensor> &ge_outputs) {
    if (s != ge::SUCCESS) {
      done(s);
      return;
    }
    outputs = ge_outputs;
    done(ge::SUCCESS);
  };
  GE_CHK_STATUS_RET(RunPromptAsync(req, inputs, callback, model_id));
  notification.WaitForNotification();
  GELOGI("[PromptManager] RunPrompt end, ret:%d.", ret);
  return ret;
}

ge::Status PromptManager::RunPrompt(const std::vector<LLMReq> &reqs, const std::vector<ge::Tensor> &inputs,
                                    std::vector<ge::Tensor> &outputs, uint64_t model_id) {
  GELOGI("[PromptManager] RunPrompt begin model id:%lu.", model_id);
  Notification notification;
  ge::Status ret = ge::SUCCESS;
  auto callback = [&notification, &ret, &outputs](ge::Status s, std::vector<ge::Tensor> &ge_outputs) -> void {
    outputs = std::move(ge_outputs);
    ret = s;
    notification.Notify();
  };
  GE_CHK_STATUS_RET(RunPromptAsync(reqs, inputs, callback, model_id));
  notification.WaitForNotification();
  GELOGI("[PromptManager] RunPrompt end, ret:%u.", ret);
  return ret;
}

ge::Status PromptManager::RunPromptAsync(const LLMReq &req, const std::vector<ge::Tensor> &inputs,
                                         ge::RunAsyncCallback callback, uint64_t model_id) {
  GE_CHK_BOOL_RET_STATUS(auto_batching_, ge::LLM_PARAM_INVALID, "This API is not supported in manual batching mode");
  GE_CHK_STATUS_RET_NOLOG(CheckInputs(inputs, 1L, model_id));
  GE_CHK_STATUS_RET_NOLOG(CheckPrefix(req));
  auto input_args = RunArgs{req, inputs, callback, std::chrono::steady_clock::now(), model_id};
  GELOGI("Begin to run prompt async, inputs size:%zu, req_id:%lu, prefix_id:%lu, model_id:%lu.",
         inputs.size(), req.GetReqId(), req.GetPrefixId(), model_id);
  ge::Status ret = task_queues_[model_id]->Push(std::move(input_args));
  GEEVENT("[LlmPerf] after enqueue req_id:%lu, prefix_id:%lu, args_q size:%u.",
          req.GetReqId(), req.GetPrefixId(), task_queues_[model_id]->Size());
  GE_CHK_BOOL_RET_STATUS(ret, ge::FAILED, "Fail to push input args, req_id:%lu, cluster:%lu.",
                         req.GetReqId(), cluster_id_);
  GELOGI("Success to run prompt async, req_id:%lu, prefix_id:%lu, cluster:%lu.",
         req.GetReqId(), req.GetPrefixId(), cluster_id_);
  return ge::SUCCESS;
}

ge::Status PromptManager::RunPromptAsync(const std::vector<LLMReq> &reqs, const std::vector<ge::Tensor> &inputs,
                                         ge::RunAsyncCallback callback, uint64_t model_id) {
  GE_CHK_BOOL_RET_STATUS(!auto_batching_, ge::LLM_PARAM_INVALID, "This API is not supported in manual batching mode");
  const auto batch_size = batch_sizes_[model_id];
  GE_CHK_BOOL_RET_STATUS((batch_size == -1) || (reqs.size() <= static_cast<size_t>(batch_size)),
                         ge::LLM_PARAM_INVALID,
                         "Number of reqs (%zu) should <= batch_size (%d)",
                         reqs.size(), batch_size);
  GE_CHK_STATUS_RET_NOLOG(CheckInputs(inputs, static_cast<int64_t>(reqs.size()), model_id));
  std::vector<RunArgs> run_args_list;
  const auto tp_enqueue = std::chrono::steady_clock::now();
  for (const auto &req : reqs) {
    GE_CHK_STATUS_RET_NOLOG(CheckPrefix(req));
    auto input_args = RunArgs{req, inputs, nullptr, tp_enqueue, model_id};
    run_args_list.emplace_back(std::move(input_args));
  }
  run_args_list.front().callback = std::move(callback);

  auto inference_task = ge::MakeUnique<ManualBatchInferenceTask>(std::move(run_args_list), inputs);
  GE_CHECK_NOTNULL(inference_task);
  const auto &request_desc = inference_task->RequestsDesc();
  (void) task_queues_[model_id]->Push(std::move(inference_task));
  GEEVENT("[LlmPerf] after enqueue request: %s, args_q size:%u.", request_desc.c_str(), task_queues_[model_id]->Size());
  GELOGI("Success to run prompt async, requests = %s", request_desc.c_str());
  return ge::SUCCESS;
}

ge::Status PromptManager::CheckInputs(const std::vector<ge::Tensor> &inputs,
                                      const int64_t num_requests,
                                      uint64_t model_id) {
  GE_ASSERT_TRUE(inputs.size() == input_shapes_[model_id].size(),
                 "inputs tensor size != the option of input_shapes, %zu != %zu.", inputs.size(),
                 input_shapes_[model_id].size());
  for (size_t i = 0U; i < inputs.size(); i++) {
    const auto &input = inputs[i];
    auto input_shape = input_shapes_[model_id][i];
    const auto batch_size = batch_sizes_[model_id];
    if (batch_size != 1) {
      GE_ASSERT_TRUE(inputs_batch_dim_indexs_[model_id][i] < static_cast<int64_t>(input_shape.size()),
                     "[PromptManager] batch dim index:%ld is out of range, dim size:%zu",
                     inputs_batch_dim_indexs_[model_id][i], input_shape.size());
      if (inputs_batch_dim_indexs_[model_id][i] != -1) {
        GELOGI("%u batch dim index:%ld", i, inputs_batch_dim_indexs_[model_id][i]);
        UpdateInputShape(batch_size, inputs_batch_dim_indexs_[model_id][i], num_requests, input_shape);
      }
    }
    bool is_equal = llm::LLMUtils::IsTensorDimsValid(input.GetTensorDesc().GetShape().GetDims(), input_shape);
    if (!is_equal) {
      GELOGE(ge::FAILED, "%zu input shape is not equal to the expected. %s != %s, option %s = %s", i,
             LLMUtils::DimsToStr(input.GetTensorDesc().GetShape().GetDims()).c_str(),
             LLMUtils::DimsToStr(input_shape).c_str(),
             LLM_OPTION_MODEL_INPUTS_SHAPES,
             LLMUtils::DimsToStr(input_shapes_[model_id][i]).c_str());
      return ge::FAILED;
    }
    is_equal = (input.GetTensorDesc().GetDataType() == input_dtypes_[model_id][i]);
    if (!is_equal) {
      GELOGE(ge::FAILED, "%zu input dtype is not equal to the %s option given before. %s != %s", i,
             LLM_OPTION_MODEL_INPUTS_DTYPES,
             ge::TypeUtils::DataTypeToSerialString(input.GetTensorDesc().GetDataType()).c_str(),
             ge::TypeUtils::DataTypeToSerialString(input_dtypes_[model_id][i]).c_str());
      return ge::FAILED;
    }
  }
  return ge::SUCCESS;
}

void PromptManager::UpdateInputShape(const int64_t batch_size,
                                     const size_t batch_dim_index,
                                     const int64_t num_requests,
                                     std::vector<int64_t> &input_shape) const {
  if (auto_batching_) {
    if (batch_size > 1) {
      input_shape[batch_dim_index] = 1L;
    }
  } else {
    if (batch_size == -1) {
      input_shape[batch_dim_index] = num_requests;
    }
  }
}

ge::Status PromptManager::CheckPrefix(const LLMReq &llm_req) {
  if ((llm_req.GetReqId() != kInvalidReqId) && (llm_req.GetPrefixId() != kInvalidPrefixId) &&
      (preload_prefix_ids_.find(llm_req.GetPrefixId()) == preload_prefix_ids_.end())) {
    GELOGE(ge::LLM_PREFIX_NOT_EXIST, "Can not find kv cache of prefix_id:%lu in cluster:%lu, req_id:%lu. Please check!",
           llm_req.GetPrefixId(), cluster_id_, llm_req.GetReqId());
    return ge::LLM_PREFIX_NOT_EXIST;
  }
  return ge::SUCCESS;
}

ge::Status PromptManager::LLMReqComplete(const LLMReq &req) {
  std::lock_guard<std::mutex> lock(prompt_clean_mtx_);
  GELOGD("Begin to release prompt request kv cache, req_id:%lu, cluster_id:%lu.", req.GetReqId(), cluster_id_);
  LLMReqInfo req_info = {
      .req_id = req.GetReqId(), .prefix_id = kInvalidPrefixId, .model_id = 0UL, .prompt_length = req.GetPromptLength()};
  // release kv cache
  ge::DataFlowInfo data_flow_info;
  std::vector<int64_t> dims{static_cast<int64_t>(sizeof(LLMReqInfo) / sizeof(uint8_t))};
  ge::TensorDesc tensor_desc(ge::Shape(dims), ge::FORMAT_ND, ge::DT_UINT8);
  ge::Tensor tensor(tensor_desc, ge::PtrToPtr<LLMReqInfo, uint8_t>(&req_info), sizeof(LLMReqInfo));
  GE_CHK_STATUS_RET(llm::GeApi::GetInstance().FeedDataFlowGraph(kDefaultGraphId,
                                                                flow_graph_io_info_.prompt_clean_kv_indices_,
                                                                {tensor},
                                                                data_flow_info,
                                                                wait_time_info_.nn_execute_wait_time));
  std::vector<ge::Tensor> outputs;
  GE_CHK_STATUS_RET(llm::GeApi::GetInstance().FetchDataFlowGraph(kDefaultGraphId,
                                                                 flow_graph_io_info_.finished_clean_kv_indices_,
                                                                 outputs,
                                                                 data_flow_info,
                                                                 wait_time_info_.nn_execute_wait_time));
  GE_CHK_BOOL_RET_STATUS(outputs.size() == flow_graph_io_info_.finished_clean_kv_indices_.size(), ge::FAILED,
                         "Invalid outputs size! outputs.size is %zu, expected size is %zu.", outputs.size(),
                         flow_graph_io_info_.finished_clean_kv_indices_.size());
  for (size_t i = 0UL; i < outputs.size(); i++) {
    int32_t *result = reinterpret_cast<int32_t *>(outputs[i].GetData());
    GE_CHK_BOOL_RET_STATUS(*result == ge::SUCCESS, ge::FAILED,
                           "Fail to release prompt request kv cache, req_id:%lu, cluster_id:%lu, result:%d, index:%zu.",
                           req.GetReqId(), cluster_id_, *result, i);
  }
  GEEVENT("[LlmPerf] Success to release prompt request kv cache, req_info size:%zu, req_id:%lu, clustr_id:%lu.",
          sizeof(req_info), req.GetReqId(), cluster_id_);
  return ge::SUCCESS;
}

ge::Status PromptManager::Finalize() {
  StopQueue();
  if (is_finalized_.load()) {
    GELOGW("PromptManager is already finalized.");
    return ge::SUCCESS;
  }
  StopQueue();
  for (auto &prompt_thread : prompt_threads_) {
    if (prompt_thread.joinable()) {
      prompt_thread.join();
    }
  }
  for (auto &prompt_fetch_out_thread : prompt_fetch_output_threads_) {
    if (prompt_fetch_out_thread.joinable()) {
      prompt_fetch_out_thread.join();
    }
  }
  is_finalized_.store(true);
  return ge::SUCCESS;
}

void PromptManager::LlmPromptInputThread(size_t model_id) {
  while (prompt_thread_run_flag_) {
    std::unique_ptr<InferenceTask> inference_task;
    if (!task_queues_[model_id]->Pop(inference_task)) {
      continue;
    }
    std::lock_guard<std::mutex> lock(prompt_execute_mtx_);
    const auto tp_dequeue = std::chrono::steady_clock::now();
    for (const auto &args : inference_task->GetRunArgsList()) {
      GEEVENT("[LlmPerf] A new loop start, req_id:%lu, prefix_id:%lu, cluster_id:%lu, queue_wait_time_us: %ld.",
              args.req.GetReqId(), args.req.GetPrefixId(), args.req.GetPromptClusterId(),
              std::chrono::duration_cast<std::chrono::microseconds>(tp_dequeue - args.enqueue_time).count());
    }
    inference_task->Execute(prompt_models_[model_id]);
    GELOGD("inference task executed successfully, request = %s", inference_task->RequestsDesc().c_str());
  }
  GELOGI("Prompt inference thread exit");
}

void PromptManager::LlmPromptInputThreadForMultiStages(size_t model_id) {
  const auto num_stages = flow_graph_manager_.GetPipelineStageNum(model_id);
  semaphore_[model_id]->SetMaxSize(num_stages);
  for (size_t i = 0; i < num_stages; ++i) {
    semaphore_[model_id]->Push(0);
  }
  int32_t unused = 0;
  while (prompt_thread_run_flag_) {
    std::unique_ptr<InferenceTask> inference_task;
    if ((!semaphore_[model_id]->Pop(unused)) || (!task_queues_[model_id]->Pop(inference_task))) {
      continue;
    }
    const auto tp_dequeue = std::chrono::steady_clock::now();
    for (const auto &args : inference_task->GetRunArgsList()) {
      GEEVENT("[LlmPerf] A new loop start, req_id:%lu, prefix_id:%lu, cluster_id:%lu, queue_wait_time_us: %ld.",
              args.req.GetReqId(), args.req.GetPrefixId(), args.req.GetPromptClusterId(),
              std::chrono::duration_cast<std::chrono::microseconds>(tp_dequeue - args.enqueue_time).count());
    }
    std::lock_guard<std::mutex> lock(prompt_execute_mtx_);
    if (inference_task->ExecuteAsync(prompt_models_[model_id]) != ge::SUCCESS) {
      semaphore_[model_id]->Push(0);
      continue;
    }
    fetch_output_queues_[model_id]->Push(std::move(inference_task));
  }
  GEEVENT("execute async thread exit");
}

void PromptManager::LlmPromptOutputThread(size_t model_id) {
  while (prompt_thread_run_flag_) {
    std::unique_ptr<InferenceTask> inference_task;
    if (!fetch_output_queues_[model_id]->Pop(inference_task)) {
      continue;
    }
    {
      std::lock_guard<std::mutex> lock(prompt_execute_mtx_);
      inference_task->FetchAndCallback(prompt_models_[model_id]);
    }
    semaphore_[model_id]->Push(0);
  }
  GEEVENT("fetch output thread exit");
}

ge::Status PromptManager::PreloadPromptPrefix(const LLMReq &req, const std::vector<ge::Tensor> &inputs,
                                              uint64_t model_id) {
  // prefix_id will be checked again in device udf
  GELOGD("Begin to preload prompt prefix kv cache, prefix_id:%lu, cluster_id:%lu.", req.GetPrefixId(), cluster_id_);
  {
    std::lock_guard<std::mutex> lock(prompt_execute_mtx_);
    auto iter = std::find(preload_prefix_ids_.begin(), preload_prefix_ids_.end(), req.GetPrefixId());
    if (iter != preload_prefix_ids_.end()) {
      GELOGE(ge::LLM_PREFIX_ALREADY_EXIST, "Prefix kv cache is exist, prefix_id:%lu, cluster_id:%lu.",
             req.GetPrefixId(), cluster_id_);
      return ge::LLM_PREFIX_ALREADY_EXIST;
    }
  }
  LLMReq preload_req(req);
  preload_req.SetReqId(kInvalidReqId);
  std::vector<ge::Tensor> outputs;
  const auto ret =
      auto_batching_ ? RunPrompt(preload_req, inputs, outputs, model_id) :
      RunPrompt(std::vector<LLMReq>{preload_req}, inputs, outputs, model_id);
  GE_CHK_STATUS_RET_NOLOG(ret);
  {
    std::lock_guard<std::mutex> lock(prompt_execute_mtx_);
    preload_prefix_ids_.emplace(preload_req.GetPrefixId());
  }
  GELOGD("Success to preload prompt prefix kv cache, prefix_id:%lu, cluster_id:%lu.", req.GetPrefixId(), cluster_id_);
  return ge::SUCCESS;
}

ge::Status PromptManager::ReleasePromptPrefix(const LLMReq &req, uint64_t model_id) {
  GELOGD("Begin to release prompt prefix kv cache, prefix_id:%lu, cluster_id:%lu.", req.GetPrefixId(), cluster_id_);
  std::lock_guard<std::mutex> lock(prompt_execute_mtx_);
  auto iter = preload_prefix_ids_.find(req.GetPrefixId());
  if (iter == preload_prefix_ids_.end()) {
    GEEVENT("Prefix id:%lu does not exist in current prompt cluster:%lu.", req.GetPrefixId(), cluster_id_);
    return ge::SUCCESS;
  }
  LLMReqInfo info = {.req_id = kInvalidReqId,
                     .prefix_id = req.GetPrefixId(),
                     .model_id = model_id,
                     .prompt_length = req.GetPromptLength()};
  // release kv cache
  ge::DataFlowInfo data_flow_info;
  std::vector<int64_t> dims{static_cast<int64_t>(sizeof(LLMReqInfo) / sizeof(uint8_t))};
  ge::TensorDesc tensor_desc(ge::Shape(dims), ge::FORMAT_ND, ge::DT_UINT8);
  ge::Tensor tensor(tensor_desc, ge::PtrToPtr<LLMReqInfo, uint8_t>(&info), sizeof(LLMReqInfo));
  // only one input, broadcast to all slice udf
  GE_ASSERT_TRUE(flow_graph_io_info_.prompt_clean_kv_indices_.size() == 1UL);
  GE_CHK_STATUS_RET(llm::GeApi::GetInstance().FeedDataFlowGraph(kDefaultGraphId,
                                                                flow_graph_io_info_.prompt_clean_kv_indices_,
                                                                {tensor},
                                                                data_flow_info,
                                                                wait_time_info_.nn_execute_wait_time));
  std::vector<ge::Tensor> outputs;
  GE_CHK_STATUS_RET(llm::GeApi::GetInstance().FetchDataFlowGraph(kDefaultGraphId,
                                                                 flow_graph_io_info_.finished_clean_kv_indices_,
                                                                 outputs,
                                                                 data_flow_info,
                                                                 wait_time_info_.nn_execute_wait_time));
  GE_CHK_BOOL_RET_STATUS(outputs.size() == flow_graph_io_info_.finished_clean_kv_indices_.size(), ge::FAILED,
                         "Invalid outputs size! outputs.size is %zu, expected size is %zu.", outputs.size(),
                         flow_graph_io_info_.finished_clean_kv_indices_.size());
  for (size_t i = 0UL; i < outputs.size(); i++) {
    auto *result = reinterpret_cast<int32_t *>(outputs[i].GetData());
    GE_CHK_BOOL_RET_STATUS(*result == ge::SUCCESS, ge::FAILED,
                           "Fail to release prompt prefix, prefix_id:%lu, cluster_id:%lu, result:%d, index:%zu.",
                           req.GetPrefixId(), cluster_id_, *result, i);
  }
  (void) preload_prefix_ids_.erase(iter);
  GELOGD("Success to release prompt prefix kv cache, prefix_id:%lu, cluster_id:%lu.", req.GetPrefixId(), cluster_id_);
  return ge::SUCCESS;
}

ge::Status PromptManager::UnlinkClusters(const std::vector<ClusterInfo> &clusters, std::vector<ge::Status> &rets,
                                         const int32_t timeout) {
  ge::Status ret = link_manager_.UnlinkClusters(clusters, LinkOperator::ServerUnlink, rets, timeout);
  GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "prompt unlink clusters failed");
  return ge::SUCCESS;
}

ge::Status PromptManager::PrepareIoIndicesForStages(
    const std::vector<std::map<ge::AscendString, ge::AscendString>> &model_options) {
  const auto &nn_mode_io_infos = flow_graph_manager_.GetNnModelIoInfos();
  // prompt所有stage都至少有req_id输入，所以不需要另外增加control input
  flow_graph_io_info_.nn_model_inputs_indices_per_stages_.resize(model_num_);
  GE_CHK_STATUS_RET_NOLOG(LLMUtils::ParsePipelineInputIndices(model_options,
                                                              nn_mode_io_infos,
                                                              flow_graph_io_info_.nn_model_inputs_indices_per_stages_));
  const auto &nn_model_io_infos = flow_graph_manager_.GetNnModelIoInfos();
  flow_graph_io_info_.nn_inputs_indices_per_stages_.resize(model_num_);
  for (size_t i = 0U; i < nn_model_io_infos.size(); ++i) {
    const auto &nn_model_io_info = nn_model_io_infos[i];
    if (nn_model_io_info.GetPipelineStageNum() <= 1U) {
      flow_graph_io_info_.nn_inputs_indices_per_stages_[i].emplace_back(flow_graph_io_info_.nn_inputs_indices_[i]);
      continue;
    }
    const auto &nn_flow_input_indices = flow_graph_io_info_.nn_inputs_indices_[i];
    const auto it_req_info_start = nn_flow_input_indices.cbegin() + nn_model_io_info.GetInferenceInputNum();
    std::vector<uint32_t> req_info_input_indices(it_req_info_start, it_req_info_start + kDefaultInputNum);
    auto &input_indices = flow_graph_io_info_.nn_model_inputs_indices_per_stages_[i];
    for (size_t j = 0U; j < input_indices.size(); ++j) {
      auto &stage_input_indices = input_indices[j];
      GELOGI("pipeline stage = %zu, input indices = %s", j, ToString(stage_input_indices).c_str());
      (void)stage_input_indices.insert(stage_input_indices.cend(), req_info_input_indices.cbegin(),
                                       req_info_input_indices.cend());
      (void)flow_graph_io_info_.nn_inputs_indices_per_stages_[i].emplace_back(std::move(stage_input_indices));
    }
  }
  return ge::SUCCESS;
}
}  // namespace llm

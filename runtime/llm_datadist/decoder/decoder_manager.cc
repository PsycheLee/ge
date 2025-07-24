/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "decoder_manager.h"
#include <algorithm>
#include <numeric>
#include "dflow/inc/data_flow/flow_graph/model_pp.h"
#include "graph/utils/tensor_adapter.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/type_utils.h"
#include "common/helper/model_helper.h"
#include "common/llm_notification.h"

namespace llm {
namespace {
constexpr const char kOptionEnable[] = "enable";
constexpr const char kOptionDisable[] = "disable";
constexpr int32_t kInvalidBatchId = -1;
}  // namespace
void DecoderFlowGraphIoInfo::PrepareIoIndices(const std::vector<NnModelIoInfo> &nn_model_io_infos,
                                              const DecoderFlowGraphIoNum &decoder_flow_graph_io_num,
                                              size_t device_num,
                                              const std::vector<std::vector<bool>> &device_need_outputs) {
  nn_inputs_indices_.resize(nn_model_io_infos.size());
  sync_kv_func_req_input_indices_.resize(decoder_flow_graph_io_num.sync_kv_func_req_input_num);
  decoder_batch_index_input_indices_.resize(decoder_flow_graph_io_num.batch_index_input_num);
  update_link_input_indices_.resize(decoder_flow_graph_io_num.update_link_input_num);
  std::vector<std::vector<uint32_t> *> targets = {};
  for (size_t i = 0U; i < nn_inputs_indices_.size(); i++) {
    nn_inputs_indices_[i].resize(decoder_flow_graph_io_num.nn_input_nums[i]);
    targets.emplace_back(&nn_inputs_indices_[i]);
  }
  targets.insert(targets.end(),
                 {&sync_kv_func_req_input_indices_, &decoder_batch_index_input_indices_, &update_link_input_indices_});
  LLMUtils::GenerateIndices(targets);
  GELOGI(
      "Decoder nn_inputs_indices_:%s, sync_kv_func_req_input_indices_:%s, decoder_batch_index_input_indices_:%s, "
      "update_link_input_indices_:%s",
      ToString(nn_inputs_indices_).c_str(), ToString(sync_kv_func_req_input_indices_).c_str(),
      ToString(decoder_batch_index_input_indices_).c_str(), ToString(update_link_input_indices_).c_str());

  size_t output_index = 0UL;
  nn_outputs_indices_.resize(nn_model_io_infos.size());
  for (size_t device_id = 0UL; device_id < device_num; device_id++) {
    decoder_finish_sync_kv_indices_.emplace_back(output_index++);
    decoder_finish_merge_kv_indices_.emplace_back(output_index++);
    update_link_finish_status_indices_.emplace_back(output_index++);
    for (size_t i = 0; i < nn_model_io_infos.size(); ++i) {
      if (!device_need_outputs[device_id][i]) {
        continue;
      }
      for (size_t j = 0; j < decoder_flow_graph_io_num.nn_output_nums[i]; ++j) {
        nn_outputs_indices_[i].emplace_back(output_index++);
      }
    }
  }
  GELOGI(
      "Decoder out decoder_finish_sync_kv_indices:%s, decoder_finish_merge_kv_indices:%s, "
      "update_link_finish_status_indices:%s, nn_outputs_indices:%s",
      ToString(decoder_finish_sync_kv_indices_).c_str(), ToString(decoder_finish_merge_kv_indices_).c_str(),
      ToString(update_link_finish_status_indices_).c_str(), ToString(nn_outputs_indices_).c_str());
}

size_t DecoderFlowGraphIoInfo::NonNnInputNum() const {
  return sync_kv_func_req_input_indices_.size() +
      decoder_batch_index_input_indices_.size() +
      update_link_input_indices_.size();
}

size_t DecoderFlowGraphIoInfo::NnFlowFuncInputNum(size_t model_id, size_t stage_id) const {
  return nn_inputs_indices_per_stages_[model_id][stage_id].size();
}

int64_t DecoderFlowGraphIoInfo::NnInputNum(size_t model_id, size_t stage_id) const {
  return nn_input_num_per_stage_[model_id][stage_id];
}

ge::Status DecoderManager::ParsePipelineExecution(
    const std::vector<std::map<ge::AscendString, ge::AscendString>> &model_options) {
  const auto &nn_model_io_infos = flow_graph_manager_.GetNnModelIoInfos();
  flow_graph_io_info_.nn_model_inputs_indices_per_stages_.resize(model_num_);
  GE_CHK_STATUS_RET_NOLOG(LLMUtils::ParsePipelineInputIndices(model_options, nn_model_io_infos,
                                                              flow_graph_io_info_.nn_model_inputs_indices_per_stages_));
  input_control_shapes_.resize(model_num_);
  input_control_dtypes_.resize(model_num_);
  input_control_tensors_.resize(model_num_);
  input_batch_id_shapes_.resize(model_num_);
  input_batch_id_dtypes_.resize(model_num_);
  batch_nums_.resize(model_num_, 1);
  for (size_t i = 0; i < nn_model_io_infos.size(); ++i) {
    if (nn_model_io_infos[i].GetPipelineStageNum() <= 1U) {
      continue;
    }
    if (i > 0) {
      GELOGE(ge::LLM_PARAM_INVALID, "Ssm not support pipeline partition now.");
      return ge::LLM_PARAM_INVALID;
    }
    const auto it = model_options[i].find(LLM_OPTION_PIPELINE_EXECUTION);
    if (it != model_options[i].end()) {
      const std::string opt_value = it->second.GetString();
      GELOGI("Model %zu option %s = %s", i, LLM_OPTION_PIPELINE_EXECUTION, opt_value.c_str());
      static const std::set<std::string> valid_values{kOptionEnable, kOptionDisable};
      GE_CHK_BOOL_RET_STATUS(valid_values.find(opt_value) != valid_values.cend(), ge::LLM_PARAM_INVALID,
                             "Option [%s] value is invalid, value = %s, expect enable|disable",
                             LLM_OPTION_PIPELINE_EXECUTION, opt_value.c_str());
      if ((opt_value == kOptionDisable) && NeedControlInput(i)) {
        std::vector<int64_t> shape{};  // scalar
        input_control_shapes_[i].emplace_back(std::move(shape));
        input_control_dtypes_[i].emplace_back(ge::DT_INT8);
        ge::TensorDesc ge_tensor_desc(ge::Shape{}, ge::FORMAT_ND, ge::DT_INT8);
        ge::Tensor tensor(ge_tensor_desc);
        uint8_t unused = 0;
        (void)tensor.SetData(&unused, sizeof(unused));
        input_control_tensors_[i].emplace_back(std::move(tensor));
      }
      if (opt_value == kOptionDisable) {
        GELOGI("pipeline execution was disabled by option %s", LLM_OPTION_PIPELINE_EXECUTION);
        continue;
      }
    }
    GELOGI("pipeline execution was enabled, pipeline stage num = %zu", nn_model_io_infos[i].GetPipelineStageNum());
    // 使能交错式调度时, 需要新增batch id输入
    std::vector<int64_t> shape{};  // scalar
    input_batch_id_shapes_[i].emplace_back(std::move(shape));
    input_batch_id_dtypes_[i].emplace_back(ge::DT_INT32);
    batch_nums_[i] = static_cast<int32_t>(nn_model_io_infos[i].GetPipelineStageNum());
  }
  return ge::SUCCESS;
}

bool DecoderManager::NeedControlInput(uint64_t model_id) const {
  const auto &nn_model_inputs_indices_per_stage = flow_graph_io_info_.nn_model_inputs_indices_per_stages_[model_id];
  for (size_t i = 0U; i < nn_model_inputs_indices_per_stage.size(); ++i) {
    auto num_inputs = nn_model_inputs_indices_per_stage[i].size();
    if (i == (nn_model_inputs_indices_per_stage.size() - 1U)) {
      num_inputs += flow_graph_manager_.GetNnModelIoInfos()[model_id].GetPostProcessExternalInputNum();
    }
    if (num_inputs == 0U) {
      return true;
    }
  }
  return false;
}

void DecoderManager::PrepareIoIndices() {
  // FlowData: NnInputs|PostProcessInputs|[BatchId]
  const auto &nn_model_io_infos = flow_graph_manager_.GetNnModelIoInfos();
  DecoderFlowGraphIoNum decoder_flow_graph_io_num;
  decoder_flow_graph_io_num.nn_input_nums.resize(model_num_, 0UL);
  decoder_flow_graph_io_num.nn_output_nums.resize(model_num_, 0UL);
  for (size_t i = 0; i < nn_model_io_infos.size(); i++) {
    const auto &nn_model_io_info = nn_model_io_infos[i];
    decoder_flow_graph_io_num.nn_input_nums[i] = nn_model_io_info.GetInferenceInputNum() +
                                                 nn_model_io_info.GetPostProcessExternalInputNum() +
                                                 input_batch_id_dtypes_[i].size() + input_control_dtypes_[i].size();
    if (i > 0) {
      // ssm need model_id input
      decoder_flow_graph_io_num.nn_input_nums[i] += 1;
    }
    decoder_flow_graph_io_num.nn_output_nums[i] =
        flow_graph_manager_.HasPostProcessModel(i)
            ? static_cast<uint32_t>(nn_model_io_info.GetPostProcessModelOutputIndices().size())
            : nn_model_io_info.GetInferenceOutputNum();
  }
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
  flow_graph_io_info_.PrepareIoIndices(nn_model_io_infos, decoder_flow_graph_io_num, device_num, device_need_outputs);
}

void DecoderManager::PrepareIoIndicesForStages() {
  const auto &nn_model_io_infos = flow_graph_manager_.GetNnModelIoInfos();
  flow_graph_io_info_.nn_inputs_indices_per_stages_.resize(model_num_);
  flow_graph_io_info_.nn_input_num_per_stage_.resize(model_num_);
  for (size_t i = 0; i < nn_model_io_infos.size(); ++i) {
    const auto &nn_model_io_info = nn_model_io_infos[i];
    if (nn_model_io_info.GetPipelineStageNum() <= 1U) {
      flow_graph_io_info_.nn_inputs_indices_per_stages_[i].emplace_back(flow_graph_io_info_.nn_inputs_indices_[i]);
      const auto nn_input_num = static_cast<int64_t>(nn_model_io_info.GetInferenceInputNum());
      flow_graph_io_info_.nn_input_num_per_stage_[i].emplace_back(nn_input_num);
      continue;
    }
    const auto &nn_flow_input_indices = flow_graph_io_info_.nn_inputs_indices_[i];
    const auto postprocess_external_input_num = static_cast<int64_t>(nn_model_io_info.GetPostProcessExternalInputNum());
    const auto it_pp_input_start = nn_flow_input_indices.cbegin() + nn_model_io_info.GetInferenceInputNum();
    const auto it_pp_input_end = it_pp_input_start + postprocess_external_input_num;
    const auto it_batch_id_end = it_pp_input_end + static_cast<int64_t>(input_batch_id_dtypes_[i].size());
    const auto it_control_input_end = it_batch_id_end + static_cast<int64_t>(input_control_dtypes_[i].size());
    std::vector<uint32_t> pp_input_indices(it_pp_input_start, it_pp_input_end);
    std::vector<uint32_t> batch_id_indices(it_pp_input_end, it_batch_id_end);
    std::vector<uint32_t> control_input_indices(it_batch_id_end, it_control_input_end);
    std::vector<uint32_t> req_info_input_indices;
    if (i > 0) {
      const auto it_req_info_input_end = it_batch_id_end + static_cast<int64_t>(input_req_info_dtypes_.size());
      req_info_input_indices.insert(req_info_input_indices.end(), it_control_input_end, it_req_info_input_end);
    }
    GELOGI("postprocess input indices = %s, batch_id_input_indices = %s, control_input_indices = %s",
           ToString(pp_input_indices).c_str(),
           ToString(batch_id_indices).c_str(),
           ToString(control_input_indices).c_str());
    auto &input_indices = flow_graph_io_info_.nn_model_inputs_indices_per_stages_[i];
    for (size_t j = 0U; j < input_indices.size(); ++j) {
      auto &stage_input_indices = input_indices[j];
      flow_graph_io_info_.nn_input_num_per_stage_[i].emplace_back(static_cast<int64_t>(stage_input_indices.size()));
      // 尾stage: 需要后处理
      if (j == (input_indices.size() - 1)) {
        stage_input_indices.insert(stage_input_indices.cend(), pp_input_indices.cbegin(), pp_input_indices.cend());
      }
      stage_input_indices.insert(stage_input_indices.cend(), batch_id_indices.cbegin(), batch_id_indices.cend());
      if (stage_input_indices.empty()) {
        GELOGI("stage [%zu] need control input", i);
        stage_input_indices.insert(stage_input_indices.cend(),
                                   control_input_indices.cbegin(), control_input_indices.cend());
      }
      GELOGI("pipeline stage = %zu, input indices = %s", j, ToString(stage_input_indices).c_str());
      stage_input_indices.insert(stage_input_indices.cend(),
                                 req_info_input_indices.cbegin(), req_info_input_indices.cend());
      flow_graph_io_info_.nn_inputs_indices_per_stages_[i].emplace_back(std::move(stage_input_indices));
    }
  }
}

void DecoderManager::PrepareFlowDataInfo(std::vector<FlowDataInfo> &flow_data_infos) {
  // prompt flow data info
  auto nn_model_io_infos = flow_graph_manager_.GetNnModelIoInfos();
  // nn flow data info
  for (size_t i = 0; i < nn_model_io_infos.size(); i++) {
    const auto &nn_model_io_info = nn_model_io_infos[i];
    auto input_shapes = nn_model_io_info.GetInputsDataShape();
    auto input_dtypes = nn_model_io_info.GetInputsDataDtypes();
    input_shapes.insert(input_shapes.cend(), input_batch_id_shapes_[i].cbegin(), input_batch_id_shapes_[i].cend());
    input_dtypes.insert(input_dtypes.cend(), input_batch_id_dtypes_[i].cbegin(), input_batch_id_dtypes_[i].cend());
    input_shapes.insert(input_shapes.cend(), input_control_shapes_[i].cbegin(), input_control_shapes_[i].cend());
    input_dtypes.insert(input_dtypes.cend(), input_control_dtypes_[i].cbegin(), input_control_dtypes_[i].cend());
    if (i > 0) {
      input_shapes.insert(input_shapes.cend(), input_req_info_shapes_.cbegin(), input_req_info_shapes_.cend());
      input_dtypes.insert(input_dtypes.cend(), input_req_info_dtypes_.cbegin(), input_req_info_dtypes_.cend());
    }
    flow_graph_manager_.CreateFlowDataInfo("NnFlowData_", flow_graph_io_info_.nn_inputs_indices_[i], input_shapes,
                                           input_dtypes, flow_data_infos);
  }
  // req flow data info
  flow_graph_manager_.CreateFlowDataInfo("ReqFlowData_", flow_graph_io_info_.sync_kv_func_req_input_indices_, {}, {},
                                         flow_data_infos);
  // batch index flow data info
  flow_graph_manager_.CreateFlowDataInfo("BatchIndexFlowData_", flow_graph_io_info_.decoder_batch_index_input_indices_,
                                         {}, {}, flow_data_infos);
  // update link flow data info
  flow_graph_manager_.CreateFlowDataInfo("LinkInfoFlowData_", flow_graph_io_info_.update_link_input_indices_, {}, {},
                                         flow_data_infos);
}

ge::Status DecoderManager::BuildUdfFlowFuncs(const std::string &compile_config_file,
                                             DecoderFlowFuncsInfo &decoder_flow_funcs_info) {
  // 构造每个flow func对于flow node的IO映射，需要和flow graph的io顺序一致
  size_t nn_input_num = 0UL;
  std::vector<std::vector<uint32_t>> all_nn_func_inputs_indices(model_num_);
  std::vector<std::vector<uint32_t> *> targets;
  for (size_t i = 0; i < model_num_; ++i) {
    all_nn_func_inputs_indices[i].resize(
        flow_graph_io_info_.NnFlowFuncInputNum(i, decoder_flow_funcs_info.pipeline_stage_ids[i]));
    nn_input_num += all_nn_func_inputs_indices[i].size();
    targets.emplace_back(&all_nn_func_inputs_indices[i]);
  }
  std::vector<uint32_t> sync_func_inputs_indices(flow_graph_io_info_.sync_kv_func_req_input_indices_.size());
  std::vector<uint32_t> merge_kv_func_inputs_indices(flow_graph_io_info_.decoder_batch_index_input_indices_.size());
  std::vector<uint32_t> link_func_inputs_indices(flow_graph_io_info_.update_link_input_indices_.size());
  targets.insert(targets.end(), {&sync_func_inputs_indices, &merge_kv_func_inputs_indices, &link_func_inputs_indices});
  LLMUtils::GenerateIndices(targets);
  const size_t flow_node_inputs_num = nn_input_num + flow_graph_io_info_.NonNnInputNum();
  decoder_flow_funcs_info.flow_node_input_num = static_cast<uint32_t>(flow_node_inputs_num);

  targets.clear();
  decoder_flow_funcs_info.flow_node_output_num = decoder_flow_funcs_info.sync_kv_output_num +
      decoder_flow_funcs_info.merge_kv_output_num + decoder_flow_funcs_info.link_func_output_num;
  decoder_flow_funcs_info.sync_func_outputs_indices.resize(decoder_flow_funcs_info.sync_kv_output_num);
  decoder_flow_funcs_info.merge_kv_func_output_indices.resize(decoder_flow_funcs_info.merge_kv_output_num);
  decoder_flow_funcs_info.link_func_outputs_indices.resize(decoder_flow_funcs_info.link_func_output_num);
  targets.insert(targets.end(), {&decoder_flow_funcs_info.sync_func_outputs_indices,
                                 &decoder_flow_funcs_info.merge_kv_func_output_indices,
                                 &decoder_flow_funcs_info.link_func_outputs_indices});
  decoder_flow_funcs_info.nn_execute_output_indices.resize(model_num_);
  for (size_t i = 0; i < model_num_; ++i) {
    if (decoder_flow_funcs_info.need_outputs[i]) {
      decoder_flow_funcs_info.nn_execute_output_indices[i].resize(flow_graph_io_info_.nn_outputs_indices_[i].size());
      targets.emplace_back(&decoder_flow_funcs_info.nn_execute_output_indices[i]);
      decoder_flow_funcs_info.flow_node_output_num += decoder_flow_funcs_info.nn_execute_output_indices[i].size();
    }
  }
  LLMUtils::GenerateIndices(targets);
  ProcessPointCompileConfig process_point_compile_config = ProcessPointCompileConfig(
      decoder_flow_funcs_info.flow_node_input_num, decoder_flow_funcs_info.flow_node_output_num);
  CreateNnFuncOfCompileConfig(process_point_compile_config, decoder_flow_funcs_info, all_nn_func_inputs_indices);
  process_point_compile_config.AddUdfFuncInfo("_BuiltIn_sync_kv_cache_func", sync_func_inputs_indices,
                                              decoder_flow_funcs_info.sync_func_outputs_indices);
  process_point_compile_config.AddUdfFuncInfo("_BuiltIn_merge_kv_cache_func", merge_kv_func_inputs_indices,
                                              decoder_flow_funcs_info.merge_kv_func_output_indices);
  process_point_compile_config.AddUdfFuncInfo("_BuiltIn_update_link_func", link_func_inputs_indices,
                                              decoder_flow_funcs_info.link_func_outputs_indices);
  if (flow_graph_manager_.GetEnableBufCfg()) {
    std::set<uint32_t> kv_tensor_sizes;
    GE_CHK_STATUS_RET(flow_graph_manager_.GetKvTensorSizes(kv_tensor_sizes) , "Get kv tensor size failed.");
    process_point_compile_config.ConstructBufCfg(kv_tensor_sizes);
  }
  const auto ret = process_point_compile_config.CreateFuncPpCompileConfig(compile_config_file);
  GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "create func pp compile config failed");
  return ge::SUCCESS;
}

void DecoderManager::CreateNnFuncOfCompileConfig(ProcessPointCompileConfig &process_point_compile_config,
                                                 DecoderFlowFuncsInfo &decoder_flow_funcs_info,
                                                 std::vector<std::vector<uint32_t>> &all_nn_func_inputs_indices) const {
  for (size_t i = 0UL; i < model_num_; ++i) {
    std::ostringstream oss;
    if (i == 0UL) {
      oss << "_BuiltIn_execute_flow_model_func";
    } else {
      oss << "_BuiltIn_execute_flow_model_ssm" << i << "_func";
    }
    process_point_compile_config.AddUdfFuncInfo(oss.str(), all_nn_func_inputs_indices[i],
                                                decoder_flow_funcs_info.nn_execute_output_indices[i]);
  }
}

ge::Status DecoderManager::PrepareExecuteNodeInfo(const std::vector<FlowDataInfo> &flow_data_infos,
                                                  std::vector<FlowNodeInfo> &flow_node_infos) {
  GELOGI("[DecoderManager] CreateDecoderFlowNodes begin.");
  const auto device_num = flow_graph_manager_.GetDeployedDeviceNum();
  for (size_t device_id = 0UL; device_id < device_num; device_id++) {
    const std::string &compile_config_file =
        "./invoke_decoder_func_" + std::to_string(cluster_id_) + "_" + to_string(device_id) + ".json";
    DecoderFlowFuncsInfo decoder_flow_funcs_info;
    decoder_flow_funcs_info.pipeline_stage_ids.resize(model_num_, 0UL);
    decoder_flow_funcs_info.need_outputs.resize(model_num_, false);
    std::vector<uint32_t> flow_data_indexes;
    for (size_t i = 0; i < model_num_; ++i) {
      const auto num_pipeline_stages = flow_graph_manager_.GetPipelineStageNum(i);
      const auto device_num_per_stage = flow_graph_manager_.GetDeployedDeviceNum() / num_pipeline_stages;
      const auto stage_id = device_id / device_num_per_stage;
      const auto index_in_stage = device_id % device_num_per_stage;
      decoder_flow_funcs_info.pipeline_stage_ids[i] = stage_id;
      decoder_flow_funcs_info.need_outputs[i] = flow_graph_manager_.NeedOutput(i, stage_id, index_in_stage);
      flow_data_indexes.insert(flow_data_indexes.end(),
                               flow_graph_io_info_.nn_inputs_indices_per_stages_[i][stage_id].cbegin(),
                               flow_graph_io_info_.nn_inputs_indices_per_stages_[i][stage_id].cend());
    }
    flow_data_indexes.insert(flow_data_indexes.cend(), flow_graph_io_info_.sync_kv_func_req_input_indices_.cbegin(),
                             flow_graph_io_info_.sync_kv_func_req_input_indices_.cend());
    flow_data_indexes.insert(flow_data_indexes.cend(), flow_graph_io_info_.decoder_batch_index_input_indices_.cbegin(),
                             flow_graph_io_info_.decoder_batch_index_input_indices_.cend());
    flow_data_indexes.insert(flow_data_indexes.cend(), flow_graph_io_info_.update_link_input_indices_.cbegin(),
                             flow_graph_io_info_.update_link_input_indices_.cend());
    const auto ret = BuildUdfFlowFuncs(compile_config_file, decoder_flow_funcs_info);
    GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "build udf flow funcs failed");
    const auto pp_setter = [device_id, decoder_flow_funcs_info, this](ge::dflow::FunctionPp pp) {
      SetFunctionPpInitParam(static_cast<int64_t>(device_id), decoder_flow_funcs_info, pp);
      return pp;
    };
    std::vector<uint32_t> dst_indices;
    std::vector<std::string> src_names;
    uint32_t dst_index = 0U;
    for (const auto &index : flow_data_indexes) {
      const auto &flow_data_info = flow_data_infos[index];
      src_names.emplace_back(flow_data_info.name);
      dst_indices.emplace_back(dst_index);
      ++dst_index;
    }
    // data 只有一个输出
    const std::vector<uint32_t> src_indices(src_names.size(), 0U);
    const std::string flow_node_name =
        "DecoderExecute_" + std::to_string(cluster_id_) + "_" + std::to_string(device_id);
    flow_node_infos.emplace_back(FlowNodeInfo{
        flow_node_name, decoder_flow_funcs_info.flow_node_input_num, decoder_flow_funcs_info.flow_node_output_num,
        compile_config_file, pp_setter, static_cast<int32_t>(device_id), src_names, src_indices, dst_indices, true});
  }
  return ge::SUCCESS;
}

void DecoderManager::SetFunctionPpInitParam(int64_t device_id, const DecoderFlowFuncsInfo &decoder_flow_funcs_info,
                                            ge::dflow::FunctionPp &pp) {
  pp.SetInitParam("nn_need_set_output", decoder_flow_funcs_info.need_outputs);
  pp.SetInitParam("device_index", device_id);
  pp.SetInitParam("cluster_id", static_cast<int64_t>(cluster_id_));
  const std::vector<int64_t> sync_output_indices(decoder_flow_funcs_info.sync_func_outputs_indices.begin(),
                                                 decoder_flow_funcs_info.sync_func_outputs_indices.end());
  const std::vector<int64_t> merge_kv_output_indices(decoder_flow_funcs_info.merge_kv_func_output_indices.begin(),
                                                     decoder_flow_funcs_info.merge_kv_func_output_indices.end());
  const std::vector<int64_t> link_output_indices(decoder_flow_funcs_info.link_func_outputs_indices.begin(),
                                                 decoder_flow_funcs_info.link_func_outputs_indices.end());
  pp.SetInitParam("sync_kv_output_indices", sync_output_indices);
  pp.SetInitParam("merge_kv_output_indices", merge_kv_output_indices);
  pp.SetInitParam("link_func_output_indices", link_output_indices);
  SetMultipleModelInitParams(decoder_flow_funcs_info, pp, device_id);
  SetPostInitParams(decoder_flow_funcs_info, pp, device_id);
}

void DecoderManager::SetMultipleModelInitParams(const DecoderFlowFuncsInfo &decoder_flow_funcs_info,
                                                ge::dflow::FunctionPp &pp, int64_t device_id) {
  const auto &nn_model_io_infos = flow_graph_manager_.GetNnModelIoInfos();
  std::vector<std::vector<int64_t>> all_model_refdata_shapes(model_num_);
  std::vector<ge::DataType> all_model_refdata_types(model_num_);
  std::vector<ge::AscendString> depend_keys(model_num_);
  std::vector<int64_t> kv_sizes(model_num_);
  std::vector<int64_t> batch_nums(model_num_, 1L);
  std::vector<int64_t> nn_input_nums(model_num_);
  std::vector<int64_t> cached_tensor_sizes(model_num_);
  std::vector<std::vector<int64_t>> all_nn_output_indices(model_num_);
  std::vector<bool> enable_page_attentions(model_num_);
  std::vector<bool> enable_input_fusions(model_num_);
  for (size_t i = 0U; i < nn_model_io_infos.size(); i++) {
    const auto nn_model_io_info = nn_model_io_infos[i];
    all_model_refdata_shapes[i] = nn_model_io_info.GetInputsRefDataShape()[0UL];
    all_model_refdata_types[i] = nn_model_io_info.GetInputsRefDataDtypes()[0UL];
    const std::string &modelpp_depend_key =
        llm::LLMUtils::AddModelPpClosure(flow_graph_manager_, i, device_id, cluster_id_, pp);
    depend_keys[i] = modelpp_depend_key.c_str();
    kv_sizes[i] = nn_model_io_info.GetInputRefDataNum(decoder_flow_funcs_info.pipeline_stage_ids[i]);
    if (!input_batch_id_shapes_[i].empty()) {
      batch_nums[i] = static_cast<int64_t>(flow_graph_manager_.GetPipelineStageNum(i));
    }
    cached_tensor_sizes[i] = static_cast<int64_t>(nn_model_io_info.GetKvCacheShapeSize() / batch_sizes_[i]);
    nn_input_nums[i] = flow_graph_io_info_.NnInputNum(i, decoder_flow_funcs_info.pipeline_stage_ids[i]);
    all_nn_output_indices[i] = std::vector<int64_t>(decoder_flow_funcs_info.nn_execute_output_indices[i].begin(),
                                                    decoder_flow_funcs_info.nn_execute_output_indices[i].end());
    enable_page_attentions[i] = all_paged_attention_options_[i]->enable;
    enable_input_fusions[i] = nn_model_io_info.EnableInputFusion();
  }
  pp.SetInitParam("depend_key", depend_keys);
  pp.SetInitParam("kv_in_data_shape", all_model_refdata_shapes);
  pp.SetInitParam("kv_in_data_type", all_model_refdata_types);
  pp.SetInitParam("cached_kv_max_tensor_size", cached_tensor_sizes);
  // 使用交错式执行时, 通过该参数设置给udf
  pp.SetInitParam("batch_num", batch_nums);
  pp.SetInitParam("nn_input_num", nn_input_nums);
  pp.SetInitParam("enable_paged_attention", enable_page_attentions);
  pp.SetInitParam("kv_size", kv_sizes);
  pp.SetInitParam("nn_output_indices", all_nn_output_indices);
  pp.SetInitParam("enable_input_fusion", enable_input_fusions);
}

void DecoderManager::SetPostInitParams(const DecoderFlowFuncsInfo &decoder_flow_funcs_info, ge::dflow::FunctionPp &pp,
                                       int64_t device_id) {
  std::vector<ge::AscendString> post_depend_keys(model_num_, "");
  std::vector<std::vector<int64_t>> all_post_output_indices(model_num_);
  std::vector<int64_t> post_external_input_nums(model_num_);
  const auto &nn_model_io_infos = flow_graph_manager_.GetNnModelIoInfos();
  std::ostringstream oss;
  for (size_t i = 0; i < nn_model_io_infos.size(); i++) {
    if (flow_graph_manager_.HasPostProcessModel(i)) {
      if (decoder_flow_funcs_info.need_outputs[i]) {
        oss.clear();
        oss << "invoke_postprocess_modelpp_" << device_id << "_model" << i;
        post_depend_keys[i] = oss.str().c_str();
        auto invoke_postprocess_modelpp = ge::dflow::ModelPp(
            oss.str().c_str(), flow_graph_manager_.GetPostProcessModelOmPath(i).front().c_str());
        pp.AddInvokedClosure(oss.str().c_str(), invoke_postprocess_modelpp);
        all_post_output_indices[i] = nn_model_io_infos[i].GetPostProcessModelOutputIndices();
      }
      if (decoder_flow_funcs_info.pipeline_stage_ids[i] == (nn_model_io_infos[i].GetPipelineStageNum() - 1U)) {
        post_external_input_nums[i] = static_cast<int64_t>(nn_model_io_infos[i].GetPostProcessExternalInputNum());
      }
    }
  }
  pp.SetInitParam("postprocess_depend_key", post_depend_keys);
  pp.SetInitParam("postprocess_output_indices", all_post_output_indices);
  pp.SetInitParam("postprocess_external_input_num", post_external_input_nums);
}

ge::Status DecoderManager::Initialize(
    const std::vector<std::map<ge::AscendString, std::vector<ge::ModelBufferData>>> &model_defines,
    const std::vector<std::map<ge::AscendString, ge::AscendString>> &model_options,
    const std::map<ge::AscendString, ge::AscendString> &options) {
  GEEVENT("[DecoderManager] cluster:%lu begin initialize.", cluster_id_);
  const auto start = std::chrono::steady_clock::now();
  model_num_ = model_defines.size();
  GE_CHK_STATUS_RET(LLMUtils::ParserWaitTimeInfo(options, wait_time_info_), "parser wait time info failed");
  all_paged_attention_options_.resize(model_num_);
  all_block_space_managers_.resize(model_num_);
  all_paged_attention_inputs_datas_.resize(model_num_, DecoderPagedAttentionInputsData());
  all_paged_attention_inputs_.resize(model_num_);
  for (size_t i = 0U; i < model_num_; ++i) {
    all_paged_attention_options_[i] = ge::MakeShared<PagedAttentionOptions>();
    all_block_space_managers_[i] = ge::MakeShared<BlockSpaceManager>();
  }
  for (size_t i = 0U; i < model_num_; ++i) {
    GE_CHK_STATUS_RET(LLMUtils::InitPagedAttentionOptions(model_options[i], *all_paged_attention_options_[i]),
                      "[DecoderManager] Failed to initialize paged attention");
    if (all_paged_attention_options_[i]->enable) {
      (void)all_block_space_managers_[i]->Init(
          all_paged_attention_options_[i]->max_seq_len, all_paged_attention_options_[i]->max_seq_len,
          all_paged_attention_options_[i]->blocks_num, all_paged_attention_options_[i]->block_size);
    }
  }
  GE_CHK_STATUS_RET(flow_graph_manager_.PrepareFlowGraphInfo(model_defines, model_options, options),
                                                             "parse flow graph info failed");
  input_shapes_.resize(model_num_);
  input_dtypes_.resize(model_num_);
  batch_sizes_.resize(model_num_, kDefaultBatchSize);
  inputs_batch_dim_indexs_.resize(model_num_);
  for (size_t i = 0; i < model_num_; ++i) {
    input_shapes_[i] = flow_graph_manager_.GetNnModelIoInfos()[i].GetInputsDataShape();
    input_dtypes_[i] = flow_graph_manager_.GetNnModelIoInfos()[i].GetInputsDataDtypes();
    batch_sizes_[i] = flow_graph_manager_.GetNnModelIoInfos()[i].GetBatchSize();
    inputs_batch_dim_indexs_[i] = flow_graph_manager_.GetNnModelIoInfos()[i].GetInputBatchDimIndex();
  }
  std::vector<int64_t> dims{static_cast<int64_t>(sizeof(DecoderReqInfo) / sizeof(uint8_t))};
  input_req_info_shapes_.emplace_back(dims);
  input_req_info_dtypes_.emplace_back(ge::DT_UINT8);

  GE_CHK_STATUS_RET(ParsePipelineExecution(model_options), "[DecoderManager] parse pipeline stage execution failed");
  PrepareIoIndices();
  PrepareIoIndicesForStages();
  std::vector<FlowDataInfo> flow_data_infos;
  PrepareFlowDataInfo(flow_data_infos);
  std::vector<FlowNodeInfo> flow_node_infos;
  PrepareExecuteNodeInfo(flow_data_infos, flow_node_infos);
  GE_CHK_STATUS_RET(flow_graph_manager_.ConstructFlowGraph(flow_data_infos, flow_node_infos),
                    "construct flow graph failed");
  GE_CHK_STATUS_RET(flow_graph_manager_.BuildFlowGraph(options), "build flow graph failed");

  GE_CHK_STATUS_RET(LLMUtils::ParseBatchMode(options, auto_batching_), "[DecoderManager] parse batch mode failed.");
  std::vector<ModelDesc> model_desces;
  model_desces.resize(model_num_);
  for (size_t i = 0; i < model_num_; ++i) {
    auto &model_desc = model_desces[i];
    model_desc.batch_size = static_cast<int32_t>(batch_sizes_[i]);
    model_desc.batch_num = batch_nums_[i];
    model_desc.wait_time_info = wait_time_info_;
    model_desc.input_shapes = input_shapes_[i];  // 只包含nn本身
    model_desc.input_dtypes = input_dtypes_[i];
    model_desc.inputs_batch_dim_index = inputs_batch_dim_indexs_[i];
    model_desc.decoder_inputs_token_indices = flow_graph_io_info_.nn_inputs_indices_[i]; // 包含nn, pp, control, batch_id
    model_desc.decoder_out_token_indices = flow_graph_io_info_.nn_outputs_indices_[i];
    model_desc.pull_kv_indices = flow_graph_io_info_.sync_kv_func_req_input_indices_;
    model_desc.batch_indices = flow_graph_io_info_.decoder_batch_index_input_indices_;
    model_desc.pull_kv_out_indices = flow_graph_io_info_.decoder_finish_sync_kv_indices_;
    model_desc.merge_kv_out_indices = flow_graph_io_info_.decoder_finish_merge_kv_indices_;
    model_desc.control_input_tensors = input_control_tensors_[i];
    model_desc.inference_input_num = flow_graph_manager_.GetNnModelIoInfos()[i].GetInferenceInputNum();
    if (model_desc.inputs_batch_dim_index.empty()) {
      model_desc.inputs_batch_dim_index.resize(input_shapes_[i].size(), -1L);
    }
    model_desc.enable_inputs_fusion = flow_graph_manager_.GetNnModelIoInfos()[i].EnableInputFusion();
    GE_CHK_BOOL_RET_STATUS(!(all_paged_attention_options_[i]->enable && model_desc.enable_inputs_fusion),
                           ge::LLM_PARAM_INVALID, "Enable input fusion is not supported in PA");
  }
  if (auto_batching_) {
    // auto batching just support one model now.
    GE_CHK_STATUS_RET(decoder_scheduler_.Initialize(model_desces[0UL], all_paged_attention_options_[0UL],
                                                    all_block_space_managers_[0UL]),
                      "[DecoderManager] Failed to initialize scheduler");
  } else {
    kv_cache_manager_.Initialize(model_desces, all_paged_attention_options_, all_block_space_managers_);
    decoder_model_executor_.Initialize(model_desces);
  }
  link_manager_.Initialize(flow_graph_io_info_.update_link_input_indices_,
                           flow_graph_io_info_.update_link_finish_status_indices_,
                           flow_graph_manager_.GetDeployedDeviceNum(), cluster_id_);
  GEEVENT("[DecoderManager] cluster:%lu end initialize.", cluster_id_);
  const auto end = std::chrono::steady_clock::now();
  GEEVENT("[DecoderManager] cluster:%lu end initialize, cost time:%zu", cluster_id_,
          std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
  return ge::SUCCESS;
}

DecoderManager::~DecoderManager() {
  Finalize();
}

ge::Status DecoderManager::Finalize() {
  decoder_scheduler_.Finalize();
  decoder_model_executor_.Finalize();
  GELOGD("[DecoderManager] Finalize END.");
  return ge::SUCCESS;
}

ge::Status DecoderManager::RunDecoderAsync(const LLMReq &req, const std::vector<ge::Tensor> &inputs,
                                           ge::RunAsyncCallback callback) {
  uint64_t model_id = 0UL;
  std::vector<ge::Tensor> merged_inputs;
  merged_inputs.insert(merged_inputs.cend(), inputs.cbegin(), inputs.cend());
  const auto &paged_attention_options = all_paged_attention_options_[model_id];
  if (paged_attention_options->enable) {
    if (req.GetSequenceLen() > paged_attention_options->blocks_num * paged_attention_options->block_size) {
      GELOGE(ge::LLM_SEQ_LEN_OVER_LIMIT, "Request [%lu] seq len:%lu over limit: block_num:%lu, block_size:%lu",
             req.GetReqId(), req.GetSequenceLen(), paged_attention_options->blocks_num,
             paged_attention_options->block_size);
      return ge::LLM_SEQ_LEN_OVER_LIMIT;
    }
    GE_CHK_STATUS_RET(CreateSingleBatchPagedAttentionInput(),
                      "Request [%lu] create single batch paged attention tensor failed", req.GetReqId());
    auto inference_input_num =
        static_cast<size_t>(flow_graph_manager_.GetNnModelIoInfos()[model_id].GetInferenceInputNum());
    merged_inputs.insert(merged_inputs.cbegin() + inference_input_num - 1,
                         single_batch_paged_attention_inputs_.cbegin(), single_batch_paged_attention_inputs_.cend());
  }
  GE_CHK_BOOL_RET_STATUS(auto_batching_, ge::LLM_PARAM_INVALID, "This API is not supported in manual batching mode");
  GE_ASSERT_TRUE(merged_inputs.size() == input_shapes_[model_id].size(),
                 "inputs tensor size != the option of input_shapes, %zu != %zu.",
                 merged_inputs.size(), input_shapes_[model_id].size());
  GE_CHK_STATUS_RET(CheckInputs(merged_inputs, model_id), "Request [%lu] failed to check inputs", req.GetReqId());

  DecoderRequest decoder_request;
  decoder_request.req = req;
  decoder_request.callback = std::move(callback);
  decoder_request.input_tensor = merged_inputs;
  GE_CHK_STATUS_RET(decoder_scheduler_.DispatchRequest(std::move(decoder_request)),
                    "[DecoderManager] push req_id:%lu failed.", req.GetReqId());
  GELOGI("[DecoderManager][Call] RunDecoderAsync successfully, req_id:%lu.", req.GetReqId());
  return ge::SUCCESS;
}

ge::Status DecoderManager::CheckInputs(const vector<ge::Tensor> &inputs, uint64_t model_id) {
  GE_ASSERT_TRUE(inputs.size() == input_shapes_[model_id].size(),
                 "inputs tensor size != the option of input_shapes, %zu != %zu.", inputs.size(),
                 input_shapes_[model_id].size());
  if (inputs_batch_dim_indexs_[model_id].empty()) {
    inputs_batch_dim_indexs_[model_id].resize(inputs.size(), 0UL);
  }
  for (uint32_t i = 0U; i < inputs.size(); i++) {
    const auto &input = inputs[i];
    auto input_shape = input_shapes_[model_id][i];
    if (auto_batching_) {
      GE_ASSERT_TRUE(inputs_batch_dim_indexs_[model_id][i] < static_cast<int64_t>(input_shape.size()),
                     "[DecoderManager] batch dim index:%ld is out of range, dim size:%zu",
                     inputs_batch_dim_indexs_[model_id][i], input_shape.size());
      if (inputs_batch_dim_indexs_[model_id][i] != -1) {
        GELOGI("%u batch dim index:%ld", i, inputs_batch_dim_indexs_[model_id][i]);
        input_shape[inputs_batch_dim_indexs_[model_id][i]] = 1L;
      }
    }
    bool is_equal = llm::LLMUtils::IsTensorDimsValid(input.GetTensorDesc().GetShape().GetDims(), input_shape);
    if (!is_equal) {
      GELOGE(ge::FAILED, "%u input shape is not equal to the %s option given before. %s != %s", i,
             LLM_OPTION_MODEL_INPUTS_SHAPES, LLMUtils::DimsToStr(input.GetTensorDesc().GetShape().GetDims()).c_str(),
             LLMUtils::DimsToStr(input_shape).c_str());
      return ge::FAILED;
    }
    is_equal = (input.GetTensorDesc().GetDataType() == input_dtypes_[model_id][i]);
    if (!is_equal) {
      GELOGE(ge::FAILED, "%u input dtype is not equal to the %s option given before. %s != %s", i,
             LLM_OPTION_MODEL_INPUTS_DTYPES,
             ge::TypeUtils::DataTypeToSerialString(input.GetTensorDesc().GetDataType()).c_str(),
             ge::TypeUtils::DataTypeToSerialString(input_dtypes_[model_id][i]).c_str());
      return ge::FAILED;
    }
  }
  return ge::SUCCESS;
}

ge::Status DecoderManager::RunDecoder(const LLMReq &req, const std::vector<ge::Tensor> &inputs,
                                      std::vector<ge::Tensor> &output) {
  GE_CHK_BOOL_RET_STATUS(auto_batching_, ge::LLM_PARAM_INVALID, "This API is not supported in manual batching mode");
  Notification notification;
  ge::Status ret = ge::SUCCESS;
  auto done = [&ret, &notification](ge::Status s) {
    ret = s;
    notification.Notify();
  };
  auto callback = [done, &output](ge::Status s, std::vector<ge::Tensor> &ge_outputs) {
    if (s != ge::SUCCESS) {
      done(s);
      return;
    }
    output = ge_outputs;
    done(ge::SUCCESS);
    return;
  };
  GE_CHK_STATUS_RET(RunDecoderAsync(req, inputs, callback));
  notification.WaitForNotification();
  return ret;
}

ge::Status DecoderManager::LLMReqComplete(const LLMReq &req) {
  std::lock_guard<std::mutex> lk(mu_);
  for (size_t i = 0U; i < all_paged_attention_options_.size(); i++) {
    const auto &page_attention_option = all_paged_attention_options_[i];
    if (page_attention_option->enable) {
      const auto it = req_id_to_batch_index_.find(req.GetReqId());
      if (it != req_id_to_batch_index_.end()) {
        (void)req_id_to_batch_index_.erase(it);
      }
      all_block_space_managers_[i]->Free(req);
    }
  }
  if (auto_batching_) {
    (void)decoder_scheduler_.CompleteRequest(req.GetReqId());
  }
  return ge::SUCCESS;
}

ge::Status DecoderManager::PullKvToCache(const std::vector<LLMReq> &reqs, uint64_t model_id,
                                         std::vector<ge::Status> &statuses) {
  GE_CHK_BOOL_RET_STATUS((!auto_batching_), ge::LLM_PARAM_INVALID, "This API is not supported in auto batching mode");
  return kv_cache_manager_.BatchPullKv(reqs, model_id, wait_time_info_.sync_kv_wait_time, statuses);
}

ge::Status DecoderManager::MergeKvFromCacheToBatch(const std::vector<uint64_t> &req_ids,
                                                   const std::vector<int32_t> &batch_ids,
                                                   const std::vector<int32_t> &batch_indices,
                                                   uint64_t model_id,
                                                   std::vector<ge::Status> &statuses) {
  GE_CHK_BOOL_RET_STATUS((!auto_batching_), ge::LLM_PARAM_INVALID, "This API is not supported in auto batching mode");
  if (all_paged_attention_options_[model_id]->enable) {
    GE_ASSERT_TRUE(req_ids.size() == batch_indices.size(), "Reqs size %zu should be equal to batch_indices size %zu.",
                   req_ids.size(), batch_indices.size());
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0U; i < req_ids.size(); ++i) {
      req_id_to_batch_index_[req_ids[i]] = batch_indices[i];
    }
  }
  return kv_cache_manager_.BatchMergeKv(req_ids, batch_ids, batch_indices, model_id, statuses);
}

ge::Status DecoderManager::RunDecoder(const std::vector<LLMReq> &requests,
                                      const std::vector<ge::Tensor> &inputs,
                                      std::vector<ge::Tensor> &outputs, uint64_t model_id) {
  std::vector<ge::Tensor> merged_inputs;
  merged_inputs.insert(merged_inputs.cend(), inputs.cbegin(), inputs.cend());
  const auto &paged_attention_options = all_paged_attention_options_[model_id];
  if (paged_attention_options->enable) {
    auto max_req = *std::max_element(requests.cbegin(), requests.cend(),
                                     [](const LLMReq &req_0, const LLMReq &req_1) -> bool {
                                       return (req_0.GetSequenceLen() < req_1.GetSequenceLen());
                                     });
    if (max_req.GetSequenceLen() > paged_attention_options->blocks_num * paged_attention_options->block_size) {
      GELOGE(ge::LLM_SEQ_LEN_OVER_LIMIT, "Request [%lu] seq len:%lu over limit: block_num:%lu, block_size:%lu",
             max_req.GetReqId(), max_req.GetSequenceLen(), paged_attention_options->blocks_num,
             paged_attention_options->block_size);
      return ge::LLM_SEQ_LEN_OVER_LIMIT;
    }
    GE_CHK_STATUS_RET(GeneratePagedAttentionInput(requests, model_id), "Generate paged attention input failed");
    size_t inference_input_num =
        static_cast<size_t>(flow_graph_manager_.GetNnModelIoInfos()[model_id].GetInferenceInputNum());
    merged_inputs.insert(merged_inputs.cbegin() + inference_input_num - 1,
                         all_paged_attention_inputs_[model_id].cbegin(), all_paged_attention_inputs_[model_id].cend());
  }
  std::vector<uint64_t> req_ids(requests.size());
  std::transform(requests.cbegin(), requests.cend(), req_ids.begin(),
                 [](const LLMReq& req) {return req.GetReqId();});
  return RunDecoder(req_ids, merged_inputs, outputs, model_id);
}

ge::Status DecoderManager::GeneratePagedAttentionInput(const std::vector<LLMReq> &requests, uint64_t model_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto max = std::max_element(req_id_to_batch_index_.begin(), req_id_to_batch_index_.end(),
                              [](const std::pair<uint64_t, int32_t>& p1, const std::pair<uint64_t, int32_t>& p2) {
                                return p1.second < p2.second;
                              });
  int64_t actual_batch_size = IsDynamicBatch(model_id) ? (max->second + 1) : batch_sizes_[model_id];
  const auto &paged_attention_options = all_paged_attention_options_[model_id];
  int64_t max_block_num_per_seq = static_cast<int64_t>(std::ceil(
      static_cast<ge::float32_t>(paged_attention_options->max_seq_len) / paged_attention_options->block_size));
  all_paged_attention_inputs_datas_[model_id].Init(actual_batch_size, max_block_num_per_seq);
  for (size_t i = 0U; i < requests.size(); ++i) {
    auto request = requests[i];
    if (request.GetSequenceLen() == 0UL) {
      GEEVENT("[DecoderManager] Req_id:%lu seq len is 0.", request.GetReqId());
      continue;
    }
    const auto ret = all_block_space_managers_[model_id]->AppendSlot(request);
    if (ret == ge::LLM_NO_FREE_BLOCK) {
      GELOGE(ret, "Req_id:%lu append slot failed as no free block.", request.GetReqId());
      return ret;
    }
    const auto it = req_id_to_batch_index_.find(request.GetReqId());
    if (it == req_id_to_batch_index_.end()) {
      GELOGE(ge::FAILED, "Can not find request:%lu batch index.", request.GetReqId());
      return ge::FAILED;
    }
    auto batch_index = it->second;
    all_paged_attention_inputs_datas_[model_id].UpdateBlockTable(
        batch_index, all_block_space_managers_[model_id]->GetBlockTable(request));
  }
  all_paged_attention_inputs_[model_id].clear();
  all_paged_attention_inputs_[model_id].emplace_back(
      ge::TensorDesc(ge::Shape({actual_batch_size, max_block_num_per_seq}), ge::FORMAT_ND, ge::DT_INT32));
  GE_ASSERT_SUCCESS(LLMUtils::UpdateInputTensor(
      0UL, actual_batch_size,
      reinterpret_cast<uint8_t *>(all_paged_attention_inputs_datas_[model_id].block_table.data()),
      all_paged_attention_inputs_[model_id][0UL]));
  return ge::SUCCESS;
}

ge::Status DecoderManager::CreateSingleBatchPagedAttentionInput () {
  // auto batching method.
  const auto &paged_attention_options = all_paged_attention_options_[0UL];
  int64_t max_block_num_per_seq = static_cast<int64_t>(std::ceil(
      static_cast<ge::float32_t>(paged_attention_options->max_seq_len) / paged_attention_options->block_size));
  single_batch_paged_attention_inputs_.clear();
  single_batch_paged_attention_inputs_.emplace_back(ge::TensorDesc(ge::Shape({1, max_block_num_per_seq}),
                                                                   ge::FORMAT_ND, ge::DT_INT32));
  single_batch_paged_attention_inputs_data_.Init(1, max_block_num_per_seq);
  GE_ASSERT_SUCCESS(LLMUtils::UpdateInputTensor(
      0UL, 1, reinterpret_cast<uint8_t *>(single_batch_paged_attention_inputs_data_.block_table.data()),
      single_batch_paged_attention_inputs_[0UL]));
  return ge::SUCCESS;
}

ge::Status DecoderManager::RunDecoder(const std::vector<uint64_t> &req_ids,
                                      const std::vector<ge::Tensor> &inputs,
                                      std::vector<ge::Tensor> &outputs, uint64_t model_id) {
  GE_CHK_BOOL_RET_STATUS((!auto_batching_), ge::LLM_PARAM_INVALID, "This API is not supported in auto batching mode");
  GE_CHK_BOOL_RET_STATUS(CheckInputs(inputs, model_id) == ge::SUCCESS, ge::LLM_PARAM_INVALID, "Failed to check inputs");

  std::unique_lock<std::mutex> lk(mu_exec_model_);
  const auto tp_start = std::chrono::steady_clock::now();
  std::chrono::steady_clock::time_point tp_feed_end;
  int32_t batch_id = 0;
  if (!input_batch_id_dtypes_[model_id].empty()) {  // 交错执行
    GE_CHK_STATUS_RET(kv_cache_manager_.CheckAndGetBatchId(req_ids, batch_id, model_id), "Failed to get batch id");
    GE_CHK_STATUS_RET(kv_cache_manager_.CheckRequests(req_ids, batch_id, model_id), "Failed to check request ids");
    GE_CHK_STATUS_RET(decoder_model_executor_.ExecuteModelAsync(inputs, batch_id, model_id),
                      "Failed to execute decoder model, batch_id = %d",
                      batch_id);
    tp_feed_end = std::chrono::steady_clock::now();
    const auto cost_in_us = std::chrono::duration_cast<std::chrono::microseconds>(tp_feed_end - tp_start);
    GEEVENT("[LlmPerf] ExecuteModelAsync ended, batch_id = %d, elapsed_us = %ld", batch_id, cost_in_us.count());
    ge::Status ret = ge::SUCCESS;
    std::condition_variable done_cv;
    const auto callback = [&done_cv, &ret, &outputs](ge::Status status, std::vector<ge::Tensor> &ge_outputs) -> void {
      outputs = std::move(ge_outputs);
      ret = status;
      done_cv.notify_all();
    };
    decoder_model_executor_.RegisterCallback(std::move(callback));
    done_cv.wait(lk);  // wait时释放锁, 另一个线程可以在等待结果时下发另一个batch id的请求到NPU
    GE_CHK_STATUS_RET(ret, "Failed to fetch output, batch_id = %d", batch_id);
  } else {  // 非交错执行
    GE_CHK_STATUS_RET(kv_cache_manager_.CheckRequests(req_ids, batch_id, model_id), "Failed to check request ids");
    GE_CHK_STATUS_RET(decoder_model_executor_.ExecuteModelAsync(inputs, kInvalidBatchId, model_id),
                      "Failed to execute decoder model, batch_id = %d", batch_id);
    tp_feed_end = std::chrono::steady_clock::now();
    const auto cost_in_us = std::chrono::duration_cast<std::chrono::microseconds>(tp_feed_end - tp_start);
    GEEVENT("[LlmPerf] ExecuteModelAsync ended, batch_id = %d, elapsed_us = %ld", batch_id, cost_in_us.count());
    GE_CHK_STATUS_RET(decoder_model_executor_.GetModelOutput(outputs, model_id), "Failed to fetch model outputs");
  }
  lk.unlock();  // 尽早释放
  const auto tp_fetch_output_end = std::chrono::steady_clock::now();
  const auto cost_in_us = std::chrono::duration_cast<std::chrono::microseconds>(tp_fetch_output_end - tp_feed_end);
  GEEVENT("[LlmPerf] FetchOutput ended, batch_id = %d, elapsed_us = %ld", batch_id, cost_in_us.count());
  return ge::SUCCESS;
}

ge::Status DecoderManager::LinkClusters(const std::vector<ClusterInfo> &clusters, std::vector<ge::Status> &rets,
                                        const int32_t timeout) {
  ge::Status ret = link_manager_.LinkClusters(clusters, rets, timeout);
  GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "decoder link clusters failed");
  return ret;
}

ge::Status DecoderManager::UnlinkClusters(const std::vector<ClusterInfo> &clusters, std::vector<ge::Status> &rets,
                                          const int32_t timeout) {
  ge::Status ret = link_manager_.UnlinkClusters(clusters, LinkOperator::ClientUnlink, rets, timeout);
  GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "decoder unlink clusters failed");
  return ret;
}

size_t DecoderManager::GetNumFreeBlock(uint64_t model_id) {
  if (all_paged_attention_options_[model_id]->enable) {
    return all_block_space_managers_[model_id]->GetNumFreeBlock();
  }
  return 0U;
}
}  // namespace llm

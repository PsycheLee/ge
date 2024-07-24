/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "prompt/prompt_model_executor.h"
#include "graph/utils/tensor_adapter.h"
#include "common/util/mem_utils.h"
#include "common/llm_ge_api.h"
#include "common/llm_common.h"

namespace llm {
namespace {
constexpr uint32_t kDefaultGraphId = 0U;
constexpr size_t kDefaultInputFusionInputNum = 2UL;
}  // namespace
ge::Status PromptModelExecutor::ExecuteModelAsync(const std::vector<RunArgs> &run_args_list,
                                                  std::vector<ge::Tensor> &inputs) {
  ge::DataFlowInfo data_flow_info;
  ge::Tensor req_tensor = GenerateLLmReqInfoTensor(run_args_list);
  if (enable_input_fusion_) {
    GE_CHK_BOOL_RET_STATUS(nn_input_indices_.size() == kDefaultInputFusionInputNum, ge::LLM_PARAM_INVALID,
                           "input num should be 2 when enable input fusion");
    GELOGI("Begin to feed tensor data, inputs_indices:%u", nn_input_indices_.front());
    // enable input fusion, nn input num is 1
    auto ret = GeApi::GetInstance().FeedRawData(kDefaultGraphId, nn_input_indices_.front(), inputs, data_flow_info,
                                                wait_time_info_.nn_execute_wait_time);
    GE_CHK_STATUS_RET(ret, "Failed to feed data, inputs_indices:%u", nn_input_indices_.front());
    GELOGI("Begin to feed data, inputs_indices:%u", nn_input_indices_.back());
    ret = GeApi::GetInstance().FeedDataFlowGraph(kDefaultGraphId, {nn_input_indices_.back()}, {req_tensor},
                                                 data_flow_info, wait_time_info_.nn_execute_wait_time);
    GE_CHK_STATUS_RET(ret, "Failed to feed data, inputs_indices:%u", nn_input_indices_.back());
    return ge::SUCCESS;
  }
  inputs.emplace_back(std::move(req_tensor));
  GELOGI("Begin to feed data, inputs_indices:%s", ge::ToString(nn_input_indices_).c_str());
  auto ret = GeApi::GetInstance().FeedDataFlowGraph(kDefaultGraphId,
                                                    nn_input_indices_,
                                                    inputs,
                                                    data_flow_info,
                                                    wait_time_info_.nn_execute_wait_time);
  GE_CHK_STATUS_RET(ret, "Failed to feed data, inputs_indices:%s", ge::ToString(nn_input_indices_).c_str());
  GELOGI("Feed data successfully");
  return ge::SUCCESS;
}

ge::Status PromptModelExecutor::CheckNnFuncResultBeforeNn() const {
  const auto start = std::chrono::steady_clock::now();
  ge::DataFlowInfo data_flow_info;
  std::vector<ge::Tensor> outputs;
  ge::Status ret =
      GeApi::GetInstance().FetchDataFlowGraph(kDefaultGraphId,
                                              check_nn_output_indices_,
                                              outputs,
                                              data_flow_info, wait_time_info_.nn_execute_wait_time);
  GE_CHK_BOOL_RET_STATUS((ret == ge::SUCCESS) && (!outputs.empty()),
                         ge::FAILED,
                         "fetch check nn result failed, ret = %u, output num = %zu", ret, outputs.size());
  ret = LLMUtils::CheckOutputsRetCode(outputs);
  GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "nn func check failed when execute nn");
  const auto end = std::chrono::steady_clock::now();
  GELOGI("[LlmPerf] check nn func result success, execute_time_us: %ld",
         std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
  return ge::SUCCESS;
}

ge::Tensor PromptModelExecutor::GenerateLLmReqInfoTensor(const std::vector<RunArgs> &arg_list) {
  std::vector<LLMReqInfo> llm_reg_infos;
  for (const auto &arg : arg_list) {
    const uint64_t req_id = arg.req.GetReqId();
    const uint64_t prefix_id = arg.req.GetPrefixId();
    const uint64_t prompt_length = arg.req.GetPromptLength();
    const uint64_t model_id = arg.modelId;
    llm_reg_infos.emplace_back(LLMReqInfo{req_id, prefix_id, model_id, prompt_length});
  }
  const auto data_size = llm_reg_infos.size() * sizeof(LLMReqInfo);
  const std::vector<int64_t> dims{static_cast<int64_t>(data_size)};
  const ge::TensorDesc req_tensor_desc(ge::Shape(dims), ge::FORMAT_ND, ge::DT_UINT8);
  const ge::Tensor
      req_tensor(req_tensor_desc, ge::PtrToPtr<LLMReqInfo, uint8_t>(llm_reg_infos.data()), data_size);
  return req_tensor;
}

ge::Status PromptModelExecutor::FetchResult(const bool is_infer_prefix, vector<ge::Tensor> &outputs) {
  return is_infer_prefix ? FetchPrefixResult(outputs) : FetchInferenceResult(outputs);
}

ge::Status PromptModelExecutor::FetchNnResult(const vector<uint32_t> &output_indices,
                                              std::vector<ge::Tensor> &outputs) const {
  GE_CHK_STATUS_RET(CheckNnFuncResultBeforeNn(), "CheckNnFuncResultBeforeNn failed");
  ge::DataFlowInfo data_flow_info;
  GELOGI("Begin to fetch data, output_indices:%s", ge::ToString(output_indices).c_str());
  const auto ret = GeApi::GetInstance().FetchDataFlowGraph(kDefaultGraphId,
                                                           output_indices,
                                                           outputs,
                                                           data_flow_info,
                                                           wait_time_info_.nn_execute_wait_time);
  GE_CHK_STATUS_RET(ret, "Fetch NN result failed");
  GELOGI("fetch nn result successfully");
  return ge::SUCCESS;
}

ge::Status PromptModelExecutor::FetchPrefixResult(std::vector<ge::Tensor> &outputs) {
  GE_CHK_STATUS_RET_NOLOG(FetchNnResult(prefix_result_output_indices_, outputs));
  const auto execute_ret = *(ge::PtrToPtr<uint8_t, ge::Status>(outputs[0].GetData()));
  GE_CHK_STATUS(execute_ret, "Check prefix result failed");
  return execute_ret;
}

ge::Status PromptModelExecutor::FetchInferenceResult(std::vector<ge::Tensor> &outputs) {
  return FetchNnResult(nn_outputs_indices_, outputs);
}

void PromptModelExecutor::SetWaitTimeInfo(const DecoderWaitTimeInfo &wait_time_info) {
  wait_time_info_ = wait_time_info;
}

void PromptModelExecutor::SetNnInputIndices(const std::vector<uint32_t> &nn_input_indices) {
  nn_input_indices_ = nn_input_indices;
}

void PromptModelExecutor::SetCheckNnOutputIndices(const std::vector<uint32_t> &check_nn_output_indices) {
  check_nn_output_indices_ = check_nn_output_indices;
}

void PromptModelExecutor::SetPrefixResultOutputIndices(const std::vector<uint32_t> &prefix_result_output_indices) {
  prefix_result_output_indices_ = prefix_result_output_indices;
}

void PromptModelExecutor::SetNnOutputsIndices(const vector<uint32_t> &nn_outputs_indices) {
  nn_outputs_indices_ = nn_outputs_indices;
}

void PromptModelExecutor::SetEnableInputFusionInfo(const bool enable_input_fusion) {
  enable_input_fusion_ = enable_input_fusion;
}

ge::Status InferenceTask::ExecuteAsync(PromptModelExecutor &prompt_model) {
  tp_start_ = std::chrono::steady_clock::now();
  const auto ret = prompt_model.ExecuteModelAsync(run_args_list_, input_tensors_);
  const auto tp_feed_end = std::chrono::steady_clock::now();
  GEEVENT("execute graph async ended, ret = %u, requests = %s, feed_time_us = %ld",
          ret, RequestsDesc().c_str(),
          std::chrono::duration_cast<std::chrono::microseconds>(tp_feed_end - tp_start_).count());
  GE_CHK_STATUS(ret, "Fail to feed data, requests = %s", RequestsDesc().c_str());
  (void) CallbackOnError(ret);
  return ret;
}

void InferenceTask::Callback(const RunArgs &run_args, const ge::Status status, std::vector<ge::Tensor> &outputs) {
  if (run_args.callback != nullptr) {
    run_args.callback(TransRetToLlmCodes(status), outputs);
  }
}

ge::Status InferenceTask::CallbackOnError(const ge::Status status) {
  if (status != ge::SUCCESS) {
    for (const auto &run_args : run_args_list_) {
      std::vector<ge::Tensor> outputs;
      GELOGE(status, "Callback on error, ret:%d, req_id:%lu, prefix_id:%lu",
             status,
             run_args.req.GetReqId(),
             run_args.req.GetPrefixId());
      Callback(run_args, status, outputs);
      GEEVENT("[LlmPerf] callback ended, ret = %u, req_id:%lu, prefix_id:%lu, prompt_length:%lu",
              status, run_args.req.GetReqId(), run_args.req.GetPrefixId(), run_args.req.GetPromptLength());
    }
  }
  return status;
}

const std::string &InferenceTask::RequestsDesc() {
  if (requests_desc_.empty()) {
    std::vector<std::string> request_descs;
    for (const auto &run_args : run_args_list_) {
      std::stringstream ss;
      ss << "{req_id:" << run_args.req.GetReqId()
         << ", prefix_id:" << run_args.req.GetPrefixId()
         << ", prompt_length:" << run_args.req.GetPromptLength()
         << "}";
      request_descs.emplace_back(ss.str());
    }
    requests_desc_ = ge::ToString(request_descs);
  }
  return requests_desc_;
}

bool InferenceTask::IsPrefixInfer() const {
  const auto &first_req = run_args_list_.front();
  const uint64_t req_id = first_req.req.GetReqId();
  const uint64_t prefix_id = first_req.req.GetPrefixId();
  const bool is_prefix_infer = ((req_id == kInvalidReqId) && (prefix_id != kInvalidPrefixId));
  return is_prefix_infer;
}

ge::Status InferenceTask::Execute(PromptModelExecutor &prompt_model) {
  GE_CHK_STATUS_RET_NOLOG(ExecuteAsync(prompt_model));
  FetchAndCallback(prompt_model);
  return ge::SUCCESS;
}

const std::vector<RunArgs> &InferenceTask::GetRunArgsList() const {
  return run_args_list_;
}

ge::Status InferenceTask::FetchAndCallback(PromptModelExecutor &prompt_model) {
  // 1. Fetch outputs
  const bool prefix_infer_flag = IsPrefixInfer();
  std::vector<ge::Tensor> outputs;
  const auto ret = prompt_model.FetchResult(prefix_infer_flag, outputs);
  GE_CHK_STATUS(ret, "Failed to fetch result");
  GE_CHK_STATUS_RET(CallbackOnError(ret));
  const auto tp_end = std::chrono::steady_clock::now();

  // 2. Callback output
  return CallbackOutputs(tp_end, outputs);
}

ge::Status InferenceTask::CallbackOutputs(const std::chrono::steady_clock::time_point &tp_end,
                                          std::vector<ge::Tensor> &outputs) {
  const auto &run_args = run_args_list_.front();
  Callback(run_args, ge::SUCCESS, outputs);
  GEEVENT(
      "[LlmPerf] Success to execute prompt graph, requests = %s, execute_time_us: %ld, total_time_us: %ld",
      RequestsDesc().c_str(),
      std::chrono::duration_cast<std::chrono::microseconds>(tp_end - tp_start_).count(),
      std::chrono::duration_cast<std::chrono::microseconds>(tp_end - run_args.enqueue_time).count());
  return ge::SUCCESS;
}

SingleBatchInferenceTask::SingleBatchInferenceTask(RunArgs run_args) {
  input_tensors_ = std::move(run_args.input_tensor);
  run_args_list_.emplace_back(std::move(run_args));
}

AutoBatchInferenceTask::AutoBatchInferenceTask(std::vector<RunArgs> &run_args_list,
                                               std::vector<ge::Tensor> input_tensors) {
  run_args_list_ = std::move(run_args_list);
  input_tensors_ = std::move(input_tensors);
}

ge::Status AutoBatchInferenceTask::CallbackOutputs(const std::chrono::steady_clock::time_point &tp_end,
                                                   std::vector<ge::Tensor> &outputs) {
  // 1. disassemble outputs
  std::vector<std::vector<ge::Tensor>> output_tensors_per_req(run_args_list_.size());
  auto ret = CopyOutputs(outputs, output_tensors_per_req);
  GE_CHK_STATUS(ret, "Failed to copy outputs");
  GE_CHK_STATUS_RET_NOLOG(CallbackOnError(ret));

  // 2. callback
  const auto execute_time = std::chrono::duration_cast<std::chrono::microseconds>(tp_end - tp_start_).count();
  for (size_t batch_id = 0U; batch_id < run_args_list_.size(); ++batch_id) {
    auto &executor_args = run_args_list_[batch_id];
    const auto &req = executor_args.req;
    auto &output_tensors = output_tensors_per_req[batch_id];
    Callback(executor_args, ret, output_tensors);
    GEEVENT("[LlmPerf] callback ended, req_id:%lu, prefix_id:%lu, prompt_length:%lu, "
            "execute_time_us: %ld, total_time_us: %ld",
            req.GetReqId(), req.GetPrefixId(), req.GetPromptLength(),
            execute_time,
            std::chrono::duration_cast<std::chrono::microseconds>(tp_end - executor_args.enqueue_time).count());
  }
  return ge::SUCCESS;
}

ge::Status AutoBatchInferenceTask::CopyOutputs(std::vector<ge::Tensor> &outputs,
                                               std::vector<std::vector<ge::Tensor>> &output_tensors) {
  GELOGD("Copy output tensors start, batch_size = %zu", run_args_list_.size());
  for (size_t output_index = 0U; output_index < outputs.size(); ++output_index) {
    auto &output = outputs[output_index];
    auto ge_tensor = ge::TensorAdapter::AsGeTensor(output);
    auto &tensor_desc = ge_tensor.MutableTensorDesc();
    auto &shape = ge_tensor.MutableTensorDesc().MutableShape();
    GELOGD("Output[%zu] shape = [%s]", output_index, shape.ToString().c_str());
    GE_CHK_BOOL_RET_STATUS(shape.GetDim(0) >= static_cast<int64_t>(run_args_list_.size()), ge::FAILED,
                           "insufficient output batch size, index = %zu, shape = [%s], batch_size = %zu",
                           output_index, shape.ToString().c_str(), run_args_list_.size());
    shape.SetDim(0, 1);
    int64_t output_size = ge::GetSizeInBytes(shape.GetShapeSize(), tensor_desc.GetDataType());
    GE_CHK_BOOL_RET_STATUS(output_size >= 0, ge::FAILED,
                           "Failed to calc output tensor size, index = %zu, shape = %s",
                           output_index, shape.ToString().c_str());
    auto src_addr = output.GetData();
    for (size_t batch_index = 0U; batch_index < run_args_list_.size(); ++batch_index) {
      ge::GeTensor output_tensor(tensor_desc);
      constexpr size_t kMemAlignment = 64U;
      const auto output_buffer = ge::MakeShared<ge::AlignedPtr>(output_size, kMemAlignment);
      GE_CHECK_NOTNULL(output_buffer,
                       "Failed to allocate output buffer, output index = %zu, shape = %s",
                       output_index, shape.ToString().c_str());
      const auto ret = memcpy_s(output_buffer->MutableGet(), output_size, src_addr, output_size);
      GE_CHK_BOOL_RET_STATUS(ret == EOK, ge::FAILED, "Failed to copy output, size = %ld", output_size);
      GELOGD("Copy output[%zu] to batch_index[%zu] successfully", output_index, batch_index);
      output_tensor.SetData(output_buffer, output_size);
      output_tensors[batch_index].emplace_back(ge::TensorAdapter::AsTensor(output_tensor));
      src_addr += output_size;
    }
  }
  GELOGD("Copy output tensors ended");
  return ge::SUCCESS;
}

ManualBatchInferenceTask::ManualBatchInferenceTask(std::vector<RunArgs> run_args_list,
                                                   std::vector<ge::Tensor> input_tensors) {
  run_args_list_ = std::move(run_args_list);
  input_tensors_ = std::move(input_tensors);
}

ge::Status ManualBatchInferenceTask::CallbackOnError(const ge::Status status) {
  if (status != ge::SUCCESS) {
    std::vector<ge::Tensor> outputs;
    Callback(run_args_list_.front(), status, outputs);
    GELOGE(status, "Callback on error, ret:%d, requests = %s",
           status,
           RequestsDesc().c_str());
    GEEVENT("[LlmPerf] callback ended, ret = %u, requests = %s", status, RequestsDesc().c_str());
  }
  return status;
}
}  // namespace llm

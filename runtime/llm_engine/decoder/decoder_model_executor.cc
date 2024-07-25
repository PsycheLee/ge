/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "decoder/decoder_model_executor.h"
#include "graph/utils/tensor_adapter.h"
#include "graph/utils/tensor_utils.h"
#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "common/llm_ge_api.h"

namespace llm {
namespace {
constexpr uint32_t kGraphId = 0U;
}  // namespace
void DecoderModelExecutor::Initialize(const ModelDesc &model_desc) {
  std::vector<ModelDesc> model_desces = {model_desc};
  Initialize(model_desces);
}
void DecoderModelExecutor::Initialize(const std::vector<ModelDesc> &model_desces) {
  batch_sizes_.resize(model_desces.size(), 0);
  decoder_inputs_token_indices_.resize(model_desces.size());
  decoder_out_token_indices_.resize(model_desces.size());
  control_input_tensors_.resize(model_desces.size());
  batch_id_tensors_.resize(model_desces.size());
  execution_timeout_in_ms_ = model_desces[0UL].wait_time_info.nn_execute_wait_time;
  enable_inputs_fusion_.resize(model_desces.size(), false);
  for (size_t i = 0; i < model_desces.size(); ++i) {
    batch_sizes_[i] = model_desces[i].batch_size;
    decoder_inputs_token_indices_[i] = model_desces[i].decoder_inputs_token_indices;
    decoder_out_token_indices_[i] = model_desces[i].decoder_out_token_indices;
    control_input_tensors_[i] = model_desces[i].control_input_tensors;
    if (model_desces[i].batch_num > 1) {
      for (int32_t batch_id = 0U; batch_id < model_desces[i].batch_num; ++batch_id) {
        ge::TensorDesc ge_tensor_desc(ge::Shape{}, ge::FORMAT_ND, ge::DT_INT32);
        ge::Tensor tensor(ge_tensor_desc);
        (void) tensor.SetData(ge::PtrToPtr<int32_t, uint8_t>(&batch_id), sizeof(batch_id));
        batch_id_tensors_[i].emplace_back(std::move(tensor));
      }
    }
    enable_inputs_fusion_[i] = model_desces[i].enable_inputs_fusion;
  }
  fetch_ths_.emplace_back(&DecoderModelExecutor::CallbackThread, this, 0UL);
  output_tensor_sizes_.resize(model_desces.size());
  full_batch_output_tensor_sizes_.resize(model_desces.size());
  output_tensor_descs_.resize(model_desces.size());
  GELOGI("DecoderModelExecutor initialized, execution_timeout_in_ms = %d", execution_timeout_in_ms_);
}

void DecoderModelExecutor::Finalize() {
  (void) waiting_callbacks_.Push(nullptr);
  for (auto &fetch_th_ : fetch_ths_) {
    if (fetch_th_.joinable()) {
      fetch_th_.join();
    }
  }
  GELOGI("DecoderModelExecutor finalized");
}

ge::Status DecoderModelExecutor::ExecuteModelAsync(const std::vector<ge::Tensor> &inputs, int32_t batch_id,
                                                   uint64_t model_id) {
  ge::DataFlowInfo data_flow_info;
  GELOGI("decoder_inputs_token_indices_ size:%zu, tensor size:%zu", decoder_inputs_token_indices_[model_id].size(),
         inputs.size());
  auto input_tensors = inputs;
  if (batch_id >= 0) {
    input_tensors.emplace_back(batch_id_tensors_[model_id][static_cast<size_t>(batch_id)]);
  } else if (!control_input_tensors_[model_id].empty()) {
    input_tensors.emplace_back(control_input_tensors_[model_id].front());
  }
  if (model_id > 0UL) {
    std::vector<int64_t> dims{static_cast<int64_t>(sizeof(DecoderReqInfo) / sizeof(uint8_t))};
    ge::TensorDesc req_tensor_desc(ge::Shape(dims), ge::FORMAT_ND, ge::DT_UINT8);
    DecoderReqInfo info = {.model_id = model_id};
    ge::Tensor req_tensor(req_tensor_desc, ge::PtrToPtr<DecoderReqInfo, uint8_t>(&info), sizeof(DecoderReqInfo));
    input_tensors.emplace_back(req_tensor);
  }
  if (enable_inputs_fusion_[model_id]) {
    const auto &input_indices = decoder_inputs_token_indices_[model_id];
    // enable input fusion, nn input num is 1
    auto ret = GeApi::GetInstance().FeedRawData(kGraphId, input_indices.front(), inputs, data_flow_info,
                                                execution_timeout_in_ms_);
    GE_CHK_STATUS_RET(ret, "decoder graph feed raw data failed.");
    // enable input fusion, nn input num is 1
    std::vector<uint32_t> not_nn_indices(input_indices.begin() + 1, input_indices.end());
    if (not_nn_indices.empty()) {
      return ge::SUCCESS;
    }
    std::vector<ge::Tensor> not_nn_inputs(input_tensors.begin() + inputs.size(), input_tensors.end());
    ret = GeApi::GetInstance().FeedDataFlowGraph(kGraphId, not_nn_indices, not_nn_inputs, data_flow_info,
                                                 execution_timeout_in_ms_);
    GE_CHK_STATUS_RET(ret, "decoder graph feed data failed.");
    return ge::SUCCESS;
  }

  auto ret = GeApi::GetInstance().FeedDataFlowGraph(kGraphId, decoder_inputs_token_indices_[model_id], input_tensors,
                                                    data_flow_info, execution_timeout_in_ms_);
  GE_CHK_STATUS_RET(ret, "decoder graph feed data failed.");
  GELOGI("Decoder model feed inputs successfully");
  return ge::SUCCESS;
}

void DecoderModelExecutor::RegisterCallback(ge::RunAsyncCallback callback) {
  waiting_callbacks_.Push(std::move(callback));
}

void DecoderModelExecutor::CallbackThread(int64_t model_id) {
  while (true) {
    ge::RunAsyncCallback callback;
    if ((!waiting_callbacks_.Pop(callback)) || (callback == nullptr)) {
      break;
    }
    std::vector<ge::Tensor> outputs;
    ge::DataFlowInfo data_flow_info;
    auto ret = GeApi::GetInstance().FetchDataFlowGraph(kGraphId, decoder_out_token_indices_[model_id], outputs,
                                                       data_flow_info, execution_timeout_in_ms_);
    if (ret == ge::SUCCESS) {
      ret = CacheOutputTensorDescs(outputs);
    }
    callback(ret, outputs);
  }
  GEEVENT("Callback thread exit");
}

ge::Status DecoderModelExecutor::GetModelOutput(std::vector<ge::Tensor> &outputs, uint64_t model_id) {
  ge::DataFlowInfo data_flow_info;
  const auto ret = GeApi::GetInstance().FetchDataFlowGraph(kGraphId, decoder_out_token_indices_[model_id], outputs,
                                                           data_flow_info, execution_timeout_in_ms_);
  GE_CHK_STATUS_RET(ret, "decoder graph fetch data failed.");
  return ge::SUCCESS;
}

ge::Status DecoderModelExecutor::CacheOutputTensorDescs(const std::vector<ge::Tensor> &outputs, uint64_t model_id) {
  // invoke in a single thread
  if (!output_tensor_descs_[model_id].empty()) {
    // 校验新的tensor size与第一次缓存时一致
    GE_CHK_STATUS_RET_NOLOG(CheckOutputTensorSizes(outputs, model_id));
    return ge::SUCCESS;
  }

  std::vector<ge::GeTensorDesc> output_tensor_descs(outputs.size());
  output_tensor_sizes_[model_id].resize(outputs.size());
  full_batch_output_tensor_sizes_[model_id].resize(outputs.size());
  for (size_t i = 0U; i < outputs.size(); ++i) {
    auto &output_desc = output_tensor_descs[i];
    output_desc = ge::TensorAdapter::AsGeTensor(outputs[i]).GetTensorDesc();
    auto shape = output_desc.GetShape();
    constexpr size_t kDimBatch = 0;
    GE_CHK_BOOL_RET_STATUS(shape.GetDim(kDimBatch) == static_cast<int64_t>(batch_sizes_[model_id]),
                           ge::FAILED,
                           "Output [%zu] is invalid, batch dim = %ld, but expect %zu",
                           i, shape.GetDim(kDimBatch), batch_sizes_[model_id]);
    int64_t tensor_size = -1;
    GE_CHK_GRAPH_STATUS_RET(ge::TensorUtils::GetTensorSizeInBytes(output_desc, tensor_size),
                            "Failed to get tensor size, output index = %zu, shape = %s",
                            i, ge::ToString(shape.GetDims()).c_str());
    full_batch_output_tensor_sizes_[model_id][i] = static_cast<size_t>(tensor_size);

    constexpr int64_t kSingleBatchSize = 1;
    GE_CHK_GRAPH_STATUS_RET(shape.SetDim(kDimBatch, kSingleBatchSize),
                            "Failed to update tensor batch dim, input index = %zu, shape = %s",
                            i, ge::ToString(shape.GetDims()).c_str());
    output_desc.SetShape(shape);
    output_desc.SetOriginShape(shape);
    GE_CHK_GRAPH_STATUS_RET(ge::TensorUtils::GetTensorSizeInBytes(output_desc, tensor_size),
                            "Failed to get tensor size, output index = %zu, shape = %s",
                            i, ge::ToString(shape.GetDims()).c_str());
    output_tensor_sizes_[model_id][i] = static_cast<size_t>(tensor_size);
    GELOGI("Output index = %zu, shape = %s, single_batch_shape = [%s], dtype = %d, size = %zu",
           i,
           ge::ToString(outputs[i].GetTensorDesc().GetShape().GetDims()).c_str(),
           shape.ToString().c_str(),
           static_cast<int32_t>(output_desc.GetDataType()),
           output_tensor_sizes_[model_id][i]);
  }
  output_tensor_descs_[model_id] = std::move(output_tensor_descs);
  return ge::SUCCESS;
}

ge::Status DecoderModelExecutor::CheckOutputTensorSizes(const std::vector<ge::Tensor> &outputs, uint64_t model_id) {
  for (size_t i = 0U; i < outputs.size(); ++i) {
    const auto &output = outputs[i];
    GE_CHK_BOOL_RET_STATUS(output.GetSize() >= full_batch_output_tensor_sizes_[model_id][i],
                           ge::FAILED,
                           "Output [%zu] tensor size changed, cached size = %zu, current size = %zu",
                           i,
                           full_batch_output_tensor_sizes_[model_id][i],
                           output.GetSize());
  }
  return ge::SUCCESS;
}

ge::Status DecoderModelExecutor::TryPrepareOutputTensors(
    const std::vector<DecoderRequest> &requests,
    std::map<int32_t, std::vector<ge::Tensor>> &batch_index_to_output_tensors, uint64_t model_id) const {
  GE_CHK_BOOL_RET_SPECIAL_STATUS((output_tensor_descs_[model_id].empty()), ge::SUCCESS,
                                 "output tensor desc not cached yet");
  batch_index_to_output_tensors.clear(); // 每次根据当前的batch重新构造
  return PrepareOutputTensors(requests, batch_index_to_output_tensors);
}

ge::Status DecoderModelExecutor::PrepareOutputTensors(
    const std::vector<DecoderRequest> &requests,
    std::map<int32_t, std::vector<ge::Tensor>> &batch_index_to_output_tensors, uint64_t model_id) const {
  GE_CHK_BOOL_RET_SPECIAL_STATUS((!batch_index_to_output_tensors.empty()),
                                 ge::SUCCESS,
                                 "Output tensors already prepared");
  GELOGD("PrepareOutputTensors started");
  for (const auto &request : requests) {
    std::vector<ge::Tensor> single_batch_outputs;
    single_batch_outputs.reserve(output_tensor_descs_[model_id].size());
    const auto batch_index = request.batch_index;
    for (size_t i = 0U; i < output_tensor_descs_[model_id].size(); ++i) {
      constexpr size_t kMemAlignment = 64U;
      const auto output_size = output_tensor_sizes_[model_id][i];
      const auto output_buffer = ge::MakeShared<ge::AlignedPtr>(output_size, kMemAlignment);
      GE_ASSERT_NOTNULL(output_buffer);
      ge::GeTensor output_tensor(output_tensor_descs_[model_id][i]);
      output_tensor.SetData(output_buffer, output_size);
      single_batch_outputs.emplace_back(ge::TensorAdapter::AsTensor(output_tensor));
    }
    batch_index_to_output_tensors[batch_index] = std::move(single_batch_outputs);
  }
  GELOGD("PrepareOutputTensors ended successfully");
  return ge::SUCCESS;
}
}  // namespace

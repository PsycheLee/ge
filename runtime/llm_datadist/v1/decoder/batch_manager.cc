/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "decoder/batch_manager.h"
#include "graph/utils/tensor_adapter.h"
#include "graph/utils/tensor_utils.h"
#include "common/checker.h"
#include "common/ge_common/util.h"
#include "common/util/mem_utils.h"
#include "ge_common/string_util.h"
#include "common/llm_ge_api.h"

namespace llm {
ge::Status BatchInputAssembler::Initialize(const ModelDesc &model_desc) {
  GE_CHK_STATUS_RET(CheckModelDesc(model_desc), "Failed to validate model desc");
  num_inputs_ = model_desc.input_shapes.size();
  GE_CHK_STATUS_RET(ParseCopyArgs(model_desc), "Failed to parse copy args");
  inputs_batch_dim_index_ = model_desc.inputs_batch_dim_index;
  batch_input_tensors_.resize(inputs_batch_dim_index_.size());
  for (size_t i = 0U; i < inputs_batch_dim_index_.size(); ++i) {
    InitBatchInputTensors(model_desc.input_shapes[i], model_desc.input_dtypes[i], batch_input_tensors_[i]);
  }
  return ge::SUCCESS;
}

ge::Status BatchInputAssembler::CheckModelDesc(const ModelDesc &model_desc) {
  GE_ASSERT_TRUE(model_desc.input_shapes.size() == model_desc.input_dtypes.size(),
                 "[DecoderManager] input shape size:%zu mismatches input dtypes size:%zu",
                 model_desc.input_shapes.size(), model_desc.input_dtypes.size());
  GE_ASSERT_TRUE(model_desc.input_shapes.size() == model_desc.inputs_batch_dim_index.size(),
                 "[DecoderManager] input shape size:%lu mismatches input batch dim index size:%zu",
                 model_desc.input_shapes.size(), model_desc.inputs_batch_dim_index.size());
  return ge::SUCCESS;
}

void BatchInputAssembler::InitBatchInputTensors(const std::vector<int64_t> &dims,
                                                const ge::DataType data_type,
                                                ge::Tensor &input_tensor) {
  ge::Shape ge_shape(dims);
  ge::TensorDesc ge_tensor_desc(ge_shape);
  ge_tensor_desc.SetDataType(data_type);
  ge_tensor_desc.SetOriginShape(ge_shape);
  input_tensor.SetTensorDesc(ge_tensor_desc);
  int64_t input_size = 0;
  ge::TensorUtils::GetTensorMemorySizeInBytes(ge::TensorAdapter::TensorDesc2GeTensorDesc(ge_tensor_desc), input_size);
  std::vector<uint8_t> input_data(input_size, 0);
  input_tensor.SetData(input_data);
  GELOGI("Success to init batch input tensors, size:%zu, addr:%lu",
         input_tensor.GetSize(),
         ge::PtrToValue(input_tensor.GetData()));
}

ge::Status BatchInputAssembler::ParseCopyArgs(const ModelDesc &model_desc) {
  copy_times_.resize(num_inputs_);
  batch_strides_.resize(num_inputs_);
  batch_sizes_.resize(num_inputs_);
  input_sizes_.resize(num_inputs_);
  for (size_t i = 0; i < num_inputs_; ++i) {
    const auto &input_shape = model_desc.input_shapes[i];
    GE_CHK_STATUS_RET(CheckTensorSize(input_shape, model_desc.input_dtypes[i]),
                      "Check tensor size for input [%zu] failed", i);
    const int64_t batch_dim_index = model_desc.inputs_batch_dim_index[i];
    if (batch_dim_index == -1) {
      GELOGI("[DecoderManager] Input:%zu is not need batching", i);
      continue;
    }

    GE_CHK_BOOL_RET_STATUS(batch_dim_index < static_cast<int64_t>(input_shape.size()),
                           ge::PARAM_INVALID,
                           "[DecoderManager] batch dim index:%ld is out of range, dim size:%zu",
                           batch_dim_index, input_shape.size());
    uint64_t element_size = ge::GetSizeByDataType(model_desc.input_dtypes[i]);

    // overflow checked in CheckTensorSize
    copy_times_[i] =
        std::accumulate(input_shape.begin(),
                        input_shape.begin() + batch_dim_index,
                        1,
                        std::multiplies<int64_t>());
    batch_strides_[i] =
        std::accumulate(input_shape.begin() + batch_dim_index,
                        input_shape.end(),
                        element_size,
                        std::multiplies<int64_t>());
    batch_sizes_[i] =
        std::accumulate(input_shape.begin() + batch_dim_index + 1,
                        input_shape.end(),
                        element_size,
                        std::multiplies<int64_t>());
    input_sizes_[i] = copy_times_[i] * batch_sizes_[i];
    GELOGI("Input [%zu], shape = %s, batch_dim = %ld, copy_times = %lu, batch_stride = %lu, "
           "copy_size = %lu, single_tensor_size = %lu",
           i,
           ge::ToString(input_shape).c_str(),
           model_desc.inputs_batch_dim_index[i],
           copy_times_[i],
           batch_strides_[i],
           batch_sizes_[i],
           input_sizes_[i]);
  }
  return ge::SUCCESS;
}

ge::Status BatchInputAssembler::CheckTensorSize(const vector<int64_t> &dims, const ge::DataType data_type) {
  int64_t tensor_size = -1;
  const auto ret = ge::TensorUtils::CalcTensorMemSize(ge::GeShape(dims), ge::FORMAT_ND, data_type, tensor_size);
  GE_CHK_BOOL_RET_STATUS(ret == ge::GRAPH_SUCCESS,
                         ge::PARAM_INVALID,
                         "Invalid tensor shape: %s",
                         ge::ToString(dims).c_str());
  return ge::SUCCESS;
}

ge::Status BatchInputAssembler::AssembleInput(const std::vector<ge::Tensor> &inputs, const uint64_t batch_index) {
  GE_CHK_BOOL_RET_STATUS(inputs.size() == num_inputs_,
                         ge::PARAM_INVALID,
                         "Expect %zu inputs, but got %zu",
                         num_inputs_,
                         inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto &input_tensor = inputs[i];
    auto &batch_input_tensor = batch_input_tensors_[i];
    const int64_t batch_dim_index = inputs_batch_dim_index_[i];
    GE_CHK_BOOL_RET_STATUS(input_tensor.GetSize() >= input_sizes_[i],
                           ge::PARAM_INVALID, "input [%zu] tensor size (%zu) is invalid, expected size = %lu",
                           i, input_tensor.GetSize(), input_sizes_[i]);
    if (batch_dim_index == -1) {
      GELOGI("[DecoderManager] Input:%zu is not need batching", i);
      batch_input_tensor = input_tensor;
      continue;
    }

    uint64_t copy_times = copy_times_[i];
    uint64_t batch_stride = batch_strides_[i];
    uint64_t batch_size = batch_sizes_[i];
    for (size_t j = 0U; j < copy_times; ++j) {
      const auto offset_to_first_batch = j * batch_stride;
      const auto target_batch_offset = offset_to_first_batch + batch_index * batch_size;
      const auto dst_addr = batch_input_tensor.GetData() + target_batch_offset;
      const auto dst_max = batch_input_tensor.GetSize() - target_batch_offset;
      const auto src_addr = input_tensor.GetData() + j * batch_size;
      const auto copy_ret = memcpy_s(dst_addr, dst_max, src_addr, batch_size);
      GE_CHK_BOOL_RET_STATUS(copy_ret == EOK,
                             ge::FAILED,
                             "copy input_tensor data failed. dst_max = %lu, copy_size = %lu",
                             dst_max, batch_size);
    }
  }
  return ge::SUCCESS;
}

const std::vector<ge::Tensor> &BatchInputAssembler::GetInputTensors() const {
  return batch_input_tensors_;
}

ge::Status BatchManager::Initialize(const ModelDesc &model_desc) {
  GE_CHK_STATUS_RET_NOLOG(batch_inputs_.Initialize(model_desc));
  idle_batch_indices_.SetCapacity(model_desc.batch_size);
  idle_batch_indices_.Start();
  for (int32_t i = 0; i < model_desc.batch_size; ++i) {
    DecoderRequest decoder_request;
    decoder_request.batch_index = i;
    (void) idle_batch_indices_.Push(std::move(decoder_request), INT32_MAX); // will not block
  }
  return ge::SUCCESS;
}

void BatchManager::Finalize(std::vector<DecoderRequest> &unprocessed_requests) {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<DecoderRequest> unused;
  idle_batch_indices_.Stop(unused);
  for (auto &req_id_and_request : req_id_to_request_) {
    unprocessed_requests.emplace_back(std::move(req_id_and_request.second));
  }
  req_id_to_request_.clear();
}

bool BatchManager::WaitIdleBatchIndex(int32_t &batch_index, const int32_t timeout_in_ms) {
  DecoderRequest decoder_request;
  const auto wait_success = idle_batch_indices_.Pop(decoder_request, timeout_in_ms);
  if (wait_success) {
    batch_index = decoder_request.batch_index;
  }
  return wait_success;
}

ge::Status BatchManager::OccupyBatch(const int32_t batch_index, DecoderRequest &request) {
  const auto request_id = request.req.GetReqId();
  {
    std::lock_guard<std::mutex> lk(mu_);
    GE_CHK_STATUS_RET(batch_inputs_.AssembleInput(request.input_tensor, batch_index),
                      "Request [%lu] assemble input failed", request_id);
    req_id_to_batch_index_[request_id] = batch_index;
    batch_index_to_request_id_[batch_index] = request_id;
    request.input_tensor.clear();
    request.batch_index = batch_index;
    req_id_to_request_[request_id] = std::move(request);
  }
  GEEVENT("Request [%lu] take batch id [%d], batch index [%d]", request_id, batch_id_, batch_index);
  return ge::SUCCESS;
}

int32_t BatchManager::GetBatchIndex(const uint64_t request_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = req_id_to_batch_index_.find(request_id);
  return it != req_id_to_batch_index_.cend() ? it->second : -1;
}

ge::Status BatchManager::UpdateBatch(const int32_t batch_index, DecoderRequest &&request) {
  const auto request_id = request.req.GetReqId();
  request.batch_index = batch_index;
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = req_id_to_request_.find(request_id);
  // 上一轮没结束, 禁止相同的请求
  GE_CHK_BOOL_RET_STATUS(it == req_id_to_request_.cend(),
                         ge::LLM_REPEAT_REQUEST,
                         "prev request not finished, request id = %lu",
                         request_id);
  GE_CHK_STATUS_RET(batch_inputs_.AssembleInput(request.input_tensor, batch_index),
                    "Request [%lu] failed to added to batch [%d]", request_id, batch_index);
  request.input_tensor.clear();
  req_id_to_request_[request_id] = std::move(request);
  GELOGD("request id = %lu, batch index = %zu", request_id, batch_index);
  return ge::SUCCESS;
}

ge::Status BatchManager::CompleteRequest(const uint64_t request_id) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = req_id_to_batch_index_.find(request_id);
  if (it == req_id_to_batch_index_.cend()) {
    GELOGW("request id [%ld] does not existed", request_id);
    GEEVENT("request id [%ld] does not existed", request_id);
    return ge::SUCCESS;
  }
  // size 确保足够，不会超时
  const auto batch_index = it->second;
  GEEVENT("Request [%ld] was complete, release batch_id [%d], batch_index [%d]", request_id, batch_id_, batch_index);
  DecoderRequest decoder_request;
  decoder_request.batch_index = batch_index;
  GE_CHK_BOOL_RET_STATUS(idle_batch_indices_.Push(std::move(decoder_request), 0),
                         ge::FAILED,
                         "Failed to push to idle queue");
  (void) req_id_to_batch_index_.erase(it);
  (void) batch_index_to_request_id_.erase(batch_index);
  (void) req_id_to_request_.erase(request_id);
  return ge::SUCCESS;
}

bool BatchManager::CollectCurrentBatch(std::vector<DecoderRequest> &batched_request) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto batch_size = req_id_to_batch_index_.size();
  if (batch_size == 0U) {
    GELOGD("batch is empty");
    return false;
  }
  if (req_id_to_request_.size() == batch_size) {
    for (auto &req_id_and_request : req_id_to_request_) {
      batched_request.emplace_back(std::move(req_id_and_request.second));
    }
    req_id_to_request_.clear();
    return true;
  }
  GELOGW("Batch inputs not ready, waiting request ids = %s", GetRequestIdsInWaiting().c_str());
  return false;
}

bool BatchManager::IsEmpty() const {
  std::lock_guard<std::mutex> lk(mu_);
  return req_id_to_batch_index_.empty();
}

std::vector<DecoderRequest> BatchManager::PopAllTimeoutRequests() {
  std::lock_guard<std::mutex> lk(mu_);
  const auto tp_current = std::chrono::steady_clock::now();
  std::vector<DecoderRequest> timeout_reqs;
  for (auto it = req_id_to_request_.begin(); it != req_id_to_request_.end();) {
    const auto req_id = it->first;
    const auto &request = it->second;
    if (tp_current >= request.tp_timeout) {
      GELOGW("Request [%lu] in batch [%d] timed out", req_id, request.batch_index);
      timeout_reqs.emplace_back(std::move(it->second));
      it = req_id_to_request_.erase(it);
    } else {
      ++it;
    }
  }
  return timeout_reqs;
}

std::string BatchManager::GetRequestIdsInWaiting() const {
  // invoked while holding the lock
  std::vector<uint64_t> request_ids_in_waiting;
  for (const auto &batch_index_and_request_id : batch_index_to_request_id_) {
    const auto request_id = batch_index_and_request_id.second;
    if (req_id_to_request_.find(request_id) == req_id_to_request_.cend()) {
      request_ids_in_waiting.emplace_back(request_id);
    }
  }
  return ge::ToString(request_ids_in_waiting);
}

const std::vector<ge::Tensor> &BatchManager::GetInputTensors() const {
  return batch_inputs_.GetInputTensors();
}

size_t BatchManager::GetIdleBatchSize() const {
  return idle_batch_indices_.Size();
}

void BatchManager::SetBatchId(const int32_t batch_id) {
  batch_id_ = batch_id;
}
}  // namespace llm

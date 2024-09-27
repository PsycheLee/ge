/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_DECODER_BATCH_MANAGER_H_
#define AIR_RUNTIME_LLM_ENGINE_DECODER_BATCH_MANAGER_H_

#include "common/blocking_queue.h"
#include "common/llm_inner_types.h"
#include "common/llm_utils.h"
#include "common/llm_req_queue.h"

namespace llm {
struct ModelDesc {
  int32_t batch_size;
  int32_t batch_num;
  uint32_t inference_input_num;
  std::vector<std::vector<int64_t>> input_shapes;
  std::vector<ge::DataType> input_dtypes;
  std::vector<int64_t> inputs_batch_dim_index;
  std::vector<uint32_t> decoder_inputs_token_indices; // 包含nn, pp, control, batch_id
  std::vector<uint32_t> pull_kv_indices;
  std::vector<uint32_t> batch_indices;
  std::vector<uint32_t> decoder_out_token_indices;
  std::vector<uint32_t> pull_kv_out_indices;
  std::vector<uint32_t> merge_kv_out_indices;
  DecoderWaitTimeInfo wait_time_info;
  std::vector<ge::Tensor> control_input_tensors;
  bool enable_inputs_fusion;
};

class BatchInputAssembler {
 public:
  ge::Status Initialize(const ModelDesc &model_desc);
  ge::Status AssembleInput(const std::vector<ge::Tensor> &inputs, const uint64_t batch_index);
  const std::vector<ge::Tensor> &GetInputTensors() const;

 private:
  static ge::Status CheckModelDesc(const ModelDesc &model_desc);
  ge::Status ParseCopyArgs(const ModelDesc &model_desc);
  static void InitBatchInputTensors(const std::vector<int64_t> &dims,
                                    const ge::DataType data_type,
                                    ge::Tensor &input_tensor);
  static ge::Status CheckTensorSize(const std::vector<int64_t> &dims, const ge::DataType data_type);

  size_t num_inputs_ = 0UL;
  std::vector<ge::Tensor> batch_input_tensors_;
  std::vector<int64_t> inputs_batch_dim_index_;
  std::vector<uint64_t> copy_times_;
  std::vector<uint64_t> batch_strides_;
  std::vector<uint64_t> batch_sizes_;
  std::vector<uint64_t> input_sizes_;
};

class BatchManager {
 public:
  ge::Status Initialize(const ModelDesc &model_desc);
  void Finalize(std::vector<DecoderRequest> &unprocessed_requests);

  bool WaitIdleBatchIndex(int32_t &batch_index, const int32_t timeout_in_ms);
  ge::Status OccupyBatch(const int32_t batch_index, DecoderRequest &request);
  ge::Status UpdateBatch(const int32_t batch_index, DecoderRequest &&request);
  ge::Status CompleteRequest(const uint64_t request_id);
  int32_t GetBatchIndex(const uint64_t request_id) const;

  bool CollectCurrentBatch(std::vector<DecoderRequest> &batched_request);
  bool IsEmpty() const;
  size_t GetIdleBatchSize() const;
  std::vector<DecoderRequest> PopAllTimeoutRequests();
  const std::vector<ge::Tensor> &GetInputTensors() const;

  std::string GetRequestIdsInWaiting() const;
  void SetBatchId(const int32_t batch_id);

 private:
  mutable std::mutex mu_;
  int32_t batch_id_ = 0;
  BatchInputAssembler batch_inputs_;
  LlmReqQueue idle_batch_indices_;
  std::map<uint64_t, int32_t> req_id_to_batch_index_;
  std::map<int32_t, uint64_t> batch_index_to_request_id_;
  // 防止req_id_to_batch_index_中的信息在callback前因complete被删除, 这里冗余存储batch index
  std::map<uint64_t, DecoderRequest> req_id_to_request_;
};
}  // namespace llm
#endif  // AIR_RUNTIME_LLM_ENGINE_DECODER_BATCH_MANAGER_H_

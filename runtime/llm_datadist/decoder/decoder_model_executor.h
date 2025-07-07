/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_DECODER_DECODER_MODEL_EXECUTOR_H_
#define AIR_RUNTIME_LLM_ENGINE_DECODER_DECODER_MODEL_EXECUTOR_H_

#include <condition_variable>
#include <thread>
#include "common/blocking_queue.h"
#include "common/llm_inner_types.h"
#include "common/llm_utils.h"
#include "dflow/inc/data_flow/data_flow_operators.h"
#include "common/llm_blocking_queue.h"
#include "decoder/batch_manager.h"
#include "common/llm_req_queue.h"

namespace llm {
class DecoderModelExecutor {
 public:
  void Initialize(const ModelDesc &model_desc);
  void Initialize(const std::vector<ModelDesc> &model_desces);
  void Finalize();
  ge::Status ExecuteModelAsync(const std::vector<ge::Tensor> &inputs, int32_t batch_id = -1, uint64_t model_id = 0UL);
  ge::Status CacheOutputTensorDescs(const std::vector<ge::Tensor> &outputs, uint64_t model_id = 0UL);
//  ge::Status ExecuteModelAsync(const std::vector<ge::Tensor> &inputs, const int32_t batch_id, uint64_t model_id);
  void RegisterCallback(ge::RunAsyncCallback callback);
  ge::Status GetModelOutput(std::vector<ge::Tensor> &outputs, uint64_t model_id = 0UL);
  ge::Status TryPrepareOutputTensors(const std::vector<DecoderRequest> &requests,
                                     std::map<int32_t, std::vector<ge::Tensor>> &batch_index_to_output_tensors,
                                     uint64_t model_id = 0UL) const;
  ge::Status PrepareOutputTensors(const std::vector<DecoderRequest> &requests,
                                  std::map<int32_t, std::vector<ge::Tensor>> &batch_index_to_output_tensors,
                                  uint64_t model_id = 0UL) const;
 private:
  ge::Status CheckOutputTensorSizes(const std::vector<ge::Tensor> &outputs, uint64_t model_id);
  void CallbackThread(int64_t model_id);

  std::vector<std::thread> fetch_ths_;
  ge::BlockingQueue<ge::RunAsyncCallback> waiting_callbacks_;
  std::vector<size_t> batch_sizes_;
  int32_t execution_timeout_in_ms_ = -1;
  std::vector<std::vector<uint32_t>> decoder_inputs_token_indices_;
  std::vector<std::vector<uint32_t>> decoder_out_token_indices_;

  std::vector<std::vector<ge::GeTensorDesc>> output_tensor_descs_;
  std::vector<std::vector<size_t>> output_tensor_sizes_;
  std::vector<std::vector<size_t>> full_batch_output_tensor_sizes_;
  std::vector<std::vector<ge::Tensor>> control_input_tensors_;
  std::vector<std::vector<ge::Tensor>> batch_id_tensors_;
  std::vector<bool> enable_inputs_fusion_;
};
}  // namespace
#endif  // AIR_RUNTIME_LLM_ENGINE_DECODER_DECODER_MODEL_EXECUTOR_H_

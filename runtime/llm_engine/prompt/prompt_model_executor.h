/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_PROMPT_PROMPT_MODEL_EXECUTOR_H_
#define AIR_RUNTIME_LLM_ENGINE_PROMPT_PROMPT_MODEL_EXECUTOR_H_

#include <vector>
#include "common/llm_utils.h"
#include "common/llm_blocking_queue.h"
#include "common/llm_inner_types.h"
#include "common/flow_graph_manager.h"

namespace llm {
class PromptModelExecutor {
 public:
  ge::Status ExecuteModelAsync(const std::vector<RunArgs> &run_args_list, std::vector<ge::Tensor> &inputs);
  ge::Status FetchResult(const bool is_infer_prefix, std::vector<ge::Tensor> &outputs);
  void SetWaitTimeInfo(const DecoderWaitTimeInfo &wait_time_info);
  void SetNnInputIndices(const vector<uint32_t> &nn_input_indices);
  void SetCheckNnOutputIndices(const vector<uint32_t> &check_nn_output_indices);
  void SetPrefixResultOutputIndices(const vector<uint32_t> &prefix_result_output_indices);
  void SetNnOutputsIndices(const vector<uint32_t> &nn_outputs_indices);
  void SetEnableInputFusionInfo(const bool enable_input_fusion);

 private:
  static ge::Tensor GenerateLLmReqInfoTensor(const std::vector<RunArgs> &arg_list);
  ge::Status CheckNnFuncResultBeforeNn() const;
  ge::Status FetchNnResult(const std::vector<uint32_t> &output_indices, std::vector<ge::Tensor> &outputs) const;
  ge::Status FetchPrefixResult(std::vector<ge::Tensor> &outputs);
  ge::Status FetchInferenceResult(std::vector<ge::Tensor> &outputs);

  DecoderWaitTimeInfo wait_time_info_;
  std::vector<uint32_t> nn_input_indices_;
  std::vector<uint32_t> check_nn_output_indices_;
  std::vector<uint32_t> prefix_result_output_indices_;
  std::vector<uint32_t> nn_outputs_indices_;
  bool enable_input_fusion_{false};
};

class InferenceTask {
 public:
  InferenceTask() = default;
  virtual ~InferenceTask() = default;
  ge::Status ExecuteAsync(PromptModelExecutor &prompt_model);
  ge::Status Execute(PromptModelExecutor &prompt_model);
  ge::Status FetchAndCallback(PromptModelExecutor &prompt_model);
  const std::string &RequestsDesc();

  const vector<RunArgs> &GetRunArgsList() const;
  virtual ge::Status CallbackOnError(const ge::Status status);

 protected:
  virtual ge::Status CallbackOutputs(const std::chrono::steady_clock::time_point &tp_end,
                                     std::vector<ge::Tensor> &outputs);
  static void Callback(const RunArgs &run_args,
                       const ge::Status status,
                       std::vector<ge::Tensor> &outputs);
  bool IsPrefixInfer() const;

 protected:
  std::vector<ge::Tensor> input_tensors_;
  std::vector<RunArgs> run_args_list_;
  std::chrono::steady_clock::time_point tp_start_;

 private:
  std::string requests_desc_;
};

class SingleBatchInferenceTask : public InferenceTask {
 public:
  explicit SingleBatchInferenceTask(RunArgs run_args);
};

class AutoBatchInferenceTask : public InferenceTask {
 public:
  AutoBatchInferenceTask(std::vector<RunArgs> &run_args_list,
                         std::vector<ge::Tensor> input_tensors);

 protected:
  ge::Status CallbackOutputs(const std::chrono::steady_clock::time_point &tp_end, vector<ge::Tensor> &outputs) override;

 private:
  ge::Status CopyOutputs(std::vector<ge::Tensor> &outputs,
                         std::vector<std::vector<ge::Tensor>> &output_tensors);
};

class ManualBatchInferenceTask : public InferenceTask {
 public:
  ManualBatchInferenceTask(std::vector<RunArgs> run_args_list,
                           std::vector<ge::Tensor> input_tensors);
 protected:
  ge::Status CallbackOnError(const ge::Status status) override;
};
}  // namespace llm
#endif  // AIR_RUNTIME_LLM_ENGINE_PROMPT_PROMPT_MODEL_EXECUTOR_H_

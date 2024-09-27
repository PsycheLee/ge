/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_PROMPT_PROMPT_BATCH_MANAGER_H_
#define AIR_RUNTIME_LLM_ENGINE_PROMPT_PROMPT_BATCH_MANAGER_H_

#include <vector>
#include <cstdint>
#include <thread>
#include "external/graph/types.h"
#include "common/llm_utils.h"
#include "common/llm_blocking_queue.h"
#include "common/llm_inner_types.h"
#include "common/blocking_queue.h"
#include "prompt/prompt_model_executor.h"

namespace llm {
struct ModelIoDesc {
  int32_t batch_size;
  std::vector<std::vector<int64_t>> input_shapes;
  std::vector<ge::DataType> input_dtypes;
  std::vector<int64_t> inputs_batch_dim_index;
  std::string input_paddings;
};

class PromptBatchState {
 public:
  ge::Status Initialize(const ModelIoDesc &model_io_desc);
  void Add(RunArgs run_args);
  ge::Status PrepareInputs();
  void Reset();
  std::vector<RunArgs> &MutableRunArgsList() {
    return run_args_list_;
  }
  std::vector<ge::Tensor> &MutableInputTensors() {
    return batch_input_tensors_;
  }
  bool IsFull() const {
    return is_full_;
  }
  bool IsEmpty() const {
    return run_args_list_.empty();
  }

 private:
  struct PaddingValue {
    bool need_set_value = false;
    ge::DataType data_type = ge::DT_INT32;
    int32_t int_value = 0;
    float_t float_value = 0.0f;
    std::string value_str;
  };
  static ge::Status CollectDynamicDims(const std::vector<int64_t> &shape_dims,
                                       const int64_t batch_dim_index,
                                       std::vector<size_t> &dynamic_dims);
  ge::Status ParsePaddingValues(const ModelIoDesc &model_io_desc);
  ge::Status ParsePaddingValue(const size_t index, const std::string &value_str);
  ge::Status MergeInputs();
  ge::Status MergeInput(const size_t input_index);
  void UpdateDynamicDims(const size_t input_index, ge::GeShape &tensor_shape) const;
  ge::Status AllocateInputTensor(const size_t input_index,
                                 const ge::GeTensorDesc &tensor_desc,
                                 const ge::GeShape &tensor_shape,
                                 ge::GeTensor &input_tensor) const;
  size_t SizeAfterBatchDim(const size_t input_index, const std::vector<int64_t> &shape);
  static size_t CalcSubCopyTimesAndBlockSize(const std::vector<int64_t> &src_shape, const size_t batch_dim_index);
  ge::Status ParseCopyArgs(const ModelIoDesc &model_io_desc);

  uint64_t max_seq_len_ = 0;
  int32_t batch_size_ = -1;
  bool is_full_ = false;
  std::vector<RunArgs> run_args_list_;
  std::vector<ge::DataType> input_dtypes_;
  std::vector<std::vector<size_t>> seq_len_dims_;
  std::vector<ge::Tensor> batch_input_tensors_;
  std::vector<bool> input_is_dynamic_;
  std::vector<int64_t> batch_dim_indices_;
  std::vector<size_t> copy_times_;
  std::vector<size_t> dtype_sizes_;
  std::vector<PaddingValue> padding_values_;
};

class PromptBatchManager {
 public:
  ge::Status Initialize(const ModelIoDesc &model_io_desc,
                        ge::BlockingQueue<RunArgs> &request_queue,
                        ge::BlockingQueue<std::unique_ptr<InferenceTask>> &task_queue);
  void Finalize();
  ge::Status EnsureNotEmpty();

 private:
  void BatchThread();
  ge::Status SubmitBatch(std::unique_ptr<InferenceTask> &inference_task);

  ModelIoDesc model_io_desc_;
  std::thread batch_thread_;
  std::atomic_bool running_{true};
  ge::BlockingQueue<RunArgs> *request_queue_;
  ge::BlockingQueue<std::unique_ptr<InferenceTask>> *task_queue_;
  PromptBatchState batching_batch_;
  std::mutex mu_batching_;
  std::condition_variable cv_not_full_;
  std::condition_variable cv_not_empty_;
};

class PromptTaskQueueBase {
 public:
  PromptTaskQueueBase() = default;
  virtual ~PromptTaskQueueBase() = default;
  virtual void Finalize();
  virtual bool Push(RunArgs run_args) = 0;
  bool Push(std::unique_ptr<InferenceTask> inference_task);
  virtual size_t Size() const = 0;
  virtual bool Pop(std::unique_ptr<InferenceTask> &inference_task) = 0;

 protected:
  mutable ge::BlockingQueue<std::unique_ptr<InferenceTask>> task_queue_;
};

class PromptTaskQueue : public PromptTaskQueueBase {
 public:
  bool Push(RunArgs run_args) override;
  size_t Size() const override;
  bool Pop(std::unique_ptr<InferenceTask> &inference_task) override;
};

class BatchingPromptTaskQueue : public PromptTaskQueueBase {
 public:
  ge::Status Initialize(const ModelIoDesc &model_io_desc);
  void Finalize() override;
  bool Push(RunArgs run_args) override;
  size_t Size() const override;
  bool Pop(std::unique_ptr<InferenceTask> &inference_task) override;

 private:
  std::mutex mu_;
  PromptBatchManager batch_manager_;
  mutable ge::BlockingQueue<RunArgs> request_queue_;
};
}  // namespace llm
#endif  // AIR_RUNTIME_LLM_ENGINE_PROMPT_PROMPT_BATCH_MANAGER_H_

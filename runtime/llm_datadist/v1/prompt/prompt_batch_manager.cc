/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "prompt/prompt_batch_manager.h"
#include "common/plugin/ge_make_unique_util.h"
#include "tensor_adapter.h"
#include "tensor_utils.h"
#include "checker.h"
#include "base/common/compile_profiling/ge_call_wrapper.h"

namespace llm {
namespace {
constexpr size_t kDefaultCopyTimes = 1U;
constexpr int64_t kBatchDimIndexNone = -1;
constexpr size_t kValidItemSize = 2U;
constexpr size_t kMaxDimNumAfterDimIndex = 2U;
constexpr int64_t kWaitTimeInSec = 5U;
}  // namespace
ge::Status PromptBatchState::Initialize(const ModelIoDesc &model_io_desc) {
  batch_size_ = model_io_desc.batch_size;
  batch_dim_indices_ = model_io_desc.inputs_batch_dim_index;
  seq_len_dims_.resize(model_io_desc.input_shapes.size());
  input_dtypes_ = model_io_desc.input_dtypes;
  for (size_t input_index = 0U; input_index < model_io_desc.input_shapes.size(); ++input_index) {
    ge::Shape ge_shape(model_io_desc.input_shapes[input_index]);
    ge::TensorDesc ge_tensor_desc(ge_shape);
    ge_tensor_desc.SetDataType(model_io_desc.input_dtypes[input_index]);
    ge_tensor_desc.SetOriginShape(ge_shape);
    batch_input_tensors_.emplace_back(ge_tensor_desc);
    dtype_sizes_.emplace_back(ge::GetSizeByDataType(model_io_desc.input_dtypes[input_index]));
  }
  GE_CHK_STATUS_RET_NOLOG(ParseCopyArgs(model_io_desc));
  GE_CHK_STATUS_RET_NOLOG(ParsePaddingValues(model_io_desc));
  return ge::SUCCESS;
}

void PromptBatchState::Add(RunArgs run_args) {
  run_args_list_.emplace_back(std::move(run_args));
  const auto &llm_req = run_args_list_.back().req;
  if (llm_req.GetPromptLength() > max_seq_len_) {
    max_seq_len_ = llm_req.GetPromptLength();
  }

  if (((llm_req.GetPrefixId() != UINT64_MAX) && (llm_req.GetReqId() == UINT64_MAX)) ||
      (run_args_list_.size() == static_cast<size_t>(batch_size_))) {
    is_full_ = true;
  }
}

ge::Status PromptBatchState::PrepareInputs() {
  for (size_t input_index = 0U; input_index < batch_input_tensors_.size(); ++input_index) {
    auto input_tensor = ge::TensorAdapter::AsGeTensorShared(batch_input_tensors_[input_index]);
    auto &tensor_desc = input_tensor.MutableTensorDesc();
    auto &tensor_shape = tensor_desc.MutableShape();
    UpdateDynamicDims(input_index, tensor_shape);
    GE_CHK_STATUS_RET_NOLOG(AllocateInputTensor(input_index, tensor_desc, tensor_shape, input_tensor));
  }
  GE_CHK_STATUS_RET_NOLOG(MergeInputs());
  return ge::SUCCESS;
}

void PromptBatchState::Reset() {
  is_full_ = false;
  max_seq_len_ = 0;
  run_args_list_.clear();
}

ge::Status PromptBatchState::ParseCopyArgs(const ModelIoDesc &model_io_desc) {
  copy_times_.resize(model_io_desc.input_shapes.size(), kDefaultCopyTimes);
  for (size_t input_index = 0U; input_index < model_io_desc.input_shapes.size(); ++input_index) {
    const auto batch_dim_index = batch_dim_indices_[input_index];
    const auto &shape_dims = model_io_desc.input_shapes[input_index];
    GE_CHK_STATUS_RET(CollectDynamicDims(shape_dims, batch_dim_index, seq_len_dims_[input_index]),
                      "Failed to collect dynamic dims, input_index = %zu", input_index);
    GE_LOGW_IF((!seq_len_dims_[input_index].empty()) && (batch_dim_index == kBatchDimIndexNone),
               "Input[%zu] is dynamic shaped %s, but batch_dim_index = -1",
               input_index, ge::ToString(shape_dims).c_str());
    if (batch_dim_index >= 0) {
      const auto dim_index = static_cast<size_t>(batch_dim_index);
      GE_CHK_BOOL_RET_STATUS(dim_index < shape_dims.size(),
                             ge::LLM_PARAM_INVALID,
                             "Input[%zu] batch dim index (%ld) out of range [0, %zu)",
                             input_index, batch_dim_index, shape_dims.size());
      // (..., batch_dim, -1, -1) or (..., batch_dim, -1)
      GE_CHK_BOOL_RET_STATUS((shape_dims.size() - 1U - batch_dim_index) <= kMaxDimNumAfterDimIndex,
                             ge::LLM_PARAM_INVALID,
                             "No more than 2 dims are supported after batch_dim, "
                             "input_index = %zu, batch_dim_index = %ld, shape = %s",
                             input_index, batch_dim_index, ge::ToString(shape_dims).c_str());
      const auto copy_times = std::accumulate(shape_dims.cbegin(), shape_dims.cbegin() + batch_dim_index,
                                              1, std::multiplies<int64_t>());
      copy_times_[input_index] = static_cast<size_t>(copy_times);
      GELOGI("input_index = %zu, shape = %s, batch_dim_index = %ld, copy_times = %zu",
             input_index, ge::ToString(shape_dims).c_str(), batch_dim_index, copy_times_[input_index]);
    }
  }
  return ge::SUCCESS;
}

ge::Status PromptBatchState::CollectDynamicDims(const std::vector<int64_t> &shape_dims,
                                                const int64_t batch_dim_index,
                                                std::vector<size_t> &dynamic_dims) {
  for (size_t dim_idx = 0U; dim_idx < shape_dims.size(); ++dim_idx) {
    GE_CHK_BOOL_RET_STATUS(shape_dims[dim_idx] >= -1,
                           ge::LLM_PARAM_INVALID,
                           "Invalid shape dims: %s",
                           ge::ToString(shape_dims).c_str());
    if ((shape_dims[dim_idx] == -1) && (static_cast<int64_t>(dim_idx) != batch_dim_index)) {
      GE_CHK_BOOL_RET_STATUS(static_cast<int64_t>(dim_idx) > batch_dim_index,
                             ge::LLM_PARAM_INVALID,
                             "Dynamic dims are not supported before batch_dim, "
                             "batch_dim_index = %ld, shape = %s",
                             batch_dim_index, ge::ToString(shape_dims).c_str());
      dynamic_dims.emplace_back(dim_idx);
    }
  }
  return ge::SUCCESS;
}

ge::Status PromptBatchState::ParsePaddingValues(const ModelIoDesc &model_io_desc) {
  padding_values_.resize(model_io_desc.input_shapes.size());
  if (model_io_desc.input_paddings.empty()) {
    GELOGI("option %s not set, padding zero by default", LLM_OPTION_MODEL_INPUTS_PADDING);
    return ge::SUCCESS;
  }
  GELOGI("%s = %s", LLM_OPTION_MODEL_INPUTS_PADDING, model_io_desc.input_paddings.c_str());
  const auto paddings = ge::StringUtils::Split(model_io_desc.input_paddings, ';');
  for (const auto &padding : paddings) {
    const auto index_and_value = ge::StringUtils::Split(padding, ':');
    GE_CHK_BOOL_RET_STATUS(index_and_value.size() == kValidItemSize,
                           ge::LLM_PARAM_INVALID,
                           "element format should be ${index}:${value}, but value = %s, option_value = %s",
                           padding.c_str(), model_io_desc.input_paddings.c_str());
    size_t index = 0;
    GE_CHK_STATUS_RET(LLMUtils::ToNumber(index_and_value.front(), index),
                      "index not a number, value = %s, option_value = %s",
                      padding.c_str(), model_io_desc.input_paddings.c_str());
    GE_CHK_STATUS_RET(ParsePaddingValue(index, index_and_value.back()),
                      "Failed to parse padding value, value = %s, option_value = %s",
                      padding.c_str(), model_io_desc.input_paddings.c_str());
  }
  return ge::SUCCESS;
}

ge::Status PromptBatchState::ParsePaddingValue(const size_t index, const std::string &value_str) {
  GE_CHK_BOOL_RET_STATUS(index < padding_values_.size(),
                         ge::LLM_PARAM_INVALID,
                         "index (%zu) out of range [0, %zu)",
                         index, padding_values_.size());
  auto &padding_value = padding_values_[index];
  padding_value.data_type = input_dtypes_[index];
  const auto supported = ((padding_value.data_type == ge::DT_INT32) || (padding_value.data_type == ge::DT_FLOAT));
  GE_CHK_BOOL_RET_STATUS(supported, ge::LLM_PARAM_INVALID,
                         "Unsupported data type: %d",
                         static_cast<int32_t>(padding_value.data_type));
  if (padding_value.data_type == ge::DT_INT32) {
    GE_CHK_STATUS_RET_NOLOG(LLMUtils::ToNumber(value_str, padding_value.int_value));
  } else {
    GE_CHK_STATUS_RET_NOLOG(LLMUtils::ToNumber(value_str, padding_value.float_value));
  }
  padding_value.need_set_value = true;
  padding_value.value_str = value_str;
  GELOGI("input_index = %zu, padding value = %s", index, value_str.c_str());
  return ge::SUCCESS;
}

ge::Status PromptBatchState::AllocateInputTensor(const size_t input_index,
                                                 const ge::GeTensorDesc &tensor_desc,
                                                 const ge::GeShape &tensor_shape,
                                                 ge::GeTensor &input_tensor) const {
  // allocate tensor memory
  int64_t tensor_size = -1;
  GE_CHK_GRAPH_STATUS_RET(ge::TensorUtils::GetTensorSizeInBytes(tensor_desc, tensor_size),
                          "Failed to calc tensor size, index = %zu, shape = [%s]",
                          input_index, tensor_shape.ToString().c_str());
  GELOGD("input[%zu], shape = [%s], size = %ld", input_index, tensor_shape.ToString().c_str(), tensor_size);
  const auto &padding_value = padding_values_[input_index];
  if (padding_value.need_set_value) {  // padding部分需要设置为指定值
    if (padding_value.data_type == ge::DT_INT32) {
      std::vector<int32_t> value(tensor_shape.GetShapeSize(), padding_value.int_value);
      input_tensor.SetData(ge::PtrToPtr<int32_t, uint8_t>(value.data()), tensor_size);
    } else {
      std::vector<float> value(tensor_shape.GetShapeSize(), padding_value.float_value);
      input_tensor.SetData(ge::PtrToPtr<float_t, uint8_t>(value.data()), tensor_size);
    }
    GELOGD("input[%zu], tensor need padding, init tensor with value: %s",
           input_index, padding_value.value_str.c_str());
  } else {  // 保证size足够即可
    if (input_tensor.GetData().GetSize() < static_cast<size_t>(tensor_size)) {
      input_tensor.SetData(std::vector<uint8_t>(tensor_size, 0));
      GELOGD("Reallocate input tensor data, index = %zu, size = %ld", input_index, tensor_size);
    }
  }
  return ge::SUCCESS;
}

void PromptBatchState::UpdateDynamicDims(const size_t input_index, ge::GeShape &tensor_shape) const {
  const auto &seq_len_dims = seq_len_dims_[input_index];
  // update dynamic seq_len dims
  if (!seq_len_dims.empty()) {
    for (const auto dim_index : seq_len_dims) {
      tensor_shape.SetDim(dim_index, static_cast<int64_t>(max_seq_len_));
    }
  }
  // update dynamic batch_size dim
  if ((batch_size_ == -1) && (batch_dim_indices_[input_index] != -1)) {
    tensor_shape.SetDim(batch_dim_indices_[input_index], static_cast<int64_t>(run_args_list_.size()));
  }
}


ge::Status PromptBatchState::MergeInputs() {
  GELOGI("start to merge inputs, request_count = %zu", run_args_list_.size());
  for (size_t input_index = 0U; input_index < batch_input_tensors_.size(); ++input_index) {
    GE_CHK_STATUS_RET_NOLOG(MergeInput(input_index));
  }
  GELOGI("merge input ended successfully");
  return ge::SUCCESS;
}

ge::Status PromptBatchState::MergeInput(const size_t input_index) {
  auto &batch_input_tensor = batch_input_tensors_[input_index];
  const auto &dst_shape = batch_input_tensor.GetTensorDesc().GetShape().GetDims();
  const int64_t batch_dim_index = batch_dim_indices_[input_index];
  auto dst_base_addr = batch_input_tensor.GetData();
  GE_CHECK_NOTNULL(dst_base_addr);
  const auto dst_addr_end = dst_base_addr + batch_input_tensor.GetSize();
  if (batch_dim_index == kBatchDimIndexNone) {  // 不组batch的输入默认取第一个
    batch_input_tensors_[input_index] = run_args_list_.front().input_tensor[input_index];
    return ge::SUCCESS;
  }
  const size_t copy_times = copy_times_[input_index];
  const size_t dst_batch_size = SizeAfterBatchDim(input_index, dst_shape);
  const size_t dst_batch_stride = dst_batch_size * dst_shape[batch_dim_index];
  GELOGD("input_index = %zu, shape = %s, batch_dim_index = %ld, copy_times = %zu, dst_batch_size = %zu",
         input_index, ge::ToString(dst_shape).c_str(), batch_dim_index, copy_times, dst_batch_size);
  for (size_t batch_index = 0U; batch_index < run_args_list_.size(); ++batch_index) {
    const auto &src_tensor = run_args_list_[batch_index].input_tensor[input_index];
    const auto &src_shape = src_tensor.GetTensorDesc().GetShape().GetDims();
    const auto src_batch_size = SizeAfterBatchDim(input_index, src_shape);
    GELOGD("batch_index = %zu, shape = %s, src_batch_size = %zu",
           batch_index, ge::ToString(src_shape).c_str(), src_batch_size);
    auto src_addr = src_tensor.GetData();
    if (src_batch_size == dst_batch_size) {  // batch dim后shape相同
      for (size_t i = 0U; i < copy_times; ++i) {
        auto *dst_addr = dst_base_addr + dst_batch_size * batch_index + i * dst_batch_stride;
        const auto dst_max = static_cast<size_t>(dst_addr_end - dst_addr);
        const auto copy_ret = memcpy_s(dst_addr, dst_max, src_addr, src_batch_size);
        GE_CHK_BOOL_RET_STATUS(copy_ret == EOK, ge::FAILED,
                               "Failed to copy input, input_index = %zu, batch_index = %zu, "
                               "dst_max = %zu, copy_size = %zu, dst_shape = %s, src_shape = %s",
                               input_index, batch_index, dst_max, src_batch_size,
                               ge::ToString(dst_shape).c_str(), ge::ToString(src_shape).c_str());
        src_addr += src_batch_size;
      }
      continue;
    }
    // batch dim后shape不同, 需要分多次拷贝
    const auto sub_copy_times = CalcSubCopyTimesAndBlockSize(src_shape, batch_dim_index);
    const auto sub_copy_stride = dst_shape.back() * dtype_sizes_[input_index];
    const auto block_size = src_shape.back() * dtype_sizes_[input_index];
    GELOGD("sub_copy_times = %zu, sub_copy_stride = %zu, block_size = %zu",
           sub_copy_times, sub_copy_stride, block_size);
    for (size_t i = 0U; i < copy_times; ++i) {
      for (size_t j = 0U; j < sub_copy_times; ++j) {
        auto *dst_addr = dst_base_addr + dst_batch_size * batch_index + i * dst_batch_stride + j * sub_copy_stride;
        const auto dst_max = static_cast<size_t>(dst_addr_end - dst_addr);
        const auto copy_ret = memcpy_s(dst_addr, dst_max, src_addr, block_size);
        GE_CHK_BOOL_RET_STATUS(copy_ret == EOK, ge::FAILED,
                               "Failed to copy input, input_index = %zu, batch_index = %zu, "
                               "dst_max = %zu, copy_size = %zu, dst_shape = %s, src_shape = %s",
                               input_index, batch_index, dst_max, block_size,
                               ge::ToString(dst_shape).c_str(), ge::ToString(src_shape).c_str());
        src_addr += block_size;
      }
    }
  }
  return ge::SUCCESS;
}

size_t PromptBatchState::SizeAfterBatchDim(const size_t input_index, const std::vector<int64_t> &shape) {
  auto batch_dim_index = std::max(batch_dim_indices_[input_index], 0L);
  return std::accumulate(shape.cbegin() + batch_dim_index + 1,
                         shape.cend(),
                         dtype_sizes_[input_index],
                         std::multiplies<int64_t>());
}

size_t PromptBatchState::CalcSubCopyTimesAndBlockSize(const std::vector<int64_t> &src_shape,
                                                      const size_t batch_dim_index) {
  // (..., batch_dim, -1) , (..., batch_dim, -1, -1)
  return (src_shape.size() - batch_dim_index == 2U) ? 1U : src_shape[src_shape.size() - 2U];
}

ge::Status PromptBatchManager::Initialize(const ModelIoDesc &model_io_desc,
                                          ge::BlockingQueue<RunArgs> &request_queue,
                                          ge::BlockingQueue<std::unique_ptr<InferenceTask>> &task_queue) {
  model_io_desc_ = model_io_desc;
  request_queue_ = &request_queue;
  task_queue_ = &task_queue;
  GE_CHK_STATUS_RET(batching_batch_.Initialize(model_io_desc), "Failed to init batch state");
  batch_thread_ = std::thread(&PromptBatchManager::BatchThread, this);
  return ge::SUCCESS;
}

void PromptBatchManager::Finalize() {
  running_ = false;
  cv_not_empty_.notify_all();
  if (batch_thread_.joinable()) {
    batch_thread_.join();
  }
}

void PromptBatchManager::BatchThread() {
  SET_THREAD_NAME(pthread_self(), "ge_llm_batch");
  while (running_) {
    {
      std::unique_lock<std::mutex> lk(mu_batching_);
      bool wait_ret = false;
      while (!wait_ret) {
        wait_ret = cv_not_full_.wait_for(lk, std::chrono::seconds(kWaitTimeInSec), [this]() -> bool {
          return !batching_batch_.IsFull() || !running_;
        });
      }
    }
    RunArgs run_args;
    if (running_ && request_queue_->Pop(run_args)) {
      std::unique_ptr<InferenceTask> inference_task;
      {
        std::lock_guard<std::mutex> lk(mu_batching_);
        batching_batch_.Add(std::move(run_args));
        if (batching_batch_.IsFull()) {
          GELOGD("batch is full, start to submit requests, size = %zu", batching_batch_.MutableRunArgsList().size());
          GE_CHK_STATUS(SubmitBatch(inference_task), "Failed to submit batch");
        }
      }
      if (inference_task != nullptr) {
        task_queue_->Push(std::move(inference_task));
      }
      cv_not_empty_.notify_all();
    }
  }
}

ge::Status PromptBatchManager::EnsureNotEmpty() {
  std::unique_lock<std::mutex> lk(mu_batching_);
  bool wait_ret = false;
  while (!wait_ret) {
    wait_ret = cv_not_empty_.wait_for(lk, std::chrono::seconds(kWaitTimeInSec), [this]() -> bool {
      return (task_queue_->Size() > 0U) || (!batching_batch_.IsEmpty()) || (!running_);
    });
  }
  GE_CHK_BOOL_RET_SPECIAL_STATUS((!running_), ge::LLM_ENGINE_FINALIZED, "already stopped");
  ge::Status ret = ge::SUCCESS;
  if (task_queue_->Size() == 0U) {  // batching_batch_ not empty
    GELOGD("start to submit requests, size = %zu", batching_batch_.MutableRunArgsList().size());
    std::unique_ptr<InferenceTask> inference_task;
    ret = SubmitBatch(inference_task);
    GE_CHK_STATUS_RET(ret, "Failed to submit current batch");
    lk.unlock();
    task_queue_->Push(std::move(inference_task));
  }
  return ret;
}

ge::Status PromptBatchManager::SubmitBatch(std::unique_ptr<InferenceTask> &inference_task) {
  GE_CHK_BOOL_RET_STATUS(running_, ge::FAILED, "already stopped");
  ge::Status ret = ge::SUCCESS;
  auto &run_args_list = batching_batch_.MutableRunArgsList();
  auto guard_callback = [this, &ret, &run_args_list]() {
    AutoBatchInferenceTask(run_args_list, {}).CallbackOnError(ret);
    batching_batch_.Reset();
    cv_not_full_.notify_all();
  };
  GE_MAKE_GUARD(run_args_list, guard_callback);
  ret = batching_batch_.PrepareInputs();
  GE_CHK_STATUS_RET(ret, "Failed to prepare inputs");
  auto &input_tensors = batching_batch_.MutableInputTensors();
  inference_task = ge::MakeUnique<AutoBatchInferenceTask>(run_args_list, input_tensors);
  ret = (inference_task != nullptr) ? ge::SUCCESS : ge::MEMALLOC_FAILED;
  GE_CHK_STATUS_RET(ret, "Failed to create inference task");
  return ge::SUCCESS;
}

void PromptTaskQueueBase::Finalize() {
  task_queue_.Stop();
}

bool PromptTaskQueueBase::Push(std::unique_ptr<InferenceTask> inference_task) {
  GELOGD("push task, request = %s", inference_task->RequestsDesc().c_str());
  return task_queue_.Push(std::move(inference_task));
}

bool PromptTaskQueue::Push(RunArgs run_args) {
  auto task = ge::MakeUnique<SingleBatchInferenceTask>(std::move(run_args));
  GE_ASSERT_NOTNULL(task);
  GELOGD("push task, request = %s", task->RequestsDesc().c_str());
  return task_queue_.Push(std::move(task));
}

bool PromptTaskQueue::Pop(unique_ptr<InferenceTask> &inference_task) {
  return task_queue_.Pop(inference_task);
}

size_t PromptTaskQueue::Size() const {
  return task_queue_.Size();
}

ge::Status BatchingPromptTaskQueue::Initialize(const ModelIoDesc &model_io_desc) {
  task_queue_.SetMaxSize(1);  // 不用提前组太多batch
  return batch_manager_.Initialize(model_io_desc, request_queue_, task_queue_);
}

void BatchingPromptTaskQueue::Finalize() {
  PromptTaskQueueBase::Finalize();
  request_queue_.Stop();
  batch_manager_.Finalize();
}

bool BatchingPromptTaskQueue::Push(RunArgs run_args) {
  GELOGD("push request, req_id = %lu, prefix_id = %lu", run_args.req.GetReqId(), run_args.req.GetPrefixId());
  return request_queue_.Push(std::move(run_args));
}

bool BatchingPromptTaskQueue::Pop(unique_ptr<InferenceTask> &inference_task) {
  const auto ret = batch_manager_.EnsureNotEmpty();
  return ret == ge::SUCCESS ? task_queue_.Pop(inference_task) : false;
}

size_t BatchingPromptTaskQueue::Size() const {
  return request_queue_.Size();
}
}  // namespace llm

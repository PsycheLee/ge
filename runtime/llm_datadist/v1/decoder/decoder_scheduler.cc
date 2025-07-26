/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "decoder/decoder_scheduler.h"
#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "common/llm_common.h"
#include "base/common/compile_profiling/ge_call_wrapper.h"

namespace llm {
namespace {
constexpr uint32_t kGraphId = 0U;
constexpr int32_t kWaitNewRequestTimeoutInMs = 5000;
constexpr int32_t kWaitNewBatchTimeoutInMs = 200;
constexpr int32_t kEvictIntervalInMs = 200;
constexpr uint64_t kPagedAttentionTensorNum = 1UL;
}  // namespace

ge::Status DecoderScheduler::Initialize(const ModelDesc &model_desc,
                                        std::shared_ptr<PagedAttentionOptions> &paged_attention_options,
                                        std::shared_ptr<BlockSpaceManager> &block_space_manager) {
  wait_time_info_ = model_desc.wait_time_info;
  batch_states_ = std::vector<BatchManager>(model_desc.batch_num);
  merge_kv_mu_per_batch_ = std::vector<std::mutex>(model_desc.batch_num);
  batch_size_ = model_desc.batch_size;
  inference_input_num_ = model_desc.inference_input_num;
  paged_attention_options_ = paged_attention_options;
  block_space_manager_ = block_space_manager;
  kv_cache_manager_.Initialize(model_desc, paged_attention_options, block_space_manager);
  model_executor_.Initialize(model_desc);
  for (size_t batch_id = 0U; batch_id < batch_states_.size(); ++batch_id) {
    GE_CHK_STATUS_RET_NOLOG(batch_states_[batch_id].Initialize(model_desc));
    auto batch_id_int = static_cast<int32_t>(batch_id);
    batch_states_[batch_id].SetBatchId(batch_id_int);
  }
  GE_CHK_STATUS_RET_NOLOG(InitPagedAttentionInput());

  prepare_q_.Start();
  running_.store(true);
  timeout_request_evict_thread_ = std::thread(&DecoderScheduler::TimeoutRequestEvictThread, this);
  pull_kv_thread_ = std::thread(&DecoderScheduler::SyncKvThread, this);
  if (batch_states_.size() == 1U) {
    inference_thread_ = std::thread(&DecoderScheduler::InferenceThread, this);
  } else {
    inference_thread_ = std::thread(&DecoderScheduler::PipelineInferenceThread, this);
  }
  GELOGI("Scheduler initialized");
  return ge::SUCCESS;
}

void DecoderScheduler::Finalize() {
  GEEVENT("Scheduler finalize start");
  running_ = false;
  cv_.notify_all();
  batch_full_cv_.notify_all();
  std::vector<DecoderRequest> unprocessed_requests;
  prepare_q_.Stop(unprocessed_requests);
  if (pull_kv_thread_.joinable()) {
    pull_kv_thread_.join();
  }
  if (inference_thread_.joinable()) {
    inference_thread_.join();
  }
  model_executor_.Finalize();
  if (timeout_request_evict_thread_.joinable()) {
    timeout_request_evict_thread_.join();
  }
  for (auto &batch_state : batch_states_) {
    batch_state.Finalize(unprocessed_requests);
  }
  CallbackOnError(unprocessed_requests, ge::LLM_ENGINE_FINALIZED);
  GEEVENT("Scheduler finalized successfully");
}

ge::Status DecoderScheduler::DispatchRequest(DecoderRequest request) {
  const auto request_id = request.req.GetReqId();
  request.tp_request_start = std::chrono::steady_clock::now();
  request.tp_timeout = request.tp_request_start + std::chrono::milliseconds(wait_time_info_.process_req_wait_time);
  const auto req_id = request.req.GetReqId();
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = req_id_to_step_id_and_batch_id_.find(req_id);
  // case1. 该request的第一次请求，加入Prepare队列等待调度
  if (it == req_id_to_step_id_and_batch_id_.cend()) {
    GELOGD("request id [%ld] not in batch, add to prepare queue", request_id);
    (void) req_id_to_step_id_and_batch_id_.emplace(request.req.GetReqId(), std::make_pair(0, -1));
    // 超时通过API接口返回，不需要callback
    request.step_id = 0;
    const auto push_success = prepare_q_.Push(std::move(request), wait_time_info_.process_req_wait_time);
    GE_CHK_BOOL_RET_STATUS(push_success, ge::FAILED,
                           "Request [%lu] request queue is full, enqueue timeout", request_id);
    GEEVENT("Request [%lu] added to prepare queue", request_id);
    return ge::SUCCESS;
  }

  // case2. 在batch中的请求，直接组batch
  // 失败通过接口返回, 不回调
  const auto batch_id = it->second.second;
  auto &batch_state = batch_states_[batch_id];
  int32_t batch_index = batch_state.GetBatchIndex(request_id);  // request must in batch
  request.step_id = ++it->second.first;
  GE_CHK_STATUS_RET_NOLOG(batch_state.UpdateBatch(batch_index, std::move(request)));
  cv_.notify_all();
  GEEVENT("Request [%lu] added to batch", request_id);
  return ge::SUCCESS;
}

ge::Status DecoderScheduler::CompleteRequest(const uint64_t request_id) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = req_id_to_step_id_and_batch_id_.find(request_id);
  auto ret = ge::SUCCESS;
  if (it != req_id_to_step_id_and_batch_id_.cend()) {
    const auto batch_id = it->second.second;
    if (batch_id >= 0) {
      ret = batch_states_[it->second.second].CompleteRequest(request_id);
    }
    (void) req_id_to_step_id_and_batch_id_.erase(it);
    cv_.notify_all();
    batch_full_cv_.notify_all();
  }
  return ret;
}

void DecoderScheduler::InferenceThread() {
  SET_THREAD_NAME(pthread_self(), "ge_llm_infer");
  GELOGI("process thread started");
  while (running_) {
    // 1. 等待当前batch中的输入都就绪
    // 此处需要与MergeKV互斥, 需要确保merge kv后在当前一轮被执行掉
    std::unique_lock<std::mutex> lk(merge_kv_mu_per_batch_.front());
    std::vector<DecoderRequest> requests; // 当前step, batch中包含的Requests
    if (!CollectCurrentBatch(lk, requests)) {
      // 没有组成新batch, 获取batch中已经超时的Request，并回调
      lk.unlock(); // 处理回调同时可以copy KV
      CallbackOnError(requests, ge::LLM_WAIT_PROC_TIMEOUT);
      continue;
    }

    // 2. 执行增量推理
    // 此时batch中所有非idle的batch index已经更新到当前iteration的输入
    // 所以不会有其他更新
    std::vector<ge::Tensor> outputs;
    std::map<int32_t, std::vector<ge::Tensor>> batch_index_to_output_tensors;
    const auto ret = ExecuteModel(requests, outputs, batch_index_to_output_tensors);

    // 3. callback
    lk.unlock();  // 释放merge_kv_mu_, 可以在callback同步执行merge kv的操作
    (void) CallbackOutputs(requests, ret, outputs, batch_index_to_output_tensors);
  }
  GEEVENT("process thread ended");
}

void DecoderScheduler::PipelineInferenceThread() {
  SET_THREAD_NAME(pthread_self(), "ge_llm_inferp");
  GELOGI("process thread started");
  int32_t batch_id = -1;
  const auto num_batches = static_cast<int32_t>(batch_states_.size());
  while (WaitForAnyRequest()) {
    // Next batch state
    batch_id = (batch_id + 1) % num_batches;
    GELOGD("process batch[%d]", batch_id);

    // 1. 等待当前batch中的输入都就绪
    // 此处需要与MergeKV互斥, 需要确保merge kv后在当前一轮被执行掉
    auto &batch_state = batch_states_[batch_id];
    std::vector<DecoderRequest> requests; // 当前step, batch中包含的Requests
    std::unique_lock<std::mutex> lk(merge_kv_mu_per_batch_[batch_id]);
    if (!CollectCurrentBatch(lk, batch_state, requests)) {
      // 当前batch为空, 继续尝试下一个batch
      continue;
    }

    // 2. 执行增量推理
    auto ret = ExecuteModelAsync(batch_state, batch_id, requests, std::move(lk));
    CallbackIfError(requests, ret);
  }
  GEEVENT("process thread ended");
}

void DecoderScheduler::SyncKvThread() {
  SET_THREAD_NAME(pthread_self(), "ge_llm_synckv");
  GEEVENT("SyncKV thread started");
  while (running_) {
    DecoderRequest request;
    if (!prepare_q_.Pop(request, kWaitNewRequestTimeoutInMs)) {
      GELOGD("No new request");
      continue;
    }

    const auto ret = SyncKv(request);
    (void) CallbackIfError(request, ret);
  }
  GEEVENT("SyncKV thread ended");
}

void DecoderScheduler::TimeoutRequestEvictThread() {
  SET_THREAD_NAME(pthread_self(), "ge_llm_evict");
  GELOGI("TimeoutRequestsEvictThread started");
  while (running_) {
    const auto timeout_requests = prepare_q_.ExtractTimeoutRequests();
    CallbackOnError(timeout_requests, ge::LLM_WAIT_PROC_TIMEOUT);
    std::this_thread::sleep_for(std::chrono::milliseconds(kEvictIntervalInMs));
  }
  GELOGI("TimeoutRequestsEvictThread ended");
}

bool DecoderScheduler::WaitForAnyRequest() {
  std::unique_lock<std::mutex> lk(mu_);
  cv_.wait(lk, [this]() -> bool {
    return HasAnyRequest() || (!running_);
  });
  return running_;
}

ge::Status DecoderScheduler::SyncKv(DecoderRequest &request) {
  const auto req_id = request.req.GetReqId();
  GELOGD("Request [%lu] Sync kv start", req_id);
  // 1. 拉取kv到local device cache
  auto ret = kv_cache_manager_.PullKv(request.req, wait_time_info_.sync_kv_wait_time);
  GE_CHK_STATUS_RET(ret, "Request [%lu] failed to pull KV", req_id);

  const auto time_left = GetLeftTimeInMs(request);
  GE_CHK_BOOL_RET_STATUS(time_left > 0, ge::LLM_WAIT_PROC_TIMEOUT, "Request [%lu] timed out after pull KV", req_id);

  // 2. 等待空闲batch index
  int32_t idle_batch_id = 0;
  int32_t idle_batch_index = -1;
  bool wait_success;
  if (batch_states_.size() == 1U) {
    wait_success = batch_states_.front().WaitIdleBatchIndex(idle_batch_index, time_left);
  } else {
    wait_success = WaitIdleBatchIndex(idle_batch_id, idle_batch_index, time_left);
  }
  GE_CHK_BOOL_RET_STATUS(wait_success,
                         ge::LLM_WAIT_PROC_TIMEOUT,
                         "Request [%lu] failed to get an idle batch index in [%d] ms",
                         req_id, time_left);

  // 等待device空闲(防止被推理覆盖)
  // 3. Merge KV到batch中
  std::lock_guard<std::mutex> lk_merge_kv(merge_kv_mu_per_batch_[idle_batch_id]);
  ret = MergeKv(request, idle_batch_id, idle_batch_index);
  GELOGD("Request [%lu] Sync kv ended, ret = %u", req_id, ret);
  return ret;
}

bool DecoderScheduler::WaitIdleBatchIndex(int32_t &batch_id, int32_t &batch_index, const int32_t timeout_in_ms) {
  std::unique_lock<std::mutex> lk(mu_);
  const auto wait_success = batch_full_cv_.wait_for(lk, std::chrono::milliseconds(timeout_in_ms), [this]() -> bool {
    return HasAnyIdleBatch() || (!running_);
  }) && running_;
  if (wait_success) {
    // holding the lock, batch state can not be changed
    std::map<size_t, int32_t> idle_size_to_batch_state;
    size_t min_idle_batch_size = UINT32_MAX;
    // 寻找剩余idle batch最少的batch, 优先组满batch，而不是分散在多个batch
    for (size_t i = 0U; i < batch_states_.size(); ++i) {
      const auto &batch_state = batch_states_[i];
      const auto idle_batch_size = batch_state.GetIdleBatchSize();
      GELOGD("batch_id = %zu, idle_batch_size = %zu", i, idle_batch_size);
      if ((idle_batch_size > 0) && (idle_batch_size < min_idle_batch_size)) {
        min_idle_batch_size = idle_batch_size;
        batch_id = static_cast<int32_t>(i);
      }
    }
    GE_ASSERT_TRUE(batch_states_[batch_id].WaitIdleBatchIndex(batch_index, timeout_in_ms));  // will not block
    GELOGD("will merge to batch_id = %d, batch_index = %d", batch_id, batch_index);
  }
  return wait_success;
}

ge::Status DecoderScheduler::ExecuteModel(const std::vector<DecoderRequest> &requests,
                                          std::vector<ge::Tensor> &outputs,
                                          std::map<int32_t, std::vector<ge::Tensor>> &batch_index_to_output_tensors) {
  const auto &inputs = batch_states_.front().GetInputTensors();
  std::vector<ge::Tensor> model_inputs;
  model_inputs.insert(model_inputs.cend(), inputs.cbegin(), inputs.cend());
  std::vector<DecoderRequest> filtered_requests;
  filtered_requests.insert(filtered_requests.cend(), requests.cbegin(), requests.cend());
  if (paged_attention_options_->enable) {
    GE_CHK_STATUS_RET(UpdatePagedAttentionInputTensor(filtered_requests), "Construct non user input failed");
    model_inputs[inference_input_num_ - 1] = paged_attention_inputs_[0];
  }
  const auto tp_start = std::chrono::steady_clock::now();
  GE_CHK_STATUS_RET(model_executor_.ExecuteModelAsync(model_inputs),
                    "Failed to execute model");
  const auto tp_feed_end = std::chrono::steady_clock::now();
  auto cost_in_us = std::chrono::duration_cast<std::chrono::microseconds>(tp_feed_end - tp_start);
  GEEVENT("[LlmPerf] ExecuteModelAsync ended, elapsed_us = %ld", cost_in_us.count());

  // 在执行模型同时, 分配输出内存
  GE_CHK_STATUS_RET(model_executor_.TryPrepareOutputTensors(filtered_requests, batch_index_to_output_tensors),
                    "Failed to prepare output tensors");
  const auto tp_prepare_output_end = std::chrono::steady_clock::now();
  cost_in_us = std::chrono::duration_cast<std::chrono::microseconds>(tp_prepare_output_end - tp_feed_end);
  GEEVENT("[LlmPerf] PrepareOutputTensor ended, elapsed_us = %ld", cost_in_us.count());

  GE_CHK_STATUS_RET(model_executor_.GetModelOutput(outputs), "Failed to get model outputs");
  GE_CHK_STATUS_RET(model_executor_.CacheOutputTensorDescs(outputs), "Failed to cache output tensor desc");
  const auto tp_fetch_output_end = std::chrono::steady_clock::now();
  cost_in_us = std::chrono::duration_cast<std::chrono::microseconds>(tp_fetch_output_end - tp_prepare_output_end);
  GEEVENT("[LlmPerf] FetchOutput ended, elapsed_us = %ld", cost_in_us.count());
  return ge::SUCCESS;
}

ge::Status DecoderScheduler::ExecuteModelAsync(const BatchManager &batch_state,
                                               const int32_t batch_id,
                                               std::vector<DecoderRequest> &requests,
                                               std::unique_lock<std::mutex> &&lk) {
  const auto tp_start = std::chrono::steady_clock::now();
  GE_CHK_STATUS_RET_NOLOG(model_executor_.ExecuteModelAsync(batch_state.GetInputTensors(), batch_id));
  const auto tp_feed_end = std::chrono::steady_clock::now();
  auto cost_in_us = std::chrono::duration_cast<std::chrono::microseconds>(tp_feed_end - tp_start);
  GEEVENT("[LlmPerf] ExecuteModelAsync ended, batch_id = %d, elapsed_us = %ld", batch_id, cost_in_us.count());

  // 在执行模型同时, 分配输出内存
  std::map<int32_t, std::vector<ge::Tensor>> batch_index_to_output_tensors;
  GE_CHK_STATUS_RET(model_executor_.TryPrepareOutputTensors(requests, batch_index_to_output_tensors),
                    "Failed to prepare output tensors");

  // 交给回调线程等待输出并处理回调
  // 延长lock时间，直到该batch的model执行完成
  auto defer_lock = ge::MakeShared<std::unique_lock<std::mutex>>(std::move(lk));
  GE_ASSERT_NOTNULL(defer_lock);
  auto callback =
      [this, tp_feed_end, batch_id, requests, batch_index_to_output_tensors, defer_lock]
          (ge::Status ret, std::vector<ge::Tensor> &outputs) mutable -> void {
        defer_lock->unlock(); // 提前释放, 处理回调同时可以copy KV
        const auto tp_end = std::chrono::steady_clock::now();
        const auto cost = std::chrono::duration_cast<std::chrono::microseconds>(tp_end - tp_feed_end);
        GEEVENT("[LlmPerf] FetchOutput ended, batch_id = %d, elapsed_us = %ld", batch_id, cost.count());
        (void) CallbackOutputs(requests, ret, outputs, batch_index_to_output_tensors);
      };
  model_executor_.RegisterCallback(std::move(callback));
  return ge::SUCCESS;
}

ge::Status DecoderScheduler::MergeKv(DecoderRequest &request, const int32_t batch_id, const int32_t batch_index) {
  const auto req_id = request.req.GetReqId();
  const auto merge_ret = kv_cache_manager_.MergeKv(req_id, batch_id, batch_index);
  GE_CHK_STATUS_RET(merge_ret, "Request [%lu] Failed to merge kv to batch", req_id);

  // 检查是否被提前complete, 避免进batch后丢失complete
  // 实际上, API使用者应该在该request callback后执行Complete
  std::lock_guard<std::mutex> lk(mu_);  // 与complete同一把锁
  const auto it = req_id_to_step_id_and_batch_id_.find(req_id);
  if (it == req_id_to_step_id_and_batch_id_.cend()) {
    GELOGW("Request [%lu] already completed", req_id);
    return ge::LLM_REQUEST_ALREADY_COMPLETED;
  }
  it->second.second = batch_id;
  GE_CHK_STATUS_RET(batch_states_[batch_id].OccupyBatch(batch_index, request),
                    "Request [%lu] failed to add to batch", req_id);
  cv_.notify_all();
  return ge::SUCCESS;
}

bool DecoderScheduler::CollectCurrentBatch(std::unique_lock<std::mutex> &lock,
                                           BatchManager &batch_state,
                                           std::vector<DecoderRequest> &batched_requests) {
  const auto pred_func = [this, &batch_state, &batched_requests]() -> bool {
    return batch_state.IsEmpty() || batch_state.CollectCurrentBatch(batched_requests) || (!running_);
  };
  const auto tp_wait_start = std::chrono::steady_clock::now();
  bool batch_ready = false;
  while ((!batch_state.IsEmpty()) && running_) {  // 如果batch非空，则需要等到request都到达
    batch_ready = cv_.wait_for(lock, std::chrono::milliseconds(kWaitNewBatchTimeoutInMs), pred_func);
    if (batch_ready) {
      break;
    }

    // 检查是否有超时的
    CallbackOnError(batch_state.PopAllTimeoutRequests(), ge::LLM_WAIT_PROC_TIMEOUT);
  }

  const auto tp_batch_ready = std::chrono::steady_clock::now();
  const auto cost_in_us = std::chrono::duration_cast<std::chrono::microseconds>(tp_batch_ready - tp_wait_start);
  GEEVENT("[LlmPerf] Collect batch ended, batch_size = %zu, wait_success = %d, elapsed_us = %ld",
          batched_requests.size(), static_cast<int32_t>(running_), cost_in_us.count());
  return batch_ready;
}

bool DecoderScheduler::CollectCurrentBatch(std::unique_lock<std::mutex> &lock,
                                           std::vector<DecoderRequest> &batched_requests) {
  const auto pred_func = [this, &batched_requests]() -> bool {
    return batch_states_.front().CollectCurrentBatch(batched_requests) || (!running_);
  };
  const auto tp_wait_start = std::chrono::steady_clock::now();
  const auto batch_ready = cv_.wait_for(lock, std::chrono::milliseconds(kWaitNewBatchTimeoutInMs), pred_func);
  const auto tp_batch_ready = std::chrono::steady_clock::now();
  const auto cost_in_us = std::chrono::duration_cast<std::chrono::microseconds>(tp_batch_ready - tp_wait_start);
  if (!batch_ready) {
    batched_requests = batch_states_.front().PopAllTimeoutRequests();
    return false;
  }
  GEEVENT("[LlmPerf] Collect batch ended, batch_size = %zu, wait_success = %d, elapsed_us = %ld",
          batched_requests.size(), static_cast<int32_t>(running_), cost_in_us.count());
  return running_;
}

ge::Status DecoderScheduler::CallbackOutputs(
    const std::vector<DecoderRequest> &requests,
    const ge::Status status,
    const std::vector<ge::Tensor> &outputs,
    std::map<int32_t, std::vector<ge::Tensor>> &batch_index_to_output_tensors) {
  GE_CHK_STATUS_RET_NOLOG(CallbackIfError(requests, status));
  GE_CHK_STATUS_RET_NOLOG(model_executor_.PrepareOutputTensors(requests, batch_index_to_output_tensors));
  const auto tp_start = std::chrono::steady_clock::now();
  for (const auto &request : requests) {
    const auto batch_index = request.batch_index;
    const auto &callback = request.callback;
    if (callback != nullptr) {
      std::vector<ge::Tensor> single_batch_outputs;
      const auto ret = GetOutputTensors(outputs,
                                        batch_index,
                                        batch_index_to_output_tensors,
                                        single_batch_outputs);
      callback(TransRetToLlmCodes(ret), single_batch_outputs);
    }
  }
  const auto tp_end = std::chrono::steady_clock::now();
  const auto cost_in_us = std::chrono::duration_cast<std::chrono::microseconds>(tp_end - tp_start);
  GEEVENT("[LlmPerf] CallbackOutputs ended, batch size = %zu, elapsed_us = %ld",
          requests.size(), cost_in_us.count());
  // 尽早callback完成, 在callback完成后打印, 与用户脚本的后处理可以overlap
  for (const auto &request : requests) {
    GEEVENT("Request [%lu] step [%d] callback ended, request total elapsed_us = %ld",
            request.req.GetReqId(),
            request.step_id,
            std::chrono::duration_cast<std::chrono::microseconds>(tp_start - request.tp_request_start).count());
  }
  return ge::SUCCESS;
}

ge::Status DecoderScheduler::CallbackIfError(const DecoderRequest &requests, const ge::Status status) {
  if (status != ge::SUCCESS) {
    CallbackOnError({requests}, status);
  }
  return status;
}

ge::Status DecoderScheduler::CallbackIfError(const std::vector<DecoderRequest> &requests,
                                             const ge::Status status) {
  if (status != ge::SUCCESS) {
    CallbackOnError(requests, status);
  }
  return status;
}

void DecoderScheduler::CallbackOnError(const std::vector<DecoderRequest> &requests, const ge::Status status) {
  static const std::set<ge::Status> kWarningStatus = {
      ge::LLM_REQUEST_ALREADY_COMPLETED, ge::LLM_ENGINE_FINALIZED
  };
  const auto is_warning = (kWarningStatus.find(status) != kWarningStatus.cend());
  const auto tp_callback = std::chrono::steady_clock::now();
  std::vector<ge::Tensor> outputs;
  // cur_req_id_to_request_在同一个线程中操作, 不需要加锁
  for (const auto &request : requests) {
    const auto &callback = request.callback;
    if (is_warning) {
      GELOGW("Request [%lu] step [%d] process failed, error_code = %u, elapsed_us = %ld",
             request.req.GetReqId(),
             request.step_id,
             status,
             std::chrono::duration_cast<std::chrono::microseconds>(tp_callback - request.tp_request_start).count());
    } else {
      GELOGE(status, "Request [%lu] step [%d] process failed, error_code = %u, elapsed_us = %ld",
             request.req.GetReqId(),
             request.step_id,
             status,
             std::chrono::duration_cast<std::chrono::microseconds>(tp_callback - request.tp_request_start).count());
    }
    if (callback != nullptr) {
      callback(TransRetToLlmCodes(status), outputs);
    }
  }
}

int32_t DecoderScheduler::GetLeftTimeInMs(const DecoderRequest &decoder_request) {
  return static_cast<int32_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
      decoder_request.tp_timeout - std::chrono::steady_clock::now()).count());
}

bool DecoderScheduler::HasAnyRequest() const {
  return std::any_of(batch_states_.cbegin(),
                     batch_states_.cend(),
                     [](const BatchManager &batch_state) -> bool {
                       return (!batch_state.IsEmpty());
                     });
}

bool DecoderScheduler::HasAnyIdleBatch() const {
  return std::any_of(batch_states_.cbegin(),
                     batch_states_.cend(),
                     [](const BatchManager &batch_state) -> bool {
                       return batch_state.GetIdleBatchSize() > 0U;
                     });
}

ge::Status DecoderScheduler::GetOutputTensors(
    const std::vector<ge::Tensor> &outputs,
    const int32_t batch_index,
    const std::map<int32_t, std::vector<ge::Tensor>> &batch_index_to_output_tensors,
    std::vector<ge::Tensor> &single_batch_outputs) {
  single_batch_outputs = batch_index_to_output_tensors.at(batch_index);
  for (size_t i = 0U; i < outputs.size(); ++i) {
    const auto *output_data = outputs[i].GetData();
    const auto output_size = single_batch_outputs[i].GetSize();
    const auto output_buffer = single_batch_outputs[i].GetData();
    // size checked in CheckOutputTensorSizes
    const auto cpy_ret = memcpy_s(output_buffer,
                                  output_size,
                                  output_data + (batch_index * output_size),
                                  output_size);
    GE_CHK_BOOL_RET_STATUS(cpy_ret == EOK, ge::FAILED, "copy output_data failed. size = %zu", output_size);
  }
  GELOGD("GetOutputTensors success, batch index = %d", batch_index);
  return ge::SUCCESS;
}

ge::Status DecoderScheduler::InitPagedAttentionInput() {
  if (!paged_attention_options_->enable) {
    return ge::SUCCESS;
  }
  int64_t batch_size = static_cast<int64_t>(IsDynamicBatch() ? paged_attention_options_->max_seqs_num : batch_size_);
  paged_attention_inputs_.clear();
  max_block_num_per_seq_ = static_cast<int64_t>(std::ceil(
      static_cast<ge::float32_t>(paged_attention_options_->max_seq_len) / paged_attention_options_->block_size));
  paged_attention_inputs_.emplace_back(ge::TensorDesc(ge::Shape({batch_size, max_block_num_per_seq_}),
                                                      ge::FORMAT_ND, ge::DT_INT32));
  paged_attention_inputs_data_.Init(batch_size, max_block_num_per_seq_);
  return ge::SUCCESS;
}

ge::Status DecoderScheduler::ApendSlotForReq(const LLMReq &req, std::vector<DecoderRequest> &requests) {
  auto ret = block_space_manager_->AppendSlot(req);
  if (ret == ge::SUCCESS) {
    return ret;
  }
  GE_ASSERT_TRUE((ret == ge::LLM_NO_FREE_BLOCK), "append slot for req:%lu failed, ret=%u", req.GetReqId(), ret);
  DecoderRequest &last_req = *std::max_element(requests.begin(), requests.end());
  last_req.is_free = true;
  if (last_req.req.GetReqId() == req.GetReqId()) {
    return ge::LLM_NO_FREE_BLOCK;
  }
  block_space_manager_->Free(last_req.req);
  CompleteRequest(last_req.req.GetReqId());
  CallbackOnError({last_req}, ge::LLM_NO_FREE_BLOCK);
  return block_space_manager_->AppendSlot(req);
}

ge::Status DecoderScheduler::UpdatePagedAttentionInputTensor(std::vector<DecoderRequest> &requests) {
  for (size_t i = 0U; i < requests.size(); ++i) {
    if (requests[i].is_free) {
      continue;
    }
    auto request = requests[i];
    const auto ret = ApendSlotForReq(request.req, requests);
    if (ret == ge::LLM_NO_FREE_BLOCK) {
      GELOGW("req_id:%lu append slot failed, as no free block.", request.req.GetReqId());
      requests[i].is_free = true;
      block_space_manager_->Free(request.req);
      CompleteRequest(request.req.GetReqId());
      CallbackOnError({request}, ge::LLM_NO_FREE_BLOCK);
      continue;
    }
    auto batch_index = requests[i].batch_index;
    paged_attention_inputs_data_.UpdateBlockTable(batch_index, block_space_manager_->GetBlockTable(request.req));
  }

  auto it = std::remove_if(requests.begin(), requests.end(), [](DecoderRequest req) {return req.is_free = true;});
  requests.erase(it, requests.end());
  GE_ASSERT_TRUE(paged_attention_inputs_.size() == kPagedAttentionTensorNum);
  int64_t max_batch_index = -1L;
  for (const DecoderRequest& request : requests) {
    if (request.batch_index > max_batch_index) {
      max_batch_index = request.batch_index;
    }
  }
  int64_t actual_batch_size = IsDynamicBatch() ? (max_batch_index + 1L) : batch_size_;
  GE_ASSERT_SUCCESS(LLMUtils::UpdateInputTensor(
      0UL, actual_batch_size, reinterpret_cast<uint8_t *>(paged_attention_inputs_data_.block_table.data()),
      paged_attention_inputs_[0]));
  return ge::SUCCESS;
}
}  // namespace llm

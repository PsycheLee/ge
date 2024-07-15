/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/llm_req_queue.h"

namespace llm {
namespace {
constexpr size_t kDefaultQueueSize = 2048U;
constexpr int32_t kEvictIntervalInMs = 200;
}  // namespace
LlmReqQueue::LlmReqQueue(const size_t max_size) : max_size_(max_size) {}
LlmReqQueue::LlmReqQueue() : LlmReqQueue(kDefaultQueueSize) {}

void LlmReqQueue::SetCapacity(const size_t capacity) {
  const std::lock_guard<std::mutex> lock(mutex_);
  max_size_ = capacity;
}

void LlmReqQueue::Start() {
  const std::unique_lock<std::mutex> lock(mutex_);
  requests_.clear();
  is_stopped_ = false;
}

void LlmReqQueue::Stop(std::vector<DecoderRequest> &unprocessed_requests) {
  const std::unique_lock<std::mutex> lock(mutex_);
  is_stopped_ = true;
  full_cond_.notify_all();
  empty_cond_.notify_all();
  std::vector<ge::Tensor> outputs;
  for (auto &request : requests_) {
    unprocessed_requests.emplace_back(std::move(request));
  }
  requests_.clear();
}

bool LlmReqQueue::Push(DecoderRequest &&request, const int32_t timeout_in_ms) {
  std::unique_lock<std::mutex> lock(mutex_);
  const bool wait_success = full_cond_.wait_for(lock, std::chrono::milliseconds(timeout_in_ms), [this]() -> bool {
    return (requests_.size() < max_size_) || is_stopped_;
  });
  if ((!wait_success) || is_stopped_) {
    return false;
  }
  requests_.emplace_back(std::move(request));
  empty_cond_.notify_one();
  return true;
}

bool LlmReqQueue::Pop(DecoderRequest &request, const int32_t timeout_in_ms) {
  std::unique_lock<std::mutex> lk(mutex_);
  const auto wait_success = empty_cond_.wait_for(lk, std::chrono::milliseconds(timeout_in_ms), [this]() -> bool {
    return (!requests_.empty()) || (is_stopped_);
  });
  if ((!wait_success) || is_stopped_) {
    GELOGD("Wait failed, is_stopped = %d", static_cast<int32_t>(is_stopped_));
    return false;
  }
  request = std::move(requests_.front());
  requests_.pop_front();
  full_cond_.notify_one();
  return true;
}

std::vector<DecoderRequest> LlmReqQueue::ExtractTimeoutRequests() {
  std::vector<DecoderRequest> timeout_request;
  std::lock_guard<std::mutex> lk(mutex_);
  const auto current_ts = std::chrono::steady_clock::now();
  while (!requests_.empty()) {
    auto &request = requests_.front();
    if (current_ts > request.tp_timeout) {
      request.input_tensor.clear();  // 减少move的
      timeout_request.emplace_back(std::move(request));
      requests_.pop_front();
    } else {
      break;
    }
  }
  return timeout_request;
}

size_t LlmReqQueue::Size() const {
  const std::unique_lock<std::mutex> lock(mutex_);
  return requests_.size();
}
}  // namespace llm

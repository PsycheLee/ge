/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef LLM_ENGINE_INC_COMMON_LLM_BLOCKING_QUEUE_H_
#define LLM_ENGINE_INC_COMMON_LLM_BLOCKING_QUEUE_H_

#include <algorithm>
#include <condition_variable>
#include <vector>
#include <mutex>
#include "common/llm_inner_types.h"
#include "llm_datadist/llm_error_codes.h"

namespace llm {
constexpr uint32_t kDefaultMaxQueueSize = 2048U;
constexpr int32_t kDefaultWaitTimeoutInSec = 600;
constexpr int32_t kDefaultWaitNonEmptyInSec = 5;

class DecoderRequestQueue {
 public:
  explicit DecoderRequestQueue(const uint32_t max_size = kDefaultMaxQueueSize) : max_size_(max_size) {}

  ~DecoderRequestQueue() = default;

  bool Pop(RunArgs &item, const LLMReq &req, const int32_t time_out = kDefaultWaitTimeoutInSec) {
    std::unique_lock<std::mutex> lock(mutex_);
    while (!empty_cond_.wait_for(lock, std::chrono::seconds(time_out),
                                 [this]() -> bool { return (!queue_.empty()) || (is_stopped_); })) {
      return false;
    }
    const auto &iter =
        std::find_if(queue_.cbegin(), queue_.cend(), [req](const RunArgs &args) { return args.req == req; });
    if (iter == queue_.cend()) {
      return false;
    }
    if (is_stopped_) {
      return false;
    }

    item = *iter;
    queue_.erase(iter);

    full_cond_.notify_all();

    return true;
  }

  bool Pop(RunArgs &item, const std::map<LLMReq, RequestState> &exclude = {}, const int32_t time_out = INT32_MAX) {
    std::unique_lock<std::mutex> lock(mutex_);
    while (!empty_cond_.wait_for(lock, std::chrono::seconds(time_out),
                                 [this]() -> bool { return (!queue_.empty()) || (is_stopped_); })) {
      return false;
    }

    if (is_stopped_) {
      return false;
    }

    if (exclude.empty()) {
      item = std::move(queue_.front());
      queue_.erase(queue_.cbegin());
    } else {
      auto iter = std::find_if(queue_.begin(), queue_.end(),
                               [&exclude](const RunArgs &args) { return exclude.find(args.req) == exclude.cend(); });
      if (iter == queue_.cend()) {
        return false;
      }
      item = std::move(*iter);
      queue_.erase(iter);
    }

    full_cond_.notify_all();

    return true;
  }

  bool Push(RunArgs item) {
    std::unique_lock<std::mutex> lock(mutex_);

    while ((queue_.size() >= max_size_) && (!is_stopped_)) {
      full_cond_.wait(lock);
    }

    if (is_stopped_) {
      return false;
    }

    queue_.emplace_back(std::move(item));

    empty_cond_.notify_all();

    return true;
  }

  void Stop() {
    {
      const std::unique_lock<std::mutex> lock(mutex_);
      is_stopped_ = true;
    }

    full_cond_.notify_all();
    empty_cond_.notify_all();
  }

  bool IsFull() {
    const std::unique_lock<std::mutex> lock(mutex_);
    return queue_.size() >= max_size_;
  }

  void Clear() {
    const std::unique_lock<std::mutex> lock(mutex_);
    queue_.clear();
  }

  void SetMaxSize(const uint32_t size) {
    const std::unique_lock<std::mutex> lock(mutex_);
    if (size == 0U) {
      max_size_ = kDefaultMaxQueueSize;
      return;
    }
    max_size_ = size;
  }

  uint32_t Size() {
    const std::unique_lock<std::mutex> lock(mutex_);
    return static_cast<uint32_t>(queue_.size());
  }
  bool Empty() {
    const std::unique_lock<std::mutex> lock(mutex_);
    return queue_.size() == 0;
  }

  bool WaitNonEmpty() {
    std::unique_lock<std::mutex> lock(mutex_);
    return empty_cond_.wait_for(lock, std::chrono::seconds(kDefaultWaitNonEmptyInSec),
                                [this]() -> bool { return (!queue_.empty()) || (is_stopped_); });
  }

  bool IsReqExist(const LLMReq &req) {
    const std::unique_lock<std::mutex> lock(mutex_);
    const auto &iter =
        std::find_if(queue_.cbegin(), queue_.cend(), [&req](const RunArgs &args) { return args.req == req; });
    if (iter == queue_.cend()) {
      return false;
    }
    return true;
  }

  bool GetTimeOutRequest(const int32_t process_req_wait_time, std::vector<RunArgs> &run_args) {
    const std::unique_lock<std::mutex> lock(mutex_);
    const auto &current_time = std::chrono::steady_clock::now();
    auto iter =
        std::find_if(queue_.rbegin(), queue_.rend(), [&current_time, process_req_wait_time](const RunArgs &args) {
          const auto wait_time =
              std::chrono::duration_cast<std::chrono::milliseconds>(current_time - args.enqueue_time).count();
          return wait_time >= process_req_wait_time;
        });
    if (iter == queue_.rend()) {
      return false;
    }
    run_args.assign(iter, queue_.rend());
    for (auto erase_iter = queue_.begin(); erase_iter != iter.base(); ++erase_iter) {
      std::vector<ge::Tensor> outputs;
      erase_iter->callback(ge::LLM_WAIT_PROC_TIMEOUT, outputs);
      GELOGI("[DecoderManager] clear req_id:%lu is in request list.", erase_iter->req.GetReqId());
    }
    queue_.erase(queue_.begin(), iter.base());
    return true;
  }

 private:
  std::vector<RunArgs> queue_;
  std::mutex mutex_;
  std::condition_variable empty_cond_;
  std::condition_variable full_cond_;
  uint32_t max_size_;

  bool is_stopped_{false};
};
}  // namespace llm

#endif  // LLM_ENGINE_INC_COMMON_LLM_BLOCKING_QUEUE_H_

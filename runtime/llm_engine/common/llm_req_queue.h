/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_COMMON_LLM_REQ_QUEUE_H_
#define AIR_RUNTIME_LLM_ENGINE_COMMON_LLM_REQ_QUEUE_H_

#include <condition_variable>
#include <list>
#include <mutex>
#include <thread>
#include "common/llm_inner_types.h"

namespace llm {

class LlmReqQueue {
 public:
  explicit LlmReqQueue(const size_t max_size);
  LlmReqQueue();
  ~LlmReqQueue() = default;

  void Start();
  void Stop(std::vector<DecoderRequest> &unprocessed_requests);
  void SetCapacity(const size_t capacity);
  bool Pop(DecoderRequest &request, const int32_t timeout_in_ms);
  bool Push(DecoderRequest &&request, const int32_t timeout_in_ms);
  size_t Size() const;

  std::vector<DecoderRequest> ExtractTimeoutRequests();

 private:
  mutable std::mutex mutex_;
  bool is_stopped_{false};
  std::list<DecoderRequest> requests_;
  std::condition_variable empty_cond_;
  std::condition_variable full_cond_;
  uint32_t max_size_;
};
}  // namespace llm

#endif  // AIR_RUNTIME_LLM_ENGINE_COMMON_LLM_REQ_QUEUE_H_

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef LLM_ENGINE_INC_COMMON_LLM_NOTIFICATION_H
#define LLM_ENGINE_INC_COMMON_LLM_NOTIFICATION_H

#include <mutex>
#include <condition_variable>

namespace llm {
class Notification {
 public:
  Notification() : notified_(0) {}
  ~Notification() {}

  void Notify() {
    {
      std::unique_lock<std::mutex> lock(mu_);
      notified_ = true;
    }
    cv_.notify_all();
  }

  void WaitForNotification() {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [this] { return notified_; });
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool notified_;
};
}  // namespace llm
#endif  // LLM_ENGINE_INC_COMMON_LLM_NOTIFICATION_H

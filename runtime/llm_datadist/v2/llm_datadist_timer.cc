/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "llm_datadist_timer.h"
#include <chrono>
#include "graph/def_types.h"
#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "common/ge_common/debug/ge_log.h"
#include "common/ge_common/debug/log.h"
#include "base/common/compile_profiling/ge_call_wrapper.h"

namespace llm {
namespace {
constexpr uint64_t kMilliToMicro = 1000U;
constexpr uint64_t kTimerWaitInterval = 2U;

uint64_t GetCurrentTimeStamp() {
  const auto current_time = std::chrono::steady_clock::now();
  auto duration = current_time.time_since_epoch();
  return std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
}

}  // namespace
LlmDatadistTimer &LlmDatadistTimer::Instance() {
  static LlmDatadistTimer instance;
  return instance;
}

void LlmDatadistTimer::Init() {
  if (is_init_) {
    return;
  }
  running_ = true;
  time_thread_ = std::thread(&LlmDatadistTimer::TimerThreadLoop, this);
  is_init_ = true;
}

void LlmDatadistTimer::Finalize() {
  running_ = false;
  if (time_thread_.joinable()) {
    time_thread_.join();
  }
  is_init_ = false;
}

void *LlmDatadistTimer::CreateTimer(const TimerCallback &callback) {
  static uint32_t timer_cnt = 0U;
  GE_ASSERT_NOTNULL(callback, "timer callback is nullptr");
  if (timer_cnt == UINT32_MAX) {
    GELOGE(ge::LLM_PARAM_INVALID, "create timer reaches num limit[%u]", UINT32_MAX);
  }
  std::shared_ptr<TimerInfo> timer = ge::MakeShared<TimerInfo>();
  GE_ASSERT_NOTNULL(timer, "failed to create timer");
  timer->timer_id = timer_cnt;
  timer->timer_callback = callback;
  std::unique_lock<std::mutex> lk(mutex_);
  timer_infos_[timer_cnt] = timer;
  ++timer_cnt;

  GELOGI("CreateTimer success, timer_id:%u", timer->timer_id);
  return ge::PtrToPtr<TimerInfo, void>(timer.get());
}

ge::Status LlmDatadistTimer::DeleteTimer(const void *handle) {
  auto timer = ge::PtrToPtr<void, TimerInfo>(handle);
  GE_ASSERT_NOTNULL(timer, "timer handle is nullptr");
  std::unique_lock<std::mutex> lk(mutex_);
  const auto &iter = timer_infos_.find(timer->timer_id);
  GE_CHK_BOOL_RET_STATUS(iter != timer_infos_.cend(), ge::LLM_PARAM_INVALID,
                         "not find timer info, delete timer[%u] failed", timer->timer_id);
  GELOGI("DeleteTimer success, timer_id:%u", timer->timer_id);
  (void)timer_infos_.erase(iter);
  return ge::SUCCESS;
}

ge::Status LlmDatadistTimer::StartTimer(void *handle, uint32_t period, bool one_shot) {
  GELOGI("Start timer, period:%u, one shot:%u", period, one_shot);
  auto timer = ge::PtrToPtr<void, TimerInfo>(handle);
  GE_ASSERT_NOTNULL(timer, "timer handle is nullptr");
  std::unique_lock<std::mutex> lk(mutex_);
  const auto &iter = timer_infos_.find(timer->timer_id);
  GE_CHK_BOOL_RET_STATUS(iter != timer_infos_.cend(), ge::LLM_PARAM_INVALID,
                         "not find timer info, start timer[%u] failed", timer->timer_id);
  timer->period = period;
  timer->one_shot_flag = one_shot;
  timer->is_start = true;
  timer->next_time_stamp = (GetCurrentTimeStamp() + static_cast<uint64_t>(period) * kMilliToMicro);
  return ge::SUCCESS;
}

ge::Status LlmDatadistTimer::StopTimer(void *handle) {
  auto timer = ge::PtrToPtr<void, TimerInfo>(handle);
  GE_ASSERT_NOTNULL(timer, "timer handle is nullptr");
  std::unique_lock<std::mutex> lk(mutex_);
  const auto &iter = timer_infos_.find(timer->timer_id);
  GE_CHK_BOOL_RET_STATUS(iter != timer_infos_.cend(), ge::LLM_PARAM_INVALID,
                         "not find timer info, stop timer[%u] failed", timer->timer_id);
  timer->is_start = false;
  return ge::SUCCESS;
}

void LlmDatadistTimer::ProcessTimerInContext() {
  std::vector<TimerCallback> inner_callback_list;
  {
    std::unique_lock<std::mutex> lk(mutex_);
    const uint64_t current_time = GetCurrentTimeStamp();
    for (const auto &iter : timer_infos_) {
      auto timer_info = iter.second;
      if ((!timer_info->is_start) || (current_time < timer_info->next_time_stamp)) {
        continue;
      }
      inner_callback_list.emplace_back(iter.second->timer_callback);
      if (timer_info->one_shot_flag) {
        timer_info->is_start = false;
      } else {
        timer_info->next_time_stamp = (current_time + timer_info->period * kMilliToMicro);
      }
    }
  }
  for (const auto &callback : inner_callback_list) {
    callback();
  }
}

void LlmDatadistTimer::TimerThreadLoop() {
  SET_THREAD_NAME(pthread_self(), "ge_llm_stats");
  while (running_) {
    std::this_thread::sleep_for(std::chrono::milliseconds(kTimerWaitInterval));
    ProcessTimerInContext();
  }
  GELOGI("Timer loop thread exit");
}
}  // namespace llm
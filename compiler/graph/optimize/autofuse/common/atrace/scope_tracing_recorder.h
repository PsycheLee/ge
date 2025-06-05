/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#ifndef AUTOFUSE_SCOPE_TRACING_RECORDER_H
#define AUTOFUSE_SCOPE_TRACING_RECORDER_H

#include <chrono>
#include "tracing_type.h"
#include "tracing_recorder_manager.h"
namespace ge {
class ScopeTracingRecorder {
  static std::string ToString(const std::vector<std::string> &msgs) {
    std::string out;
    for (const auto &msg : msgs) {
      out.append(msg).append(",");
    }
    return out;
  }

 public:
  ScopeTracingRecorder(const TracingModule stage, std::string msg)
      : stage_(stage),
        msg_(std::move(msg)),
        start_(std::chrono::time_point_cast<std::chrono::nanoseconds>(std::chrono::high_resolution_clock::now())
                   .time_since_epoch()
                   .count()) {}
  ScopeTracingRecorder(const TracingModule stage, const std::vector<std::string> &msgs)
      : stage_(stage),
        msg_(ToString(msgs)),
        start_(std::chrono::time_point_cast<std::chrono::nanoseconds>(std::chrono::high_resolution_clock::now())
                   .time_since_epoch()
                   .count()) {}
  ~ScopeTracingRecorder() {
    auto end = std::chrono::time_point_cast<std::chrono::nanoseconds>(std::chrono::high_resolution_clock::now())
                   .time_since_epoch()
                   .count();
    TracingRecorderManager::Instance().RecordDuration(stage_, {msg_}, end - start_);
  }

 private:
  TracingModule stage_;
  std::string msg_;
  uint64_t start_;
};
}  // namespace ge
// 记录函数级打点
#define TRACING_PERF_SCOPE(module, ...) \
  ge::ScopeTracingRecorder scope##__COUNTER__(module, std::vector<std::string>{__VA_ARGS__})
// 记录代码片段打点,START和END需要成对使用
#define TRACING_TIMESTAMP_START(stage, ...) \
  ge::TracingRecorderManager::Instance().Record(stage, std::vector<std::string>{__VA_ARGS__}, TracingEvent::kEventStart)
#define TRACING_TIMESTAMP_END(stage, ...)                                                       \
  do {                                                                                          \
    ge::TracingRecorderManager::Instance().Record(stage, std::vector<std::string>{__VA_ARGS__}, \
                                                  TracingEvent::kEventEnd);                     \
  } while (false)

// 记录代码片段耗时,START和END需要成对使用
#define TRACING_DURATION_START()                                                                         \
  const uint64_t startUsec_##__COUNTER__ =                                                               \
      (std::chrono::time_point_cast<std::chrono::nanoseconds>(std::chrono::high_resolution_clock::now()) \
           .time_since_epoch()                                                                           \
           .count())

#define TRACING_DURATION_END(stage, ...)                                                                           \
  do {                                                                                                             \
    const uint64_t endUsec_##__COUNTER__ =                                                                         \
        (std::chrono::time_point_cast<std::chrono::nanoseconds>(std::chrono::high_resolution_clock::now())         \
             .time_since_epoch()                                                                                   \
             .count());                                                                                            \
    const auto duration = (endUsec_##__COUNTER__ - startUsec_##__COUNTER__);                                       \
    ge::TracingRecorderManager::Instance().RecordDuration(stage, std::vector<std::string>{__VA_ARGS__}, duration); \
  } while (false)

#endif  // AUTOFUSE_SCOPE_TRACING_RECORDER_H

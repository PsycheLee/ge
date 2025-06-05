/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#ifndef AUTOFUSE_TRACING_RECORDER_MANAGER_H
#define AUTOFUSE_TRACING_RECORDER_MANAGER_H
#include "tracing_type.h"
#include "tracing_recorder.h"
namespace ge {
class TracingRecorderManager {
 public:
  static TracingRecorderManager &Instance();
  // 记录一个外部事件，包括:
  // module:模块
  // msg:事件名
  // et:事件开始/结束/时间戳
  void Record(TracingModule module, const std::string &msg, TracingEvent et);
  // 记录一个外部事件，包括:
  // module:模块
  // msgs:事件名(主事件名/子事件名)
  // et:事件开始/结束/时间戳
  void Record(TracingModule module, const std::vector<std::string> &msgs, TracingEvent et);
  void RecordDuration(TracingModule module, const std::vector<std::string> &msgs, uint64_t duration);
  // 上报Tracing日志(落盘)
  Status Report(TracingModule module);
  TracingRecorderManager(const TracingRecorderManager &) = delete;
  TracingRecorderManager(TracingRecorderManager &&) = delete;
  TracingRecorderManager &operator=(const TracingRecorderManager &) = delete;
  TracingRecorderManager &operator=(TracingRecorderManager &&) = delete;

 private:
  TracingRecorderManager();
  ~TracingRecorderManager() = default;
  void InitTracingRecorder();
  [[nodiscard]] TracingRecorder *GetTracingRecorder(TracingModule module) const;
  std::vector<std::unique_ptr<TracingRecorder>> tracing_recorders_;
};
}  // namespace ge
#endif  // AUTOFUSE_TRACING_RECORDER_MANAGER_H

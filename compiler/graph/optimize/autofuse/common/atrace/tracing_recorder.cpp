/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/
#include "tracing_recorder.h"
#include "mmpa/mmpa_api.h"
#include "utrace/atrace_api.h"

namespace ge {
namespace {
constexpr char_t const *kGEInitTraceHandleName = "GE_Init_Trace";
constexpr char_t const *kGECompileTraceHandleName = "GE_Compile_Trace";
constexpr char_t const *kGELoadTraceHandleName = "GE_Load_Trace";
std::map<TracingModule, std::string> kModuleToHandleName = {
    {TracingModule::kCANNInitialize, kGEInitTraceHandleName},
    {TracingModule::kModelCompile, kGECompileTraceHandleName},
    {TracingModule::kModelLoad, kGELoadTraceHandleName},
};
}

TracingRecorder::TracingRecorder(const TracingModule module) {
  module_ = module;
  Initialize();
}

void TracingRecorder::Record(const std::vector<std::string> &tracing_msg, const TracingEvent ev) {
  auto record = RecordMsgs(tracing_msg, ev);
  if (record != nullptr) {
    auto now = std::chrono::high_resolution_clock::now();
    record->time = std::chrono::time_point_cast<std::chrono::nanoseconds>(now).time_since_epoch().count();
  }
  GELOGD("Record tracing record %s", record->Debug().c_str());
}

void TracingRecorder::Initialize() {
  TraceAttr attr{};
  attr.exitSave = true; // 退出进程时落盘
  attr.msgSize = kMaxAtracingProfilingMsgSize;
  attr.msgNum = kMaxAtracingProfilingRecordNum;
  const auto &iter = kModuleToHandleName.find(module_);
  if (iter != kModuleToHandleName.end()) {
    handle_ = AtraceCreateWithAttr(TracerType::TRACER_TYPE_SCHEDULE, iter->second.c_str(), &attr);
    if (handle_ < 0) {
      GELOGW("Create trace handle failed for module[%d].", static_cast<int32_t>(module_));
      return;
    }
  }
  is_init_ = true;
}

void TracingRecorder::SubmitTraceMsgs(const TracingRecord *tracing_record) {
  AtracingReporter reporter(handle_, tracing_record);
  if (reporter.Report() != SUCCESS) {
    GELOGW("Report failed of module[%d] for record[%s].", static_cast<int32_t>(module_),
           tracing_record->Debug().c_str());
    return;
  }
}

void TracingRecorder::Report(const TracingRecord *tracing_record, int64_t record_num) {
  for (int64_t i = 0L; i < record_num; ++i) {
    SubmitTraceMsgs(&tracing_record[i]);
  }
}

void TracingRecorder::Finalize() {
  GELOGI("Event handle of [%u] has been reported and destroyed.", module_);
  AtraceDestroy(handle_);
  handle_ = -1;
  is_init_ = false;
}

void TracingRecorder::Report() {
  auto records_num = static_cast<int32_t>(records_.size());
  int32_t offset = 0;
  while (records_num > 0) {
    if (!is_init_) {
      GELOGI("%d msg have been left, need reinit and report again.", records_num);
      Initialize();
    }
    auto loop_record_num = std::min(records_num, kMaxAtracingProfilingRecordNum);
    Report(&records_[offset], loop_record_num);
    records_num -= loop_record_num;
    offset += loop_record_num;
    GELOGI("%d msgs have been recorded, and the next step is to persist them to disk.", loop_record_num);
    Finalize();
  }
  records_.clear();
}

TracingRecorder::~TracingRecorder() {
  Report();
}

void TracingRecorder::RecordDuration(const std::vector<std::string> &tracing_msg, uint64_t duration) {
  auto record = RecordMsgs(tracing_msg, TracingEvent::kEventDuration);
  if (record != nullptr) {
    record->time = duration;
  }
}

TracingRecord *TracingRecorder::RecordMsgs(const std::vector<std::string> &tracing_msg, const TracingEvent ev) {
  std::lock_guard guard(mu_);
  TracingRecord record;
  record.pid = mmGetPid();
  record.thread = mmGetTid();
  record.tracing_msgs = tracing_msg;
  record.event = static_cast<uint8_t>(ev);
  records_.emplace_back(record);
  return &records_.back();
}
}
/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/
#include "atracing_reporter.h"
#include "utrace/atrace_api.h"
#include "graph/def_types.h"
namespace ge {
Status AtracingReporter::Report() {
  if ((tracing_record_ == nullptr) || (handle_ < 0)) {
    GELOGW("Report failed as handle or record is invalid");
    return FAILED;
  }
  const auto msg = ToAtracingProfilingData();
  size_t buf_size = msg.size() > kMaxAtracingProfilingMsgSize ? kMaxAtracingProfilingMsgSize : msg.size();
  TraStatus trace_status = AtraceSubmit(handle_, PtrToPtr<char_t, void>(msg.c_str()), buf_size);
  GELOGD("Record atracing msg: %s success", msg.c_str());
  return (trace_status == TRACE_SUCCESS) ? SUCCESS : FAILED;
}

std::string AtracingReporter::ToAtracingProfilingData() const {
  std::string merged_msg;
  merged_msg.append("p=")
      .append(std::to_string(tracing_record_->pid))
      .append(",t=")
      .append(std::to_string(tracing_record_->thread))
      .append(",et=")
      .append(std::to_string(tracing_record_->event))
      .append(",s=")
      .append(std::to_string(tracing_record_->start))
      .append(",d=")
      .append(std::to_string(tracing_record_->duration))
      .append(",msg=");
  int32_t id = 0;
  for (const auto &msg : tracing_record_->tracing_msgs) {
    if (id != 0) {
      merged_msg.append(",");
    }
    merged_msg.append(msg);
    id++;
  }
  return merged_msg;
}
}
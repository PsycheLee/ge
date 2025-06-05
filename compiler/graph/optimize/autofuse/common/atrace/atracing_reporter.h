/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AUTOFUSE_ATRACING_REPORTER_H
#define AUTOFUSE_ATRACING_REPORTER_H
#include "tracing_type.h"
#include "utrace/atrace_types.h"
#include "utrace/atrace_api.h"
namespace ge {
class AtracingReporter {
 public:
  explicit AtracingReporter(const TraHandle handle, const TracingRecord *tracing_record)
      : tracing_record_(tracing_record), handle_(handle) {
  }
  Status Report();

 private:
  std::string ToAtracingProfilingData() const;
  const TracingRecord *tracing_record_{nullptr};
  TraHandle handle_{-1};
};
}  // namespace ge

#endif  // AUTOFUSE_ATRACING_REPORTER_H

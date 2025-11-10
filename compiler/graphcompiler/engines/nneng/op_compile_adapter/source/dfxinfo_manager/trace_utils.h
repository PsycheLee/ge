/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2024. All rights reserved.
 * Description: trace_utils.h
 */

#ifndef ATC_OPCOMPILER_TE_FUSION_SOURCE_COMMON_TRACE_UTILS_H_
#define ATC_OPCOMPILER_TE_FUSION_SOURCE_COMMON_TRACE_UTILS_H_

#include <string>
#include "utrace/atrace_types.h"

namespace te {
namespace fusion {
class TraceUtils {
public:
    static void SubmitGlobalTrace(const std::string &traceMsg);
    static void SubmitCompileDetailTrace(const uint64_t threadId, const int64_t opId, const std::string &opType,
                                         const std::string &action);
private:
    static void SubmitCompileDetailTrace(const uint64_t threadId, const std::string &traceMsg);
    static bool SubmitTraceInfo(const TraHandle &traceHandle, const std::string &traceMsg);
};
}
}
#endif  // ATC_OPCOMPILER_TE_FUSION_SOURCE_COMMON_TRACE_UTILS_H_
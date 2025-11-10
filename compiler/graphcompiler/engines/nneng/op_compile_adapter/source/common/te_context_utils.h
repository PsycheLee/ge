/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2023. All rights reserved.
 * Description: te_context_utils.h
 */

#ifndef ATC_OPCOMPILER_TE_FUSION_SOURCE_COMMON_TE_CONTEXT_UTILS_H_
#define ATC_OPCOMPILER_TE_FUSION_SOURCE_COMMON_TE_CONTEXT_UTILS_H_

#include <string>
#include "inc/te_fusion_types.h"

namespace te {
namespace fusion {
class TeContextUtils {
public:
    static std::string GetBuildMode();
    static std::string GetBuildStep();
    static std::string GetTuningPath();
    static std::string GetBuildInnerModel();
    static std::string GetDeterministic();
    static std::string GetStatusCheck();
    static std::string GetPerformanceMode();
    static JIT_MODE GetJitCompile();
    static bool EnableShapeGeneralized();
    static bool EnableOpBankUpdate();
private:
    static bool GetContextValue(const std::string &key, std::string &value, bool isThreadLocal = false);
    static std::string GetContextValue(const std::string &key, bool isThreadLocal = false);
};
}
}
#endif  // ATC_OPCOMPILER_TE_FUSION_SOURCE_COMMON_TE_CONTEXT_UTILS_H_
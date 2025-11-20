/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2023. All rights reserved.
 * Description: te_context_utils.h
 */

#ifndef ATC_OPCOMPILER_TE_FUSION_SOURCE_COMMON_COMPILE_RESULT_UTILS_H_
#define ATC_OPCOMPILER_TE_FUSION_SOURCE_COMMON_COMPILE_RESULT_UTILS_H_

#include <string>
#include "inc/te_fusion_types.h"

namespace te {
namespace fusion {
class CompileResultUtils {
public:
    static CompileResultPtr ParseCompileResult(const std::string &jsonFilePath);
    static bool GetCompileResultKernelName(const CompileResultPtr &compileRetPtr, std::string &kernelName);
private:
    static bool SetBinFilePath(const CompileResultPtr &compileRetPtr);
    static bool SetKernelBin(const CompileResultPtr &compileRetPtr);
    static bool SetKernelBinBySo(const CompileResultPtr &compileRetPtr);
    static void SetHeaderFilePath(const CompileResultPtr &compileRetPtr);
};
}
}
#endif  // ATC_OPCOMPILER_TE_FUSION_SOURCE_COMMON_COMPILE_RESULT_UTILS_H_
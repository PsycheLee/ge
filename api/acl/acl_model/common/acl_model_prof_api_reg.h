/**
* @file acl_model_prof_api_reg.h
*
* Copyright (c) Huawei Technologies Co., Ltd. 2025 All Rights reserved.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
*/

#ifndef ACL_PROF_API_REG_H_
#define ACL_PROF_API_REG_H_

#include "acl/acl_base.h"
#include "aprof_pub.h"

namespace acl {
        enum class AclMdlProfType {
            // start with 0x020000U
            ModelProfTypeStart = MSPROF_REPORT_ACL_MODEL_BASE_TYPE,
            AclmdlExecute,
            AclmdlLoadFromMemWithQ,
            AclmdlLoadFromMemWithMem,
            AclmdlGetDesc,
            AclmdlLoadFromFile,
            AclmdlLoadFromFileWithMem,
            AclmdlLoadFromMem,
            AclmdlBundleLoadFromFile,
            AclmdlBundleLoadFromMem,
            AclmdlBundleLoadModelWithMem,
            AclmdlBundleLoadModelWithConfig,
            AclmdlBundleUnload,
            AclmdlBundleUnloadModel,
            AclmdlSetInputAIPP,
            AclmdlSetAIPPByInputIndex,
            AclmdlExecuteAsync,
            AclmdlQuerySize,
            AclmdlQuerySizeFromMem,
            AclmdlSetDynamicBatchSize,
            AclmdlSetDynamicHWSize,
            AclmdlSetInputDynamicDims,
            AclmdlLoadWithConfig,
            AclmdlLoadFromFileWithQ,
            AclmdlUnload,
            AclCreateTensorDesc,
            AclDestroyTensorDesc,
            AclTransTensorDescFormat,
            // this is the end, can not add after ModelProfTypeEnd
            ModelProfTypeEnd,
        };

    class AclMdlProfilingReporter {
    public:
        explicit AclMdlProfilingReporter(const AclMdlProfType apiId);
        virtual ~AclMdlProfilingReporter() noexcept;
    private:
        uint64_t startTime_ = 0UL;
        const AclMdlProfType aclApi_;
    };
}  // namespace acl

#define ACL_PROFILING_REG(apiId) \
    const acl::AclMdlProfilingReporter profilingReporter(apiId)
#endif 

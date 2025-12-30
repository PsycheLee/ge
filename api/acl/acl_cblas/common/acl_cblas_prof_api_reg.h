/**
* @file acl_cblas_prof_api_reg.h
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

#define CBLAS_PROF_TYPE_START_OFFSET 0x006000U

namespace acl {
        enum class AclCblasProfType {
            // start with 0x046000U
            CblasProfTypeStart = MSPROF_REPORT_ACL_OTHERS_BASE_TYPE + CBLAS_PROF_TYPE_START_OFFSET,
            AclblasGemmEx,
            AclblasCreateHandleForGemmEx,
            AclblasCreateHandleForHgemm,
            AclblasHgemm,
            AclblasS8gemm,
            AclblasCreateHandleForS8gemm,
            AclblasGemvEx,
            AclblasCreateHandleForGemvEx,
            AclblasHgemv,
            AclblasCreateHandleForHgemv,
            AclblasCreateHandleForS8gemv,
            AclblasS8gemv,
            // this is the end, can not add after CblasProfTypeEnd
            CblasProfTypeEnd
        };

    class AclCblasProfilingReporter {
    public:
        explicit AclCblasProfilingReporter(const AclCblasProfType apiId);
        virtual ~AclCblasProfilingReporter() noexcept;
    private:
        uint64_t startTime_ = 0UL;
        const AclCblasProfType aclApi_;
    };
}  // namespace acl

#define ACL_PROFILING_REG(apiId) \
    const acl::AclCblasProfilingReporter profilingReporter(apiId)
#endif 

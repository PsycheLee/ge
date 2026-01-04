/**
* @file prof_api_reg.h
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

#define OP_COMPILE_PROF_TYPE_START_OFFSET 0x000000U

namespace acl {
        enum class AclOpCompileProfType {
            // start with 0x010000U
            OpCompileProfTypeStart = MSPROF_REPORT_ACL_OP_BASE_TYPE + OP_COMPILE_PROF_TYPE_START_OFFSET,
            AclopCompile,
            AclopCompileAndExecute,
            AclopCompileAndExecuteV2,
            AclGenGraphAndDumpForOp,
            OpCompile,
            OpCompileAndDump,
            // this is the end, can not add after OpCompileProfTypeEnd
            OpCompileProfTypeEnd
        };

    class AclOpCompilerProfilingReporter {
    public:
        explicit AclOpCompilerProfilingReporter(const AclOpCompileProfType apiId);
        virtual ~AclOpCompilerProfilingReporter() noexcept;
    private:
        uint64_t startTime_ = 0UL;
        const AclOpCompileProfType aclApi_;
    };
}  // namespace acl

#define ACL_PROFILING_REG(apiId) \
    const acl::AclOpCompilerProfilingReporter profilingReporter(apiId)
#endif 

/**
* @file acl_op_executor_prof_api_reg.h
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

#define OP_EXEC_PROF_TYPE_START_OFFSET 0x008000U

namespace acl {
    enum class AclOpExecProfType {
        // start with 0x018000U
        OpExecProfTypeStart = MSPROF_REPORT_ACL_OP_BASE_TYPE + OP_EXEC_PROF_TYPE_START_OFFSET,
        AclopLoad,
        AclopExecute,
        AclopCreateHandle,
        AclopDestroyHandle,
        AclopExecWithHandle,
        AclopExecuteV2,
        AclopCreateKernel,
        AclopUpdateParams,
        AclopInferShape,
        AclopCast,
        AclopCreateHandleForCast,
        AclopCreateAttr,
        AclopDestroyAttr,
        // this is the end, can not add after OpExecProfTypeEnd
        OpExecProfTypeEnd,
    };

    class AclOpExecProfilingReporter {
    public:
        explicit AclOpExecProfilingReporter(const AclOpExecProfType apiId);
        virtual ~AclOpExecProfilingReporter() noexcept;
    private:
        uint64_t startTime_ = 0UL;
        const AclOpExecProfType aclApi_;
    };
}  // namespace acl

#define ACL_PROFILING_REG(apiId) \
    const acl::AclOpExecProfilingReporter profilingReporter(apiId)
#endif 

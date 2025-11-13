/**
 * @file acl_op_executor_common_inner.h
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2019-2020. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef ACL_COMMON_INNER_API_H_
#define ACL_COMMON_INNER_API_H_

#include <map>
#include "acl/acl_base.h"
#include "runtime/acl_rt_impl.h"
#include "runtime/mem_base.h"
#include "acl_op_executor_log_inner.h"

namespace acl {
    void SetCastHasTruncateAttr(const bool hasTruncate);

    bool GetIfCastHasTruncateAttr();

    ACL_FUNC_VISIBILITY void SetGlobalCompileFlag(const int32_t flag);

    ACL_FUNC_VISIBILITY int32_t GetGlobalCompileFlag();

    ACL_FUNC_VISIBILITY void SetGlobalJitCompileFlag(const int32_t flag);

    ACL_FUNC_VISIBILITY int32_t GetGlobalJitCompileFlag();
}

#endif // ACL_COMMON_INNER_API_H_

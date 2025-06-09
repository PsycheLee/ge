/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include <string>
#include <map>
#include <queue>
#include <iostream>
#include "ascendcl_stub.h"
#include "runtime/kernel.h"
#include "runtime/mem.h"
#include "mmpa/mmpa_api.h"


aclError aclrtMemcpy(void *dst, size_t dest_max, const void *src, size_t count, aclrtMemcpyKind kind) 
{
    const char * const kEnvRecordPath = "CONSTANT_FOLDING_PASS";
    char record_path[MMPA_MAX_PATH] = {};
    (void)mmGetEnv(kEnvRecordPath, &record_path[0], static_cast<uint32_t>(MMPA_MAX_PATH));
    if (std::string(&record_path[0]).find("mock_fail") != std::string::npos) {
        return -1;
    }
    const char *const kEnvRecordPath1 = "NPU_COLLECT_PATH_EXE";
    (void)mmGetEnv(kEnvRecordPath1, &record_path[0], static_cast<uint32_t>(MMPA_MAX_PATH));
    if (!std::string(&record_path[0]).empty()) {
        return ACL_SUCCESS;
    }
    size_t reserve_mem_size_ = 200UL * 1024UL * 1024UL;
    if (dst != nullptr && src != nullptr) {
        dest_max = std::min(dest_max, reserve_mem_size_);
        memcpy_s(dst, dest_max, src, count);
    }
    return ACL_SUCCESS;
}

aclError aclrtRecordNotify(aclrtNotify notify, aclrtStream stream)
{
    return ACL_SUCCESS;
}

aclError aclrtBinaryGetFunctionByEntry(aclrtBinHandle binHandle, uint64_t funcEntry, aclrtFuncHandle *funcHandle)
{
    return ACL_SUCCESS;
}

aclError aclrtLaunchKernel(aclrtFuncHandle funcHandle, uint32_t blockDim, const void *argsData, size_t argsSize,
    aclrtStream stream)
{
    return ACL_SUCCESS;
}

aclError aclrtStreamGetId(aclrtStream stream, int32_t *streamId)
{
    return ACL_SUCCESS;
}

aclError aclrtWaitAndResetNotify(aclrtNotify notify, aclrtStream stream, uint32_t timeout)
{
    return ACL_SUCCESS;
}

aclError aclrtGetDevice(int32_t *deviceId)
{
    return ACL_SUCCESS;
}

aclError aclrtMemcpyAsync(void *dst, size_t destMax, const void *src, size_t count, aclrtMemcpyKind kind,
    aclrtStream stream)
{
    return ACL_SUCCESS;
}

aclError aclrtGetThreadLastTaskId(uint32_t *taskId)
{
    return ACL_SUCCESS;
}
  
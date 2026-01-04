/**
* @file op_task.cpp
*
* Copyright (C) Huawei Technologies Co., Ltd. 2019-2020. All Rights Reserved.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
*/

#include "op_task.h"
#include "acl_op_executor_error_codes_inner.h"

namespace acl {

namespace {
    typedef void *rtSmDesc_t;
    typedef void *rtStream_t;

    typedef int32_t rtError_t;
    extern "C" rtError_t rtKernelLaunch(const void *stubFunc, uint32_t blockDim, void *args, uint32_t argsSize,
                                 rtSmDesc_t *smDesc, rtStream_t stm);
}

TbeOpTask::TbeOpTask(const void *const stubFunction, const uint32_t block) : OpTask(),
    stubFunc_(stubFunction), blockDim_(block)
{
}

aclError TbeOpTask::ExecuteAsync(const int32_t numInputs,
                                 const aclDataBuffer *const inputs[],
                                 const int32_t numOutputs,
                                 aclDataBuffer *const outputs[],
                                 const aclrtStream stream)
{
    // update args
    auto *const ptrArgs = reinterpret_cast<uintptr_t *>(args_.get());
    int32_t argIndex = 0;
    for (int32_t i = 0; i < numInputs; ++i) {
        ptrArgs[argIndex] = reinterpret_cast<uintptr_t>(inputs[i]->data);
        argIndex++;
    }
    for (int32_t i = 0; i < numOutputs; ++i) {
        ptrArgs[argIndex] = reinterpret_cast<uintptr_t>(outputs[i]->data);
        argIndex++;
    }

    // launch kernel
    ACL_LOG_DEBUG("To launch kernel, stubFunc = %s, block dim = %u, arg size = %u",
                  reinterpret_cast<const char_t *>(stubFunc_), blockDim_, argSize_);
    const auto ret = rtKernelLaunch(stubFunc_, blockDim_, const_cast<uint8_t *>(args_.get()),
        argSize_, nullptr, stream);
    return ACL_GET_ERRCODE_RTS(ret);
}

void OpTask::SetArgs(std::unique_ptr<uint8_t[]> &&args, const uint32_t argSize)
{
    args_ = std::move(args);
    argSize_ = argSize;
}
} // namespace acl
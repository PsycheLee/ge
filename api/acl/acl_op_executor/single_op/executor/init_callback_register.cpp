/**
* @file init_callback_register.cpp
*
* Copyright (c) Huawei Technologies Co., Ltd. 2025. All Rights reserved.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */

#include "runtime/acl_rt_impl.h"
#include "acl_op_executor_error_codes_inner.h"
#include "common/acl_op_executor_log_inner.h"
#include "single_op/acl_op_resource_manager.h"

namespace {
void HandleReleaseSourceByStream(aclrtStream stream, bool isCreate)
{
    acl::AclOpResourceManager::GetInstance().HandleReleaseSourceByStream(stream, isCreate);
}
}

namespace acl {
// --------------------------------initialize----------------------------------------------------------------------
aclError AclOpExecutorInitCallbackFunc(const char *configBuffer, size_t bufferSize, void *userData)
{
    (void) userData;
    ACL_LOG_INFO("start to enter AclOpExecutorInitCallbackFunc");

    if ((configBuffer != nullptr) && (bufferSize != 0UL)) {
      // config max_opqueue_num
        ACL_LOG_INFO("set max_opqueue_num in aclInit");
        auto ret = acl::AclOpResourceManager::GetInstance().HandleMaxOpQueueConfig(configBuffer);
        if (ret != ACL_SUCCESS) {
            ACL_LOG_ERROR("[Process][QueueConfig]process HandleMaxOpQueueConfig failed");
            return ret;
        }
        ACL_LOG_INFO("set HandleMaxOpQueueConfig success");
    }
    return ACL_SUCCESS;
}
__attribute__((constructor)) aclError RegAclOpExecutorInitCallback()
{
    return aclInitCallbackRegisterImpl(ACL_REG_TYPE_ACL_OP_EXECUTOR, AclOpExecutorInitCallbackFunc, nullptr);
}
__attribute__((destructor)) aclError UnRegAclOpExecutorInitCallback()
{
    return aclInitCallbackUnRegisterImpl(ACL_REG_TYPE_ACL_OP_EXECUTOR, AclOpExecutorInitCallbackFunc);
}

aclError AclOpResourceInitCallbackFunc(const char *configBuffer, size_t bufferSize, void *userData)
{
    (void)configBuffer;
    (void)bufferSize;
    (void)userData;
    ACL_LOG_INFO("start to enter AclOpResourceInitCallbackFunc");
    // register ge release function by stream
    auto rtErr = rtRegStreamStateCallback("ACL_MODULE_STREAM_OP", &HandleReleaseSourceByStream);
    if (rtErr != RT_ERROR_NONE) {
        ACL_LOG_ERROR("register release function by stream to runtime failed, ret:%d", rtErr);
        return ACL_GET_ERRCODE_RTS(rtErr);
    }
    return ACL_SUCCESS;
}
__attribute__((constructor)) aclError RegResourceInitCallback()
{
    return aclInitCallbackRegisterImpl(ACL_REG_TYPE_OTHER, AclOpResourceInitCallbackFunc, nullptr);
}
__attribute__((destructor)) aclError UnRegResourceInitCallback()
{
    return aclInitCallbackUnRegisterImpl(ACL_REG_TYPE_OTHER, AclOpResourceInitCallbackFunc);
}

// --------------------------- finalize --------------------------------------------------
aclError AclOpResourceFinalizeCallbackFunc(void *userData)
{
    (void)userData;
    ACL_LOG_INFO("start to enter AclOpResourceFinalizeCallbackFunc");
    // unregister ge release function by stream
    auto rtErr = rtRegStreamStateCallback("ACL_MODULE_STREAM_OP", nullptr);
    if (rtErr != RT_ERROR_NONE) {
        ACL_LOG_ERROR("unregister release function by stream to runtime failed, ret:%d", rtErr);
        return ACL_GET_ERRCODE_RTS(rtErr);
    }
    return ACL_SUCCESS;
}
__attribute__((constructor)) aclError RegResourceFinalizeCallback()
{
    return aclFinalizeCallbackRegisterImpl(ACL_REG_TYPE_OTHER, AclOpResourceFinalizeCallbackFunc, nullptr);
}
__attribute__((destructor)) aclError UnRegResourceFinalizeCallback()
{
    return aclFinalizeCallbackUnRegisterImpl(ACL_REG_TYPE_OTHER, AclOpResourceFinalizeCallbackFunc);
}
}
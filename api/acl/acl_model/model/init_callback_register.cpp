/**
* @file init_callback_register.cpp
*
* Copyright (c) Huawei Technologies Co., Ltd. 2025. All Rights reserved.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
*/

#include "acl/acl_rt.h"
#include "executor/ge_executor.h"
#include "acl_resource_manager.h"
#include "acl_model_error_codes_inner.h"
#include "acl_model_json_parser.h"
#include "common/acl_model_log_inner.h"

namespace {
void HandleReleaseSourceByDevice(int32_t deviceId, aclrtDeviceState state, void *args)
{
    acl::AclResourceManager::GetInstance().HandleReleaseSourceByDevice(deviceId, state, args);
}

void HandleReleaseSourceByStream(aclrtStream stream, aclrtStreamState state, void *args)
{
    acl::AclResourceManager::GetInstance().HandleReleaseSourceByStream(stream, state, args);
}
}

namespace acl {
// --------------------------------initialize----------------------------------------------------------------------
aclError AclMdlInitCallbackFunc(const char *configStr, size_t len, void *userData)
{
    (void)configStr;
    (void)len;
    (void)userData;
    ACL_LOG_INFO("start to enter AclMdlInitCallbackFunc");
    // init GeExecutor
    ge::GeExecutor executor;
    ACL_LOG_INFO("call ge interface executor.Initialize");
    auto geRet = executor.Initialize();
    ACL_REQUIRES_CALL_GE_OK(geRet, "[Init][Geexecutor]init ge executor failed, ge errorCode = %u", geRet);
    return ACL_SUCCESS;
}
__attribute__((constructor)) aclError RegAclMdlInitCallback()
{
    return aclInitCallbackRegister(ACL_REG_TYPE_ACL_MODEL, AclMdlInitCallbackFunc, nullptr);
}
__attribute__((destructor)) aclError UnRegAclMdlInitCallback()
{
    return aclInitCallbackUnRegister(ACL_REG_TYPE_ACL_MODEL, AclMdlInitCallbackFunc);
}

aclError ResourceInitCallbackFunc(const char *configStr, size_t len, void *userData)
{
    (void)configStr;
    (void)len;
    (void)userData;
    ACL_LOG_INFO("start to enter ResourceInitCallbackFunc");
    // register ge release function by stream
    auto aclErr = aclrtRegStreamStateCallback("ACL_MODULE_STREAM_MODEL", &HandleReleaseSourceByStream, nullptr);
    if (aclErr != ACL_ERROR_NONE) {
        ACL_LOG_ERROR("register release function by stream to runtime failed, ret:%d", aclErr);
        return aclErr;
    }

    // register ge release function by device
    aclErr = aclrtRegDeviceStateCallback("ACL_MODULE_DEVICE", &HandleReleaseSourceByDevice, nullptr);
    if (aclErr != ACL_ERROR_NONE) {
        ACL_LOG_ERROR("register release function by device to runtime failed, ret:%d", aclErr);
        return aclErr;
    }
    return ACL_SUCCESS;
}
__attribute__((constructor)) aclError RegResourceInitCallback()
{
    return aclInitCallbackRegister(ACL_REG_TYPE_OTHER, ResourceInitCallbackFunc, nullptr);
}
__attribute__((destructor)) aclError UnRegResourceInitCallback()
{
    return aclInitCallbackUnRegister(ACL_REG_TYPE_OTHER, ResourceInitCallbackFunc);
}

// --------------------------------finalize----------------------------------------------------------------------
aclError AclMdlFinalizeCallbackFunc(void *userData)
{
    (void)userData;
    ACL_LOG_INFO("start to enter AclMdlFinalizeCallbackFunc");
    // Finalize GeExecutor
    ge::GeExecutor executor;
    const ge::Status geRet = executor.Finalize();
    if (geRet != ge::SUCCESS) {
        ACL_LOG_ERROR("[Finalize][Ge]finalize ge executor failed, ge errorCode = %u", geRet);
        return ACL_GET_ERRCODE_GE(geRet);
    }
    return ACL_SUCCESS;
}
__attribute__((constructor)) aclError RegAclMdlFinalizeCallback()
{
    return aclFinalizeCallbackRegister(ACL_REG_TYPE_ACL_MODEL, AclMdlFinalizeCallbackFunc, nullptr);
}
__attribute__((destructor)) aclError UnRegAclMdlFinalizeCallback()
{
    return aclFinalizeCallbackUnRegister(ACL_REG_TYPE_ACL_MODEL, AclMdlFinalizeCallbackFunc);
}

aclError ResourceFinalizeCallbackFunc(void *userData)
{
    (void)userData;
    ACL_LOG_INFO("start to enter ResourceFinalizeCallbackFunc");
    // unregister ge release function by stream
    auto aclErr = aclrtRegStreamStateCallback("ACL_MODULE_STREAM_MODEL", nullptr, nullptr);
    if (aclErr != ACL_ERROR_NONE) {
        ACL_LOG_ERROR("unregister release function by stream to runtime failed, ret:%d", aclErr);
        return aclErr;
    }

    // unregister ge release function by device
    aclErr = aclrtRegDeviceStateCallback("ACL_MODULE_DEVICE", nullptr, nullptr);
    if (aclErr != ACL_ERROR_NONE) {
        ACL_LOG_ERROR("unregister release function by device to runtime failed, ret:%d", aclErr);
        return aclErr;
    }
    return ACL_SUCCESS;
}
__attribute__((constructor)) aclError RegResourceFinalizeCallback()
{
    return aclFinalizeCallbackRegister(ACL_REG_TYPE_OTHER, ResourceFinalizeCallbackFunc, nullptr);
}
__attribute__((destructor)) aclError UnRegResourceFinalizeCallback()
{
    return aclFinalizeCallbackUnRegister(ACL_REG_TYPE_OTHER, ResourceFinalizeCallbackFunc);
}
}
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "model/acl_model_impl_om2.h"

aclError aclmdlSetConfigOptImplOm2(aclmdlConfigHandle *handle, aclmdlConfigAttr attr,
    const void *attrValue, size_t valueSize)
{
    (void)handle;
    (void)attr;
    (void)attrValue;
    (void)valueSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetExternalWeightAddressImplOm2(aclmdlConfigHandle *handle, const char *weightFileName,
    void *devPtr, size_t size)
{
    (void)handle;
    (void)weightFileName;
    (void)devPtr;
    (void)size;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclmdlConfigHandle *aclmdlCreateConfigHandleImplOm2()
{
    return nullptr;
}

aclError aclmdlDestroyConfigHandleImplOm2(aclmdlConfigHandle *handle)
{
    (void)handle;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetExecConfigOptImplOm2(aclmdlExecConfigHandle *handle, aclmdlExecConfigAttr attr,
                                      const void *attrValue, size_t valueSize)
{
    (void)handle;
    (void)attr;
    (void)attrValue;
    (void)valueSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

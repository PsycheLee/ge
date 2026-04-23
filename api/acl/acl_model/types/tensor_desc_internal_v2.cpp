/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "model/acl_model_impl_v2.h"

aclTensorDesc *aclCreateTensorDescImplV2(aclDataType dataType,
                                         int numDims,
                                         const int64_t *dims,
                                         aclFormat format)
{
    return nullptr;
}

void aclDestroyTensorDescImplV2(const aclTensorDesc *desc)
{
}

aclError aclSetTensorShapeRangeImplV2(aclTensorDesc* desc, size_t dimsCount, int64_t dimsRange[][ACL_TENSOR_SHAPE_RANGE_NUM])
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclSetTensorValueRangeImplV2(aclTensorDesc *desc, size_t valueCount,
    int64_t valueRange[][ACL_TENSOR_VALUE_RANGE_NUM])
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclDataType aclGetTensorDescTypeImplV2(const aclTensorDesc *desc)
{
    return ACL_DT_UNDEFINED;
}

aclFormat aclGetTensorDescFormatImplV2(const aclTensorDesc *desc)
{
    return ACL_FORMAT_UNDEFINED;
}

size_t aclGetTensorDescSizeImplV2(const aclTensorDesc *desc)
{
    return 0;
}

size_t aclGetTensorDescElementCountImplV2(const aclTensorDesc *desc)
{
    return 0;
}

size_t aclGetTensorDescNumDimsImplV2(const aclTensorDesc *desc)
{
    return 0;
}

aclError aclGetTensorDescDimRangeImplV2(const aclTensorDesc* desc,
                                        size_t index,
                                        size_t dimRangeNum,
                                        int64_t *dimRange)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

int64_t aclGetTensorDescDimImplV2(const aclTensorDesc *desc, size_t index)
{
    return 0;
}

aclError aclGetTensorDescDimV2ImplV2(const aclTensorDesc *desc, size_t index, int64_t *dimSize)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

void aclSetTensorDescNameImplV2(aclTensorDesc *desc, const char *name)
{
}

const char *aclGetTensorDescNameImplV2(aclTensorDesc *desc)
{
    return nullptr;
}

aclError aclTransTensorDescFormatImplV2(const aclTensorDesc *srcDesc, aclFormat dstFormat, aclTensorDesc **dstDesc)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclSetTensorStorageFormatImplV2(aclTensorDesc *desc, aclFormat format)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclSetTensorStorageShapeImplV2(aclTensorDesc *desc, int numDims, const int64_t *dims)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclSetTensorFormatImplV2(aclTensorDesc *desc, aclFormat format)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclSetTensorShapeImplV2(aclTensorDesc *desc, int numDims, const int64_t *dims)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclSetTensorOriginFormatImplV2(aclTensorDesc *desc, aclFormat format)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclSetTensorOriginShapeImplV2(aclTensorDesc *desc, int numDims, const int64_t *dims)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclTensorDesc *aclGetTensorDescByIndexImplV2(aclTensorDesc *desc, size_t index)
{
    return nullptr;
}

void *aclGetTensorDescAddressImplV2(const aclTensorDesc *desc)
{
    return nullptr;
}

aclError aclSetTensorDynamicInputImplV2(aclTensorDesc *desc, const char *dynamicInputName)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclSetTensorConstImplV2(aclTensorDesc *desc, void *dataBuffer, size_t length)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclSetTensorPlaceMentImplV2(aclTensorDesc *desc, aclMemType memType)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

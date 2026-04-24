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

aclTensorDesc *aclCreateTensorDescImplOm2(aclDataType dataType,
                                         int numDims,
                                         const int64_t *dims,
                                         aclFormat format)
{
    (void)dataType;
    (void)numDims;
    (void)dims;
    (void)format;
    return nullptr;
}

void aclDestroyTensorDescImplOm2(const aclTensorDesc *desc)
{
    (void)desc;
}

aclError aclSetTensorShapeRangeImplOm2(aclTensorDesc *desc, size_t dimsCount, int64_t dimsRange[][ACL_TENSOR_SHAPE_RANGE_NUM])
{
    (void)desc;
    (void)dimsCount;
    (void)dimsRange;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclSetTensorValueRangeImplOm2(aclTensorDesc *desc, size_t valueCount,
    int64_t valueRange[][ACL_TENSOR_VALUE_RANGE_NUM])
{
    (void)desc;
    (void)valueCount;
    (void)valueRange;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclDataType aclGetTensorDescTypeImplOm2(const aclTensorDesc *desc)
{
    (void)desc;
    return ACL_DT_UNDEFINED;
}

aclFormat aclGetTensorDescFormatImplOm2(const aclTensorDesc *desc)
{
    (void)desc;
    return ACL_FORMAT_UNDEFINED;
}

size_t aclGetTensorDescSizeImplOm2(const aclTensorDesc *desc)
{
    (void)desc;
    return 0;
}

size_t aclGetTensorDescElementCountImplOm2(const aclTensorDesc *desc)
{
    (void)desc;
    return 0;
}

size_t aclGetTensorDescNumDimsImplOm2(const aclTensorDesc *desc)
{
    (void)desc;
    return 0;
}

aclError aclGetTensorDescDimRangeImplOm2(const aclTensorDesc *desc,
                                        size_t index,
                                        size_t dimRangeNum,
                                        int64_t *dimRange)
{
    (void)desc;
    (void)index;
    (void)dimRangeNum;
    (void)dimRange;
    return ACL_ERROR_API_NOT_SUPPORT;
}

int64_t aclGetTensorDescDimImplOm2(const aclTensorDesc *desc, size_t index)
{
    (void)desc;
    (void)index;
    return 0;
}

aclError aclGetTensorDescDimV2ImplOm2(const aclTensorDesc *desc, size_t index, int64_t *dimSize)
{
    (void)desc;
    (void)index;
    (void)dimSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

void aclSetTensorDescNameImplOm2(aclTensorDesc *desc, const char *name)
{
    (void)desc;
    (void)name;
}

const char *aclGetTensorDescNameImplOm2(aclTensorDesc *desc)
{
    (void)desc;
    return nullptr;
}

aclError aclTransTensorDescFormatImplOm2(const aclTensorDesc *srcDesc, aclFormat dstFormat, aclTensorDesc **dstDesc)
{
    (void)srcDesc;
    (void)dstFormat;
    (void)dstDesc;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclSetTensorStorageFormatImplOm2(aclTensorDesc *desc, aclFormat format)
{
    (void)desc;
    (void)format;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclSetTensorStorageShapeImplOm2(aclTensorDesc *desc, int numDims, const int64_t *dims)
{
    (void)desc;
    (void)numDims;
    (void)dims;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclSetTensorFormatImplOm2(aclTensorDesc *desc, aclFormat format)
{
    (void)desc;
    (void)format;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclSetTensorShapeImplOm2(aclTensorDesc *desc, int numDims, const int64_t *dims)
{
    (void)desc;
    (void)numDims;
    (void)dims;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclSetTensorOriginFormatImplOm2(aclTensorDesc *desc, aclFormat format)
{
    (void)desc;
    (void)format;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclSetTensorOriginShapeImplOm2(aclTensorDesc *desc, int numDims, const int64_t *dims)
{
    (void)desc;
    (void)numDims;
    (void)dims;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclTensorDesc *aclGetTensorDescByIndexImplOm2(aclTensorDesc *desc, size_t index)
{
    (void)desc;
    (void)index;
    return nullptr;
}

void *aclGetTensorDescAddressImplOm2(const aclTensorDesc *desc)
{
    (void)desc;
    return nullptr;
}

aclError aclSetTensorDynamicInputImplOm2(aclTensorDesc *desc, const char *dynamicInputName)
{
    (void)desc;
    (void)dynamicInputName;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclSetTensorConstImplOm2(aclTensorDesc *desc, void *dataBuffer, size_t length)
{
    (void)desc;
    (void)dataBuffer;
    (void)length;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclSetTensorPlaceMentImplOm2(aclTensorDesc *desc, aclMemType memType)
{
    (void)desc;
    (void)memType;
    return ACL_ERROR_API_NOT_SUPPORT;
}

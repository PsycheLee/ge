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

aclmdlDesc *aclmdlCreateDescImplV2()
{
    return nullptr;
}

aclError aclmdlDestroyDescImplV2(aclmdlDesc *modelDesc)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDescImplV2(aclmdlDesc *modelDesc, uint32_t modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDescFromFileImplV2(aclmdlDesc *modelDesc, const char *modelPath)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDescFromMemImplV2(aclmdlDesc *modelDesc, const void *model, size_t modelSize)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

size_t aclmdlGetNumInputsImplV2(aclmdlDesc *modelDesc)
{
    return 0;
}

size_t aclmdlGetNumOutputsImplV2(aclmdlDesc *modelDesc)
{
    return 0;
}

size_t aclmdlGetInputSizeByIndexImplV2(aclmdlDesc *modelDesc, size_t index)
{
    return 0;
}

size_t aclmdlGetOutputSizeByIndexImplV2(aclmdlDesc *modelDesc, size_t index)
{
    return 0;
}

aclmdlExecConfigHandle *aclmdlCreateExecConfigHandleImplV2()
{
    return nullptr;
}

aclError aclmdlDestroyExecConfigHandleImplV2(const aclmdlExecConfigHandle *handle)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclmdlDataset *aclmdlCreateDatasetImplV2()
{
    return nullptr;
}

aclError aclmdlDestroyDatasetImplV2(const aclmdlDataset *dataset)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlAddDatasetBufferImplV2(aclmdlDataset *dataset, aclDataBuffer *dataBuffer)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

size_t aclmdlGetDatasetNumBuffersImplV2(const aclmdlDataset *dataset)
{
    return 0;
}

aclDataBuffer *aclmdlGetDatasetBufferImplV2(const aclmdlDataset *dataset, size_t index)
{
    return nullptr;
}

aclTensorDesc *aclmdlGetDatasetTensorDescImplV2(const aclmdlDataset *dataset, size_t index)
{
    return nullptr;
}

aclError aclmdlSetDatasetTensorDescImplV2(aclmdlDataset *dataset, aclTensorDesc *tensorDesc, size_t index)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadFromFileImplV2(const char *modelPath, uint32_t *bundleId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadFromMemImplV2(const void *model,  size_t modelSize, uint32_t *bundleId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromFileImplV2(const char *modelPath, uint32_t *modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromFileWithMemImplV2(const char *modelPath, uint32_t *modelId,
                                         void *workPtr, size_t workSize,
                                         void *weightPtr, size_t weightSize)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromMemImplV2(const void *model, size_t modelSize, uint32_t *modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetModelNumImplV2(uint32_t bundleId, size_t *modelNum)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetModelIdImplV2(uint32_t bundleId, size_t index, uint32_t *modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclmdlBundleQueryInfo *aclmdlBundleCreateQueryInfoImplV2()
{
    return nullptr;
}

aclError aclmdlBundleDestroyQueryInfoImplV2(aclmdlBundleQueryInfo *queryInfo)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleQueryInfoFromFileImplV2(const char* fileName, aclmdlBundleQueryInfo *queryInfo)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleQueryInfoFromMemImplV2(const void *model, size_t modelSize, aclmdlBundleQueryInfo *queryInfo)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetQueryModelNumImplV2(const aclmdlBundleQueryInfo *queryInfo, size_t *modelNum)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetVarWeightSizeImplV2(const aclmdlBundleQueryInfo *queryInfo, size_t *variableWeightSize)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetSizeImplV2(const aclmdlBundleQueryInfo *queryInfo, size_t index, size_t *workSize,
                                   size_t *constWeightSize)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleInitFromFileImplV2(const char* modelPath, void *varWeightPtr, size_t varWeightSize,
                                        uint32_t *bundleId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleInitFromMemImplV2(const void* model, size_t modelSize, void *varWeightPtr,
                                       size_t varWeightSize, uint32_t *bundleId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadModelImplV2(uint32_t bundleId, size_t index, uint32_t *modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadModelWithMemImplV2(uint32_t bundleId, size_t index, void *workPtr, size_t workSize,
                                            void *weightPtr, size_t weightSize, uint32_t *modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadModelWithConfigImplV2(uint32_t bundleId, size_t index, aclmdlConfigHandle *handle,
                                               uint32_t *modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleUnloadModelImplV2(uint32_t bundleId, uint32_t modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromMemWithMemImplV2(const void *model, size_t modelSize,
                                        uint32_t *modelId, void *workPtr, size_t workSize,
                                        void *weightPtr, size_t weightSize)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromFileWithQImplV2(const char *modelPath, uint32_t *modelId, const uint32_t *inputQ,
                                       size_t inputQNum, const uint32_t *outputQ, size_t outputQNum)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromMemWithQImplV2(const void *model, size_t modelSize, uint32_t *modelId,
    const uint32_t *inputQ, size_t inputQNum, const uint32_t *outputQ, size_t outputQNum)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlExecuteImplV2(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlExecuteV2ImplV2(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output, aclrtStream stream,
                               const aclmdlExecConfigHandle *handle)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlExecuteAsyncImplV2(uint32_t modelId, const aclmdlDataset *input,
                                  aclmdlDataset *output, aclrtStream stream)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlUnloadImplV2(uint32_t modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleUnloadImplV2(uint32_t bundleId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlQuerySizeImplV2(const char *fileName, size_t *workSize, size_t *weightSize)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlQuerySizeFromMemImplV2(const void *model, size_t modelSize, size_t *workSize, size_t *weightSize)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetDynamicBatchSizeImplV2(uint32_t modelId, aclmdlDataset *dataset, size_t index, uint64_t batchSize)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetDynamicHWSizeImplV2(uint32_t modelId, aclmdlDataset *dataset, size_t index,
    uint64_t height, uint64_t width)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetInputDynamicDimsImplV2(uint32_t modelId, aclmdlDataset *dataset, size_t index, const aclmdlIODims *dims)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetOutputDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDimsV2ImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDimsRangeImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODimsRange *dimsRange)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetCurOutputDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

const char *aclmdlGetOpAttrImplV2(aclmdlDesc *modelDesc, const char *opName, const char *attr)
{
    return nullptr;
}

const char *aclmdlGetInputNameByIndexImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    return nullptr;
}

const char *aclmdlGetOutputNameByIndexImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    return nullptr;
}

aclFormat aclmdlGetInputFormatImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    return ACL_FORMAT_UNDEFINED;
}

aclFormat aclmdlGetOutputFormatImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    return ACL_FORMAT_UNDEFINED;
}

aclDataType aclmdlGetInputDataTypeImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    return ACL_DT_UNDEFINED;
}

aclDataType aclmdlGetOutputDataTypeImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    return ACL_DT_UNDEFINED;
}

aclError aclmdlGetInputIndexByNameImplV2(const aclmdlDesc *modelDesc, const char *name, size_t *index)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetOutputIndexByNameImplV2(const aclmdlDesc *modelDesc, const char *name, size_t *index)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDynamicBatchImplV2(const aclmdlDesc *modelDesc, aclmdlBatch *batch)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDynamicHWImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlHW *hw)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDynamicGearCountImplV2(const aclmdlDesc *modelDesc, size_t index, size_t *gearCount)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDynamicDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims, size_t gearCount)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlCreateAndGetOpDescImplV2(uint32_t deviceId, uint32_t streamId, uint32_t taskId, char *opName,
    size_t opNameLen, aclTensorDesc **inputDesc, size_t *numInputs, aclTensorDesc **outputDesc, size_t *numOutputs)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadWithConfigImplV2(const aclmdlConfigHandle *handle, uint32_t *modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

const char *aclmdlGetTensorRealNameImplV2(const aclmdlDesc *modelDesc, const char *name)
{
    return nullptr;
}

aclError aclRecoverAllHcclTasksImplV2(int32_t deviceId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

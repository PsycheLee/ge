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

aclmdlDesc *aclmdlCreateDescImplOm2()
{
    return nullptr;
}

aclError aclmdlDestroyDescImplOm2(aclmdlDesc *modelDesc)
{
    (void)modelDesc;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDescImplOm2(aclmdlDesc *modelDesc, uint32_t modelId)
{
    (void)modelDesc;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDescFromFileImplOm2(aclmdlDesc *modelDesc, const char *modelPath)
{
    (void)modelDesc;
    (void)modelPath;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDescFromMemImplOm2(aclmdlDesc *modelDesc, const void *model, size_t modelSize)
{
    (void)modelDesc;
    (void)model;
    (void)modelSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

size_t aclmdlGetNumInputsImplOm2(aclmdlDesc *modelDesc)
{
    (void)modelDesc;
    return 0;
}

size_t aclmdlGetNumOutputsImplOm2(aclmdlDesc *modelDesc)
{
    (void)modelDesc;
    return 0;
}

size_t aclmdlGetInputSizeByIndexImplOm2(aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return 0;
}

size_t aclmdlGetOutputSizeByIndexImplOm2(aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return 0;
}

aclmdlExecConfigHandle *aclmdlCreateExecConfigHandleImplOm2()
{
    return nullptr;
}

aclError aclmdlDestroyExecConfigHandleImplOm2(const aclmdlExecConfigHandle *handle)
{
    (void)handle;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclmdlDataset *aclmdlCreateDatasetImplOm2()
{
    return nullptr;
}

aclError aclmdlDestroyDatasetImplOm2(const aclmdlDataset *dataset)
{
    (void)dataset;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlAddDatasetBufferImplOm2(aclmdlDataset *dataset, aclDataBuffer *dataBuffer)
{
    (void)dataset;
    (void)dataBuffer;
    return ACL_ERROR_API_NOT_SUPPORT;
}

size_t aclmdlGetDatasetNumBuffersImplOm2(const aclmdlDataset *dataset)
{
    (void)dataset;
    return 0;
}

aclDataBuffer *aclmdlGetDatasetBufferImplOm2(const aclmdlDataset *dataset, size_t index)
{
    (void)dataset;
    (void)index;
    return nullptr;
}

aclTensorDesc *aclmdlGetDatasetTensorDescImplOm2(const aclmdlDataset *dataset, size_t index)
{
    (void)dataset;
    (void)index;
    return nullptr;
}

aclError aclmdlSetDatasetTensorDescImplOm2(aclmdlDataset *dataset, aclTensorDesc *tensorDesc, size_t index)
{
    (void)dataset;
    (void)tensorDesc;
    (void)index;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadFromFileImplOm2(const char *modelPath, uint32_t *bundleId)
{
    (void)modelPath;
    (void)bundleId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadFromMemImplOm2(const void *model,  size_t modelSize, uint32_t *bundleId)
{
    (void)model;
    (void)modelSize;
    (void)bundleId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromFileImplOm2(const char *modelPath, uint32_t *modelId)
{
    (void)modelPath;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromFileWithMemImplOm2(const char *modelPath, uint32_t *modelId,
                                         void *workPtr, size_t workSize,
                                         void *weightPtr, size_t weightSize)
{
    (void)modelPath;
    (void)modelId;
    (void)workPtr;
    (void)workSize;
    (void)weightPtr;
    (void)weightSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromMemImplOm2(const void *model, size_t modelSize, uint32_t *modelId)
{
    (void)model;
    (void)modelSize;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetModelNumImplOm2(uint32_t bundleId, size_t *modelNum)
{
    (void)bundleId;
    (void)modelNum;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetModelIdImplOm2(uint32_t bundleId, size_t index, uint32_t *modelId)
{
    (void)bundleId;
    (void)index;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclmdlBundleQueryInfo *aclmdlBundleCreateQueryInfoImplOm2()
{
    return nullptr;
}

aclError aclmdlBundleDestroyQueryInfoImplOm2(aclmdlBundleQueryInfo *queryInfo)
{
    (void)queryInfo;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleQueryInfoFromFileImplOm2(const char *fileName, aclmdlBundleQueryInfo *queryInfo)
{
    (void)fileName;
    (void)queryInfo;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleQueryInfoFromMemImplOm2(const void *model, size_t modelSize, aclmdlBundleQueryInfo *queryInfo)
{
    (void)model;
    (void)modelSize;
    (void)queryInfo;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetQueryModelNumImplOm2(const aclmdlBundleQueryInfo *queryInfo, size_t *modelNum)
{
    (void)queryInfo;
    (void)modelNum;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetVarWeightSizeImplOm2(const aclmdlBundleQueryInfo *queryInfo, size_t *variableWeightSize)
{
    (void)queryInfo;
    (void)variableWeightSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetSizeImplOm2(const aclmdlBundleQueryInfo *queryInfo, size_t index, size_t *workSize,
                                   size_t *constWeightSize)
{
    (void)queryInfo;
    (void)index;
    (void)workSize;
    (void)constWeightSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleInitFromFileImplOm2(const char *modelPath, void *varWeightPtr, size_t varWeightSize,
                                        uint32_t *bundleId)
{
    (void)modelPath;
    (void)varWeightPtr;
    (void)varWeightSize;
    (void)bundleId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleInitFromMemImplOm2(const void *model, size_t modelSize, void *varWeightPtr,
                                       size_t varWeightSize, uint32_t *bundleId)
{
    (void)model;
    (void)modelSize;
    (void)varWeightPtr;
    (void)varWeightSize;
    (void)bundleId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadModelImplOm2(uint32_t bundleId, size_t index, uint32_t *modelId)
{
    (void)bundleId;
    (void)index;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadModelWithMemImplOm2(uint32_t bundleId, size_t index, void *workPtr, size_t workSize,
                                            void *weightPtr, size_t weightSize, uint32_t *modelId)
{
    (void)bundleId;
    (void)index;
    (void)workPtr;
    (void)workSize;
    (void)weightPtr;
    (void)weightSize;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadModelWithConfigImplOm2(uint32_t bundleId, size_t index, aclmdlConfigHandle *handle,
                                               uint32_t *modelId)
{
    (void)bundleId;
    (void)index;
    (void)handle;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleUnloadModelImplOm2(uint32_t bundleId, uint32_t modelId)
{
    (void)bundleId;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromMemWithMemImplOm2(const void *model, size_t modelSize,
                                        uint32_t *modelId, void *workPtr, size_t workSize,
                                        void *weightPtr, size_t weightSize)
{
    (void)model;
    (void)modelSize;
    (void)modelId;
    (void)workPtr;
    (void)workSize;
    (void)weightPtr;
    (void)weightSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromFileWithQImplOm2(const char *modelPath, uint32_t *modelId, const uint32_t *inputQ,
                                       size_t inputQNum, const uint32_t *outputQ, size_t outputQNum)
{
    (void)modelPath;
    (void)modelId;
    (void)inputQ;
    (void)inputQNum;
    (void)outputQ;
    (void)outputQNum;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromMemWithQImplOm2(const void *model, size_t modelSize, uint32_t *modelId,
    const uint32_t *inputQ, size_t inputQNum, const uint32_t *outputQ, size_t outputQNum)
{
    (void)model;
    (void)modelSize;
    (void)modelId;
    (void)inputQ;
    (void)inputQNum;
    (void)outputQ;
    (void)outputQNum;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlExecuteImplOm2(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output)
{
    (void)modelId;
    (void)input;
    (void)output;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlExecuteV2ImplOm2(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output, aclrtStream stream,
                               const aclmdlExecConfigHandle *handle)
{
    (void)modelId;
    (void)input;
    (void)output;
    (void)stream;
    (void)handle;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlExecuteAsyncImplOm2(uint32_t modelId, const aclmdlDataset *input,
                                  aclmdlDataset *output, aclrtStream stream)
{
    (void)modelId;
    (void)input;
    (void)output;
    (void)stream;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlUnloadImplOm2(uint32_t modelId)
{
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleUnloadImplOm2(uint32_t bundleId)
{
    (void)bundleId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlQuerySizeImplOm2(const char *fileName, size_t *workSize, size_t *weightSize)
{
    (void)fileName;
    (void)workSize;
    (void)weightSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlQuerySizeFromMemImplOm2(const void *model, size_t modelSize, size_t *workSize, size_t *weightSize)
{
    (void)model;
    (void)modelSize;
    (void)workSize;
    (void)weightSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetDynamicBatchSizeImplOm2(uint32_t modelId, aclmdlDataset *dataset, size_t index, uint64_t batchSize)
{
    (void)modelId;
    (void)dataset;
    (void)index;
    (void)batchSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetDynamicHWSizeImplOm2(uint32_t modelId, aclmdlDataset *dataset, size_t index,
    uint64_t height, uint64_t width)
{
    (void)modelId;
    (void)dataset;
    (void)index;
    (void)height;
    (void)width;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetInputDynamicDimsImplOm2(uint32_t modelId, aclmdlDataset *dataset, size_t index, const aclmdlIODims *dims)
{
    (void)modelId;
    (void)dataset;
    (void)index;
    (void)dims;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDimsImplOm2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    (void)modelDesc;
    (void)index;
    (void)dims;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetOutputDimsImplOm2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    (void)modelDesc;
    (void)index;
    (void)dims;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDimsV2ImplOm2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    (void)modelDesc;
    (void)index;
    (void)dims;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDimsRangeImplOm2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODimsRange *dimsRange)
{
    (void)modelDesc;
    (void)index;
    (void)dimsRange;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetCurOutputDimsImplOm2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    (void)modelDesc;
    (void)index;
    (void)dims;
    return ACL_ERROR_API_NOT_SUPPORT;
}

const char *aclmdlGetOpAttrImplOm2(aclmdlDesc *modelDesc, const char *opName, const char *attr)
{
    (void)modelDesc;
    (void)opName;
    (void)attr;
    return nullptr;
}

const char *aclmdlGetInputNameByIndexImplOm2(const aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return nullptr;
}

const char *aclmdlGetOutputNameByIndexImplOm2(const aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return nullptr;
}

aclFormat aclmdlGetInputFormatImplOm2(const aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return ACL_FORMAT_UNDEFINED;
}

aclFormat aclmdlGetOutputFormatImplOm2(const aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return ACL_FORMAT_UNDEFINED;
}

aclDataType aclmdlGetInputDataTypeImplOm2(const aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return ACL_DT_UNDEFINED;
}

aclDataType aclmdlGetOutputDataTypeImplOm2(const aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return ACL_DT_UNDEFINED;
}

aclError aclmdlGetInputIndexByNameImplOm2(const aclmdlDesc *modelDesc, const char *name, size_t *index)
{
    (void)modelDesc;
    (void)name;
    (void)index;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetOutputIndexByNameImplOm2(const aclmdlDesc *modelDesc, const char *name, size_t *index)
{
    (void)modelDesc;
    (void)name;
    (void)index;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDynamicBatchImplOm2(const aclmdlDesc *modelDesc, aclmdlBatch *batch)
{
    (void)modelDesc;
    (void)batch;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDynamicHWImplOm2(const aclmdlDesc *modelDesc, size_t index, aclmdlHW *hw)
{
    (void)modelDesc;
    (void)index;
    (void)hw;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDynamicGearCountImplOm2(const aclmdlDesc *modelDesc, size_t index, size_t *gearCount)
{
    (void)modelDesc;
    (void)index;
    (void)gearCount;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDynamicDimsImplOm2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims, size_t gearCount)
{
    (void)modelDesc;
    (void)index;
    (void)dims;
    (void)gearCount;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlCreateAndGetOpDescImplOm2(uint32_t deviceId, uint32_t streamId, uint32_t taskId, char *opName,
    size_t opNameLen, aclTensorDesc **inputDesc, size_t *numInputs, aclTensorDesc **outputDesc, size_t *numOutputs)
{
    (void)deviceId;
    (void)streamId;
    (void)taskId;
    (void)opName;
    (void)opNameLen;
    (void)inputDesc;
    (void)numInputs;
    (void)outputDesc;
    (void)numOutputs;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadWithConfigImplOm2(const aclmdlConfigHandle *handle, uint32_t *modelId)
{
    (void)handle;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

const char *aclmdlGetTensorRealNameImplOm2(const aclmdlDesc *modelDesc, const char *name)
{
    (void)modelDesc;
    (void)name;
    return nullptr;
}

aclError aclRecoverAllHcclTasksImplOm2(int32_t deviceId)
{
    (void)deviceId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

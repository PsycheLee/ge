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
#include "model_desc_internal.h"
#include "common/prof_api_reg.h"
#include "common/log_inner.h"
#include "acl_resource_manager.h"

aclmdlDesc *aclmdlCreateDescImplV2()
{
    return nullptr;
}

aclError aclmdlDestroyDescImplV2(aclmdlDesc *modelDesc)
{
    (void)modelDesc;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDescImplV2(aclmdlDesc *modelDesc, uint32_t modelId)
{
    (void)modelDesc;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDescFromFileImplV2(aclmdlDesc *modelDesc, const char *modelPath)
{
    (void)modelDesc;
    (void)modelPath;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDescFromMemImplV2(aclmdlDesc *modelDesc, const void *model, size_t modelSize)
{
    (void)modelDesc;
    (void)model;
    (void)modelSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

size_t aclmdlGetNumInputsImplV2(aclmdlDesc *modelDesc)
{
    (void)modelDesc;
    return 0;
}

size_t aclmdlGetNumOutputsImplV2(aclmdlDesc *modelDesc)
{
    (void)modelDesc;
    return 0;
}

size_t aclmdlGetInputSizeByIndexImplV2(aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return 0;
}

size_t aclmdlGetOutputSizeByIndexImplV2(aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return 0;
}

aclmdlExecConfigHandle *aclmdlCreateExecConfigHandleImplV2()
{
    return nullptr;
}

aclError aclmdlDestroyExecConfigHandleImplV2(const aclmdlExecConfigHandle *handle)
{
    (void)handle;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclmdlDataset *aclmdlCreateDatasetImplV2()
{
    return nullptr;
}

aclError aclmdlDestroyDatasetImplV2(const aclmdlDataset *dataset)
{
    (void)dataset;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlAddDatasetBufferImplV2(aclmdlDataset *dataset, aclDataBuffer *dataBuffer)
{
    (void)dataset;
    (void)dataBuffer;
    return ACL_ERROR_API_NOT_SUPPORT;
}

size_t aclmdlGetDatasetNumBuffersImplV2(const aclmdlDataset *dataset)
{
    (void)dataset;
    return 0;
}

aclDataBuffer *aclmdlGetDatasetBufferImplV2(const aclmdlDataset *dataset, size_t index)
{
    (void)dataset;
    (void)index;
    return nullptr;
}

aclTensorDesc *aclmdlGetDatasetTensorDescImplV2(const aclmdlDataset *dataset, size_t index)
{
    (void)dataset;
    (void)index;
    return nullptr;
}

aclError aclmdlSetDatasetTensorDescImplV2(aclmdlDataset *dataset, aclTensorDesc *tensorDesc, size_t index)
{
    (void)dataset;
    (void)tensorDesc;
    (void)index;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadFromFileImplV2(const char *modelPath, uint32_t *bundleId)
{
    (void)modelPath;
    (void)bundleId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadFromMemImplV2(const void *model,  size_t modelSize, uint32_t *bundleId)
{
    (void)model;
    (void)modelSize;
    (void)bundleId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromFileImplV2(const char *modelPath, uint32_t *modelId)
{
    ACL_PROFILING_REG(acl::AclProfType::AclmdlLoadFromFile);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelPath);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelId);

    gert::Om2ModelLoadArg loadArgs;
    ACL_REQUIRES_OK(acl::ConstructOm2ModelLoadArg(nullptr, 0U, nullptr, 0U, loadArgs));

    const aclError ret = acl::Om2ModelLoadFromFileWithMem(modelPath, modelId, loadArgs);
    if (ret != ACL_SUCCESS) {
        ACL_LOG_ERROR("[OM2] Load OM2 model from file failed, path [%s], errorCode [%u]", modelPath, ret);
    } else {
        ACL_LOG_INFO("[OM2] Successfully execute aclmdlLoadFromFile, modelId[%u], modelPath[%s]", *modelId, modelPath);
    }
    return ret;
}

aclError aclmdlLoadFromFileWithMemImplV2(const char *modelPath, uint32_t *modelId,
                                         void *workPtr, size_t workSize,
                                         void *weightPtr, size_t weightSize)
{
    ACL_PROFILING_REG(acl::AclProfType::AclmdlLoadFromFileWithMem);
    ACL_LOG_INFO("[OM2] start to execute aclmdlLoadFromFileWithMem, workSize[%zu], weightSize[%zu]",
                 workSize, weightSize);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelPath);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelId);

    gert::Om2ModelLoadArg loadArgs;
    ACL_REQUIRES_OK(acl::ConstructOm2ModelLoadArg(workPtr, workSize, weightPtr, weightSize, loadArgs));

    const auto ret = acl::Om2ModelLoadFromFileWithMem(modelPath, modelId, loadArgs);
    if (ret != ACL_SUCCESS) {
        ACL_LOG_ERROR("[OM2] Load OM2 model from file with mem failed, path [%s], errorCode [%u]", modelPath, ret);
    } else {
        ACL_LOG_INFO("[OM2] Load model from file[%s] with memory success, modelId[%u]", modelPath, *modelId);
    }
    return ret;
}

aclError aclmdlLoadFromMemImplV2(const void *model, size_t modelSize, uint32_t *modelId)
{
    ACL_PROFILING_REG(acl::AclProfType::AclmdlLoadFromMem);
    ACL_LOG_INFO("[OM2] start to execute aclmdlLoadFromMem, modelSize[%zu]", modelSize);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(model);
    ACL_REQUIRES_POSITIVE_WITH_INPUT_REPORT(modelSize);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelId);

    return acl::Om2ModelLoadFromMemWithMem(model, modelSize, modelId);
}

aclError aclmdlBundleGetModelNumImplV2(uint32_t bundleId, size_t *modelNum)
{
    (void)bundleId;
    (void)modelNum;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetModelIdImplV2(uint32_t bundleId, size_t index, uint32_t *modelId)
{
    (void)bundleId;
    (void)index;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclmdlBundleQueryInfo *aclmdlBundleCreateQueryInfoImplV2()
{
    return nullptr;
}

aclError aclmdlBundleDestroyQueryInfoImplV2(aclmdlBundleQueryInfo *queryInfo)
{
    (void)queryInfo;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleQueryInfoFromFileImplV2(const char *fileName, aclmdlBundleQueryInfo *queryInfo)
{
    (void)fileName;
    (void)queryInfo;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleQueryInfoFromMemImplV2(const void *model, size_t modelSize, aclmdlBundleQueryInfo *queryInfo)
{
    (void)model;
    (void)modelSize;
    (void)queryInfo;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetQueryModelNumImplV2(const aclmdlBundleQueryInfo *queryInfo, size_t *modelNum)
{
    (void)queryInfo;
    (void)modelNum;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetVarWeightSizeImplV2(const aclmdlBundleQueryInfo *queryInfo, size_t *variableWeightSize)
{
    (void)queryInfo;
    (void)variableWeightSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetSizeImplV2(const aclmdlBundleQueryInfo *queryInfo, size_t index, size_t *workSize,
                                   size_t *constWeightSize)
{
    (void)queryInfo;
    (void)index;
    (void)workSize;
    (void)constWeightSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleInitFromFileImplV2(const char *modelPath, void *varWeightPtr, size_t varWeightSize,
                                        uint32_t *bundleId)
{
    (void)modelPath;
    (void)varWeightPtr;
    (void)varWeightSize;
    (void)bundleId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleInitFromMemImplV2(const void *model, size_t modelSize, void *varWeightPtr,
                                       size_t varWeightSize, uint32_t *bundleId)
{
    (void)model;
    (void)modelSize;
    (void)varWeightPtr;
    (void)varWeightSize;
    (void)bundleId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadModelImplV2(uint32_t bundleId, size_t index, uint32_t *modelId)
{
    (void)bundleId;
    (void)index;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadModelWithMemImplV2(uint32_t bundleId, size_t index, void *workPtr, size_t workSize,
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

aclError aclmdlBundleLoadModelWithConfigImplV2(uint32_t bundleId, size_t index, aclmdlConfigHandle *handle,
                                               uint32_t *modelId)
{
    (void)bundleId;
    (void)index;
    (void)handle;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleUnloadModelImplV2(uint32_t bundleId, uint32_t modelId)
{
    (void)bundleId;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromMemWithMemImplV2(const void *model, size_t modelSize,
                                        uint32_t *modelId, void *workPtr, size_t workSize,
                                        void *weightPtr, size_t weightSize)
{
    ACL_PROFILING_REG(acl::AclProfType::AclmdlLoadFromMemWithMem);
    ACL_LOG_INFO("[OM2] start...");
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(model);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelId);

    gert::Om2ModelLoadArg loadArgs;
    ACL_REQUIRES_OK(acl::ConstructOm2ModelLoadArg(workPtr, workSize, weightPtr, weightSize, loadArgs));

    const aclError ret = acl::Om2ModelLoadFromMemWithMem(model, modelSize, modelId, loadArgs);
    if (ret != ACL_SUCCESS) {
        ACL_LOG_ERROR("[OM2] Load OM2 model from memory with mem failed, errorCode [%u]", ret);
    } else {
        ACL_LOG_INFO("[OM2] Successfully execute aclmdlLoadFromMemWithMem, modelId[%u]", *modelId);
    }
    return ret;
}

aclError aclmdlLoadFromFileWithQImplV2(const char *modelPath, uint32_t *modelId, const uint32_t *inputQ,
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

aclError aclmdlLoadFromMemWithQImplV2(const void *model, size_t modelSize, uint32_t *modelId,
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

aclError aclmdlExecuteImplV2(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output)
{
    ACL_PROFILING_REG(acl::AclProfType::AclmdlExecute);
    ACL_LOG_INFO("[OM2] start...");

    const aclError ret = acl::Om2ModelExecute(modelId, input, output, false, nullptr);
    if (ret == ACL_SUCCESS) {
        ACL_LOG_INFO("[OM2] aclmdlExecute success...");
    }
    return ret;
}

aclError aclmdlExecuteV2ImplV2(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output, aclrtStream stream,
                               const aclmdlExecConfigHandle *handle)
{
    (void)modelId;
    (void)input;
    (void)output;
    (void)stream;
    (void)handle;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlExecuteAsyncImplV2(uint32_t modelId, const aclmdlDataset *input,
                                  aclmdlDataset *output, aclrtStream stream)
{
    (void)modelId;
    (void)input;
    (void)output;
    (void)stream;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlUnloadImplV2(uint32_t modelId)
{
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleUnloadImplV2(uint32_t bundleId)
{
    (void)bundleId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlQuerySizeImplV2(const char *fileName, size_t *workSize, size_t *weightSize)
{
    (void)fileName;
    (void)workSize;
    (void)weightSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlQuerySizeFromMemImplV2(const void *model, size_t modelSize, size_t *workSize, size_t *weightSize)
{
    (void)model;
    (void)modelSize;
    (void)workSize;
    (void)weightSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetDynamicBatchSizeImplV2(uint32_t modelId, aclmdlDataset *dataset, size_t index, uint64_t batchSize)
{
    (void)modelId;
    (void)dataset;
    (void)index;
    (void)batchSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetDynamicHWSizeImplV2(uint32_t modelId, aclmdlDataset *dataset, size_t index,
    uint64_t height, uint64_t width)
{
    (void)modelId;
    (void)dataset;
    (void)index;
    (void)height;
    (void)width;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetInputDynamicDimsImplV2(uint32_t modelId, aclmdlDataset *dataset, size_t index, const aclmdlIODims *dims)
{
    (void)modelId;
    (void)dataset;
    (void)index;
    (void)dims;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    (void)modelDesc;
    (void)index;
    (void)dims;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetOutputDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    (void)modelDesc;
    (void)index;
    (void)dims;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDimsV2ImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    (void)modelDesc;
    (void)index;
    (void)dims;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDimsRangeImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODimsRange *dimsRange)
{
    (void)modelDesc;
    (void)index;
    (void)dimsRange;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetCurOutputDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    (void)modelDesc;
    (void)index;
    (void)dims;
    return ACL_ERROR_API_NOT_SUPPORT;
}

const char *aclmdlGetOpAttrImplV2(aclmdlDesc *modelDesc, const char *opName, const char *attr)
{
    (void)modelDesc;
    (void)opName;
    (void)attr;
    return nullptr;
}

const char *aclmdlGetInputNameByIndexImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return nullptr;
}

const char *aclmdlGetOutputNameByIndexImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return nullptr;
}

aclFormat aclmdlGetInputFormatImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return ACL_FORMAT_UNDEFINED;
}

aclFormat aclmdlGetOutputFormatImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return ACL_FORMAT_UNDEFINED;
}

aclDataType aclmdlGetInputDataTypeImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return ACL_DT_UNDEFINED;
}

aclDataType aclmdlGetOutputDataTypeImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return ACL_DT_UNDEFINED;
}

aclError aclmdlGetInputIndexByNameImplV2(const aclmdlDesc *modelDesc, const char *name, size_t *index)
{
    (void)modelDesc;
    (void)name;
    (void)index;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetOutputIndexByNameImplV2(const aclmdlDesc *modelDesc, const char *name, size_t *index)
{
    (void)modelDesc;
    (void)name;
    (void)index;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDynamicBatchImplV2(const aclmdlDesc *modelDesc, aclmdlBatch *batch)
{
    (void)modelDesc;
    (void)batch;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDynamicHWImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlHW *hw)
{
    (void)modelDesc;
    (void)index;
    (void)hw;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDynamicGearCountImplV2(const aclmdlDesc *modelDesc, size_t index, size_t *gearCount)
{
    (void)modelDesc;
    (void)index;
    (void)gearCount;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDynamicDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims, size_t gearCount)
{
    (void)modelDesc;
    (void)index;
    (void)dims;
    (void)gearCount;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlCreateAndGetOpDescImplV2(uint32_t deviceId, uint32_t streamId, uint32_t taskId, char *opName,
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

aclError aclmdlLoadWithConfigImplV2(const aclmdlConfigHandle *handle, uint32_t *modelId)
{
    (void)handle;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

const char *aclmdlGetTensorRealNameImplV2(const aclmdlDesc *modelDesc, const char *name)
{
    (void)modelDesc;
    (void)name;
    return nullptr;
}

aclError aclRecoverAllHcclTasksImplV2(int32_t deviceId)
{
    (void)deviceId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

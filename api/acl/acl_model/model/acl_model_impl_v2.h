/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACL_MODEL_SRC_MODEL_ACL_MODEL_IMPL_V2_H_
#define ACL_MODEL_SRC_MODEL_ACL_MODEL_IMPL_V2_H_

#include <stddef.h>
#include <stdint.h>

#include "acl_base_rt.h"
#include "acl_rt.h"
#include "acl_mdl.h"

#ifdef __cplusplus
extern "C" {
#endif

ACL_FUNC_VISIBILITY aclmdlDesc *aclmdlCreateDescImplV2();

ACL_FUNC_VISIBILITY aclError aclmdlDestroyDescImplV2(aclmdlDesc *modelDesc);

ACL_FUNC_VISIBILITY aclError aclmdlGetDescImplV2(aclmdlDesc *modelDesc, uint32_t modelId);

ACL_FUNC_VISIBILITY aclError aclmdlGetDescFromFileImplV2(aclmdlDesc *modelDesc, const char *modelPath);

ACL_FUNC_VISIBILITY aclError aclmdlGetDescFromMemImplV2(aclmdlDesc *modelDesc, const void *model, size_t modelSize);

ACL_FUNC_VISIBILITY size_t aclmdlGetNumInputsImplV2(aclmdlDesc *modelDesc);

ACL_FUNC_VISIBILITY size_t aclmdlGetNumOutputsImplV2(aclmdlDesc *modelDesc);

ACL_FUNC_VISIBILITY size_t aclmdlGetInputSizeByIndexImplV2(aclmdlDesc *modelDesc, size_t index);

ACL_FUNC_VISIBILITY size_t aclmdlGetOutputSizeByIndexImplV2(aclmdlDesc *modelDesc, size_t index);

ACL_FUNC_VISIBILITY aclmdlExecConfigHandle *aclmdlCreateExecConfigHandleImplV2();

ACL_FUNC_VISIBILITY aclError aclmdlDestroyExecConfigHandleImplV2(const aclmdlExecConfigHandle *handle);

ACL_FUNC_VISIBILITY aclmdlDataset *aclmdlCreateDatasetImplV2();

ACL_FUNC_VISIBILITY aclError aclmdlDestroyDatasetImplV2(const aclmdlDataset *dataset);

ACL_FUNC_VISIBILITY aclError aclmdlAddDatasetBufferImplV2(aclmdlDataset *dataset, aclDataBuffer *dataBuffer);

ACL_FUNC_VISIBILITY aclError aclmdlSetDatasetTensorDescImplV2(aclmdlDataset *dataset,
                                                              aclTensorDesc *tensorDesc,
                                                              size_t index);

ACL_FUNC_VISIBILITY aclTensorDesc *aclmdlGetDatasetTensorDescImplV2(const aclmdlDataset *dataset, size_t index);

ACL_FUNC_VISIBILITY size_t aclmdlGetDatasetNumBuffersImplV2(const aclmdlDataset *dataset);

ACL_FUNC_VISIBILITY aclDataBuffer *aclmdlGetDatasetBufferImplV2(const aclmdlDataset *dataset, size_t index);

ACL_FUNC_VISIBILITY aclError aclmdlLoadFromFileImplV2(const char *modelPath, uint32_t *modelId);

ACL_FUNC_VISIBILITY aclError aclmdlBundleLoadFromFileImplV2(const char *modelPath, uint32_t *bundleId);

ACL_FUNC_VISIBILITY aclError aclmdlBundleLoadFromMemImplV2(const void *model,  size_t modelSize, uint32_t *bundleId);

ACL_FUNC_VISIBILITY aclError aclmdlBundleUnloadImplV2(uint32_t bundleId);

ACL_FUNC_VISIBILITY aclError aclmdlBundleGetModelNumImplV2(uint32_t bundleId, size_t *modelNum);

ACL_FUNC_VISIBILITY aclError aclmdlBundleGetModelIdImplV2(uint32_t bundleId, size_t index, uint32_t *modelId);

ACL_FUNC_VISIBILITY aclmdlBundleQueryInfo *aclmdlBundleCreateQueryInfoImplV2();

ACL_FUNC_VISIBILITY aclError aclmdlBundleDestroyQueryInfoImplV2(aclmdlBundleQueryInfo *queryInfo);

ACL_FUNC_VISIBILITY aclError aclmdlBundleQueryInfoFromFileImplV2(const char* fileName, aclmdlBundleQueryInfo *queryInfo);

ACL_FUNC_VISIBILITY aclError aclmdlBundleQueryInfoFromMemImplV2(const void *model, size_t modelSize,
                                                                aclmdlBundleQueryInfo *queryInfo);

ACL_FUNC_VISIBILITY aclError aclmdlBundleGetQueryModelNumImplV2(const aclmdlBundleQueryInfo *queryInfo, size_t *modelNum);


ACL_FUNC_VISIBILITY aclError aclmdlBundleGetVarWeightSizeImplV2(const aclmdlBundleQueryInfo *queryInfo,
                                                                size_t *variableWeightSize);


ACL_FUNC_VISIBILITY aclError aclmdlBundleGetSizeImplV2(const aclmdlBundleQueryInfo *queryInfo, size_t index,
                                                       size_t *workSize, size_t *constWeightSize);

ACL_FUNC_VISIBILITY aclError aclmdlBundleInitFromFileImplV2(const char* modelPath, void *varWeightPtr,
                                                            size_t varWeightSize, uint32_t *bundleId);

ACL_FUNC_VISIBILITY aclError aclmdlBundleInitFromMemImplV2(const void* model, size_t modelSize, void *varWeightPtr,
                                                           size_t varWeightSize, uint32_t *bundleId);

ACL_FUNC_VISIBILITY aclError aclmdlBundleLoadModelImplV2(uint32_t bundleId, size_t index, uint32_t *modelId);

ACL_FUNC_VISIBILITY aclError aclmdlBundleLoadModelWithMemImplV2(uint32_t bundleId, size_t index, void *workPtr,
                                                                size_t workSize, void *weightPtr,
                                                                size_t weightSize, uint32_t *modelId);

ACL_FUNC_VISIBILITY aclError aclmdlBundleLoadModelWithConfigImplV2(uint32_t bundleId, size_t index,
                                                                   aclmdlConfigHandle *handle, uint32_t *modelId);

ACL_FUNC_VISIBILITY aclError aclmdlBundleUnloadModelImplV2(uint32_t bundleId, uint32_t modelId);

ACL_FUNC_VISIBILITY aclError aclmdlLoadFromMemImplV2(const void *model,  size_t modelSize, uint32_t *modelId);

ACL_FUNC_VISIBILITY aclError aclmdlLoadFromFileWithMemImplV2(const char *modelPath,
                                                             uint32_t *modelId, void *workPtr, size_t workSize,
                                                             void *weightPtr, size_t weightSize);

ACL_FUNC_VISIBILITY aclError aclmdlLoadFromMemWithMemImplV2(const void *model, size_t modelSize,
                                                            uint32_t *modelId, void *workPtr, size_t workSize,
                                                            void *weightPtr, size_t weightSize);

ACL_FUNC_VISIBILITY aclError aclmdlLoadFromFileWithQImplV2(const char *modelPath, uint32_t *modelId, const uint32_t *inputQ,
                                                           size_t inputQNum, const uint32_t *outputQ, size_t outputQNum);

ACL_FUNC_VISIBILITY aclError aclmdlLoadFromMemWithQImplV2(const void *model, size_t modelSize, uint32_t *modelId,
                                                          const uint32_t *inputQ, size_t inputQNum,
                                                          const uint32_t *outputQ, size_t outputQNum);

ACL_FUNC_VISIBILITY aclError aclmdlExecuteImplV2(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output);

ACL_FUNC_VISIBILITY aclError aclmdlExecuteV2ImplV2(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output,
                                                   aclrtStream stream, const aclmdlExecConfigHandle *handle);

ACL_FUNC_VISIBILITY  aclError aclmdlExecuteAsyncV2ImplV2(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output,
                                                         aclrtStream stream, const aclmdlExecConfigHandle *handle);

ACL_FUNC_VISIBILITY aclError aclmdlExecuteAsyncImplV2(uint32_t modelId, const aclmdlDataset *input,
                                                      aclmdlDataset *output, aclrtStream stream);

ACL_FUNC_VISIBILITY aclError aclmdlUnloadImplV2(uint32_t modelId);

ACL_FUNC_VISIBILITY aclError aclmdlQuerySizeImplV2(const char *fileName, size_t *workSize, size_t *weightSize);

ACL_FUNC_VISIBILITY aclError aclmdlQueryExeOMDescImplV2(const char *fileName, aclmdlExeOMDesc *mdlPartitionSize);

ACL_FUNC_VISIBILITY aclError aclmdlQuerySizeFromMemImplV2(const void *model, size_t modelSize, size_t *workSize,
                                                          size_t *weightSize);

ACL_FUNC_VISIBILITY aclError aclmdlSetDynamicBatchSizeImplV2(uint32_t modelId, aclmdlDataset *dataset, size_t index,
                                                             uint64_t batchSize);

ACL_FUNC_VISIBILITY aclError aclmdlSetDynamicHWSizeImplV2(uint32_t modelId, aclmdlDataset *dataset, size_t index,
                                                          uint64_t height, uint64_t width);

ACL_FUNC_VISIBILITY aclError aclmdlSetInputDynamicDimsImplV2(uint32_t modelId, aclmdlDataset *dataset, size_t index,
                                                             const aclmdlIODims *dims);

ACL_FUNC_VISIBILITY aclError aclmdlGetInputDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims);

ACL_FUNC_VISIBILITY aclError aclmdlGetInputDimsV2ImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims);

ACL_FUNC_VISIBILITY aclError aclmdlGetInputDimsRangeImplV2(const aclmdlDesc *modelDesc, size_t index,
                                                           aclmdlIODimsRange *dimsRange);

ACL_FUNC_VISIBILITY aclError aclmdlGetOutputDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims);

ACL_FUNC_VISIBILITY aclError aclmdlGetCurOutputDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims);

ACL_FUNC_VISIBILITY const char *aclmdlGetOpAttrImplV2(aclmdlDesc *modelDesc, const char *opName, const char *attr);

ACL_FUNC_VISIBILITY const char *aclmdlGetInputNameByIndexImplV2(const aclmdlDesc *modelDesc, size_t index);

ACL_FUNC_VISIBILITY const char *aclmdlGetOutputNameByIndexImplV2(const aclmdlDesc *modelDesc, size_t index);

ACL_FUNC_VISIBILITY aclFormat aclmdlGetInputFormatImplV2(const aclmdlDesc *modelDesc, size_t index);

ACL_FUNC_VISIBILITY aclFormat aclmdlGetOutputFormatImplV2(const aclmdlDesc *modelDesc, size_t index);

ACL_FUNC_VISIBILITY aclDataType aclmdlGetInputDataTypeImplV2(const aclmdlDesc *modelDesc, size_t index);

ACL_FUNC_VISIBILITY aclDataType aclmdlGetOutputDataTypeImplV2(const aclmdlDesc *modelDesc, size_t index);

ACL_FUNC_VISIBILITY aclError aclmdlGetInputIndexByNameImplV2(const aclmdlDesc *modelDesc, const char *name, size_t *index);

ACL_FUNC_VISIBILITY aclError aclmdlGetOutputIndexByNameImplV2(const aclmdlDesc *modelDesc, const char *name, size_t *index);

ACL_FUNC_VISIBILITY aclError aclmdlGetDynamicBatchImplV2(const aclmdlDesc *modelDesc, aclmdlBatch *batch);

ACL_FUNC_VISIBILITY aclError aclmdlGetDynamicHWImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlHW *hw);

ACL_FUNC_VISIBILITY aclError aclmdlGetInputDynamicGearCountImplV2(const aclmdlDesc *modelDesc, size_t index,
                                                                  size_t *gearCount);

ACL_FUNC_VISIBILITY aclError aclmdlGetInputDynamicDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims,
                                                             size_t gearCount);

ACL_FUNC_VISIBILITY aclmdlAIPP *aclmdlCreateAIPPImplV2(uint64_t batchSize);

ACL_FUNC_VISIBILITY aclError aclmdlDestroyAIPPImplV2(const aclmdlAIPP *aippParmsSet);

ACL_FUNC_VISIBILITY aclError aclmdlGetAippDataSizeImplV2(uint64_t batchSize, size_t *size);

ACL_FUNC_VISIBILITY aclError aclmdlSetAIPPInputFormatImplV2(aclmdlAIPP *aippParmsSet, aclAippInputFormat inputFormat);

ACL_FUNC_VISIBILITY aclError aclmdlSetAIPPCscParamsImplV2(aclmdlAIPP *aippParmsSet, int8_t cscSwitch,
                                                          int16_t cscMatrixR0C0, int16_t cscMatrixR0C1, int16_t cscMatrixR0C2,
                                                          int16_t cscMatrixR1C0, int16_t cscMatrixR1C1, int16_t cscMatrixR1C2,
                                                          int16_t cscMatrixR2C0, int16_t cscMatrixR2C1, int16_t cscMatrixR2C2,
                                                          uint8_t cscOutputBiasR0, uint8_t cscOutputBiasR1,
                                                          uint8_t cscOutputBiasR2, uint8_t cscInputBiasR0,
                                                          uint8_t cscInputBiasR1, uint8_t cscInputBiasR2);

ACL_FUNC_VISIBILITY aclError aclmdlSetAIPPRbuvSwapSwitchImplV2(aclmdlAIPP *aippParmsSet, int8_t rbuvSwapSwitch);

ACL_FUNC_VISIBILITY aclError aclmdlSetAIPPAxSwapSwitchImplV2(aclmdlAIPP *aippParmsSet, int8_t axSwapSwitch);

ACL_FUNC_VISIBILITY aclError aclmdlSetAIPPSrcImageSizeImplV2(aclmdlAIPP *aippParmsSet, int32_t srcImageSizeW,
                                                             int32_t srcImageSizeH);

ACL_FUNC_VISIBILITY aclError aclmdlSetAIPPScfParamsImplV2(aclmdlAIPP *aippParmsSet,
                                                          int8_t scfSwitch,
                                                          int32_t scfInputSizeW,
                                                          int32_t scfInputSizeH,
                                                          int32_t scfOutputSizeW,
                                                          int32_t scfOutputSizeH,
                                                          uint64_t batchIndex);

ACL_FUNC_VISIBILITY aclError aclmdlSetAIPPCropParamsImplV2(aclmdlAIPP *aippParmsSet,
                                                           int8_t cropSwitch,
                                                           int32_t cropStartPosW,
                                                           int32_t cropStartPosH,
                                                           int32_t cropSizeW,
                                                           int32_t cropSizeH,
                                                           uint64_t batchIndex);

ACL_FUNC_VISIBILITY aclError aclmdlSetAIPPPaddingParamsImplV2(aclmdlAIPP *aippParmsSet, int8_t paddingSwitch,
                                                              int32_t paddingSizeTop, int32_t paddingSizeBottom,
                                                              int32_t paddingSizeLeft, int32_t paddingSizeRight,
                                                              uint64_t batchIndex);

ACL_FUNC_VISIBILITY aclError aclmdlSetAIPPDtcPixelMeanImplV2(aclmdlAIPP *aippParmsSet,
                                                             int16_t dtcPixelMeanChn0,
                                                             int16_t dtcPixelMeanChn1,
                                                             int16_t dtcPixelMeanChn2,
                                                             int16_t dtcPixelMeanChn3,
                                                             uint64_t batchIndex);

ACL_FUNC_VISIBILITY aclError aclmdlSetAIPPDtcPixelMinImplV2(aclmdlAIPP *aippParmsSet,
                                                            float dtcPixelMinChn0,
                                                            float dtcPixelMinChn1,
                                                            float dtcPixelMinChn2,
                                                            float dtcPixelMinChn3,
                                                            uint64_t batchIndex);

ACL_FUNC_VISIBILITY aclError aclmdlSetAIPPPixelVarReciImplV2(aclmdlAIPP *aippParmsSet,
                                                             float dtcPixelVarReciChn0,
                                                             float dtcPixelVarReciChn1,
                                                             float dtcPixelVarReciChn2,
                                                             float dtcPixelVarReciChn3,
                                                             uint64_t batchIndex);

ACL_FUNC_VISIBILITY aclError aclmdlSetInputAIPPImplV2(uint32_t modelId,
                                                      aclmdlDataset *dataset,
                                                      size_t index,
                                                      const aclmdlAIPP *aippParmsSet);

ACL_FUNC_VISIBILITY aclError aclmdlSetAIPPByInputIndexImplV2(uint32_t modelId,
                                                             aclmdlDataset *dataset,
                                                             size_t index,
                                                             const aclmdlAIPP *aippParmsSet);

ACL_FUNC_VISIBILITY aclError aclmdlGetAippTypeImplV2(uint32_t modelId,
                                                     size_t index,
                                                     aclmdlInputAippType *type,
                                                     size_t *dynamicAttachedDataIndex);

ACL_FUNC_VISIBILITY aclError aclmdlGetFirstAippInfoImplV2(uint32_t modelId, size_t index, aclAippInfo *aippInfo);

ACL_FUNC_VISIBILITY aclError aclmdlCreateAndGetOpDescImplV2(uint32_t deviceId, uint32_t streamId,
    uint32_t taskId, char *opName, size_t opNameLen, aclTensorDesc **inputDesc, size_t *numInputs,
    aclTensorDesc **outputDesc, size_t *numOutputs);

ACL_FUNC_VISIBILITY aclError aclmdlInitDumpImplV2();

ACL_FUNC_VISIBILITY aclError aclmdlSetDumpImplV2(const char *dumpCfgPath);

ACL_FUNC_VISIBILITY aclError aclmdlFinalizeDumpImplV2();

ACL_FUNC_VISIBILITY aclError aclmdlLoadWithConfigImplV2(const aclmdlConfigHandle *handle, uint32_t *modelId);

ACL_FUNC_VISIBILITY aclError aclmdlSetExternalWeightAddressImplV2(aclmdlConfigHandle *handle, const char *weightFileName, void *devPtr, size_t size);

ACL_FUNC_VISIBILITY aclmdlConfigHandle *aclmdlCreateConfigHandleImplV2();

ACL_FUNC_VISIBILITY aclError aclmdlDestroyConfigHandleImplV2(aclmdlConfigHandle *handle);

ACL_FUNC_VISIBILITY aclError aclmdlSetConfigOptImplV2(aclmdlConfigHandle *handle, aclmdlConfigAttr attr,
    const void *attrValue, size_t valueSize);

ACL_FUNC_VISIBILITY aclError aclmdlSetExecConfigOptImplV2(aclmdlExecConfigHandle *handle, aclmdlExecConfigAttr attr,
                                                          const void *attrValue, size_t valueSize);

ACL_FUNC_VISIBILITY const char *aclmdlGetTensorRealNameImplV2(const aclmdlDesc *modelDesc, const char *name);

ACL_FUNC_VISIBILITY aclError aclRecoverAllHcclTasksImplV2(int32_t deviceId);

ACL_FUNC_VISIBILITY aclTensorDesc *aclCreateTensorDescImplV2(aclDataType dataType,
                                                             int numDims,
                                                             const int64_t *dims,
                                                             aclFormat format);

ACL_FUNC_VISIBILITY void aclDestroyTensorDescImplV2(const aclTensorDesc *desc);

ACL_FUNC_VISIBILITY aclError aclSetTensorShapeRangeImplV2(aclTensorDesc* desc,
                                                          size_t dimsCount,
                                                          int64_t dimsRange[][ACL_TENSOR_SHAPE_RANGE_NUM]);

ACL_FUNC_VISIBILITY aclError aclSetTensorValueRangeImplV2(aclTensorDesc* desc,
                                                          size_t valueCount,
                                                          int64_t valueRange[][ACL_TENSOR_VALUE_RANGE_NUM]);

ACL_FUNC_VISIBILITY aclDataType aclGetTensorDescTypeImplV2(const aclTensorDesc *desc);

ACL_FUNC_VISIBILITY aclFormat aclGetTensorDescFormatImplV2(const aclTensorDesc *desc);

ACL_FUNC_VISIBILITY size_t aclGetTensorDescSizeImplV2(const aclTensorDesc *desc);

ACL_FUNC_VISIBILITY size_t aclGetTensorDescElementCountImplV2(const aclTensorDesc *desc);

ACL_FUNC_VISIBILITY size_t aclGetTensorDescNumDimsImplV2(const aclTensorDesc *desc);

ACL_FUNC_VISIBILITY int64_t aclGetTensorDescDimImplV2(const aclTensorDesc *desc, size_t index);

ACL_FUNC_VISIBILITY aclError aclGetTensorDescDimV2ImplV2(const aclTensorDesc *desc, size_t index, int64_t *dimSize);

ACL_FUNC_VISIBILITY aclError aclGetTensorDescDimRangeImplV2(const aclTensorDesc *desc,
                                                            size_t index,
                                                            size_t dimRangeNum,
                                                            int64_t *dimRange);

ACL_FUNC_VISIBILITY void aclSetTensorDescNameImplV2(aclTensorDesc *desc, const char *name);

ACL_FUNC_VISIBILITY const char *aclGetTensorDescNameImplV2(aclTensorDesc *desc);

ACL_FUNC_VISIBILITY aclError aclTransTensorDescFormatImplV2(const aclTensorDesc *srcDesc, aclFormat dstFormat,
                                                            aclTensorDesc **dstDesc);

ACL_FUNC_VISIBILITY aclError aclSetTensorStorageFormatImplV2(aclTensorDesc *desc, aclFormat format);

ACL_FUNC_VISIBILITY aclError aclSetTensorStorageShapeImplV2(aclTensorDesc *desc, int numDims, const int64_t *dims);

ACL_FUNC_VISIBILITY aclError aclSetTensorFormatImplV2(aclTensorDesc *desc, aclFormat format);

ACL_FUNC_VISIBILITY aclError aclSetTensorShapeImplV2(aclTensorDesc *desc, int numDims, const int64_t *dims);

ACL_FUNC_VISIBILITY aclError aclSetTensorOriginFormatImplV2(aclTensorDesc *desc, aclFormat format);

ACL_FUNC_VISIBILITY aclError aclSetTensorOriginShapeImplV2(aclTensorDesc *desc, int numDims, const int64_t *dims);

ACL_FUNC_VISIBILITY aclTensorDesc *aclGetTensorDescByIndexImplV2(aclTensorDesc *desc, size_t index);

ACL_FUNC_VISIBILITY void *aclGetTensorDescAddressImplV2(const aclTensorDesc *desc);

ACL_FUNC_VISIBILITY aclError aclSetTensorDynamicInputImplV2(aclTensorDesc *desc, const char *dynamicInputName);

ACL_FUNC_VISIBILITY aclError aclSetTensorConstImplV2(aclTensorDesc *desc, void *dataBuffer, size_t length);

ACL_FUNC_VISIBILITY aclError aclSetTensorPlaceMentImplV2(aclTensorDesc *desc, aclMemType memType);

#ifdef __cplusplus
}
#endif

#endif // ACL_MODEL_SRC_MODEL_ACL_MODEL_IMPL_V2_H_

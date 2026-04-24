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

aclmdlAIPP *aclmdlCreateAIPPImplOm2(uint64_t batchSize)
{
    (void)batchSize;
    return nullptr;
}

aclError aclmdlDestroyAIPPImplOm2(const aclmdlAIPP *aippParmsSet)
{
    (void)aippParmsSet;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetAippDataSizeImplOm2(uint64_t batchSize, size_t *size)
{
    (void)batchSize;
    (void)size;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPInputFormatImplOm2(aclmdlAIPP *aippParmsSet, aclAippInputFormat inputFormat)
{
    (void)aippParmsSet;
    (void)inputFormat;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPCscParamsImplOm2(aclmdlAIPP *aippParmsSet, int8_t cscSwitch,
                                      int16_t cscMatrixR0C0, int16_t cscMatrixR0C1, int16_t cscMatrixR0C2,
                                      int16_t cscMatrixR1C0, int16_t cscMatrixR1C1, int16_t cscMatrixR1C2,
                                      int16_t cscMatrixR2C0, int16_t cscMatrixR2C1, int16_t cscMatrixR2C2,
                                      uint8_t cscOutputBiasR0, uint8_t cscOutputBiasR1, uint8_t cscOutputBiasR2,
                                      uint8_t cscInputBiasR0, uint8_t cscInputBiasR1, uint8_t cscInputBiasR2)
{
    (void)aippParmsSet;
    (void)cscSwitch;
    (void)cscMatrixR0C0;
    (void)cscMatrixR0C1;
    (void)cscMatrixR0C2;
    (void)cscMatrixR1C0;
    (void)cscMatrixR1C1;
    (void)cscMatrixR1C2;
    (void)cscMatrixR2C0;
    (void)cscMatrixR2C1;
    (void)cscMatrixR2C2;
    (void)cscOutputBiasR0;
    (void)cscOutputBiasR1;
    (void)cscOutputBiasR2;
    (void)cscInputBiasR0;
    (void)cscInputBiasR1;
    (void)cscInputBiasR2;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPRbuvSwapSwitchImplOm2(aclmdlAIPP *aippParmsSet, int8_t rbuvSwapSwitch)
{
    (void)aippParmsSet;
    (void)rbuvSwapSwitch;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPAxSwapSwitchImplOm2(aclmdlAIPP *aippParmsSet, int8_t axSwapSwitch)
{
    (void)aippParmsSet;
    (void)axSwapSwitch;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPSrcImageSizeImplOm2(aclmdlAIPP *aippParmsSet, int32_t srcImageSizeW, int32_t srcImageSizeH)
{
    (void)aippParmsSet;
    (void)srcImageSizeW;
    (void)srcImageSizeH;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPScfParamsImplOm2(aclmdlAIPP *aippParmsSet, int8_t scfSwitch,
                                      int32_t scfInputSizeW, int32_t scfInputSizeH,
                                      int32_t scfOutputSizeW, int32_t scfOutputSizeH,
                                      uint64_t batchIndex)
{
    (void)aippParmsSet;
    (void)scfSwitch;
    (void)scfInputSizeW;
    (void)scfInputSizeH;
    (void)scfOutputSizeW;
    (void)scfOutputSizeH;
    (void)batchIndex;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPCropParamsImplOm2(aclmdlAIPP *aippParmsSet, int8_t cropSwitch,
                                       int32_t cropStartPosW, int32_t cropStartPosH,
                                       int32_t cropSizeW, int32_t cropSizeH,
                                       uint64_t batchIndex)
{
    (void)aippParmsSet;
    (void)cropSwitch;
    (void)cropStartPosW;
    (void)cropStartPosH;
    (void)cropSizeW;
    (void)cropSizeH;
    (void)batchIndex;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPPaddingParamsImplOm2(aclmdlAIPP *aippParmsSet, int8_t paddingSwitch,
                                          int32_t paddingSizeTop, int32_t paddingSizeBottom,
                                          int32_t paddingSizeLeft, int32_t paddingSizeRight,
                                          uint64_t batchIndex)
{
    (void)aippParmsSet;
    (void)paddingSwitch;
    (void)paddingSizeTop;
    (void)paddingSizeBottom;
    (void)paddingSizeLeft;
    (void)paddingSizeRight;
    (void)batchIndex;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPDtcPixelMeanImplOm2(aclmdlAIPP *aippParmsSet,
                                         int16_t dtcPixelMeanChn0,
                                         int16_t dtcPixelMeanChn1,
                                         int16_t dtcPixelMeanChn2,
                                         int16_t dtcPixelMeanChn3,
                                         uint64_t batchIndex)
{
    (void)aippParmsSet;
    (void)dtcPixelMeanChn0;
    (void)dtcPixelMeanChn1;
    (void)dtcPixelMeanChn2;
    (void)dtcPixelMeanChn3;
    (void)batchIndex;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPDtcPixelMinImplOm2(aclmdlAIPP *aippParmsSet,
                                        float dtcPixelMinChn0,
                                        float dtcPixelMinChn1,
                                        float dtcPixelMinChn2,
                                        float dtcPixelMinChn3,
                                        uint64_t batchIndex)
{
    (void)aippParmsSet;
    (void)dtcPixelMinChn0;
    (void)dtcPixelMinChn1;
    (void)dtcPixelMinChn2;
    (void)dtcPixelMinChn3;
    (void)batchIndex;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPPixelVarReciImplOm2(aclmdlAIPP *aippParmsSet,
                                         float dtcPixelVarReciChn0,
                                         float dtcPixelVarReciChn1,
                                         float dtcPixelVarReciChn2,
                                         float dtcPixelVarReciChn3,
                                         uint64_t batchIndex)
{
    (void)aippParmsSet;
    (void)dtcPixelVarReciChn0;
    (void)dtcPixelVarReciChn1;
    (void)dtcPixelVarReciChn2;
    (void)dtcPixelVarReciChn3;
    (void)batchIndex;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetInputAIPPImplOm2(uint32_t modelId,
                                  aclmdlDataset *dataset,
                                  size_t index,
                                  const aclmdlAIPP *aippParmsSet)
{
    (void)modelId;
    (void)dataset;
    (void)index;
    (void)aippParmsSet;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetAippTypeImplOm2(uint32_t modelId,
                                 size_t index,
                                 aclmdlInputAippType *type,
                                 size_t *dynamicAttachedDataIndex)
{
    (void)modelId;
    (void)index;
    (void)type;
    (void)dynamicAttachedDataIndex;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPByInputIndexImplOm2(uint32_t modelId,
                                         aclmdlDataset *dataset,
                                         size_t index,
                                         const aclmdlAIPP *aippParmsSet)
{
    (void)modelId;
    (void)dataset;
    (void)index;
    (void)aippParmsSet;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetFirstAippInfoImplOm2(uint32_t modelId, size_t index, aclAippInfo *aippInfo)
{
    (void)modelId;
    (void)index;
    (void)aippInfo;
    return ACL_ERROR_API_NOT_SUPPORT;
}

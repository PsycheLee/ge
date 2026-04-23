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

aclmdlAIPP *aclmdlCreateAIPPImplV2(uint64_t batchSize)
{
    return nullptr;
}

aclError aclmdlDestroyAIPPImplV2(const aclmdlAIPP *aippParmsSet)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetAippDataSizeImplV2(uint64_t batchSize, size_t *size)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPInputFormatImplV2(aclmdlAIPP *aippParmsSet, aclAippInputFormat inputFormat)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPCscParamsImplV2(aclmdlAIPP *aippParmsSet, int8_t cscSwitch,
                                      int16_t cscMatrixR0C0, int16_t cscMatrixR0C1, int16_t cscMatrixR0C2,
                                      int16_t cscMatrixR1C0, int16_t cscMatrixR1C1, int16_t cscMatrixR1C2,
                                      int16_t cscMatrixR2C0, int16_t cscMatrixR2C1, int16_t cscMatrixR2C2,
                                      uint8_t cscOutputBiasR0, uint8_t cscOutputBiasR1, uint8_t cscOutputBiasR2,
                                      uint8_t cscInputBiasR0, uint8_t cscInputBiasR1, uint8_t cscInputBiasR2)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPRbuvSwapSwitchImplV2(aclmdlAIPP *aippParmsSet, int8_t rbuvSwapSwitch)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPAxSwapSwitchImplV2(aclmdlAIPP *aippParmsSet, int8_t axSwapSwitch)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPSrcImageSizeImplV2(aclmdlAIPP *aippParmsSet, int32_t srcImageSizeW, int32_t srcImageSizeH)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPScfParamsImplV2(aclmdlAIPP *aippParmsSet, int8_t scfSwitch,
                                      int32_t scfInputSizeW, int32_t scfInputSizeH,
                                      int32_t scfOutputSizeW, int32_t scfOutputSizeH,
                                      uint64_t batchIndex)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPCropParamsImplV2(aclmdlAIPP *aippParmsSet, int8_t cropSwitch,
                                       int32_t cropStartPosW, int32_t cropStartPosH,
                                       int32_t cropSizeW, int32_t cropSizeH,
                                       uint64_t batchIndex)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPPaddingParamsImplV2(aclmdlAIPP *aippParmsSet, int8_t paddingSwitch,
                                          int32_t paddingSizeTop, int32_t paddingSizeBottom,
                                          int32_t paddingSizeLeft, int32_t paddingSizeRight,
                                          uint64_t batchIndex)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPDtcPixelMeanImplV2(aclmdlAIPP *aippParmsSet,
                                         int16_t dtcPixelMeanChn0,
                                         int16_t dtcPixelMeanChn1,
                                         int16_t dtcPixelMeanChn2,
                                         int16_t dtcPixelMeanChn3,
                                         uint64_t batchIndex)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPDtcPixelMinImplV2(aclmdlAIPP *aippParmsSet,
                                        float dtcPixelMinChn0,
                                        float dtcPixelMinChn1,
                                        float dtcPixelMinChn2,
                                        float dtcPixelMinChn3,
                                        uint64_t batchIndex)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPPixelVarReciImplV2(aclmdlAIPP *aippParmsSet,
                                         float dtcPixelVarReciChn0,
                                         float dtcPixelVarReciChn1,
                                         float dtcPixelVarReciChn2,
                                         float dtcPixelVarReciChn3,
                                         uint64_t batchIndex)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetInputAIPPImplV2(uint32_t modelId,
                                  aclmdlDataset *dataset,
                                  size_t index,
                                  const aclmdlAIPP *aippParmsSet)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetAippTypeImplV2(uint32_t modelId,
                                 size_t index,
                                 aclmdlInputAippType *type,
                                 size_t *dynamicAttachedDataIndex)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPByInputIndexImplV2(uint32_t modelId,
                                         aclmdlDataset *dataset,
                                         size_t index,
                                         const aclmdlAIPP *aippParmsSet)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetFirstAippInfoImplV2(uint32_t modelId, size_t index, aclAippInfo *aippInfo)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

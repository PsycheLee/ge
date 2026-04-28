/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "model_common.h"

#include <cstdio>
#include <cstring>
#include <vector>
#include "common/log_inner.h"
#include "error_codes_inner.h"
#include "acl_resource_manager_v2.h"
#include "model_desc_internal.h"
#include "framework/common/types.h"

namespace {
constexpr size_t OM2_MAGIC_SIZE = 4U;
constexpr char OM2_MAGIC[OM2_MAGIC_SIZE] = {'O', 'M', '2', '\0'};
constexpr size_t DYNAMIC_BATCH_SIZE = 1U;
constexpr size_t DYNAMIC_HW_SIZE = 2U;
} // namespace

namespace acl {
// Parse batch info helper (inline implementation)
static aclError ParseBatchInfoInline(aclmdlDesc * const modelDesc, const int32_t dynamicType,
                                     const std::vector<std::vector<int64_t>> &batchInfo)
{
    const uint32_t modelId = modelDesc->modelId;
    if (dynamicType == static_cast<int32_t>(ge::DYNAMIC_DIMS)) {
        // dynamic dims, size can be [1, 4]
        const size_t dimCount = batchInfo[0U].size();
        for (size_t i = 0U; i < batchInfo.size(); ++i) {
            if (batchInfo[i].size() != dimCount) {
                ACL_LOG_INNER_ERROR("[Check][Size]Get dynamic model info invalid, model id[%u], one dim count is %zu "
                    "while another is %zu", modelId, dimCount, batchInfo[i].size());
                modelDesc->dynamicDims.clear();
                return ACL_ERROR_GE_FAILURE;
            }
            std::vector<uint64_t> oneDims;
            for (size_t j = 0U; j < dimCount; ++j) {
                oneDims.push_back(static_cast<uint64_t>(batchInfo[i][j]));
            }
            modelDesc->dynamicDims.push_back(oneDims);
        }
    } else if (batchInfo[0U].size() == DYNAMIC_BATCH_SIZE) {
        // dynamic batch, size is 1
        for (size_t i = 0U; i < batchInfo.size(); ++i) {
            if (batchInfo[i].size() != DYNAMIC_BATCH_SIZE) {
                ACL_LOG_INNER_ERROR("[Check][Size]get dynamic model info invalid, model id[%u]", modelId);
                modelDesc->dynamicBatch.clear();
                return ACL_ERROR_GE_FAILURE;
            }
            modelDesc->dynamicBatch.push_back(static_cast<uint64_t>(batchInfo[i][0U]));
        }
    } else if (batchInfo[0U].size() == DYNAMIC_HW_SIZE) {
        // dynamic hw, size is 2
        for (size_t i = 0U; i < batchInfo.size(); ++i) {
            if (batchInfo[i].size() != DYNAMIC_HW_SIZE) {
                ACL_LOG_INNER_ERROR("[Check][Size]get dynamic model info invalid, model id[%u]", modelId);
                modelDesc->dynamicHW.clear();
                return ACL_ERROR_GE_FAILURE;
            }
            modelDesc->dynamicHW.push_back({static_cast<uint64_t>(batchInfo[i][0U]),
                                            static_cast<uint64_t>(batchInfo[i][1U])});
        }
    } else {
        ACL_LOG_INNER_ERROR("[Get][DynamicModel]get dynamic model info invalid, model id[%u]", modelId);
        return ACL_ERROR_GE_FAILURE;
    }
    return ACL_SUCCESS;
}
} // namespace acl

aclError IsOm2ModelByPath(const char *modelPath, bool *isOm2)
{
    if (modelPath == nullptr || isOm2 == nullptr) {
        ACL_LOG_ERROR("[Check][Param] Invalid param, modelPath or isOm2 is nullptr.");
        return ACL_ERROR_INVALID_PARAM;
    }

    // Open file and read magic header
    FILE *fp = fopen(modelPath, "rb");
    if (fp == nullptr) {
        ACL_LOG_ERROR("[Open][File] Failed to open model file: %s", modelPath);
        return ACL_ERROR_READ_MODEL_FAILURE;
    }

    // Read first 4 bytes to check magic
    char magic[OM2_MAGIC_SIZE] = {0};
    size_t readSize = fread(magic, 1, OM2_MAGIC_SIZE, fp);
    (void)fclose(fp);

    if (readSize != OM2_MAGIC_SIZE) {
        ACL_LOG_ERROR("[Read][File] Failed to read model file magic, readSize=%zu", readSize);
        return ACL_ERROR_READ_MODEL_FAILURE;
    }

    // Check if magic is "OM2\0"
    *isOm2 = (std::memcmp(magic, OM2_MAGIC, OM2_MAGIC_SIZE) == 0);
    return ACL_SUCCESS;
}

aclError IsOm2ModelByData(const void *modelData, size_t modelSize, bool *isOm2)
{
    if (modelData == nullptr || isOm2 == nullptr) {
        ACL_LOG_ERROR("[Check][Param] Invalid param, modelData or isOm2 is nullptr.");
        return ACL_ERROR_INVALID_PARAM;
    }

    if (modelSize < OM2_MAGIC_SIZE) {
        ACL_LOG_ERROR("[Check][Param] Invalid model size: %zu, must be at least %zu bytes.",
                      modelSize, OM2_MAGIC_SIZE);
        return ACL_ERROR_INVALID_PARAM;
    }

    // Check if first 4 bytes match "OM2\0"
    *isOm2 = (std::memcmp(modelData, OM2_MAGIC, OM2_MAGIC_SIZE) == 0);
    return ACL_SUCCESS;
}

bool IsOm2ModelById(uint32_t modelId)
{
    // Query from AclResourceManagerV2
    auto &resourceManagerV2 = acl::AclResourceManagerV2::GetInstance();
    return resourceManagerV2.IsOm2ModelById(modelId);
}

bool IsOm2BundleById(uint32_t bundleId)
{
    // Query from AclResourceManagerV2
    auto &resourceManagerV2 = acl::AclResourceManagerV2::GetInstance();
    return resourceManagerV2.IsOm2BundleById(bundleId);
}

aclError FillModelDescFromTensorDescs(aclmdlDesc *modelDesc,
                                      const std::vector<ge::TensorDesc> &inputDesc,
                                      const std::vector<ge::TensorDesc> &outputDesc,
                                      const std::vector<ge::TensorDesc> &inputDescV2,
                                      const std::vector<ge::TensorDesc> &outputDescV2)
{
    // Check size consistency
    if ((inputDescV2.size() < inputDesc.size()) || (outputDescV2.size() < outputDesc.size())) {
        ACL_LOG_CALL_ERROR("[Get][ModelDescInfo]description v2 size less than description v1 size");
        return ACL_ERROR_FAILURE;
    }

    // Fill input descriptions
    for (size_t i = 0U; i < inputDesc.size(); ++i) {
        ge::AscendString inputName;
        aclmdlTensorDesc tensorDesc;
        tensorDesc.size = static_cast<size_t>(inputDesc[i].GetSize());
        const ge::graphStatus retStatus = inputDesc[i].GetName(inputName);
        if (retStatus != ge::GRAPH_SUCCESS) {
            ACL_LOG_CALL_ERROR("[Get][TensorName]the %zu input tensor GetName failed.", i);
            return ACL_GET_ERRCODE_GE(static_cast<int32_t>(retStatus));
        }
        std::string inputStr;
        if (inputName.GetString() != nullptr) {
            inputStr = std::string(inputName.GetString());
        }
        tensorDesc.name = inputStr;
        tensorDesc.format = static_cast<aclFormat>(inputDesc[i].GetFormat());
        tensorDesc.dataType = static_cast<aclDataType>(inputDesc[i].GetDataType());
        const ge::Shape shape = inputDesc[i].GetShape();
        tensorDesc.dims = shape.GetDims();
        const ge::Shape shapeV2 = inputDescV2[i].GetShape();
        tensorDesc.dimsV2 = shapeV2.GetDims();
        (void)inputDesc[i].GetShapeRange(tensorDesc.shapeRanges);
        modelDesc->inputDesc.push_back(tensorDesc);
    }

    // Fill output descriptions
    for (size_t i = 0U; i < outputDesc.size(); ++i) {
        ge::AscendString outputName;
        aclmdlTensorDesc tensorDesc;
        tensorDesc.size = static_cast<size_t>(outputDesc[i].GetSize());
        const ge::graphStatus retStatus = outputDesc[i].GetName(outputName);
        if (retStatus != ge::GRAPH_SUCCESS) {
            ACL_LOG_CALL_ERROR("[Get][TensorName]the %zu output tensor GetName failed.", i);
            return ACL_GET_ERRCODE_GE(static_cast<int32_t>(retStatus));
        }
        std::string outputStr;
        if (outputName.GetString() != nullptr) {
            outputStr = std::string(outputName.GetString());
        }
        tensorDesc.name = outputStr;
        tensorDesc.format = static_cast<aclFormat>(outputDesc[i].GetFormat());
        tensorDesc.dataType = static_cast<aclDataType>(outputDesc[i].GetDataType());
        const ge::Shape shape = outputDesc[i].GetShape();
        tensorDesc.dims = shape.GetDims();
        const ge::Shape shapeV2 = outputDescV2[i].GetShape();
        tensorDesc.dimsV2 = shapeV2.GetDims();
        (void)outputDesc[i].GetShapeRange(tensorDesc.shapeRanges);
        modelDesc->outputDesc.push_back(tensorDesc);
    }

    return ACL_SUCCESS;
}

aclError GetDynamicTensorInfoHelp(aclmdlDesc *const modelDesc, const int32_t dynamicType,
                                  const std::vector<std::vector<int64_t>> &batchInfo)
{
    if (batchInfo.empty()) {
        ACL_LOG_INFO("model is not dynamic, batchInfo is empty, modelId[%u]", modelDesc->modelId);
        return ACL_SUCCESS;
    }

    ACL_LOG_INFO("model is dynamic, modelId[%u]", modelDesc->modelId);
    const aclError retVal = acl::ParseBatchInfoInline(modelDesc, dynamicType, batchInfo);
    if (retVal != ACL_SUCCESS) {
        ACL_LOG_INNER_ERROR("[Parse][BatchInfo]get model dynamic info failed, result[%d], model id[%u]",
            retVal, modelDesc->modelId);
        return retVal;
    }

    return ACL_SUCCESS;
}

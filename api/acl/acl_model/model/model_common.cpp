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

#include "common/log_inner.h"
#include "error_codes_inner.h"
#include "acl_resource_manager_v2.h"

namespace {
constexpr size_t OM2_MAGIC_SIZE = 4U;
constexpr char OM2_MAGIC[OM2_MAGIC_SIZE] = {'O', 'M', '2', '\0'};
} // namespace

aclError IsOm2ModelByPath(const char *modelPath, bool *isOm2)
{
    if (modelPath == nullptr || isOm2 == nullptr) {
        ACL_LOG_ERROR("[Check][Param] Invalid param, modelPath or isOm2 is nullptr.");
        return ACL_ERROR_PARAM_INVALID;
    }

    // Open file and read magic header
    FILE *fp = fopen(modelPath, "rb");
    if (fp == nullptr) {
        ACL_LOG_ERROR("[Open][File] Failed to open model file: %s", modelPath);
        return ACL_ERROR_OPEN_FILE;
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
        return ACL_ERROR_PARAM_INVALID;
    }

    if (modelSize < OM2_MAGIC_SIZE) {
        ACL_LOG_ERROR("[Check][Param] Invalid model size: %zu, must be at least %zu bytes.",
                      modelSize, OM2_MAGIC_SIZE);
        return ACL_ERROR_PARAM_INVALID;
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

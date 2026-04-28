/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACL_MODEL_SRC_MODEL_MODEL_COMMON_H_
#define ACL_MODEL_SRC_MODEL_MODEL_COMMON_H_

#include <cstddef>
#include <cstdint>
#include "acl/acl_base.h"

/**
 * @brief Check if a model file is OM2 format by reading file path
 * @param modelPath Model file path
 * @param isOm2 Output parameter, true if OM2 format
 * @return ACL_SUCCESS on success, error code otherwise
 */
aclError IsOm2ModelByPath(const char *modelPath, bool *isOm2);

/**
 * @brief Check if model data is OM2 format by reading memory
 * @param modelData Model data pointer
 * @param modelSize Model data size
 * @param isOm2 Output parameter, true if OM2 format
 * @return ACL_SUCCESS on success, error code otherwise
 */
aclError IsOm2ModelByData(const void *modelData, size_t modelSize, bool *isOm2);

/**
 * @brief Check if a loaded model is OM2 format by model ID
 * @param modelId Model ID
 * @return true if OM2 format, false otherwise
 */
bool IsOm2ModelById(uint32_t modelId);

/**
 * @brief Check if a loaded bundle is OM2 format by bundle ID
 * @param bundleId Bundle ID
 * @return true if OM2 format, false otherwise
 */
bool IsOm2BundleById(uint32_t bundleId);

#endif // ACL_MODEL_SRC_MODEL_MODEL_COMMON_H_

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BASE_COMMON_TENSOR_SIZE_UTILS_TENSOR_SIZE_UTILS_H_
#define BASE_COMMON_TENSOR_SIZE_UTILS_TENSOR_SIZE_UTILS_H_

#include "graph/ge_error_codes.h"
#include "graph/ge_tensor.h"

namespace ge {

// SoC specification query key constants for padding
constexpr const char *kSocSpecModuleAICore = "AICoreSpec";
constexpr const char *kSocSpecKeyPaddingSize = "padding_size";

// Default alignment values
constexpr int64_t kDefaultPaddingSize = 32;
constexpr int64_t kDataMemAlignSize = 32;

/**
 * @brief Get the padding size for memory allocation.
 *
 * Queries SoC specification to get actual padding size.
 * Returns default value (32) if query fails.
 * Result is cached for subsequent calls.
 *
 * @return The padding size in bytes.
 */
int64_t GetPaddingSize();

/**
 * @brief Tensor memory size utilities that depend on runtime.
 */
class TensorSizeUtils {
 public:
  /**
   * @brief Calculate tensor memory size with alignment and padding.
   *
   * This function calls GetTensorSizeInBytes from graph_base,
   * then adds alignment and platform-specific padding.
   *
   * @param desc_temp Tensor descriptor
   * @param size_temp Output memory size in bytes (with alignment)
   * @return GRAPH_SUCCESS or GRAPH_FAILED
   */
  static graphStatus GetTensorMemorySizeInBytes(const GeTensorDesc &desc_temp, int64_t &size_temp);
};

}  // namespace ge

#endif  // BASE_COMMON_TENSOR_SIZE_UTILS_TENSOR_SIZE_UTILS_H_
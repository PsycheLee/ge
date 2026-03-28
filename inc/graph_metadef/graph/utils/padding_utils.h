/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INC_GRAPH_UTILS_PADDING_UTILS_H_
#define INC_GRAPH_UTILS_PADDING_UTILS_H_

#include <cstdint>

namespace ge {

// SoC specification query key constants
constexpr const char *kSocSpecModuleAICore = "AICoreSpec";
constexpr const char *kSocSpecKeyPaddingSize = "padding_size";

// Default alignment values
constexpr int64_t kDefaultPaddingSize = 32;
constexpr int64_t kDataMemAlignSize = 32;

/**
 * @brief Get the padding size for memory allocation.
 *
 * This function queries the SoC specification to get the actual padding size.
 * If the query fails, it returns the default padding size (32 bytes).
 * The result is cached for subsequent calls.
 *
 * @return The padding size in bytes.
 */
int64_t GetPaddingSize();

}  // namespace ge

#endif  // INC_GRAPH_UTILS_PADDING_UTILS_H_
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ATT_CACHE_UTILS_H_
#define ATT_CACHE_UTILS_H_

#include <string>
#include <cstdlib>

namespace att {
namespace cache {

/**
 * @brief 检查缓存是否启用
 * @return true表示缓存启用，false表示缓存禁用
 * @note 使用thread_local缓存结果，避免重复读取环境变量
 */
inline bool IsCacheEnabled() {
  static thread_local bool cached = false;
  static thread_local bool initialized = false;
  if (!initialized) {
    const char* disable_cache_str = std::getenv("AUTOFUSE_DFX_FLAGS");
    cached = !(disable_cache_str && std::string(disable_cache_str).find("--disable_cache=true") != std::string::npos);
    initialized = true;
  }
  return cached;
}

} // namespace cache
} // namespace att

#endif // ATT_CACHE_UTILS_H_

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "parse_context_cache_manager.h"

namespace optiling {
const std::string kEmptyCompileInfoJson = "{}";
ParseContextCacheManager &ParseContextCacheManager::Instance() {
  static ParseContextCacheManager parse_context_manager_instance;
  return parse_context_manager_instance;
}

ParseContextHolderPtr ParseContextCacheManager::GetParseContext(const std::string &compile_key) const {
  if (compile_key.empty() || (compile_key == kEmptyCompileInfoJson)) {
    return nullptr;
  }
  const std::lock_guard<std::mutex> lock_guard(parse_context_mutex_);
  const auto iter = this->compile_keys_to_parse_contexts_.find(compile_key);
  if (iter == this->compile_keys_to_parse_contexts_.end()) {
    return nullptr;
  }
  return iter->second;
}

void ParseContextCacheManager::AddParseContext(const std::string &compile_key,
                                               const ParseContextHolderPtr &parse_context) {
  if (compile_key.empty() || (compile_key == kEmptyCompileInfoJson)) {
    return;
  }
  const std::lock_guard<std::mutex> lock_guard(parse_context_mutex_);
  (void)this->compile_keys_to_parse_contexts_.emplace(compile_key, parse_context);
}
}  // namespace optiling

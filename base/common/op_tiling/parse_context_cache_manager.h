/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_COMMON_OP_TILING_PARSE_CONTEXT_CACHE_MANAGER_H_
#define GE_COMMON_OP_TILING_PARSE_CONTEXT_CACHE_MANAGER_H_

#include <string>
#include <mutex>
#include <memory>
#include <unordered_map>
#include "exe_graph/lowering/kernel_run_context_builder.h"

namespace optiling {
using ParseContextHolderPtr = std::shared_ptr<gert::KernelContextHolder>;
class ParseContextCacheManager {
 public:
  ParseContextCacheManager(const ParseContextCacheManager &) = delete;
  ParseContextCacheManager &operator=(const ParseContextCacheManager &)& = delete;
  static ParseContextCacheManager &Instance();

  ParseContextHolderPtr GetParseContext(const std::string &compile_key) const;
  void AddParseContext(const std::string &compile_key, const ParseContextHolderPtr &parse_context);

 private:
  ParseContextCacheManager() = default;
  ~ParseContextCacheManager() = default;
  mutable std::mutex parse_context_mutex_;
  std::unordered_map<std::string, ParseContextHolderPtr> compile_keys_to_parse_contexts_;
};
}  // namespace optiling
#endif  // GE_COMMON_OP_TILING_PARSE_CONTEXT_CACHE_MANAGER_H_

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "group_level_cache_gen.h"
#include "../../common/code_printer.h"

namespace att {
namespace cache {

ge::Status GroupLevelCacheGen::GenFixedSizeHashMapDef(ge::CodePrinter& code_printer) {
  // 生成FixedSizeHashMap模板类定义
  std::string hashmap_code = GenHashMapTemplate(0, 0, "VALUE_TYPE");
  code_printer.AddLine(hashmap_code);
  return ge::SUCCESS;
}

ge::Status GroupLevelCacheGen::GenGroupCacheTypes(ge::CodePrinter& code_printer,
                                                  size_t input_vars_size,
                                                  size_t cache_capacity) {
  // 生成常量定义
  GenConstantDefs(code_printer, input_vars_size);

  // 第二级：Group间缓存（使用TilingDataCopy）
  code_printer.AddLine("using GroupLevelCache = FixedSizeHashMap<kInputShapeSize, " +
                       std::to_string(cache_capacity) + ", TilingDataCopy>;");
  code_printer.AddLine("");

  return ge::SUCCESS;
}

ge::Status GroupLevelCacheGen::GenGroupCacheFunctions(ge::CodePrinter& code_printer,
                                                      const std::string& tiling_data_type_name) {
  (void)tiling_data_type_name;  // 未使用，保留参数以保持接口一致
  // 生成Group级缓存查找和保存函数
  // 使用全局缓存实例（在多线程环境下需要注意同步）

  // 生成缓存实例、IsCacheEnabled声明和缓存函数
  std::string cache_decl = R"(
// 第二级：Group间缓存（全局静态，用于跨Group复用）
static GroupLevelCache group_level_cache;
static bool group_cache_initialized = false;

// 查找Group级缓存
static inline bool FindGroupCache(const std::array<uint32_t, kInputShapeSize>& key, TilingDataCopy& cached_data) {
  if (!IsCacheEnabledForGroup()) {
    return false;
  }
  InitGroupCache();
  const TilingDataCopy* result = group_level_cache.Find(key);
  if (result != nullptr) {
    cached_data = *result;
    return true;
  }
  return false;
}

// 保存到Group级缓存
static inline bool SaveGroupCache(const std::array<uint32_t, kInputShapeSize>& key, const TilingDataCopy& data) {
  if (!IsCacheEnabledForGroup()) {
    return false;
  }
  InitGroupCache();
  return group_level_cache.Insert(key, data);
}

)";
  code_printer.AddLine(cache_decl);

  return ge::SUCCESS;
}

ge::Status GroupLevelCacheGen::GenCacheSwitchCode(ge::CodePrinter& code_printer) {
  // 缓存仅在编译时控制，运行时始终启用（如果生成了缓存代码）
  code_printer.AddLine(R"(
bool IsCacheEnabled() {
  return true;  // 缓存开关在编译时确定，运行时始终启用
}
)");
  return ge::SUCCESS;
}

} // namespace cache
} // namespace att

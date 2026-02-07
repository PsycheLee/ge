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
  // 第二级：Group间缓存函数（FindGroupCache/SaveGroupCache）
  code_printer.AddLine(R"(
bool FindGroupCache(std::array<uint32_t, kInputShapeSize>& input_shapes, )" + tiling_data_type_name + R"(& tiling_data, GroupLevelCache& cache) {
  const auto* result = cache.Find(input_shapes);
  if (result != nullptr) {
    GetTilingData(*result, tiling_data);
    OP_LOGD(OP_NAME, "Group level cache hit for this shape.");
    return true;
  }
  return false;
}

bool SaveGroupCache(std::array<uint32_t, kInputShapeSize>& input_shapes, TilingDataCopy& tiling_data_copy, GroupLevelCache& cache) {
  return cache.Insert(input_shapes, tiling_data_copy);
}
)");

  return ge::SUCCESS;
}

ge::Status GroupLevelCacheGen::GenCacheSwitchCode(ge::CodePrinter& code_printer) {
  // 生成缓存开关检查代码
  code_printer.AddLine(R"(
bool IsCacheEnabled() {
  const char* disable_cache_str = std::getenv("AUTOFUSE_DFX_FLAGS");
  if (disable_cache_str != nullptr && std::string(disable_cache_str).find("--disable_cache=true") != std::string::npos) {
    return false;
  }
  return true;  // 默认开启缓存
}
)");
  return ge::SUCCESS;
}

} // namespace cache
} // namespace att

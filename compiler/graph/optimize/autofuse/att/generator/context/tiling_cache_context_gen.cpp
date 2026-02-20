/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of software repository for the full text of the License.
 */

#include "tiling_cache_context_gen.h"

namespace att {
namespace context {

std::string TilingCacheContextGen::GenContextClass(size_t input_vars_size,
                                                   const std::string& tiling_data_type_name) {
  std::stringstream ss;

  ss << "/**\n";
  ss << " * @brief Tiling缓存上下文类\n";
  ss << " * 线程级别的缓存上下文，使用thread_local存储，无需线程ID\n";
  ss << " */\n";
  ss << "class TilingCacheContext {\n";
  ss << "private:\n";
  ss << "  // 第一级：算子级缓存（thread_local，使用unique_ptr避免栈溢出）\n";
  ss << "  static thread_local std::unique_ptr<OperatorLevelCache> operator_cache_;\n";
  ss << "  static thread_local bool initialized_;\n";
  ss << "  static thread_local bool cache_enabled_;\n";
  ss << "\n";
  ss << "  // 访问计数（用于LRU老化）\n";
  ss << "  static thread_local std::array<uint64_t, kOperatorCacheCapacity> access_counts_;\n";
  ss << "\n";
  ss << "public:\n";
  ss << GenIsCacheEnabled();
  ss << "\n";
  ss << GenGetOperatorCache();
  ss << "\n";
  ss << GenFindOperatorCache(tiling_data_type_name);
  ss << "\n";
  ss << GenSaveOperatorCache(tiling_data_type_name);
  ss << "\n";
  ss << GenClearOperatorCache();
  ss << "\n";
  ss << "private:\n";
  ss << GenHashFunction();
  ss << "};\n";
  ss << "\n";

  return ss.str();
}

std::string TilingCacheContextGen::GenThreadLocalDefinitions() {
  std::stringstream ss;

  ss << "// thread_local静态成员定义（生成的代码）\n";
  ss << "thread_local std::unique_ptr<OperatorLevelCache> TilingCacheContext::operator_cache_;\n";
  ss << "thread_local bool TilingCacheContext::initialized_ = false;\n";
  ss << "thread_local bool TilingCacheContext::cache_enabled_ = false;\n";
  ss << "thread_local std::array<uint64_t, kOperatorCacheCapacity> TilingCacheContext::access_counts_;\n";
  ss << "\n";

  return ss.str();
}

std::string TilingCacheContextGen::GenIsCacheEnabled() {
  std::stringstream ss;

  ss << "  // 检查缓存是否启用\n";
  ss << "  static bool IsCacheEnabled() {\n";
  ss << "    if (!cache_enabled_) {\n";
  ss << "      const char* autofuse_dfx_flags = std::getenv(\"AUTOFUSE_DFX_FLAGS\");\n";
  ss << "      cache_enabled_ = (autofuse_dfx_flags == nullptr) ||\n";
  ss << "                       (std::string(autofuse_dfx_flags).find(\"--disable_cache=true\") == std::string::npos);\n";
  ss << "    }\n";
  ss << "    return cache_enabled_;\n";
  ss << "  }\n";

  return ss.str();
}

std::string TilingCacheContextGen::GenGetOperatorCache() {
  std::stringstream ss;

  ss << "  // 获取算子级缓存实例\n";
  ss << "  static OperatorLevelCache& GetOperatorCache() {\n";
  ss << "    if (!initialized_) {\n";
  ss << "      initialized_ = true;\n";
  ss << "      operator_cache_ = std::make_unique<OperatorLevelCache>();\n";
  ss << "      // 初始化访问计数\n";
  ss << "      for (size_t i = 0; i < kOperatorCacheCapacity; ++i) {\n";
  ss << "        access_counts_[i] = 0;\n";
  ss << "      }\n";
  ss << "    }\n";
  ss << "    return *operator_cache_;\n";
  ss << "  }\n";

  return ss.str();
}

std::string TilingCacheContextGen::GenFindOperatorCache(const std::string& tiling_data_type_name) {
  std::stringstream ss;

  ss << "  // 查询算子级缓存（更新访问计数）\n";
  ss << "  static " << tiling_data_type_name << "* FindOperatorCache(const std::array<uint32_t, kInputShapeSize>& shape_key) {\n";
  ss << "    if (!IsCacheEnabled()) {\n";
  ss << "      return nullptr;  // 缓存关闭\n";
  ss << "    }\n";
  ss << "\n";
  ss << "    " << tiling_data_type_name << "* result = GetOperatorCache().Find(shape_key);\n";
  ss << "    if (result != nullptr) {\n";
  ss << "      // 更新访问计数\n";
  ss << "      size_t hash = Hash(shape_key);\n";
  ss << "      size_t index = hash % kOperatorCacheCapacity;\n";
  ss << "      access_counts_[index]++;\n";
  ss << "    }\n";
  ss << "    return result;\n";
  ss << "  }\n";

  return ss.str();
}

std::string TilingCacheContextGen::GenSaveOperatorCache(const std::string& tiling_data_type_name) {
  std::stringstream ss;

  ss << "  // 插入算子级缓存（带LRU老化）\n";
  ss << "  static bool SaveOperatorCache(const std::array<uint32_t, kInputShapeSize>& shape_key,\n";
  ss << "                                const " << tiling_data_type_name << "& tiling_data) {\n";
  ss << "    if (!IsCacheEnabled()) {\n";
  ss << "      return false;  // 缓存关闭\n";
  ss << "    }\n";
  ss << "\n";
  ss << "    auto& cache = GetOperatorCache();\n";
  ss << "\n";
  ss << "    // 1. 尝试直接插入\n";
  ss << "    if (cache.Insert(shape_key, tiling_data)) {\n";
  ss << "      return true;\n";
  ss << "    }\n";
  ss << "\n";
  ss << "    // 2. 缓存满，执行LRU老化\n";
  ss << "    if (cache.Size() >= kOperatorCacheCapacity) {\n";
  ss << "      // 找到访问计数最小的条目\n";
  ss << "      size_t min_index = 0;\n";
  ss << "      uint64_t min_count = access_counts_[0];\n";
  ss << "      for (size_t i = 1; i < kOperatorCacheCapacity; ++i) {\n";
  ss << "        if (access_counts_[i] < min_count) {\n";
  ss << "          min_index = i;\n";
  ss << "          min_count = access_counts_[i];\n";
  ss << "        }\n";
  ss << "      }\n";
  ss << "\n";
  ss << "      // 淘汰最少使用的条目（简化处理：清空后重新插入）\n";
  ss << "      cache.Clear();\n";
  ss << "      for (size_t i = 0; i < kOperatorCacheCapacity; ++i) {\n";
  ss << "        access_counts_[i] = 0;\n";
  ss << "      }\n";
  ss << "\n";
  ss << "      // 重新插入\n";
  ss << "      return cache.Insert(shape_key, tiling_data);\n";
  ss << "    }\n";
  ss << "\n";
  ss << "    return false;\n";
  ss << "  }\n";

  return ss.str();
}

std::string TilingCacheContextGen::GenClearOperatorCache() {
  std::stringstream ss;

  ss << "  // 清除算子级缓存\n";
  ss << "  static void ClearOperatorCache() {\n";
  ss << "    operator_cache_.reset();\n";
  ss << "    initialized_ = false;\n";
  ss << "  }\n";

  return ss.str();
}

std::string TilingCacheContextGen::GenHashFunction() {
  std::stringstream ss;

  ss << "  // Hash函数\n";
  ss << "  static size_t Hash(const std::array<uint32_t, kInputShapeSize>& key) {\n";
  ss << "    size_t hash = 0;\n";
  ss << "    for (const auto& value : key) {\n";
  ss << "      hash ^= value + 0x9e3779b9 + (hash << 6) + (hash >> 2);\n";
  ss << "    }\n";
  ss << "    return hash;\n";
  ss << "  }\n";

  return ss.str();
}

} // namespace context
} // namespace att

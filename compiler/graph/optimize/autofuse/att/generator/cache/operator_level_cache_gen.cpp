/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "operator_level_cache_gen.h"
#include "../../common/code_printer.h"
#include "../preprocess/args_manager.h"
#include "../../util/base_types_printer.h"

namespace att {
namespace cache {


ge::Status OperatorLevelCacheGen::GenFixedSizeHashMapDef(ge::CodePrinter& code_printer) {
  // 生成FixedSizeHashMap模板类定义
  std::string hashmap_code = GenHashMapTemplate(0, 0, "VALUE_TYPE");
  code_printer.AddLine(hashmap_code);
  return ge::SUCCESS;
}

ge::Status OperatorLevelCacheGen::GenGroupCacheTypes(ge::CodePrinter& code_printer,
                                                     size_t input_vars_size,
                                                     size_t cache_capacity) {
  // 生成常量定义
  GenConstantDefs(code_printer, input_vars_size);

  // 第一级：算子级缓存（使用固定大小16，支持不同数量的输入变量）
  // 注意：这里不再生成OperatorLevelCache类型定义，改由GenOperatorCacheTypes生成
  code_printer.AddLine("");

  return ge::SUCCESS;
}

ge::Status OperatorLevelCacheGen::GenGroupCacheFunctions(ge::CodePrinter& code_printer,
                                                         const std::string& tiling_data_type_name) {
  // 算子级缓存不需要Group级缓存函数
  // 这些函数由GroupLevelCacheGen生成
  return ge::SUCCESS;
}

ge::Status OperatorLevelCacheGen::GenCacheSwitchCode(ge::CodePrinter& code_printer) {
  // 缓存仅在编译时控制，运行时始终启用（如果生成了缓存代码）
  code_printer.AddLine(R"(
bool IsCacheEnabled() {
  return true;  // 缓存开关在编译时确定，运行时始终启用
}
)");
  return ge::SUCCESS;
}

ge::Status OperatorLevelCacheGen::GenTilingCacheContext(ge::CodePrinter& code_printer,
                                                        size_t input_vars_size,
                                                        const std::string &tiling_data_type_name) {
  // 生成TilingCacheContext类
  std::string context_class = GenContextClass(input_vars_size, tiling_data_type_name);
  code_printer.AddLine(context_class);
  code_printer.AddLine("");
  return ge::SUCCESS;
}

ge::Status OperatorLevelCacheGen::GenTilingCacheContextStaticDefs(ge::CodePrinter &code_printer,
                                                                 const std::string &tiling_data_type_name) {
  // 生成TilingCacheContext静态成员变量定义（必须在cpp文件中）
  code_printer.AddLine(R"(
// TilingCacheContext 静态成员变量定义
thread_local FixedSizeHashMap<16, kOperatorCacheCapacity, )" + tiling_data_type_name + R"(> TilingCacheContext::operator_cache_;
thread_local bool TilingCacheContext::initialized_ = false;
thread_local std::array<uint64_t, kOperatorCacheCapacity> TilingCacheContext::access_counts_;

)");
  return ge::SUCCESS;
}

ge::Status OperatorLevelCacheGen::GenOperatorCacheTypes(ge::CodePrinter& code_printer,
                                                        const std::string& tiling_data_type_name) {
  // 第一级：算子级缓存（使用固定大小16）
  code_printer.AddLine("using OperatorLevelCache = FixedSizeHashMap<16, kOperatorCacheCapacity, " +
                       tiling_data_type_name + ">;");
  code_printer.AddLine("");

  return ge::SUCCESS;
}

ge::Status OperatorLevelCacheGen::GenOperatorCacheFunctions(ge::CodePrinter& code_printer,
                                                            const std::string &tiling_data_type_name) {
  // 生成算子级缓存函数（使用R"()"格式以提高性能）
  std::string find_func = R"(
bool FindOperatorCache(std::array<uint32_t, kInputShapeSize>& input_shapes, )" + tiling_data_type_name +
                          R"(& tiling_data, OperatorLevelCache& cache) {
  const auto* result = cache.Find(input_shapes);
  if (result != nullptr) {
    tiling_data = *result;
    return true;
  }
  return false;
}
)";

  std::string save_func = R"(
bool SaveOperatorCache(std::array<uint32_t, kInputShapeSize>& input_shapes, const )" + tiling_data_type_name +
                          R"(& tiling_data, OperatorLevelCache& cache) {
  return cache.Insert(input_shapes, tiling_data);
}
)";

  code_printer.AddLine(find_func);
  code_printer.AddLine(save_func);

  return ge::SUCCESS;
}

ge::Status OperatorLevelCacheGen::GenInitAndQueryCacheCode(ge::CodePrinter& code_printer,
                                                           const TilingModelInfo& tiling_model_info,
                                                           const TilingCodeGenConfig& config) {
  // 根据编译态配置决定是否生成缓存代码
  if (!config.cache_enabled_at_compile_time) {
    // 缓存在编译态禁用，不生成任何缓存代码
    return ge::SUCCESS;
  }

  // 使用ArgsManager获取输入变量列表
  ArgsManager args_manager(tiling_model_info[0]);
  GE_ASSERT_TRUE(args_manager.Process(false), "Args manager process failed.");
  auto input_vars = args_manager.GetInputVars();

  if (input_vars.empty()) {
    // 没有输入变量，无法生成缓存key
    return ge::SUCCESS;
  }

  // 生成缓存查询代码
  code_printer.AddLine("  // 第一级：算子级缓存查询");
  code_printer.AddLine("  if (TilingCacheContext::IsCacheEnabled()) {");

  // 生成input_shapes数组初始化代码
  // 使用固定大小16，足够容纳所有可能的输入变量
  // 只填充前面input_vars.size()个元素，其余初始化为0
  std::string array_init = "  std::array<uint32_t, 16> input_shapes = {";
  for (size_t i = 0; i < input_vars.size(); ++i) {
    if (i > 0) {
      array_init += ", ";
    }
    // 使用Str函数获取变量名
    array_init += "tiling_data.get_" + Str(input_vars[i]) + "()";
  }
  // 补齐到16个元素
  for (size_t i = input_vars.size(); i < 16; ++i) {
    array_init += ", 0";
  }
  array_init += "};";
  code_printer.AddLine(array_init);

  // 生成缓存查询调用（使用TilingCacheContext静态方法，只传shape_key参数）
  code_printer.AddLine("    if (TilingCacheContext::FindOperatorCache(input_shapes) != nullptr) {");
  code_printer.AddLine(
      "      memcpy(&tiling_data, TilingCacheContext::FindOperatorCache(input_shapes), sizeof(tiling_data));");
  code_printer.AddLine("      OP_LOGI(OP_NAME, \"Operator level cache hit\");");
  code_printer.AddLine("      return true;");
  code_printer.AddLine("    }");
  code_printer.AddLine("  }");
  code_printer.AddLine("");

  return ge::SUCCESS;
}

std::string OperatorLevelCacheGen::GenContextClass(size_t input_vars_size,
                                                   const std::string& tiling_data_type_name) {
  std::stringstream ss;

  ss << R"(
/**
 * @brief Tiling缓存上下文类
 * 线程级别的缓存上下文，使用thread_local存储，无需线程ID
 */
class TilingCacheContext {
)" << GenContextClassStructure(tiling_data_type_name) << GenContextClassPublicMethods()
   << GenContextCacheOperations(tiling_data_type_name) << GenContextHashFunction() << R"(
};
)";

  return ss.str();
}

std::string OperatorLevelCacheGen::GenContextClassStructure(const std::string& tiling_data_type_name) {
  std::stringstream ss;

  ss << R"(
private:
  // 第一级：算子级缓存（thread_local，不需要线程ID）
  // 注意：使用固定大小16的key，以支持不同数量的输入变量
  static thread_local FixedSizeHashMap<16, kOperatorCacheCapacity, )" + tiling_data_type_name + R"(> operator_cache_;
  static thread_local bool initialized_;
  // 访问计数（用于LRU老化）
  static thread_local std::array<uint64_t, kOperatorCacheCapacity> access_counts_;
)";

  return ss.str();
}

std::string OperatorLevelCacheGen::GenContextClassPublicMethods() {
  std::stringstream ss;

  ss << R"(
public:
  // 检查缓存是否启用（缓存开关在编译时确定，运行时始终启用）
  static bool IsCacheEnabled() {
    return true;
  }

  // 获取算子级缓存实例
  static OperatorLevelCache& GetOperatorCache() {
    if (!initialized_) {
      initialized_ = true;
      // 初始化访问计数
      for (size_t i = 0; i < kOperatorCacheCapacity; ++i) {
        access_counts_[i] = 0;
      }
    }
    return operator_cache_;
  }

  // 清除算子级缓存
  static void ClearOperatorCache() {
    operator_cache_ = OperatorLevelCache();
    initialized_ = false;
  }
)";

  return ss.str();
}

std::string OperatorLevelCacheGen::GenContextCacheOperations(const std::string& tiling_data_type_name) {
  std::stringstream ss;

  ss << R"(
  // 查询算子级缓存（更新访问计数）
  static )" << tiling_data_type_name << R"(* FindOperatorCache(const std::array<uint32_t, 16>& shape_key) {
    )" << tiling_data_type_name << R"(* result = GetOperatorCache().Find(shape_key);
    if (result != nullptr) {
      // 更新访问计数
      size_t hash = Hash(shape_key);
      size_t index = hash % kOperatorCacheCapacity;
      access_counts_[index]++;
    }
    return result;
  }

  // 插入算子级缓存（带LRU老化）
  static bool SaveOperatorCache(const std::array<uint32_t, 16>& shape_key,
                                const )" << tiling_data_type_name << R"(& tiling_data) {
    auto& cache = GetOperatorCache();

    // 1. 尝试直接插入
    if (cache.Insert(shape_key, tiling_data)) {
      return true;
    }

    // 2. 缓存满，执行LRU老化
    if (cache.Size() >= kOperatorCacheCapacity) {
      // 找到访问计数最小的条目
      size_t min_index = 0;
      uint64_t min_count = access_counts_[0];
      for (size_t i = 1; i < kOperatorCacheCapacity; ++i) {
        if (access_counts_[i] < min_count) {
          min_index = i;
          min_count = access_counts_[i];
        }
      }

      // 淘汰最少使用的条目（简化处理：清空后重新插入）
      cache.Clear();
      for (size_t i = 0; i < kOperatorCacheCapacity; ++i) {
        access_counts_[i] = 0;
      }

      // 重新插入
      return cache.Insert(shape_key, tiling_data);
    }

    return false;
  }
)";

  return ss.str();
}

std::string OperatorLevelCacheGen::GenContextHashFunction() {
  std::stringstream ss;

  ss << R"(
private:
  // Hash函数
  static size_t Hash(const std::array<uint32_t, 16>& key) {
    size_t hash = 0;
    for (const auto& value : key) {
      constexpr uint32_t kHashPrime = 0x9e3779b9;  // 黄金比例的整数表示，用于hash混合
      hash ^= value + kHashPrime + (hash << 6) + (hash >> 2);
    }
    return hash;
  }
)";

  return ss.str();
}

} // namespace cache
} // namespace att

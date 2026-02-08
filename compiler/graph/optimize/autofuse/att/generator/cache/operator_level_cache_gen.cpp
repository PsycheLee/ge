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

  // 第一级：算子级缓存（使用TilingData类型名，不需要线程ID，因为thread_local隔离）
  code_printer.AddLine("using OperatorLevelCache = FixedSizeHashMap<kInputShapeSize, kOperatorCacheCapacity, " +
                       std::string("TilingData>;"));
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

ge::Status OperatorLevelCacheGen::GenTilingCacheContext(ge::CodePrinter& code_printer,
                                                        size_t input_vars_size,
                                                        const std::string& tiling_data_type_name) {
  // 生成TilingCacheContext类定义
  code_printer.AddLine(GenContextClass(input_vars_size, tiling_data_type_name));
  code_printer.AddLine(R"(
thread_local OperatorLevelCache TilingCacheContext::operator_cache_;
thread_local bool TilingCacheContext::initialized_ = false;
thread_local bool TilingCacheContext::cache_enabled_ = false;
thread_local std::array<uint64_t, kOperatorCacheCapacity> TilingCacheContext::access_counts_;
)");
  return ge::SUCCESS;
}

ge::Status OperatorLevelCacheGen::GenOperatorCacheTypes(ge::CodePrinter& code_printer,
                                                        const std::string& tiling_data_type_name) {
  // 第一级：算子级缓存（使用TilingData类型名）
  code_printer.AddLine("using OperatorLevelCache = FixedSizeHashMap<kInputShapeSize, kOperatorCacheCapacity, " +
                       tiling_data_type_name + ">;");
  code_printer.AddLine("");

  return ge::SUCCESS;
}

ge::Status OperatorLevelCacheGen::GenOperatorCacheFunctions(ge::CodePrinter& code_printer,
                                                            const std::string& tiling_data_type_name) {
  // 生成算子级缓存函数（使用R"()"格式以提高性能）
  std::string find_func = R"(
bool FindOperatorCache(std::array<uint32_t, kInputShapeSize>& input_shapes, )" + tiling_data_type_name + R"(& tiling_data, OperatorLevelCache& cache) {
  const auto* result = cache.Find(input_shapes);
  if (result != nullptr) {
    tiling_data = *result;
    return true;
  }
  return false;
}
)";

  std::string save_func = R"(
bool SaveOperatorCache(std::array<uint32_t, kInputShapeSize>& input_shapes, const )" + tiling_data_type_name + R"(& tiling_data, OperatorLevelCache& cache) {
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

  // 生成缓存初始化和查询代码（重构版：移除goto语句，使用early return）
  std::string data_type = config.tiling_data_type_name;

  // 两级缓存查询逻辑
  code_printer.AddLine(R"(
  // 第一级：算子级缓存查询（thread_local TilingCacheContext）
  thread_local TilingCacheContext* cache_context = nullptr;
  if (cache_context == nullptr) {
    cache_context = new TilingCacheContext();
  }

  OperatorLevelCache* operator_cache = &cache_context->GetOperatorCache();
  GroupLevelCache* group_cache = nullptr;  // 由调用方传入栈上的Group缓存

  // 构造缓存Key（仅包含输入Shape）
  std::array<uint32_t, kInputShapeSize> input_shapes;
  size_t shape_idx = 0;
  for (const auto& input : input_args) {
    for (size_t i = 0; i < input->GetShape()->GetDimNum() && shape_idx < kInputShapeSize; ++i) {
      input_shapes[shape_idx++] = input->GetShape()->GetDim(i);
    }
  }
  // 填充剩余key为0
  for (; shape_idx < kInputShapeSize; ++shape_idx) {
    input_shapes[shape_idx] = 0;
  }

  // 第一级：算子级缓存查询
  if (FindOperatorCache(input_shapes, tiling_data, *operator_cache)) {
    OP_LOGD(OP_NAME, "Operator level cache hit for this shape.");
    memcpy(user_tiling_data_ptr, &tiling_data, sizeof()" + data_type + R"();
    return true;
  }

  // 第二级：Group间缓存查询
  if (group_cache != nullptr) {
    if (FindGroupCache(input_shapes, tiling_data, *group_cache)) {
      OP_LOGD(OP_NAME, "Group level cache hit for this shape, promoting to operator level.");
      SaveOperatorCache(input_shapes, tiling_data, *operator_cache);
      memcpy(user_tiling_data_ptr, &tiling_data, sizeof()" + data_type + R"();
      return true;
    }
  }

  // 两级缓存都未命中，执行正常Tiling计算逻辑
  // ... (原有的Tiling计算代码)

  // Tiling计算完成后，保存到第一级缓存
  SaveOperatorCache(input_shapes, tiling_data, *operator_cache);
  return false;
)");

  return ge::SUCCESS;
}

std::string OperatorLevelCacheGen::GenContextClass(size_t input_vars_size,
                                                    const std::string& tiling_data_type_name) {
  (void)input_vars_size;
  std::stringstream ss;

  ss << R"(
/**
 * @brief Tiling缓存上下文类
 * 线程级别的缓存上下文，使用thread_local存储，无需线程ID
 */
class TilingCacheContext {
private:
  // 第一级：算子级缓存（thread_local，不需要线程ID）
  static thread_local OperatorLevelCache operator_cache_;
  static thread_local bool initialized_;
  static thread_local bool cache_enabled_;

  // 访问计数（用于LRU老化）
  static thread_local std::array<uint64_t, kOperatorCacheCapacity> access_counts_;

public:
  // 检查缓存是否启用
  static bool IsCacheEnabled() {
    if (!cache_enabled_) {
      const char* autofuse_dfx_flags = std::getenv("AUTOFUSE_DFX_FLAGS");
      cache_enabled_ = (autofuse_dfx_flags == nullptr) ||
                       (std::string(autofuse_dfx_flags).find("--disable_cache=true") == std::string::npos);
    }
    return cache_enabled_;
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

  // 查询算子级缓存（更新访问计数）
  static )" << tiling_data_type_name << R"(* FindOperatorCache(const std::array<uint32_t, kInputShapeSize>& shape_key) {
    if (!IsCacheEnabled()) {
      return nullptr;  // 缓存关闭
    }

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
  static bool SaveOperatorCache(const std::array<uint32_t, kInputShapeSize>& shape_key,
                                const )" << tiling_data_type_name << R"(& tiling_data) {
    if (!IsCacheEnabled()) {
      return false;  // 缓存关闭
    }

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

  // 清除算子级缓存
  static void ClearOperatorCache() {
    operator_cache_ = OperatorLevelCache();
    initialized_ = false;
  }

private:
  // Hash函数
  static size_t Hash(const std::array<uint32_t, kInputShapeSize>& key) {
    size_t hash = 0;
    for (const auto& value : key) {
      constexpr uint32_t kHashPrime = 0x9e3779b9;  // 黄金比例的整数表示，用于hash混合
      hash ^= value + kHashPrime + (hash << 6) + (hash >> 2);
    }
    return hash;
  }
};
)";

  return ss.str();
}

std::string OperatorLevelCacheGen::GenFindOperatorCache() {
  // 此函数不再使用，已集成到GenContextClass中
  return "";
}

std::string OperatorLevelCacheGen::GenSaveOperatorCache() {
  // 此函数不再使用，已集成到GenContextClass中
  return "";
}

std::string OperatorLevelCacheGen::GenIsCacheEnabled() {
  // 此函数不再使用，已集成到GenContextClass中
  return "";
}

} // namespace cache
} // namespace att

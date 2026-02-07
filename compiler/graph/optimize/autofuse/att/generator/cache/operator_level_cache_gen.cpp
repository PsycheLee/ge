/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of software repository for the full text of the License.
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

  // 第一级：算子级缓存（使用AutofuseTilingData，不需要线程ID，因为thread_local隔离）
  code_printer.AddLine("using OperatorLevelCache = FixedSizeHashMap<kInputShapeSize, kOperatorCacheCapacity, " +
                       std::string("AutofuseTilingData>;");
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
  code_printer.AddLine(GenIsCacheEnabled());
  return ge::SUCCESS;
}

ge::Status OperatorLevelCacheGen::GenTilingCacheContext(ge::CodePrinter& code_printer,
                                                        size_t input_vars_size,
                                                        const std::string& tiling_data_type_name) {
  // 生成TilingCacheContext类定义
  code_printer.AddLine(GenContextClass(input_vars_size, tiling_data_type_name));
  return ge::SUCCESS;
}

ge::Status OperatorLevelCacheGen::GenOperatorCacheTypes(ge::CodePrinter& code_printer,
                                                        const std::string& tiling_data_type_name) {
  // 第一级：算子级缓存（使用AutofuseTilingData）
  code_printer.AddLine("using OperatorLevelCache = FixedSizeHashMap<kInputShapeSize, kOperatorCacheCapacity, " +
                       tiling_data_type_name + ">;");
  code_printer.AddLine("");

  return ge::SUCCESS;
}

ge::Status OperatorLevelCacheGen::GenOperatorCacheFunctions(ge::CodePrinter& code_printer,
                                                            const std::string& tiling_data_type_name) {
  // 生成算子级缓存函数
  code_printer.AddLine(GenFindOperatorCache());
  code_printer.AddLine("");
  code_printer.AddLine(GenSaveOperatorCache());
  code_printer.AddLine("");

  return ge::SUCCESS;
}

ge::Status OperatorLevelCacheGen::GenInitAndQueryCacheCode(ge::CodePrinter& code_printer,
                                                           const TilingModelInfo& tiling_model_info,
                                                           const TilingCodeGenConfig& config) {
  // 生成缓存初始化和查询代码
  std::string data_type = config.tiling_data_type_name;

  // 两级缓存查询逻辑
  code_printer.AddLine("  // 第一级：算子级缓存查询（thread_local TilingCacheContext）");
  code_printer.AddLine("  thread_local TilingCacheContext* cache_context = nullptr;");
  code_printer.AddLine("  if (cache_context == nullptr) {");
  code_printer.AddLine("    cache_context = new TilingCacheContext();");
  code_printer.AddLine("  }");
  code_printer.AddLine("");
  code_printer.AddLine("  OperatorLevelCache* operator_cache = cache_context->GetOperatorCache();");
  code_printer.AddLine("  GroupLevelCache* group_cache = nullptr;  // 由调用方传入栈上的Group缓存");
  code_printer.AddLine("");
  code_printer.AddLine("  if (!IsCacheEnabled()) {");
  code_printer.AddLine("    OP_LOGD(OP_NAME, \"Cache is disabled by AUTOFUSE_DFX_FLAGS.\");");
  code_printer.AddLine("    goto cache_miss;");
  code_printer.AddLine("  }");
  code_printer.AddLine("");
  code_printer.AddLine("  // 构造缓存Key（仅包含输入Shape）");
  code_printer.AddLine("  std::array<uint32_t, kInputShapeSize> input_shapes;");
  code_printer.AddLine("  size_t shape_idx = 0;");
  code_printer.AddLine("  for (const auto& input : input_args) {");
  code_printer.AddLine("    for (size_t i = 0; i < input->GetShape()->GetDimNum() && shape_idx < kInputShapeSize; ++i) {");
  code_printer.AddLine("      input_shapes[shape_idx++] = input->GetShape()->GetDim(i);");
  code_printer.AddLine("    }");
  code_printer.AddLine("  }");
  code_printer.AddLine("  // 填充剩余key为0");
  code_printer.AddLine("  for (; shape_idx < kInputShapeSize; ++shape_idx) {");
  code_printer.AddLine("    input_shapes[shape_idx] = 0;");
  code_printer.AddLine("  }");
  code_printer.AddLine("");
  code_printer.AddLine("  // 第一级：算子级缓存查询");
  code_printer.AddLine("  if (FindOperatorCache(input_shapes, tiling_data, *operator_cache)) {");
  code_printer.AddLine("    OP_LOGD(OP_NAME, \"Operator level cache hit for this shape.\");");
  code_printer.AddLine("    memcpy(user_tiling_data_ptr, &tiling_data, sizeof(" + data_type + "));");
  code_printer.AddLine("    return;");
  code_printer.AddLine("  }");
  code_printer.AddLine("");
  code_printer.AddLine("  // 第二级：Group间缓存查询");
  code_printer.AddLine("  if (group_cache != nullptr) {");
  code_printer.AddLine("    if (FindGroupCache(input_shapes, tiling_data, *group_cache)) {");
  code_printer.AddLine("      OP_LOGD(OP_NAME, \"Group level cache hit for this shape, promoting to operator level.\");");
  code_printer.AddLine("      SaveOperatorCache(input_shapes, tiling_data, *operator_cache);");
  code_printer.AddLine("      memcpy(user_tiling_data_ptr, &tiling_data, sizeof(" + data_type + "));");
  code_printer.AddLine("      return;");
  code_printer.AddLine("    }");
  code_printer.AddLine("  }");
  code_printer.AddLine("");
  code_printer.AddLine("cache_miss:");
  code_printer.AddLine("  // 两级缓存都未命中，执行正常Tiling计算逻辑");
  code_printer.AddLine("  // ... (原有的Tiling计算代码)");
  code_printer.AddLine("");
  code_printer.AddLine("  // Tiling计算完成后，仅插入第一级缓存");
  code_printer.AddLine("  if (IsCacheEnabled()) {");
  code_printer.AddLine("    SaveOperatorCache(input_shapes, tiling_data, *operator_cache);");
  code_printer.AddLine("  }");

  return ge::SUCCESS;
}

std::string OperatorLevelCacheGen::GenContextClass(size_t input_vars_size,
                                                    const std::string& tiling_data_type_name) {
  std::stringstream ss;

  ss << "/**\n";
  ss << " * @brief Tiling缓存上下文类\n";
  ss << " * 线程级别的缓存上下文，使用thread_local存储，无需线程ID\n";
  ss << " */\n";
  ss << "class TilingCacheContext {\n";
  ss << "public:\n";
  ss << "  TilingCacheContext() : operator_cache_(new OperatorLevelCache()) {}\n";
  ss << "  ~TilingCacheContext() = default;\n";
  ss << "\n";
  ss << "  OperatorLevelCache* GetOperatorCache() { return operator_cache_.get(); }\n";
  ss << "\n";
  ss << "private:\n";
  ss << "  std::unique_ptr<OperatorLevelCache> operator_cache_;\n";
  ss << "};\n";
  ss << "\n";

  return ss.str();
}

std::string OperatorLevelCacheGen::GenFindOperatorCache() {
  std::stringstream ss;

  ss << "bool FindOperatorCache(std::array<uint32_t, kInputShapeSize> &input_shapes, ";
  ss << "AutofuseTilingData &tiling_data, OperatorLevelCache &cache) {\n";
  ss << "  const auto* result = cache.Find(input_shapes);\n";
  ss << "  if (result != nullptr) {\n";
  ss << "    tiling_data = *result;\n";
  ss << "    return true;\n";
  ss << "  }\n";
  ss << "  return false;\n";
  ss << "}\n";

  return ss.str();
}

std::string OperatorLevelCacheGen::GenSaveOperatorCache() {
  std::stringstream ss;

  ss << "bool SaveOperatorCache(std::array<uint32_t, kInputShapeSize> &input_shapes, ";
  ss << "const AutofuseTilingData &tiling_data, OperatorLevelCache &cache) {\n";
  ss << "  return cache.Insert(input_shapes, tiling_data);\n";
  ss << "}\n";

  return ss.str();
}

std::string OperatorLevelCacheGen::GenIsCacheEnabled() {
  std::stringstream ss;

  ss << "bool IsCacheEnabled() {\n";
  ss << "  const char* disable_cache_str = std::getenv(\"AUTOFUSE_DFX_FLAGS\");\n";
  ss << "  if (disable_cache_str != nullptr && std::string(disable_cache_str).find(\"--disable_cache=true\") != std::string::npos) {\n";
  ss << "    return false;\n";
  ss << "  }\n";
  ss << "  return true;  // 默认开启缓存\n";
  ss << "}\n";

  return ss.str();
}

} // namespace cache
} // namespace att

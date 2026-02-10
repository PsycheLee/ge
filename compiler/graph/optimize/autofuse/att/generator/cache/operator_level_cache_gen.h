/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ATT_OPERATOR_LEVEL_CACHE_GEN_H_
#define ATT_OPERATOR_LEVEL_CACHE_GEN_H_

#include "tiling_cache_code_gen.h"
#include "base/model_info.h"
#include "external/ge_common/ge_api_types.h"

namespace att {
namespace cache {

/**
 * @brief 算子级缓存代码生成器
 * 负责生成TilingCacheContext和算子级缓存相关代码
 */
class OperatorLevelCacheGen : public TilingCacheCodeGen {
public:
  OperatorLevelCacheGen() = default;
  ~OperatorLevelCacheGen() override = default;

  /**
   * @brief 生成FixedSizeHashMap模板类定义
   * @param code_printer 代码打印器
   * @return ge::Status
   */
  ge::Status GenFixedSizeHashMapDef(ge::CodePrinter& code_printer) override;

  /**
   * @brief 生成Group级缓存类型定义
   * @param code_printer 代码打印器
   * @param input_vars_size 输入变量大小
   * @param cache_capacity 缓存容量
   * @return ge::Status
   */
  ge::Status GenGroupCacheTypes(ge::CodePrinter& code_printer,
                               size_t input_vars_size,
                               size_t cache_capacity) override;

  /**
   * @brief 生成Group级缓存函数定义
   * @param code_printer 代码打印器
   * @param tiling_data_type_name TilingData类型名称
   * @return ge::Status
   */
  ge::Status GenGroupCacheFunctions(ge::CodePrinter& code_printer,
                                    const std::string& tiling_data_type_name) override;

  /**
   * @brief 生成缓存开关检查代码
   * @param code_printer 代码打印器
   * @return ge::Status
   */
  ge::Status GenCacheSwitchCode(ge::CodePrinter& code_printer) override;

  /**
   * @brief 生成TilingCacheContext类定义
   * @param code_printer 代码打印器
   * @param input_vars_size 输入变量大小
   * @param tiling_data_type_name TilingData类型名称
   * @return ge::Status
   */
  ge::Status GenTilingCacheContext(ge::CodePrinter &code_printer,
                                   size_t input_vars_size,
                                   const std::string &tiling_data_type_name);

  /**
   * @brief 生成算子级缓存类型定义
   * @param code_printer 代码打印器
   * @param tiling_data_type_name TilingData类型名称
   * @return ge::Status
   */
  static ge::Status GenOperatorCacheTypes(ge::CodePrinter &code_printer,
                                          const std::string& tiling_data_type_name);

  /**
   * @brief 生成算子级缓存函数定义
   * @param code_printer 代码打印器
   * @param tiling_data_type_name TilingData类型名称
   * @return ge::Status
   */
  static ge::Status GenOperatorCacheFunctions(ge::CodePrinter &code_printer,
                                              const std::string &tiling_data_type_name);

  /**
   * @brief 生成缓存初始化和查询代码
   * @param code_printer 代码打印器（函数体）
   * @param tiling_model_info Tiling模型信息
   * @param config 生成器配置
   * @return ge::Status
   */
  static ge::Status GenInitAndQueryCacheCode(ge::CodePrinter &code_printer,
                                             const TilingModelInfo &tiling_model_info,
                                             const TilingCodeGenConfig& config);

private:
  /**
   * @brief 生成Context类代码
   * @param input_vars_size 输入变量大小
   * @param tiling_data_type_name TilingData类型名称
   * @return std::string 生成的代码字符串
   */
  std::string GenContextClass(size_t input_vars_size, const std::string& tiling_data_type_name);

  /**
   * @brief 生成Context类结构（私有成员）
   * @return std::string 生成的代码字符串
   */
  std::string GenContextClassStructure();

  /**
   * @brief 生成Context类公共方法（IsCacheEnabled/GetOperatorCache）
   * @param tiling_data_type_name TilingData类型名称
   * @return std::string 生成的代码字符串
   */
  std::string GenContextClassPublicMethods(const std::string& tiling_data_type_name);

  /**
   * @brief 生成Context类缓存操作方法（FindOperatorCache/SaveOperatorCache）
   * @param tiling_data_type_name TilingData类型名称
   * @return std::string 生成的代码字符串
   */
  std::string GenContextCacheOperations(const std::string& tiling_data_type_name);

  /**
   * @brief 生成Context类私有Hash函数
   * @return std::string 生成的代码字符串
   */
  std::string GenContextHashFunction();

  /**
   * @brief 生成FindOperatorCache函数代码
   * @return std::string 生成的代码字符串
   */
  std::string GenFindOperatorCache();

  /**
   * @brief 生成SaveOperatorCache函数代码
   * @return std::string 生成的代码字符串
   */
  std::string GenSaveOperatorCache();

  /**
   * @brief 生成IsCacheEnabled函数代码
   * @return std::string 生成的代码字符串
   */
  std::string GenIsCacheEnabled();
};

} // namespace cache
} // namespace att

#endif // ATT_OPERATOR_LEVEL_CACHE_GEN_H_

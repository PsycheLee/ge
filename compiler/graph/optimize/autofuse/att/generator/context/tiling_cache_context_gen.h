/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of software repository for the full text of the License.
 */

#ifndef ATT_TILING_CACHE_CONTEXT_GEN_H_
#define ATT_TILING_CACHE_CONTEXT_GEN_H_

#include <string>
#include <sstream>
#include "base/base_types.h"
#include "generator_config.h"

namespace att {
namespace context {

/**
 * @brief TilingCacheContext代码生成辅助类
 * 提供生成TilingCacheContext类相关的辅助函数
 */
class TilingCacheContextGen {
public:
  TilingCacheContextGen() = default;
  ~TilingCacheContextGen() = default;

  /**
   * @brief 生成TilingCacheContext类定义
   * @param input_vars_size 输入变量大小
   * @param tiling_data_type_name TilingData类型名称
   * @return std::string 生成的代码字符串
   */
  static std::string GenContextClass(size_t input_vars_size,
                                     const std::string& tiling_data_type_name);

  /**
   * @brief 生成thread_local静态成员定义
   * @return std::string 生成的代码字符串
   */
  static std::string GenThreadLocalDefinitions();

  /**
   * @brief 生成IsCacheEnabled函数代码
   * @return std::string 生成的代码字符串
   */
  static std::string GenIsCacheEnabled();

  /**
   * @brief 生成GetOperatorCache函数代码
   * @return std::string 生成的代码字符串
   */
  static std::string GenGetOperatorCache();

  /**
   * @brief 生成FindOperatorCache函数代码
   * @param tiling_data_type_name TilingData类型名称
   * @return std::string 生成的代码字符串
   */
  static std::string GenFindOperatorCache(const std::string& tiling_data_type_name);

  /**
   * @brief 生成SaveOperatorCache函数代码（带LRU老化）
   * @param tiling_data_type_name TilingData类型名称
   * @return std::string 生成的代码字符串
   */
  static std::string GenSaveOperatorCache(const std::string& tiling_data_type_name);

  /**
   * @brief 生成ClearOperatorCache函数代码
   * @return std::string 生成的代码字符串
   */
  static std::string GenClearOperatorCache();

  /**
   * @brief 生成Hash函数代码（TilingCacheContext内部使用）
   * @return std::string 生成的代码字符串
   */
  static std::string GenHashFunction();
};

} // namespace context
} // namespace att

#endif // ATT_TILING_CACHE_CONTEXT_GEN_H_

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================
 */

#ifndef ATT_GENERATOR_PREPROCESS_VAR_INFO_H_
#define ATT_GENERATOR_PREPROCESS_VAR_INFO_H_
#include <string>
#include <vector>
#include <cstdint>

#include "base/base_types.h"
#include "base/base_expr.h"

namespace att {
struct Replacement
{
  Expr orig_expr;
  Expr new_replaced_expr;
};

struct VarInfo {
  VarInfo() = default;
  ~VarInfo() = default;
  uint32_t align{1u};  // 变量替换前的符号align值由图上确定，替换后的符号align值为1
  std::vector<HardwareDef> scopes;
  Replacement replacement;  // 用来表达替换前后的映射
  std::vector<Expr> cut_leq_cons;  // 符号相关的切分不等式约束
  std::vector<Expr> cut_eq_cons;  // 符号相关的等式约束
  bool is_input_var{false};
  bool is_const_var{false};
  bool do_search{false};
  bool is_node_innerest_dim_size{false};
  Expr init_value;
  Expr max_value;
  Expr parent_size;
  uint32_t const_value{0u};
  std::string orig_axis_name;
};
typedef std::map<Expr, VarInfo, ExprCmp> ExprInfoMap;
typedef std::map<Expr, Expr, ExprCmp> ExprExprMap;
}  // namespace

#endif  // ATT_GENERATOR_PREPROCESS_VAR_INFO_H_
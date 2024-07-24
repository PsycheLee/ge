/**
 * Copyright (C) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 */
#ifndef ATT_GENERATOR_PREPROCESS_UTILS_H_
#define ATT_GENERATOR_PREPROCESS_UTILS_H_
#include "base/base_types.h"
#include "base/base_expr.h"
#include "base/base_expr.h"
#include "generator/preprocess/var_info.h"
#include "common_utils/log.h"

namespace att {
inline bool IsInExprInfo(const ExprInfoMap& expr_infos, const Expr& expr)
{
  if (expr == nullptr) {
    ATTLOGW("Input expr is null.");
    return false;
  }
  if (expr_infos.find(expr) == expr_infos.end()) {
    ATTLOGW("Expr infos has no var: [%s].", expr->Str().c_str());
    return false;
  }
  return true;
}
}  // namespace att
#endif  // ATT_GENERATOR_PREPROCESS_UTILS_H_
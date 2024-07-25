/**
 * Copyright (C) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed unde the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the license is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ATT_CODE_GEN_PREPROCESS_ARGS_REPLACE_H_
#define ATT_CODE_GEN_PREPROCESS_ARGS_REPLACE_H_
#include <map>
#include <vector>
#include <queue>

#include "base/base_types.h"
#include "base/model_info.h"
#include "base/base_expr.h"
#include "generator/preprocess/var_info.h"

namespace att {
class ArgsReplacer {
 public:
  explicit ArgsReplacer(const ExprInfoMap& var_infos) : vars_infos_(var_infos) {}
  ~ArgsReplacer() = default;
  void GetReplaceResult(ExprExprMap& replaced_vars, ExprExprMap& replacements);
  bool DoReplace(const std::map<std::string, std::vector<Expr>>& eq_exprs);

 private:
  // 按对齐值来做变量替换，如果对齐值为1，那么不需要做变量替换，否则替换为x_div_align*align
  Expr ReplaceCommonExpr(const Expr& e, uint32_t align, ExprExprMap& new_expr_ori_expr_map);
  bool IsSupportedEqCons(const Expr& eq_expr);

  bool IsAllFactorReplaced(const ExprExprMap& replaced_vars, std::vector<Expr>& factors);
  bool InitWithEqCons(const std::map<std::string, std::vector<Expr>>& eq_exprs);
  bool GetLeafExprs();
  void GetAlignReplacedVars(const Expr& expr);
  void GetFactorReplacedVars(const Expr& expr);
  void GetSelfReplacedVars(const Expr& expr);

  bool ReplaceParentExprs();
  void ReplaceNaiveExpr();
  void Reset();

 private:
  ExprExprMap ori_expr_new_expr_map_;
  ExprExprMap new_expr_ori_expr_map_;
  ExprExprMap factor_expr_map_;
  // std::map<Expr, Expr> parent_vars_;
  std::queue<Expr> replaced_expr_queue_;
  std::map<Expr, std::vector<Expr>, ExprCmp> expr_factors_map_;
  const ExprInfoMap& vars_infos_;
};
}  // namespace att

#endif  // ATT_CODE_GEN_PREPROCESS_ARGS_REPLACE_H_
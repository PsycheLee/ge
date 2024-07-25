/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================
 */

#include "generator/preprocess/args_replace.h"

#include <string>
#include <array>

#include "common_utils/log.h"
#include "util/base_types_printer.h"
#include "base/att_const_values.h"
#include "generator/preprocess/preprocess_utils.h"

namespace att {
const std::string g_align_delim = "_div_align";
const std::string g_pow_base = "_base";
const int32_t g_defualt_init_value = 0;

inline bool IsPowerOfTwo(int32_t n)
{
  if (n <= 0) {
    return false;
  }
  return (n & (n - 1)) == 0;
}

// 调用此函数需要事先保证调用的expr类型为mod
std::array<Expr, g_size_two> GetModArgs(const Expr& mod_expr)
{
  std::array<Expr, g_size_two> num_base;
  auto args = mod_expr->GetNonNegArgs();
  if (args.front().empty() || args.front().empty()) {
    return num_base;
  }
  num_base.front() = args.front().front();
  num_base.back() = args.back().front();
  return num_base;
}

void ArgsReplacer::GetReplaceResult(ExprExprMap& replaced_vars, ExprExprMap& replacements)
{
  for (auto& new_to_ori_expr : new_expr_ori_expr_map_) {
    if (new_to_ori_expr.first->Str() != new_to_ori_expr.second->Str()) {
      replaced_vars.emplace(new_to_ori_expr.first, new_to_ori_expr.second);
      replacements.emplace(new_to_ori_expr.second, ori_expr_new_expr_map_[new_to_ori_expr.second]);
    }
  }
}

bool ArgsReplacer::DoReplace(const std::map<std::string, std::vector<Expr>>& eq_exprs)
{
  Reset();
  if (!InitWithEqCons(eq_exprs)) {
    return false;
  }
  if (!GetLeafExprs()) {
    ATTLOGW("Replace failed. Get leaf expr failed.");
    return false;
  }
  if (!ReplaceParentExprs()) {
    ATTLOGW("Replace failed. Replace parent expr failed.");
    return false;
  }
  ReplaceNaiveExpr();
  return true;
}

// 按对齐值来做变量替换，如果对齐值为1，那么不需要做变量替换，否则替换为x_div_align*align
Expr ArgsReplacer::ReplaceCommonExpr(const Expr& e, uint32_t align,
                                     ExprExprMap& new_expr_ori_expr_map)
{
  if (align <= g_min_dim_length) {
    new_expr_ori_expr_map.emplace(e, e);
    return e;
  }
  Expr new_epxr = Var(e->Str() + g_align_delim);
  new_expr_ori_expr_map.emplace(new_epxr, e);
  return Mul(IntImm(align), new_epxr);
}

bool ArgsReplacer::IsSupportedEqCons(const Expr& eq_expr)
{
  if (eq_expr->GetOpType() != OperationType::OP_MUL) {
    ATTLOGW("Replacement only support \"mod\" opration.");
    return false;
  }
  auto args = eq_expr->GetNonNegArgs();
  if (args.back().size() != g_num_one || args.front().size() != g_num_one) {
    ATTLOGW("Replacement only supports operation like num/dens.");
    return false;
  }
  if (!(args.front().front()->GetExprType() == EXPR_VARIABLE)
      || !(args.back().front()->GetExprType() == EXPR_VARIABLE)) {
    ATTLOGW("Replacement only supports opration whose lhs and rhs are symbols.");
    return false;
  }
  return true;
}

bool ArgsReplacer::IsAllFactorReplaced(const ExprExprMap& replaced_vars, std::vector<Expr>& factors)
{
  for (const auto& factor : factors) {
    if (replaced_vars.find(factor) == replaced_vars.end()) {
      return false;
    }
  }
  return true;
}

bool ArgsReplacer::InitWithEqCons(const std::map<std::string, std::vector<Expr>>& eq_exprs)
{
  for (const auto& eq_cons : eq_exprs) {
    // 如果等式约束中包含非整除约束，返回失败
    if (eq_cons.first != g_father_to_child_no_tail) {
      ATTLOGW("Var Repalce doesn't support non notail eq exprs.");
      return false;
    }
    for (const auto& expr : eq_cons.second) {
      if (IsSupportedEqCons(expr)) {
        auto args = GetModArgs(expr);
        expr_factors_map_[args[0]].emplace_back(args[1]);
        factor_expr_map_[args[1]] = args[0];
      }
    }
  }
  return true;
}

bool ArgsReplacer::GetLeafExprs()
{
  for (auto& expr_factors : expr_factors_map_) {
    for (auto& factor : expr_factors.second) {
      if (expr_factors_map_.find(factor) == expr_factors_map_.end()) {
        // 要求当前叶子节点的对齐值为2的幂次
        if (!IsInExprInfo(vars_infos_, factor)) {
          return false;
        }
        uint32_t factor_align = vars_infos_.at(factor).align;
        if (factor_align <= g_min_dim_length ||
            vars_infos_.at(factor).do_search == false) {
          GetSelfReplacedVars(factor);
          continue;
        }
        if (!IsPowerOfTwo(factor_align)) {
          ATTLOGW("Var Repalce doesn't support align is not power of 2.");
          return false;
        }
        // 每个叶子节点只能有一个父节点，反过来一个父节点可以有多个子节点
        if (ori_expr_new_expr_map_.find(factor) != ori_expr_new_expr_map_.end()) {
          ATTLOGW("Var Repalce doesn't support multi-parent case.");
          return false;
        }
        // 对于存在变量整除关系的子节点，变量替换规则为align * 2^new_var
        Expr new_variable = Var(factor->Str() + g_pow_base);
        Expr new_factor_expr = Mul(IntImm(factor_align), Pow(IntImm(g_base_two), new_variable));
        new_expr_ori_expr_map_.emplace(new_variable, factor);
        ori_expr_new_expr_map_.emplace(factor, new_factor_expr);
        replaced_expr_queue_.push(factor);
      }
    }
  }
  return true;
}

void ArgsReplacer::GetSelfReplacedVars(const Expr& expr)
{
  new_expr_ori_expr_map_.emplace(expr, expr);
  ori_expr_new_expr_map_.emplace(expr, expr);
  replaced_expr_queue_.push(expr);
}

void ArgsReplacer::GetAlignReplacedVars(const Expr& expr)
{
  Expr replaced_expr = ReplaceCommonExpr(expr, vars_infos_.at(expr).align, new_expr_ori_expr_map_);
  ori_expr_new_expr_map_.emplace(expr, replaced_expr);
  replaced_expr_queue_.push(expr);
}

void ArgsReplacer::GetFactorReplacedVars(const Expr& expr)
{
  if (IsAllFactorReplaced(ori_expr_new_expr_map_, expr_factors_map_[expr])) {
    Expr new_align_expr = IntImm(vars_infos_.at(expr).align);
    for (auto& factor : expr_factors_map_[expr]) {
      new_align_expr = Max(new_align_expr, ori_expr_new_expr_map_[factor]);
    }
    // root节点，不要求为2的幂次
    Expr new_variable;
    Expr new_expr;
    if (factor_expr_map_.find(expr) == factor_expr_map_.end()) {
      new_variable = Var(expr->Str() + g_align_delim);
      new_expr = Mul(new_align_expr, new_variable);
    } else {
      new_variable = Var(expr->Str() + g_pow_base);
      new_expr = Mul(new_align_expr, Pow(IntImm(g_base_two), new_variable));
    }
    new_expr_ori_expr_map_.emplace(new_variable, expr);
    ori_expr_new_expr_map_.emplace(expr, new_expr);
    replaced_expr_queue_.push(expr);
  }
}

bool ArgsReplacer::ReplaceParentExprs()
{
  while (!replaced_expr_queue_.empty()) {
    Expr current_expr = replaced_expr_queue_.front();
    replaced_expr_queue_.pop();
    const Expr parent_expr = vars_infos_.at(current_expr).parent_size;
    if (!IsInExprInfo(vars_infos_, parent_expr)) {
      continue;
    }
    if (!vars_infos_.at(parent_expr).do_search) {  // 只替换待搜索变量
      GetSelfReplacedVars(parent_expr);
      continue;
    }
    // 如果当前已经被替换了的变量的父节点与当前轴没有整除约束，
    // 那么只需要判断当前变量是否做关于对齐值的变量替换
    if (expr_factors_map_.find(parent_expr) == expr_factors_map_.end()) {
      GetAlignReplacedVars(parent_expr);
    } else {
      GetFactorReplacedVars(parent_expr);
    }
  }
  return true;
}

void ArgsReplacer::ReplaceNaiveExpr()
{
  for (const auto& expr_info : vars_infos_) {
    if (ori_expr_new_expr_map_.find(expr_info.first) == ori_expr_new_expr_map_.end()) {
      if (!expr_info.second.do_search) {
        ori_expr_new_expr_map_.emplace(expr_info.first, expr_info.first);
        continue;
      }
      Expr new_expr = ReplaceCommonExpr(expr_info.first, expr_info.second.align, new_expr_ori_expr_map_);
      ori_expr_new_expr_map_.emplace(expr_info.first, new_expr);
    }
  }
}

void ArgsReplacer::Reset()
{
  ori_expr_new_expr_map_.clear();
  new_expr_ori_expr_map_.clear();
  factor_expr_map_.clear();
  std::queue<Expr> empty_queue;
  replaced_expr_queue_.swap(empty_queue);  
  expr_factors_map_.clear();
}
}  // namespace
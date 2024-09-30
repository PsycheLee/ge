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

#include "base/att_expr.h"

#include <queue>
#include <symengine/assumptions.h>
#include <symengine/functions.h>
#include <symengine/simplify.h>
#include <symengine/integer.h>
#include <symengine/real_double.h>

#include "base/expr_print_manager.h"
#include "base/att_const_values.h"
#include "common_utils/log.h"
namespace att {
const std::string kNullExpr = "null";

SymExpr GetExpr(const SymEngine::RCP<const SymEngine::Basic> &expr) {
  return std::make_shared<AttExpr>(expr);
}

bool AttExpr::Contains(const Expr &e) const {
  if (e == nullptr) {
    return false;
  }
  std::string cur_str = this->Str();
  std::string sub_str = e->Str();
  auto str_idx = cur_str.find(sub_str);
  if (str_idx == std::string::npos) {
    return false;
  }
  return true;
}

inline std::vector<Expr> GetTotalExprs(
  const std::array<std::vector<Expr>, kSizeTwo> &args) {
  std::vector<Expr> total_exprs;
  for (auto &arg : args[0]) {
    total_exprs.push_back(arg);
  }
  for (auto &arg : args[1]) {
    total_exprs.push_back(arg);
  }
  return total_exprs;
}

std::vector<std::shared_ptr<BaseExpr>> AttExpr::GetPrimaryArgs() const {
  std::set<Expr> single_args;
  auto total_args = GetTotalExprs(GetNonNegArgs());
  std::queue<Expr> args_queue;
  for (auto &arg : total_args) {
    args_queue.push(arg);
  }
  while (!args_queue.empty()) {
    auto arg = args_queue.front();
    args_queue.pop();
    auto arg_elements = GetTotalExprs(arg->GetNonNegArgs());
    if (arg_elements.size() == 0u) {
      single_args.insert(arg);
    }
    for (auto &element : arg_elements) {
      args_queue.push(element);
    }
  }
  std::vector<Expr> args_list(single_args.begin(), single_args.end());
  return args_list;
}

bool AttExpr::ContainVar(const Expr &e) const {
  if (e == nullptr) {
    return false;
  }
  auto e_args = GetTotalExprs(e->GetNonNegArgs());
  if (e_args.size() != 0u) {
    return false;
  }
  auto single_args = GetPrimaryArgs();
  for (auto &arg : single_args) {
    if (arg->Eq(e)) {
      return true;
    }
  }
  return false;
}

ExprType AttExpr::GetExprType() const {
  if (SymEngine::is_a<SymEngine::Integer>(*expr_)) {
    return ExprType::EXPR_CONSTANT;
  }
  if (SymEngine::is_a<SymEngine::Rational>(*expr_)) {
    return ExprType::EXPR_CONSTANT;
  }
  if (SymEngine::is_a<SymEngine::RealDouble>(*expr_)) {
    return ExprType::EXPR_CONSTANT;
  }
  if (SymEngine::is_a<SymEngine::Symbol>(*expr_)) {
    return ExprType::EXPR_VARIABLE;
  }
  return ExprType::EXPR_OPERATION;
}

OperationType AttExpr::GetOpType() const {
  if (SymEngine::is_a<SymEngine::Add>(*expr_)) {
    return OperationType::OP_ADD;
  }
  if (SymEngine::is_a<SymEngine::Mul>(*expr_)) {
    return OperationType::OP_MUL;
  }
  if (SymEngine::is_a<SymEngine::Max>(*expr_)) {
    return OperationType::OP_MAX;
  }
  if (SymEngine::is_a<SymEngine::Min>(*expr_)) {
    return OperationType::OP_MIN;
  }
  if (SymEngine::is_a<SymEngine::Pow>(*expr_)) {
    return OperationType::OP_POW;
  }
  if (SymEngine::is_a<SymEngine::Log>(*expr_)) {
    return OperationType::OP_LOG;
  }
  if (SymEngine::is_a<SymEngine::Ceiling>(*expr_)) {
    return OperationType::OP_CEIL;
  }
  if (SymEngine::is_a<SymEngine::FunctionSymbol>(*expr_)) {
    return OperationType::OP_SELF_DEFINED_FUNC;
  }
  return OperationType::OP_NONE;
}

bool AttExpr::Eq(const Expr &e) const {
  if (e == nullptr) {
    return false;
  }
  auto sym_expr = std::dynamic_pointer_cast<AttExpr>(e);
  if (sym_expr == nullptr) {
    return false;
  }
  return expr_->__eq__(*(sym_expr->expr_));
}

Expr AttExpr::Replace(const std::map<Expr, Expr> &replace_vars_map) const {
  std::map<SymExpr, SymExpr> sym_replace_vars;
  for (const auto &old_to_new_expr : replace_vars_map) {
    auto old_expr = std::dynamic_pointer_cast<AttExpr>(old_to_new_expr.first);
    auto new_expr = std::dynamic_pointer_cast<AttExpr>(old_to_new_expr.second);
    if ((old_expr != nullptr) && (new_expr != nullptr)) {
      sym_replace_vars.emplace(old_expr, new_expr);
    }
  }
  SymEngine::map_basic_basic toReplaceVars;
  for (const auto &old_to_new_expr : sym_replace_vars) {
    toReplaceVars.emplace(old_to_new_expr.first->expr_, old_to_new_expr.second->expr_);
  }
  auto replaced_expr = expr_->subs(toReplaceVars);
  return GetExpr(replaced_expr);
}

Expr AttExpr::Simplify() const {
  SymEngine::Assumptions cons = SymEngine::Assumptions(expr_attrs_);
  SymEngine::RCP<const SymEngine::Basic> simplified_expr = SymEngine::simplify(expr_, &cons);
  return GetExpr(simplified_expr);
}

std::string AttExpr::Str() const {
  if (expr_.is_null()) {
    return kNullExpr;
  }
  if (GetExprType() == ExprType::EXPR_CONSTANT) {
    if (SymEngine::is_a<SymEngine::Rational>(*expr_)) {
      const SymEngine::Rational &x = SymEngine::down_cast<const SymEngine::Rational &>(*expr_);
      auto dens = x.get_den();
      auto nums = x.get_num();
      return "(double)(" + nums->__str__() +")/(double)(" + dens->__str__() + ")";
    }
  }
  if (GetExprType() == ExprType::EXPR_OPERATION) {
    if (GetOpType() == OperationType::OP_NONE) {
      return expr_->__str__();
    }
    auto printer = ExprManager::GetInstance().GetPrinter(GetOpType());
    if (printer != nullptr) {
      return printer(GetArgs());
    }
  }
  return expr_->__str__();
}

std::vector<Expr> AttExpr::GetArgs() const {
  std::vector<Expr> args;
  if (expr_.is_null()) {
    return args;
  }
  auto args_vec = expr_->get_args();
  for (auto &arg : args_vec) {
    args.emplace_back(GetExpr(arg));
  }
  return args;
}

bool AttExpr::IsNegative() const {
  if (GetOpType() == OperationType::OP_MUL) {
    const SymEngine::Mul &x = SymEngine::down_cast<const SymEngine::Mul &>(*expr_);
    if (x.get_coef()->is_negative()) {
      return true;
    }
  }
  if (GetOpType() == OperationType::OP_POW) {
    const SymEngine::Pow &x = SymEngine::down_cast<const SymEngine::Pow &>(*expr_);
    if (SymEngine::is_a<SymEngine::Integer>(*x.get_exp())
        or SymEngine::is_a<SymEngine::Rational>(*x.get_exp())) {
      if (SymEngine::down_cast<const SymEngine::Number &>(*x.get_exp()).is_negative()) {
        return true;
      }
    }
  }
  return false;
}

Expr AttExpr::CreateFunc(const std::string &func_name,
                         const std::vector<Expr> &args) const {
  SymEngine::vec_basic args_list;
  std::string func_name_ = func_name;
  for (const auto &arg : args) {
    auto att_arg = std::dynamic_pointer_cast<AttExpr>(arg);
    if (att_arg == nullptr) {
      return nullptr;
    }
    args_list.push_back(att_arg->expr_);
  }
  auto func = SymEngine::make_rcp<const SymEngine::FunctionSymbol>(func_name_, args_list);
  return GetExpr(func);
}

std::array<std::vector<Expr>, kSizeTwo> AttExpr::GetNonNegArgs() const {
  std::array<std::vector<Expr>, kSizeTwo> args;
  auto &positive_args = args.front();
  auto &neg_args = args.back();
  auto total_args = GetArgs();
  if (GetOpType() == OperationType::OP_ADD) {
    const SymEngine::Add &x = SymEngine::down_cast<const SymEngine::Add&>(*expr_);
    if (not x.get_coef()->is_zero()) {
      positive_args.push_back(GetExpr(x.get_coef()));
    }
    for (const auto &p : x.get_dict()) {
      if (SymEngine::eq(*(p.second), *SymEngine::minus_one)) {
        neg_args.emplace_back(GetExpr(p.first));
      } else {
        if (SymEngine::eq(*p.second, *SymEngine::one)) {
            positive_args.push_back(GetExpr(p.first));
        } else {
            positive_args.push_back(Mul(GetExpr(p.first), GetExpr(p.second)));
        }
      }
    }
    return args;
  }
  if (GetOpType() == OperationType::OP_MUL) {
    const SymEngine::Mul &x = SymEngine::down_cast<const SymEngine::Mul &>(*expr_);
    if ((not x.get_coef()->is_zero()) and (not x.get_coef()->is_one())) {
      positive_args.push_back(GetExpr(x.get_coef()));
    }
    for (const auto &p : x.get_dict()) {
      if ((SymEngine::is_a<SymEngine::Integer>(*p.second) or SymEngine::is_a<SymEngine::Rational>(*p.second))
           and SymEngine::down_cast<const SymEngine::Number &>(*p.second).is_negative()) {
        SymEngine::RCP<const SymEngine::Basic> new_expr = SymEngine::pow(p.first, SymEngine::neg(p.second));
        neg_args.emplace_back(GetExpr(new_expr));
      } else {
        if (SymEngine::eq(*p.second, *SymEngine::one)) {
            positive_args.push_back(GetExpr(p.first));
        } else {
            positive_args.push_back(Pow(GetExpr(p.first), GetExpr(p.second)));
        }
      }
    }
    return args;
  }
  args[0] = total_args;
  return args;
}

std::string PrintIntExpPow(const Expr &base, const uint32_t exp) {
  std::string res_str = "(";
  for (uint32_t i = 0u; i < exp; ++i) {
    if (i > 0u) {
      res_str += " * " + base->Str();
      continue; 
    }
    res_str += base->Str();
  }
  return res_str + ")";
}

std::string GetDefaultPowPrint(const std::vector<Expr> &base_args) {
  const size_t base_idx = 0u;
  const size_t exp_idx = 1u;
  return "pow("
         + base_args[base_idx]->Str() + ", " + base_args[exp_idx]->Str()
         + ")";
}


std::string PrintAttPowExpr(const std::vector<Expr> &base_args) {
  const size_t base_idx = 0u;
  const size_t exp_idx = 1u;
  std::vector<SymExpr> args;
  for (const auto &arg : base_args) {
    auto new_arg = std::dynamic_pointer_cast<AttExpr>(arg);
    if (new_arg == nullptr) {
      return GetDefaultPowPrint(base_args);
    }
    args.push_back(new_arg);
  }
  if (args[base_idx]->expr_->__eq__(*(SymEngine::E))) {
    return "exp(" + args[exp_idx]->Str() + ")";
  }
  if (args[exp_idx]->expr_->__eq__(*SymEngine::rational(kNumOne, kNumTwo))) {
    return "sqrt(" + args[base_idx]->Str() + ")";
  }
  if (args[exp_idx]->expr_->__eq__(*SymEngine::integer(kNumOne))) {
    return "(" + args[base_idx]->Str() + ")";
  }
  if (SymEngine::is_a<SymEngine::Integer>(*(args[exp_idx]->expr_))) {
    const SymEngine::Integer &exp_arg =  SymEngine::down_cast<const SymEngine::Integer&>(*(args[exp_idx]->expr_));
    if (exp_arg.is_positive()) {
      return PrintIntExpPow(args[base_idx], exp_arg.as_uint());
    }
  }
  return GetDefaultPowPrint(base_args);
}
REGISTER_EXPR_PRINTER(OP_POW, PrintAttPowExpr);
}  // namespace att

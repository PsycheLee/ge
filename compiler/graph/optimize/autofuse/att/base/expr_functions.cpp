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

#include <symengine/assumptions.h>
#include <symengine/functions.h>
#include <symengine/simplify.h>
#include <symengine/integer.h>
#include <symengine/real_double.h>

#include "common_utils/log.h"
#include "base/att_const_values.h"
#include "base/base_expr.h"
#include "base/att_expr.h"
namespace att {

std::ostream &operator<<(std::ostream &os, const Expr &e) {
  if (e == nullptr) {
    return os;
  }
  os << e->Str();
  return os;
}

Expr ConstructExpr(const Expr &a, const Expr &b, const OperationType &type) {
  auto lhs_expr = std::dynamic_pointer_cast<AttExpr>(a);
  auto rhs_expr = std::dynamic_pointer_cast<AttExpr>(b);
  if ((lhs_expr == nullptr) or (rhs_expr == nullptr))  {
    return nullptr;
  }
  SymEngine::RCP<const SymEngine::Basic> expr;
  SymExpr res{nullptr};
  if (type == OperationType::OP_ADD) {
    expr = SymEngine::add(lhs_expr->expr_, rhs_expr->expr_);
  }
  if (type == OperationType::OP_SUB) {
    expr = SymEngine::sub(lhs_expr->expr_, rhs_expr->expr_);
  }
  if (type == OperationType::OP_MUL) {
    expr = SymEngine::mul(lhs_expr->expr_, rhs_expr->expr_);
  }
  if (type == OperationType::OP_DIV) {
    expr = SymEngine::div(lhs_expr->expr_, rhs_expr->expr_);
  }
  if (type == OperationType::OP_MAX) {
    expr = SymEngine::max({lhs_expr->expr_, rhs_expr->expr_});
  }
  if (type == OperationType::OP_MIN) {
    expr = SymEngine::min({lhs_expr->expr_, rhs_expr->expr_});
  }
  if (type == OperationType::OP_POW) {
    expr = SymEngine::pow(lhs_expr->expr_, rhs_expr->expr_);
  }
  if (type == OperationType::OP_LOG) {
    expr = SymEngine::log(rhs_expr->expr_, lhs_expr->expr_);
  }
  if (type == OperationType::OP_NONE) {
    return nullptr;
  }
  res = GetExpr(expr);
  if (res != nullptr) {
    res->expr_attrs_.insert(lhs_expr->expr_attrs_.begin(), lhs_expr->expr_attrs_.end());
    res->expr_attrs_.insert(rhs_expr->expr_attrs_.begin(), rhs_expr->expr_attrs_.end());
  }
  return res;
}

Expr Add(const Expr &a, const Expr &b) {
  if ((a == nullptr ) || (b == nullptr)) {
    return nullptr;
  }
  auto res = ConstructExpr(a, b, OperationType::OP_ADD);
  if (res != nullptr) {
    return res;
  }
  return GetExpr(SymEngine::add(SymEngine::symbol(a->Str()), SymEngine::symbol(b->Str())));
}

Expr Sub(const Expr &a, const Expr &b) {
  if ((a == nullptr ) || (b == nullptr)) {
    return nullptr;
  }
  auto res = ConstructExpr(a, b, OperationType::OP_SUB);
  if (res != nullptr) {
    return res;
  }
  return GetExpr(SymEngine::sub(SymEngine::symbol(a->Str()), SymEngine::symbol(b->Str())));
}

Expr Mul(const Expr &a, const Expr &b) {
  if ((a == nullptr ) || (b == nullptr)) {
    return nullptr;
  }
  auto res = ConstructExpr(a, b, OperationType::OP_MUL);
  if (res != nullptr) {
    return res;
  }
  return GetExpr(SymEngine::mul(SymEngine::symbol(a->Str()), SymEngine::symbol(b->Str())));
}

Expr Div(const Expr &a, const Expr &b) {
  if ((a == nullptr ) || (b == nullptr)) {
    return nullptr;
  }
  auto is_zero = b->Eq(DoubleImm(0.0)) || b->Eq(IntImm(0));
  if (is_zero) {
    ATTLOGW("Div 0!");
    return nullptr;
  }
  auto res = ConstructExpr(a, b, OperationType::OP_DIV);
  if (res != nullptr) {
    return res;
  }
  return GetExpr(SymEngine::div(SymEngine::symbol(a->Str()), SymEngine::symbol(b->Str())));
}

Expr Max(const Expr &a, const Expr &b) {
  if ((a == nullptr ) || (b == nullptr)) {
    return nullptr;
  }
  auto res = ConstructExpr(a, b, OperationType::OP_MAX);
  if (res != nullptr) {
    return res;
  }
  return GetExpr(SymEngine::max({SymEngine::symbol(a->Str()), SymEngine::symbol(b->Str())}));
}

Expr Min(const Expr &a, const Expr &b) {
  if ((a == nullptr ) || (b == nullptr)) {
    return nullptr;
  }
  auto res = ConstructExpr(a, b, OperationType::OP_MIN);
  if (res != nullptr) {
    return res;
  }
  return GetExpr(SymEngine::min({SymEngine::symbol(a->Str()), SymEngine::symbol(b->Str())}));
}

Expr Pow(const Expr &a, const Expr &b) {
  if ((a == nullptr ) || (b == nullptr)) {
    return nullptr;
  }
  auto res = ConstructExpr(a, b, OperationType::OP_POW);
  if (res != nullptr) {
    return res;
  }
  return GetExpr(SymEngine::pow(SymEngine::symbol(a->Str()), SymEngine::symbol(b->Str())));
}

Expr Log(const Expr &a, const Expr &b) {
  if ((a == nullptr ) || (b == nullptr)) {
    return nullptr;
  }
  auto res = ConstructExpr(a, b, OperationType::OP_LOG);
  if (res != nullptr) {
    return res;
  }
  return GetExpr(SymEngine::log(SymEngine::symbol(b->Str()), SymEngine::symbol(a->Str())));
}

Expr Log(const Expr &arg) {
  if (arg == nullptr) {
    return nullptr;
  }
  auto arg_expr = std::dynamic_pointer_cast<AttExpr>(arg);
  if (arg_expr != nullptr) {
    auto expr = SymEngine::log(arg_expr->expr_);
    return GetExpr(expr);
  }
  return GetExpr(SymEngine::log(SymEngine::symbol(arg->Str())));
}

Expr DoubleImm(const double value) {
  auto expr = SymEngine::real_double(value);
  return GetExpr(expr);
}

Expr IntImm(const int value) {
  auto expr = SymEngine::integer(value);
  return GetExpr(expr);
}

Expr IntImm(const int64_t value) {
  auto expr = SymEngine::integer(value);
  return GetExpr(expr);
}

Expr IntImm(const uint32_t value) {
  return IntImm(static_cast<int32_t>(value));
}

Expr Var(const std::string &value, bool positive, bool isInteger) {
  if (value == kNullStr) {
    ATTLOGW("Create null variable");
    return nullptr;
  }
  auto expr = SymEngine::symbol(value);
  auto res = GetExpr(expr);
  if (positive) {
    res->expr_attrs_.insert(SymEngine::Gt(expr, SymEngine::integer(0)));
  }
  if (isInteger) {
    res->expr_attrs_.insert(SymEngine::integers()->contains(expr));
  }
  return res;
}

Expr Rational(const int32_t a, const int32_t b) {
  auto expr = SymEngine::Rational::from_two_ints(a, b);
  return GetExpr(expr);
}

Expr Ceiling(const Expr &a) {
  if (a == nullptr) {
    return nullptr;
  }
  auto real_expr = std::dynamic_pointer_cast<AttExpr>(a);
  if (real_expr == nullptr) {
    return nullptr;
  }
  SymEngine::RCP<const SymEngine::Basic> expr = SymEngine::ceiling(real_expr->expr_);
  return GetExpr(expr);
}
}  // namespace att

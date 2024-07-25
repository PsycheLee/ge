/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "expr.h"
#include <algorithm>
#include <numeric>
#include <set>

namespace att {

// 后续需要统一改成表驱动的形式。
std::string OperatorExpr::ToString() const {
  // 需要判空
  std::string res;
  if (op_type_ == OP_MAX) {
    res = "max(" + lhs_->ToString() + ", " + rhs_->ToString() + ")";
    return res;
  }
  if (op_type_ == OP_MIN) {
    res = "min(" + lhs_->ToString() + ", " + rhs_->ToString() + ")";
    return res;
  }
  if (op_type_ == OP_ADD) {
    res = "(" + lhs_->ToString() + " + " + rhs_->ToString() + ")";
    return res;
  }
  if (op_type_ == OP_MUL) {
    res = "(" + lhs_->ToString() + " * " + rhs_->ToString() + ")";
    return res;
  }
  if (op_type_ == OP_DIV) {
    res = "(" + lhs_->ToString() + " / " + rhs_->ToString() + ")";
    return res;
  }
  if (op_type_ == OP_SUB) {
    res = "(" + lhs_->ToString() + " - " + rhs_->ToString() + ")";
    return res;
  }
  return res;
}

ostream& operator<<(ostream &os, const OperatorExpr &e) {
  os << e.ToString();
  return os;
}

ostream& operator<<(ostream &os, const OperatorExprPtr &e) {
  os << e->ToString();
  return os;
}

PolyExprPtr Mul(const PolyExprPtr &lhs, const PolyExprPtr &rhs) {
  PolyExprPtr res = MakeShared<OperatorExpr>(lhs, rhs, OP_MUL);
  return res;
}

PolyExprPtr Add(const PolyExprPtr &lhs, const PolyExprPtr &rhs) {
  OperatorExprPtr res = MakeShared<OperatorExpr>(lhs, rhs, OP_ADD);
  return res;
}

PolyExprPtr Max(const PolyExprPtr &lhs, const PolyExprPtr &rhs) {
  OperatorExprPtr res = MakeShared<OperatorExpr>(lhs, rhs, OP_MAX);
  return res;
}

PolyExprPtr Min(const PolyExprPtr &lhs, const PolyExprPtr &rhs) {
  OperatorExprPtr res = MakeShared<OperatorExpr>(lhs, rhs, OP_MIN);
  return res;
}

PolyExprPtr Div(const PolyExprPtr &lhs, const PolyExprPtr &rhs) {
  OperatorExprPtr res = MakeShared<OperatorExpr>(lhs, rhs, OP_DIV);
  return res;
}

PolyExprPtr Sub(const PolyExprPtr &lhs, const PolyExprPtr &rhs) {
  OperatorExprPtr res = MakeShared<OperatorExpr>(lhs, rhs, OP_SUB);
  return res;
}

PolyExprPtr UpdateExpr(PolyExprPtr &lhs, PolyExprPtr &rhs, OperationType type) {
  if (lhs == nullptr) {
    return rhs;
  }
  if (rhs == nullptr) {
    return lhs;
  }
  OperatorExprPtr res = MakeShared<OperatorExpr>(lhs, rhs, type);
  return res;
}

}  // namespace att
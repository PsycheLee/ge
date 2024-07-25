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
#ifndef GENERAL_TILING_GEN_EXPR_H_
#define GENERAL_TILING_GEN_EXPR_H_
#include <iostream>
#include <string>
#include <set>
#include <memory>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <numeric>
#include "log.h"

using ostream = std::ostream;

namespace att {
enum BITNUM : uint32_t {
  BIT_64 = 0,
  BIT_32,
  BIT_16,
  BIT_8
};

enum ExprType {
  EXPR_CONSTANT = 0,
  EXPR_VARIABLE,
  EXPR_OPERATION,
  EXPR_ERR
};

enum BaseExprType {
  BASE_INT = 0,
  BASE_UINT,
  BASE_FLOAT
};

enum OperationType {
  OP_ADD = 0,
  OP_MAX,
  OP_MIN,
  OP_MUL,
  OP_DIV,
  OP_SUB,
  OP_ERR
};

struct SplitExpr;
class PolyExpr {
public:
  PolyExpr() {}
  virtual ~PolyExpr() {}
  virtual ExprType GetExprType() const
  {
    return expr_type_;
  }
  virtual OperationType GetOpType() const
  {
    return op_type_;
  }
  virtual std::string GetName() const
  {
    return name_;
  }
  virtual BaseExprType GetBaseType() const
  {
    return base_type_;
  }
  virtual void SetValue(int64_t i)
  {
    num_ = i;
  }
  virtual float GetFloatValue() const
  {
    return float_num_;
  }
  virtual void SetFloatValue(float i)
  {
    float_num_ = i;
  }
  virtual std::string ToString() const
  {
    return name_;
  }
  virtual void SetStringValue(std::string &i)
  {
    name_ = i;
  }

  ExprType expr_type_;
  OperationType op_type_;
  BaseExprType base_type_;
  std::string name_;
  int64_t num_{1};
  float float_num_{1};
};
using PolyExprPtr = std::shared_ptr<PolyExpr>;

inline ostream& operator<<(ostream &os, const PolyExprPtr &e)
{
  os << e->ToString();
  return os;
}

enum EqualType {
  EQUAL = 0,
  LARGER,
  SMALLER,
  UNDEFINED
};

struct SplitExpr {
  std::vector<int64_t> constants;
  std::set<PolyExprPtr> vars;
  SplitExpr() {}
  int64_t GetCoff() const
  {
    return std::accumulate(constants.begin(), constants.end(), 1, std::multiplies<int64_t>());
  }
  SplitExpr(const SplitExpr &other)
  {
    constants = other.constants;
    vars = other.vars;
  }
  bool Merge(const SplitExpr &other)
  {
    if (vars == other.vars) {
      int64_t currentCoff = GetCoff();
      int64_t inComingCoff = other.GetCoff();
      int64_t newCoff = currentCoff + inComingCoff;
      constants.clear();
      constants.emplace_back(newCoff);
    } else {
      return false;
    }
    return true;
  }
  EqualType Compare(const SplitExpr &other) const
  {
    if (constants == other.constants && vars == other.vars) {
      return EqualType::EQUAL;
    }
    int64_t coff1 = GetCoff();
    int64_t coff2 = other.GetCoff();
    if (vars == other.vars) {
      if (coff1 == coff2) {
        return EqualType::EQUAL;
      }
      if (coff1 < coff2) {
        return EqualType::SMALLER;
      }
      if (coff1 > coff2) {
        return EqualType::LARGER;
      }
    }
    if (coff1 == coff2) {
      if (vars.size() <= other.vars.size()) {
        for (auto &var : vars) {
          if (other.vars.find(var) == other.vars.end()) {
            return EqualType::UNDEFINED;
          }
        }
        return EqualType::SMALLER;
      } else {
        for (auto &var : other.vars) {
          if (vars.find(var) == vars.end()) {
            return EqualType::UNDEFINED;
          }
        }
        return EqualType::LARGER;
      }
    }
    return EqualType::UNDEFINED;
  }
};

class ConstantExpr : public PolyExpr {
public:
  ConstantExpr()
  {
    expr_type_ = ExprType::EXPR_CONSTANT;
  }
};

class VariableExpr : public PolyExpr {
public:
  VariableExpr()
  {
    expr_type_ = ExprType::EXPR_VARIABLE;
  }
};

class FloatImmExpr : public ConstantExpr {
public:
  FloatImmExpr() : ConstantExpr()
  {
    base_type_ = BASE_FLOAT;
  }

  FloatImmExpr(const float i) : ConstantExpr(), value_(i)
  {
    base_type_ = BASE_FLOAT;
  }

  FloatImmExpr(const FloatImmExpr &other)
  {
    value_ = other.value_;
    expr_type_ = other.expr_type_;
    base_type_ = other.base_type_;
  }

  std::string ToString() const
  {
    std::string res = std::to_string(value_);
    return res;
  }

  float GetFloatValue() const override
  {
    return value_;
  }

  void SetFloatValue(float i) override
  {
    value_ = i;
  }

  bool operator<(const FloatImmExpr &a) const
  {
    if (value_ < a.value_) {
      return true;
    }
    return false;
  }
  float value_;

};
using FloatImmExprPtr = std::shared_ptr<FloatImmExpr>;

class IntImmExpr : public ConstantExpr {
public:
  IntImmExpr() : ConstantExpr()
  {
    base_type_ = BASE_INT;
  }

  IntImmExpr(const int32_t i) : ConstantExpr(), bit_size_(BIT_32), value_(i)
  {
    base_type_ = BASE_INT;
  }

  IntImmExpr(const int64_t i) : ConstantExpr(), bit_size_(BIT_64), value_(i)
  {
    base_type_ = BASE_INT;
  }

  IntImmExpr(const int8_t i) : ConstantExpr(), bit_size_(BIT_8), value_(i)
  {
    base_type_ = BASE_INT;
  }

  IntImmExpr(const IntImmExpr &other)
  {
    bit_size_ = other.bit_size_;
    value_ = other.value_;
    expr_type_ = other.expr_type_;
    base_type_ = other.base_type_;
  }

  std::string ToString() const
  {
    std::string res = std::to_string(value_);
    return res;
  }
  void SetValue(int64_t i) override
  {
    value_ = i;
  }

  bool operator==(const IntImmExpr &a) const
  {
    if (value_ == a.value_) {
      return true;
    }
    return false;
  }

  bool operator<(const IntImmExpr &a) const
  {
    if (value_ < a.value_) {
      return true;
    }
    return false;
  }

  uint32_t bit_size_{1U};
  int64_t value_;
};
using IntImmExprPtr = std::shared_ptr<IntImmExpr>;

inline PolyExprPtr IntImm(const BITNUM bit_size, const int32_t value)
{
  IntImmExprPtr res{nullptr};
  if (bit_size == BIT_64) {
    res = MakeShared<IntImmExpr>(static_cast<int64_t>(value));
    return res;
  }
  if (bit_size == BIT_32) {
    res = MakeShared<IntImmExpr>(static_cast<int32_t>(value));
    return res;
  }
  if (bit_size == BIT_8) {
    res = MakeShared<IntImmExpr>(static_cast<int8_t>(value));
    return res;
  }
  return res;
}

class UIntImmExpr : public ConstantExpr {
public:
  UIntImmExpr() : ConstantExpr()
  {
    base_type_ = BASE_UINT;
  }
  UIntImmExpr(const uint32_t i) : ConstantExpr(), bit_size_(BIT_32), value_(i)
  {
    base_type_ = BASE_UINT;
  }
  UIntImmExpr(const uint64_t i) : ConstantExpr(), bit_size_(BIT_64), value_(i)
  {
    base_type_ = BASE_UINT;
  }
  void SetValue(int64_t i) override
  {
    value_ = static_cast<uint64_t>(i);
  }
  UIntImmExpr(const uint8_t i) : ConstantExpr(), bit_size_(BIT_8), value_(i)
  {
    base_type_ = BASE_UINT;
  }
  UIntImmExpr(const UIntImmExpr &other)
  {
    bit_size_ = other.bit_size_;
    value_ = other.value_;
    expr_type_ = other.expr_type_;
    base_type_ = other.base_type_;
  }

  std::string ToString() const
  {
    std::string res = std::to_string(value_);
    return res;
  }

  bool operator==(const UIntImmExpr &a) const
  {
    if (value_ == a.value_) {
      return true;
    }
    return false;
  }

  bool operator<(const UIntImmExpr &a) const
  {
    if (value_ < a.value_) {
      return true;
    }
    return false;
  }

  uint32_t bit_size_{1U};
  uint64_t value_{1U};
};
using UIntImmExprPtr = std::shared_ptr<UIntImmExpr>;

inline PolyExprPtr UIntImm(const BITNUM bit_size, const uint32_t value)
{
  UIntImmExprPtr res{nullptr};
  if (bit_size == BIT_64) {
    res = MakeShared<UIntImmExpr>(static_cast<uint64_t>(value));
    return res;
  }
  if (bit_size == BIT_32) {
    res = MakeShared<UIntImmExpr>(static_cast<uint32_t>(value));
    return res;
  }
  if (bit_size == BIT_8) {
    res = MakeShared<UIntImmExpr>(static_cast<uint8_t>(value));
    return res;
  }
  return res;
}

class StringImmExpr : public VariableExpr {
public:
  StringImmExpr() : VariableExpr() {}

  StringImmExpr(const std::string &str) : VariableExpr(), value_(str) {}

  std::string ToString() const
  {
    return value_;
  }

  bool operator==(const StringImmExpr &a) const
  {
    if (value_ == a.value_) {
      return true;
    }
    return false;
  }

  bool operator<(const StringImmExpr &a) const
  {
    if (value_ < a.value_) {
      return true;
    }
    return false;
  }

  std::string GetName() const override
  {
    return value_;
  }

  std::string value_;
};
using StringImmExprPtr = std::shared_ptr<StringImmExpr>;

inline PolyExprPtr StringImm(const std::string &str)
{
  StringImmExprPtr res = MakeShared<StringImmExpr>(str);
  if (res == nullptr) {
  }
  return res;
}

class OperatorExpr : public PolyExpr {
public:
  OperatorExpr(const PolyExprPtr &lhs, const PolyExprPtr &rhs, OperationType type) : lhs_(lhs), rhs_(rhs)
  {
    expr_type_ = EXPR_OPERATION;
    op_type_ = type;
  }
  PolyExprPtr lhs_;
  PolyExprPtr rhs_;
  std::string ToString() const override;
};
using OperatorExprPtr = std::shared_ptr<OperatorExpr>;

// 下面接口没有判空校验，会coredump，统一采用下面UpdateExpr接口
PolyExprPtr Max(const PolyExprPtr &lhs, const PolyExprPtr &rhs);
PolyExprPtr Min(const PolyExprPtr &lhs, const PolyExprPtr &rhs);
PolyExprPtr Add(const PolyExprPtr &lhs, const PolyExprPtr &rhs);
PolyExprPtr Mul(const PolyExprPtr &lhs, const PolyExprPtr &rhs);
PolyExprPtr Div(const PolyExprPtr &lhs, const PolyExprPtr &rhs);
PolyExprPtr Sub(const PolyExprPtr &lhs, const PolyExprPtr &rhs);

PolyExprPtr UpdateExpr(PolyExprPtr &lhs, PolyExprPtr &rhs, OperationType type);

ostream& operator<<(ostream &os, const OperatorExpr &e);
ostream& operator<<(ostream &os, const OperatorExprPtr &e);

}
using Expr = att::PolyExprPtr;
#endif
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

#ifndef ATT_BASE_EXPR_H_
#define ATT_BASE_EXPR_H_

#include <memory>
#include <limits>
#include <string>
#include <vector>
#include <map>
#include <array>

namespace att{
const uint32_t kSizeTwo = 2;
enum ExprType : size_t {
  EXPR_CONSTANT = 0,
  EXPR_VARIABLE,
  EXPR_OPERATION,
  EXPR_NONE = std::numeric_limits<size_t>::max()
};

enum OperationType : size_t {
  OP_ADD = 0,
  OP_MAX,
  OP_MIN,
  OP_MUL,
  OP_SUB,  // sub:add(a, mul(-1, b)) in symengine
  OP_DIV,  // div:mul(a, pow(b, -1)) in symengine
  OP_POW,
  OP_LOG,  // div(log(arg), log(base)) -> mul(log(arg), pow(log(base), -1)) in symengine
  OP_CEIL,
  OP_SELF_DEFINED_FUNC,
  OP_NONE = std::numeric_limits<size_t>::max()
};

class BaseExpr {
 public:
  BaseExpr() {}
  virtual ~BaseExpr() {}
  BaseExpr(const BaseExpr&) = delete;
  BaseExpr(BaseExpr&&) = delete;
  BaseExpr &operator=(const BaseExpr&) = delete;
  BaseExpr &operator=(BaseExpr&&) = delete;
  /**
   * @brief 将表达式转换成字符串
   */
  virtual std::string Str() const = 0;
  /**
   * @brief 获取表达式的类型
   */
  virtual ExprType GetExprType() const = 0;
  /**
   * @brief 获取表达式的计算类型
   */
  virtual OperationType GetOpType() const = 0;
  /**
   * @brief 对当前表达式中的表达式进行替换，例如 y= x+2. y.replace({x, 2*x}) -> y = 2*x + 2
   *        注意当前symengine对div sub的表达式替换能力有缺失，需要用户自己保证，例如x/y*z->Replace({{x/y, m}})会替换失败
   * @param map<Expr, Epxr> key被替换的表达式，value待替换的表达式 
   */
  virtual std::shared_ptr<BaseExpr> Replace(const std::map<std::shared_ptr<BaseExpr>,
    std::shared_ptr<BaseExpr>> &replaceVarsMap) const = 0;
  /**
   * @brief 对当前表达式进行化简。例如2+x+4 -> 6+x
   */
  virtual std::shared_ptr<BaseExpr> Simplify() const = 0;
  /**
   * @brief 判断当前表达式字符串中是否含有表达式e的子字符串，例如max((x+2), (4*y)) 含有 x和y
   */
  virtual bool Contains(const std::shared_ptr<BaseExpr> &e) const = 0;
  virtual bool ContainVar(const std::shared_ptr<BaseExpr> &e) const = 0;
  /**
   * @brief 判断两个Expr是否相等
   */
  virtual bool Eq(const std::shared_ptr<BaseExpr> &e) const = 0;
  /**
   * @brief 返回当前Expr的参数，例如 x+y 返回{x, y}
   */
  virtual std::vector<std::shared_ptr<BaseExpr>> GetArgs() const = 0;
  /**
   * @brief 获取当前Expr的参数中的参数，区分正负参数
   * @return array, 第一项为系数为正的参数，第二项为系数为负的参数
   */
  virtual std::array<std::vector<std::shared_ptr<BaseExpr>>, kSizeTwo> GetNonNegArgs() const = 0;
  /**
   * @brief 获取表达式最基础的元素。例如x - (y * z)，返回{x, y, z}, 注意该接口没有依据字符去重
   */
  virtual std::vector<std::shared_ptr<BaseExpr>> GetPrimaryArgs() const = 0;
  /**
   * @brief 判断当前表达式的系数是否为负数。例如 -1 * x, -1 * (x+y), pow(x, -1), pow(log(x), -1/2)
   *        只支持pow和mul两种表达式的判断。其他表达式返回false；
   */
  virtual bool IsNegative() const = 0;
  virtual std::shared_ptr<BaseExpr> CreateFunc(const std::string &func_name,
                                               const std::vector<std::shared_ptr<BaseExpr>> &args) const = 0;
};

using Expr = std::shared_ptr<BaseExpr>;

struct ExprCmp {
  bool operator()(const Expr &lhs, const Expr &rhs) const
  {
    if (lhs == nullptr) {
      return true;
    }
    if (rhs == nullptr) {
      return false;
    }
    std::string lhs_str = lhs->Str();
    std::string rhs_str = rhs->Str();
    auto cmp_res = lhs_str.compare(rhs_str);
    if (cmp_res < 0) {
      return true;
    }
    return false;
  }
};

std::ostream &operator<<(std::ostream &os, const Expr &e);
Expr Add(const Expr &a, const Expr &b);
Expr Sub(const Expr &a, const Expr &b);
Expr Mul(const Expr &a, const Expr &b);
Expr Div(const Expr &a, const Expr &b);
Expr Max(const Expr &a, const Expr &b);
Expr Min(const Expr &a, const Expr &b);
Expr Pow(const Expr &base, const Expr &arg);
// 默认以E为底
Expr Log(const Expr &arg);
Expr Log(const Expr &base, const Expr &arg);
// 创建一个空的符号，symengine并不会报错，即程序不会崩溃，但是结果不对，当前会报warning
Expr Var(const std::string &name, bool positive = true, bool isInteger = true);
Expr Rational(const int32_t, const int32_t);  // 分数
/**
 * @brief 创建一个double类型的AttExpr的智能指针
 */
Expr DoubleImm(const double);
Expr IntImm(const int32_t);
Expr IntImm(const uint32_t);
Expr IntImm(const int64_t);
Expr Ceiling(const Expr &a);
}  // namepsace att
#endif  // ATTT_BASIC_EXPR_H_
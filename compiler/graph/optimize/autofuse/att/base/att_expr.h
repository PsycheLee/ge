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

#ifndef ATT_BASE_ATT_EXPR_H_
#define ATT_BASE_ATT_EXPR_H_
#include <memory>
#include <string>
#include <vector>
#include <map>
#include <array>
#include <symengine/basic.h>
#include <symengine/dict.h>

#include "base/base_expr.h"
namespace att {
class AttExpr : public BaseExpr {
 public:
  AttExpr() : BaseExpr() {}
  explicit AttExpr(const SymEngine::RCP<const SymEngine::Basic> &e) : BaseExpr(), expr_(e) {}
  virtual ~AttExpr() {}
  /**
   * @brief 将表达式转换成字符串
   */
  virtual std::string Str() const override;
  /**
   * @brief 获取表达式的类型
   */
  virtual ExprType GetExprType() const override;
  /**
   * @brief 获取表达式的计算类型
   */
  virtual OperationType GetOpType() const override;
  /**
   * @brief 对当前表达式中的表达式进行替换，例如 y= x+2. y.replace({x, 2*x}) -> y = 2*x + 2
   * @param map<Expr, Epxr> key被替换的表达式，value待替换的表达式 
   */
  Expr Replace(const std::map<Expr, Expr> &replaceVarsMap) const override;
  /**
   * @brief 对当前表达式进行化简。例如2+x+4 -> 6+x
   */
  virtual Expr Simplify() const override;
  /**
   * @brief 判断当前表达式中是否含有子表达式e，例如max((x+2), (4*y)) 含有 x和y
   *        注意，子表达式要一一对应。
   */
  virtual bool Contains(const Expr &e) const override;
  bool ContainVar(const Expr &e) const override;
  /**
   * @brief 判断两个Expr是否相等
   */
  virtual bool Eq(const Expr &e) const override;
  /**
   * @brief 返回当前Expr的参数，例如 x+y 返回{x, y}
   *        注意 - 1. 与symengine能力保持同步，GetArgs不保序。例如x/y 返回可能为{y/x}
   *               2. 与symengine能力保持同步，对于SUB/DIV/LOG三类计算类型，分别用add/mul/pow替换
   *                  具体而言， x-y 返回{(-1*y), x}, x/y 返回 (pow(y, -1), x), logx(y)返回(log(y), pow(log(x), -1))
   *               3. 参数个数：add/mul/max/min 参数个数由任意个(>=1), pow参数只有两个(base, exp)，log参数只有一个
   */
  virtual std::vector<Expr> GetArgs() const override;
  /**
   * @brief 获取当前Expr的参数中的参数，区分正负参数
   *  主要处理以下三种情况：
   *  1. x-y 实际表达为x+(-1*y) 返回{{x},{y}}
   *  2. x/y 实际表达为x*pow(y, -1), 返回{{x}, {y}}
   *  3. logx(y)实际表达为mul(log(x), pow(log(y), -1)), 返回{{log(x)}, {log(y)}}
   * @return array, 第一项为系数为正的参数，第二项为系数为负的参数
   */
  virtual std::array<std::vector<Expr>, kSizeTwo> GetNonNegArgs() const override;
  std::vector<std::shared_ptr<BaseExpr>> GetPrimaryArgs() const override;
  /**
   * @brief 判断当前表达式的系数是否为负数。例如 -1 * x, -1 * (x+y), pow(x, -1), pow(log(x), -1/2)
   *        只支持pow和mul两种表达式的判断。其他表达式返回false；
   */
  virtual bool IsNegative() const override;
  /**
   * @brief 创建自定义函数，例如createfunc("myfun", {x, y}) -> myfun(x, y)
   */
  Expr CreateFunc(const std::string &func_name, const std::vector<Expr> &args) const override;
  SymEngine::RCP<const SymEngine::Basic> expr_;
  // 用来断言字符的属性，例如字符对应的取值是正整数。
  SymEngine::set_basic expr_attrs_;
};

using SymExpr = std::shared_ptr<AttExpr>;
SymExpr GetExpr(const SymEngine::RCP<const SymEngine::Basic> &expr);
}  // namespace att

#endif  // ATT_BASE_ATT_EXPR_H_
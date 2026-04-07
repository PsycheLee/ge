/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ATT_TERNARY_OP_H_
#define ATT_TERNARY_OP_H_

#include <memory>
#include <stack>
#include <string>
#include <utility>
#include <variant>
#include <vector>
#include "base/base_types.h"
#include "framework/common/debug/ge_log.h"

namespace att {
enum class CondType : int32_t {
  K_EQ = 0,
  K_LT,
  K_GT,
  K_LE,
  K_GE,
};

class IfCase {
 public:
  explicit IfCase(const Expr &exp) : expr_(exp) {}
  IfCase(const CondType &type_cond, const Expr &left_cond,
        const Expr &right_cond, std::shared_ptr<IfCase> &&if_case_a,
        std::shared_ptr<IfCase> &&if_case_b) : cond_type_(type_cond), cond_left_(left_cond),
        cond_right_(right_cond) {
    choice_a_ = std::move(if_case_a);
    choice_b_ = std::move(if_case_b);
  }
  std::string GetStr() const;
  std::shared_ptr<IfCase> DeepCopy() const;
  void Replace(const std::vector<std::pair<Expr, Expr>> &replace_vars);
  void GetUsedArgs(std::vector<Expr> &used_args) const;
  bool IsLeaf() const { return choice_b_ == nullptr; }
  const Expr &GetExpr() const { return expr_; }
  const Expr &GetCondLeft() const { return cond_left_; }
  const Expr &GetCondRight() const { return cond_right_; }
  CondType GetCondType() const { return cond_type_; }
  std::shared_ptr<IfCase> GetChoiceA() const { return choice_a_; }
  std::shared_ptr<IfCase> GetChoiceB() const { return choice_b_; }
  void SetCondLabel(const std::string &label) { cond_label_ = label; }
  const std::string &GetCondLabel() const { return cond_label_; }
 private:
  CondType cond_type_{};
  Expr cond_left_;
  Expr cond_right_;
  Expr expr_;
  std::string cond_label_;
  std::shared_ptr<IfCase> choice_a_;
  std::shared_ptr<IfCase> choice_b_;
};

enum class PerfValueType : int32_t {
  kBool = 0,
  kDouble,
  kInt64,
};

struct PerfExprRef {
  Expr expr;
};

struct PerfIfStmt;
struct PerfBlock;

struct PerfInlineBranchExpr {
  std::string var_name;
  std::string cond_name;
  PerfExprRef true_expr;
  PerfExprRef false_expr;
};

struct PerfDeclStmt {
  std::string var_name;
  PerfValueType value_type{PerfValueType::kDouble};
  PerfExprRef init_expr{};
  bool has_init{false};
};

struct PerfInlineBranchDecl {
  std::string var_name;
  PerfValueType value_type{PerfValueType::kDouble};
  std::string cond_name;
  PerfExprRef true_expr;
  PerfExprRef false_expr;
};

struct PerfAssignStmt {
  std::string var_name;
  PerfExprRef expr;
};

using PerfStmt =
    std::variant<PerfDeclStmt, PerfInlineBranchDecl, PerfAssignStmt, PerfInlineBranchExpr, std::shared_ptr<PerfIfStmt>>;

struct PerfBlock {
  std::vector<PerfStmt> stmts;
};

struct PerfIfStmt {
  std::string cond_name;
  PerfExprRef cond_expr;
  std::shared_ptr<PerfBlock> true_block;
  std::shared_ptr<PerfBlock> false_block;
};

struct StructuredPerfDecl {
  std::string result_var_name;
  PerfValueType result_type{PerfValueType::kDouble};
  PerfBlock block;
};

class TernaryOp {
public:
  TernaryOp() = default;
  explicit TernaryOp(const Expr &expr);
  TernaryOp(const CondType &cond_type, const Expr &cond_left, 
        const Expr &cond_right, const Expr &choice_a, const Expr &choice_b);
  TernaryOp(const Expr &var, std::shared_ptr<IfCase> &&op, 
          const std::vector<Expr> &related);
  TernaryOp(const CondType &cond_type, const Expr &cond_left, const Expr &cond_right, 
          std::shared_ptr<IfCase> &&if_case_a, std::shared_ptr<IfCase> &&if_case_b);
  TernaryOp(const CondType &cond_type, const Expr &cond_left, const Expr &cond_right, 
          const TernaryOp &ternary_op_a, const TernaryOp &ternary_op_b);
  Expr GetVariable() const;
  std::string GetTernaryOpStr() const;
  std::vector<Expr> GetRelatedVars() const;
  TernaryOp DeepCopy() const;
  std::shared_ptr<IfCase> DeepCopyIfCase() const;
  void SetVariable(const Expr &expr);
  void SetDescription(const std::string &desc);
  std::string GetDescription() const;
  void SetCondLabel(const std::string &label);
  void UpdateRelatedVars(const std::vector<std::pair<Expr, Expr>> &replace_vars);
  void Replace(const std::vector<std::pair<Expr, Expr>> &replace_vars);
  StructuredPerfDecl BuildStructuredPerfDecl(const std::string &var_name) const;
  std::string GetStructuredPerfCanonicalKey(const StructuredPerfDecl &decl) const;
private:
  Expr variable_;
  std::string description_;  // 描述信息（包含形状），用于注释显示
  std::string cond_label_;   // 条件语义标签，structured decomposition 经 perf_expr_semantic 命名
  std::shared_ptr<IfCase> ternary_op_;
  std::vector<Expr> related_vars_;
};

std::vector<std::pair<Expr, Expr>> ConcursiveReplaceVars(const std::map<Expr, TernaryOp, ExprCmp> &ternary_ops); 
std::map<Expr, std::vector<Expr>, ExprCmp> ConcursiveRelatedVars(const std::map<Expr, TernaryOp, ExprCmp> &ternary_ops);
void GetPerfVar(const std::string &prefix, Expr &res, const std::map<Expr, TernaryOp, ExprCmp> &ternary_ops);
}  // namespace att
#endif  // ATT_TERNARY_OP_H_



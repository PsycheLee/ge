/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "ternary_op.h"
#include "../generator/solver_pass_gen/solver_gen.h"
#include <cmath>

namespace att {
namespace {
void AddUsedArgs(const Expr &expr, std::vector<Expr> &used_args) {
  for (const auto &arg : expr.FreeSymbols()) {
    used_args.emplace_back(arg);
  }
}
}  // namespace

std::string IfCase::GetStr() const {
  if (choice_b_ == nullptr) {
    return Str(expr_);
  } else {
    std::string cond_str;
    if (cond_type_ == CondType::K_EQ) {
      cond_str = "IsEqual(" + Str(cond_left_) + ", " + Str(cond_right_) + ")";
    } else if (cond_type_ == CondType::K_LT) {
      cond_str = Str(cond_left_) + " < " + Str(cond_right_);
    } else if (cond_type_ == CondType::K_GT) {
      cond_str = Str(cond_left_) + " > " + Str(cond_right_);
    } else if (cond_type_ == CondType::K_LE) {
      cond_str = Str(cond_left_) + " <= " + Str(cond_right_);
    } else if (cond_type_ == CondType::K_GE) {
      cond_str = Str(cond_left_) + " >= " + Str(cond_right_);
    }
    return "TernaryOp(" + cond_str + ", " + choice_a_->GetStr() + ", " + choice_b_->GetStr() + ")";
  }
}

void IfCase::Replace(const std::vector<std::pair<Expr, Expr>> &replace_vars) {
  if (choice_b_ != nullptr) {
    cond_left_ = cond_left_.Replace(replace_vars);
    cond_right_ = cond_right_.Replace(replace_vars);
    choice_a_->Replace(replace_vars);
    choice_b_->Replace(replace_vars);
  } else {
    expr_ = expr_.Replace(replace_vars);
  }
}

std::shared_ptr<IfCase> IfCase::DeepCopy() const {
  if (choice_b_ == nullptr) {
    auto copy = std::make_shared<IfCase>(expr_);
    copy->cond_label_ = cond_label_;
    return copy;
  }
  auto copy = std::make_shared<IfCase>(cond_type_, cond_left_, cond_right_, choice_a_->DeepCopy(), choice_b_->DeepCopy());
  copy->cond_label_ = cond_label_;
  return copy;
}

void IfCase::GetUsedArgs(std::vector<Expr> &used_args) const {
  if (choice_b_ != nullptr) {
    AddUsedArgs(cond_left_, used_args);
    AddUsedArgs(cond_right_, used_args);
    choice_a_->GetUsedArgs(used_args);
    choice_b_->GetUsedArgs(used_args);
  } else {
    AddUsedArgs(expr_, used_args);
  }
}

TernaryOp::TernaryOp(const Expr &expr) {
  ternary_op_ = std::make_shared<IfCase>(expr);
  AddUsedArgs(expr, related_vars_);
}

TernaryOp::TernaryOp(const CondType &cond_type, const Expr &cond_left, const Expr &cond_right, const Expr &choice_a,
                     const Expr &choice_b) {
  ternary_op_ =
      std::make_shared<IfCase>(cond_type, cond_left, cond_right, std::make_shared<IfCase>(choice_a),
                               std::make_shared<IfCase>(choice_b));
  AddUsedArgs(cond_left, related_vars_);
  AddUsedArgs(cond_right, related_vars_);
  AddUsedArgs(choice_a, related_vars_);
  AddUsedArgs(choice_b, related_vars_);
}

TernaryOp::TernaryOp(const CondType &cond_type, const Expr &cond_left, const Expr &cond_right,
                     std::shared_ptr<IfCase> &&if_case_a, std::shared_ptr<IfCase> &&if_case_b) {
  ternary_op_ = std::make_shared<IfCase>(cond_type, cond_left, cond_right, std::move(if_case_a), std::move(if_case_b));
  ternary_op_->GetUsedArgs(related_vars_);
}

TernaryOp::TernaryOp(const Expr &var, std::shared_ptr<IfCase> &&op, const std::vector<Expr> &related) {
  variable_ = var;
  ternary_op_ = std::move(op);
  for (const auto &arg : related) {
    related_vars_.emplace_back(arg);
  }
}

TernaryOp::TernaryOp(const CondType &cond_type, const Expr &cond_left, const Expr &cond_right,
                     const TernaryOp &ternary_op_a, const TernaryOp &ternary_op_b) {
  ternary_op_ = std::make_shared<IfCase>(cond_type, cond_left, cond_right, ternary_op_a.DeepCopyIfCase(),
                                         ternary_op_b.DeepCopyIfCase());
  for (const auto &var : ternary_op_a.GetRelatedVars()) {
    related_vars_.emplace_back(var);
  }
  for (const auto &var : ternary_op_b.GetRelatedVars()) {
    related_vars_.emplace_back(var);
  }
  AddUsedArgs(cond_left, related_vars_);
  AddUsedArgs(cond_right, related_vars_);
}

void TernaryOp::SetVariable(const Expr &expr) {
  variable_ = expr;
}

void TernaryOp::SetDescription(const std::string &desc) {
  description_ = desc;
}

std::string TernaryOp::GetDescription() const {
  return description_;
}

Expr TernaryOp::GetVariable() const {
  return variable_;
}

std::string TernaryOp::GetTernaryOpStr() const {
  return ternary_op_->GetStr();
}

void TernaryOp::UpdateRelatedVars(const std::vector<std::pair<Expr, Expr>> &replace_vars) {
  ExprExprMap replace_ops;
  for (const auto &pair : replace_vars) {
    replace_ops[pair.first] = pair.second;
  }
  std::vector<Expr> new_related_vars;
  for (const auto &var : related_vars_) {
    auto iter = replace_ops.find(var);
    if (iter != replace_ops.end()) {
      new_related_vars.emplace_back(iter->second);
    } else {
      new_related_vars.emplace_back(var);
    }
  }
  related_vars_ = new_related_vars;
}

void TernaryOp::Replace(const std::vector<std::pair<Expr, Expr>> &replace_vars) {
  ternary_op_->Replace(replace_vars);
  ExprExprMap vars_map;
  std::vector<Expr> new_related_vars;
  for (const auto &pair : replace_vars) {
    vars_map[pair.first] = pair.second;
  }
  for (const auto &var : related_vars_) {
    auto iter = vars_map.find(var);
    if (iter != vars_map.end()) {
      for (const auto &arg : iter->second.FreeSymbols()) {
        new_related_vars.emplace_back(arg);
      }
    } else {
      new_related_vars.emplace_back(var);
    }
  }
  related_vars_ = new_related_vars;
}

std::vector<Expr> TernaryOp::GetRelatedVars() const {
  std::vector<Expr> res;
  for (const auto &var : related_vars_) {
    res.emplace_back(var);
  }
  return res;
}

TernaryOp TernaryOp::DeepCopy() const {
  TernaryOp copy(variable_, ternary_op_->DeepCopy(), related_vars_);
  copy.description_ = description_;
  copy.cond_label_ = cond_label_;
  return copy;
}

std::shared_ptr<IfCase> TernaryOp::DeepCopyIfCase() const {
  return ternary_op_->DeepCopy();
}

namespace {
bool InTernaryOps(const TernaryOp &ternary_op, const std::map<Expr, TernaryOp, ExprCmp> &ternary_ops,
                  const ExprExprMap &res, std::stack<Expr> &replace_stack) {
  bool ret = false;
  for (const auto &args : ternary_op.GetRelatedVars()) {
    if (ternary_ops.find(args) != ternary_ops.end() && res.find(args) == res.end()) {
      ret = true;
      replace_stack.push(args);
    }
  }
  return ret;
}

void AddRelatedVars(const Expr &expr, const TernaryOp &ternary_op, const std::map<Expr, TernaryOp, ExprCmp> &ternary_ops,
                    std::map<Expr, std::vector<Expr>, ExprCmp> &res) {
  std::vector<Expr> related_vars;
  for (const auto &arg : ternary_op.GetRelatedVars()) {
    if (const auto iter = ternary_ops.find(arg); iter != ternary_ops.end()) {
      if (res.find(arg) == res.end()) {
        AddRelatedVars(arg, iter->second, ternary_ops, res);
      }
      for (const auto &var : res.at(arg)) {
        related_vars.emplace_back(var);
      }
    } else {
      related_vars.emplace_back(arg);
    }
  }
  res[expr] = related_vars;
}
}  // namespace

std::vector<std::pair<Expr, Expr>> ConcursiveReplaceVars(const std::map<Expr, TernaryOp, ExprCmp> &ternary_ops) {
  Expr cur_var;
  Expr replace_var;
  ExprExprMap res;
  TernaryOp cur_ternary_op;
  std::stack<Expr> replace_stack;
  std::vector<std::pair<Expr, Expr>> replace_vars;
  for (const auto &pair : ternary_ops) {
    if (res.find(pair.first) != res.end()) {
      continue;
    }
    InTernaryOps(pair.second, ternary_ops, res, replace_stack);
    while (!replace_stack.empty()) {
      cur_var = replace_stack.top();
      cur_ternary_op = ternary_ops.at(cur_var).DeepCopy();
      if (!InTernaryOps(cur_ternary_op, ternary_ops, res, replace_stack)) {
        cur_ternary_op.Replace(replace_vars);
        replace_var = CreateExpr(cur_ternary_op.GetTernaryOpStr().c_str());
        res[cur_var] = replace_var;
        replace_vars.emplace_back(std::make_pair(cur_var, replace_var));
        GELOGD("Make concursive replace [%s] -> [%s].", Str(cur_var).c_str(), Str(replace_var).c_str());
        replace_stack.pop();
      }
    }
    cur_var = pair.first;
    cur_ternary_op = pair.second.DeepCopy();
    cur_ternary_op.Replace(replace_vars);
    replace_var = CreateExpr(cur_ternary_op.GetTernaryOpStr().c_str());
    res[cur_var] = replace_var;
    replace_vars.emplace_back(std::make_pair(cur_var, replace_var));
    GELOGD("Make concursive replace [%s] -> [%s].", Str(cur_var).c_str(), Str(replace_var).c_str());
  }
  return replace_vars;
}

std::map<Expr, std::vector<Expr>, ExprCmp> ConcursiveRelatedVars(const std::map<Expr, TernaryOp, ExprCmp> &ternary_ops) {
  std::vector<Expr> cur_related;
  std::map<Expr, std::vector<Expr>, ExprCmp> res;
  for (const auto &pair : ternary_ops) {
    if (res.find(pair.first) != res.end()) {
      continue;
    }
    AddRelatedVars(pair.first, pair.second, ternary_ops, res);
  }
  for (const auto &pair : res) {
    GELOGD("Make concursive vars [%s]:{%s}.", Str(pair.first).c_str(), GetVecString(pair.second).c_str());
  }
  return res;
}

void GetPerfVar(const std::string &prefix, Expr &res, const std::map<Expr, TernaryOp, ExprCmp> &ternary_ops) {
  uint32_t idx = 0;
  std::string perf_name = prefix;
  res = CreateExpr(perf_name.c_str());
  while (ternary_ops.find(res) != ternary_ops.end()) {
    perf_name = prefix + std::to_string(++idx);
    res = CreateExpr(perf_name.c_str());
  }
}

namespace {
constexpr size_t kLeafExprMaxInlineLen = 60U;
constexpr char kCanonicalTargetName[] = "structured_perf_target";
constexpr char kCanonicalPrefix[] = "structured_perf";

std::string CondToStr(CondType type, const Expr &left, const Expr &right) {
  if (type == CondType::K_EQ) {
    return "IsEqual(" + GetSmoothString(Str(left)) + ", " + GetSmoothString(Str(right)) + ")";
  } else if (type == CondType::K_LT) {
    return GetSmoothString(Str(left)) + " < " + GetSmoothString(Str(right));
  } else if (type == CondType::K_GT) {
    return GetSmoothString(Str(left)) + " > " + GetSmoothString(Str(right));
  } else if (type == CondType::K_LE) {
    return GetSmoothString(Str(left)) + " <= " + GetSmoothString(Str(right));
  } else {
    return GetSmoothString(Str(left)) + " >= " + GetSmoothString(Str(right));
  }
}

bool TryParseConstStr(const std::string &s, double &val) {
  if (s == "False") {
    val = 0.0;
    return true;
  }
  if (s == "True") {
    val = 1.0;
    return true;
  }
  try {
    size_t pos = 0;
    val = std::stod(s, &pos);
    return pos == s.size();
  } catch (...) {
    return false;
  }
}

bool TryEvalConstCond(CondType type, const Expr &left, const Expr &right, bool &result) {
  double lv = 0.0;
  double rv = 0.0;
  const bool lv_ok = TryParseConstStr(Str(left), lv);
  const bool rv_ok = TryParseConstStr(Str(right), rv);
  if (!lv_ok || !rv_ok) {
    return false;
  }
  switch (type) {
    case CondType::K_EQ:
      result = std::fabs(lv - rv) < 1e-9;
      break;
    case CondType::K_LT:
      result = (lv < rv);
      break;
    case CondType::K_GT:
      result = (lv > rv);
      break;
    case CondType::K_LE:
      result = (lv <= rv);
      break;
    default:
      result = (lv >= rv);
      break;
  }
  return true;
}

std::string MakeIndentedLine(const size_t indent, const std::string &line) {
  return std::string(indent, ' ') + line + "\n";
}

std::string NextGeneratedName(const std::string &prefix, const std::string &suffix, int &counter) {
  return prefix + "_" + suffix + std::to_string(counter++);
}

std::string BuildCondFallbackLabel(const IfCase &node) {
  return CondToStr(node.GetCondType(), node.GetCondLeft(), node.GetCondRight());
}

std::string ResolveCondLabel(const TernaryOp &op, const IfCase &node) {
  if (!node.GetCondLabel().empty()) {
    return node.GetCondLabel();
  }
  if (!op.GetCondLabel().empty()) {
    return op.GetCondLabel();
  }
  return BuildCondFallbackLabel(node);
}

void AddDeclareStmt(PerfBlock &block, const std::string &type, const std::string &name, const std::string &expr) {
  PerfStmt stmt;
  stmt.kind = PerfStmt::Kind::kDeclare;
  stmt.type = type;
  stmt.name = name;
  stmt.expr = expr;
  block.stmts.emplace_back(std::move(stmt));
}

void AddAssignStmt(PerfBlock &block, const std::string &name, const std::string &expr) {
  PerfStmt stmt;
  stmt.kind = PerfStmt::Kind::kAssign;
  stmt.name = name;
  stmt.expr = expr;
  block.stmts.emplace_back(std::move(stmt));
}

void AddIfStmt(PerfBlock &block, const std::string &cond_expr, const std::string &comment, PerfBlock true_block,
               PerfBlock false_block) {
  PerfStmt stmt;
  stmt.kind = PerfStmt::Kind::kIf;
  stmt.expr = cond_expr;
  stmt.comment = comment;
  stmt.true_block = std::make_shared<PerfBlock>(std::move(true_block));
  stmt.false_block = std::make_shared<PerfBlock>(std::move(false_block));
  block.stmts.emplace_back(std::move(stmt));
}

void BuildStructuredBlock(const TernaryOp &op, const IfCase &node, const std::string &target_name,
                          const std::string &prefix, int &counter, PerfBlock &block) {
  if (node.IsLeaf()) {
    const std::string leaf_expr = GetSmoothString(Str(node.GetExpr()));
    if (leaf_expr.length() <= kLeafExprMaxInlineLen) {
      AddAssignStmt(block, target_name, leaf_expr);
      return;
    }
    const std::string case_name = NextGeneratedName(prefix, "case", counter);
    AddDeclareStmt(block, "double", case_name, leaf_expr);
    AddAssignStmt(block, target_name, case_name);
    return;
  }

  if (bool const_result = false;
      TryEvalConstCond(node.GetCondType(), node.GetCondLeft(), node.GetCondRight(), const_result)) {
    const IfCase &taken = const_result ? *node.GetChoiceA() : *node.GetChoiceB();
    BuildStructuredBlock(op, taken, target_name, prefix, counter, block);
    return;
  }

  const std::string cond_name = NextGeneratedName(prefix, "cond", counter);
  AddDeclareStmt(block, "bool", cond_name, CondToStr(node.GetCondType(), node.GetCondLeft(), node.GetCondRight()));

  PerfBlock true_block;
  BuildStructuredBlock(op, *node.GetChoiceA(), target_name, prefix, counter, true_block);
  PerfBlock false_block;
  BuildStructuredBlock(op, *node.GetChoiceB(), target_name, prefix, counter, false_block);
  AddIfStmt(block, cond_name, ResolveCondLabel(op, node), std::move(true_block), std::move(false_block));
}

void RenderPerfBlockMigrationOnly(const PerfBlock &block, const size_t indent, std::string &out) {
  for (const auto &stmt : block.stmts) {
    if (stmt.kind == PerfStmt::Kind::kDeclare) {
      out += MakeIndentedLine(indent, stmt.type + " " + stmt.name + " = " + stmt.expr + ";");
      continue;
    }
    if (stmt.kind == PerfStmt::Kind::kAssign) {
      out += MakeIndentedLine(indent, stmt.name + " = " + stmt.expr + ";");
      continue;
    }
    if (!stmt.comment.empty()) {
      out += MakeIndentedLine(indent, "// migration-only cond label: " + stmt.comment);
    }
    out += MakeIndentedLine(indent, "if (" + stmt.expr + ") {");
    if (stmt.true_block != nullptr) {
      RenderPerfBlockMigrationOnly(*stmt.true_block, indent + 2U, out);
    }
    out += MakeIndentedLine(indent, "} else {");
    if (stmt.false_block != nullptr) {
      RenderPerfBlockMigrationOnly(*stmt.false_block, indent + 2U, out);
    }
    out += MakeIndentedLine(indent, "}");
  }
}

void RenderStructuredPerfDeclMigrationOnly(const StructuredPerfDecl &decl, std::string &preamble,
                                           std::string &ternary_expr) {
  preamble += "  " + decl.target_type + " " + decl.target_name + ";\n";
  preamble += "  {\n";
  RenderPerfBlockMigrationOnly(decl.block, 4U, preamble);
  preamble += "  }\n";
  ternary_expr = decl.target_name;
}
}  // namespace

StructuredPerfDecl TernaryOp::BuildStructuredPerfDecl(const std::string &var_prefix) const {
  StructuredPerfDecl decl;
  decl.target_name = var_prefix;
  int counter = 0;
  BuildStructuredBlock(*this, *ternary_op_, decl.target_name, var_prefix, counter, decl.block);
  return decl;
}

std::string TernaryOp::GetStructuredPerfCanonicalKey(const std::string &var_prefix) const {
  (void)var_prefix;
  StructuredPerfDecl decl = BuildStructuredPerfDecl(kCanonicalPrefix);
  decl.target_name = kCanonicalTargetName;
  std::string preamble;
  std::string ternary_expr;
  RenderStructuredPerfDeclMigrationOnly(decl, preamble, ternary_expr);
  return preamble + ternary_expr;
}

void TernaryOp::DecomposeNamedVars(const std::string &var_prefix, std::string &preamble,
                                   std::string &ternary_expr) const {
  const StructuredPerfDecl decl = BuildStructuredPerfDecl(var_prefix);
  RenderStructuredPerfDeclMigrationOnly(decl, preamble, ternary_expr);
}
}  // namespace att

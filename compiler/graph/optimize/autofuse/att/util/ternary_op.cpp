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
#include <algorithm>
#include <cctype>
#include <cmath>
#include <memory>
#include <utility>
#include "perf_expr_semantic.h"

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
    return std::make_shared<IfCase>(expr_);
  }
  auto copy = std::make_shared<IfCase>(cond_type_, cond_left_, cond_right_, choice_a_->DeepCopy(), choice_b_->DeepCopy());
  copy->SetCondLabel(cond_label_);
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
  ternary_op_ = std::make_shared<IfCase>(cond_type, cond_left, cond_right, std::make_shared<IfCase>(choice_a), std::make_shared<IfCase>(choice_b));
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
  ternary_op_ = std::make_shared<IfCase>(cond_type, cond_left, cond_right, 
                                       ternary_op_a.DeepCopyIfCase(), ternary_op_b.DeepCopyIfCase());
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

void TernaryOp::SetCondLabel(const std::string &label) {
  cond_label_ = label;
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
bool InTernaryOps(const TernaryOp &ternary_op, const std::map<Expr, TernaryOp, ExprCmp> &ternary_ops, const ExprExprMap &res,
                 std::stack<Expr> &replace_stack) {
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
} // namespace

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
constexpr size_t kSemanticNameMaxLen = 40U;

struct BuildStructuredContext {
  ScopeNamer namer;
};

std::string CondToStr(CondType type, const Expr &left, const Expr &right) {
  if (type == CondType::K_EQ) {
    return "IsEqual(" + Str(left) + ", " + Str(right) + ")";
  }
  if (type == CondType::K_LT) {
    return Str(left) + " < " + Str(right);
  }
  if (type == CondType::K_GT) {
    return Str(left) + " > " + Str(right);
  }
  if (type == CondType::K_LE) {
    return Str(left) + " <= " + Str(right);
  }
  return Str(left) + " >= " + Str(right);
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
      result = lv < rv;
      break;
    case CondType::K_GT:
      result = lv > rv;
      break;
    case CondType::K_LE:
      result = lv <= rv;
      break;
    case CondType::K_GE:
      result = lv >= rv;
      break;
    default:
      return false;
  }
  return true;
}

std::string ResolveSemanticLabel(const IfCase &node, bool is_root, const std::string &fallback_label) {
  if (!node.GetCondLabel().empty()) {
    return node.GetCondLabel();
  }
  if (is_root && !fallback_label.empty()) {
    return fallback_label;
  }
  return "";
}

bool IsIntegerLiteral(const std::string &s) {
  if (s.empty()) {
    return false;
  }
  size_t pos = 0U;
  if (s[pos] == '+' || s[pos] == '-') {
    ++pos;
  }
  if (pos >= s.size()) {
    return false;
  }
  return std::all_of(s.begin() + static_cast<std::ptrdiff_t>(pos), s.end(),
                     [](unsigned char ch) { return std::isdigit(ch) != 0; });
}

PerfValueType DeducePerfValueType(const Expr &expr) {
  const std::string expr_str = Str(expr);
  if (expr_str == "True" || expr_str == "False") {
    return PerfValueType::kBool;
  }
  if (IsIntegerLiteral(expr_str)) {
    return PerfValueType::kInt64;
  }
  return PerfValueType::kDouble;
}

std::shared_ptr<PerfBlock> MakePerfBlock() {
  return std::make_shared<PerfBlock>();
}

PerfExprRef MakePerfExprRef(const Expr &expr) {
  return PerfExprRef{expr};
}

PerfStmt MakeDeclStmt(const std::string &var_name, PerfValueType value_type, const Expr &expr) {
  PerfDeclStmt stmt;
  stmt.var_name = var_name;
  stmt.value_type = value_type;
  stmt.init_expr = MakePerfExprRef(expr);
  stmt.has_init = true;
  return stmt;
}

PerfStmt MakeDeclStmt(const std::string &var_name, PerfValueType value_type) {
  PerfDeclStmt stmt;
  stmt.var_name = var_name;
  stmt.value_type = value_type;
  stmt.has_init = false;
  return stmt;
}

PerfStmt MakeAssignStmt(const std::string &var_name, const Expr &expr) {
  PerfAssignStmt stmt;
  stmt.var_name = var_name;
  stmt.expr = MakePerfExprRef(expr);
  return stmt;
}

PerfStmt MakeInlineBranchStmt(const std::string &var_name,
                              const std::string &cond_name,
                              const Expr &true_expr,
                              const Expr &false_expr) {
  PerfInlineBranchExpr stmt;
  stmt.var_name = var_name;
  stmt.cond_name = cond_name;
  stmt.true_expr = MakePerfExprRef(true_expr);
  stmt.false_expr = MakePerfExprRef(false_expr);
  return stmt;
}

PerfStmt MakeInlineBranchDeclStmt(const std::string &var_name,
                                  PerfValueType value_type,
                                  const std::string &cond_name,
                                  const Expr &true_expr,
                                  const Expr &false_expr) {
  PerfInlineBranchDecl stmt;
  stmt.var_name = var_name;
  stmt.value_type = value_type;
  stmt.cond_name = cond_name;
  stmt.true_expr = MakePerfExprRef(true_expr);
  stmt.false_expr = MakePerfExprRef(false_expr);
  return stmt;
}

std::string BuildLeafVarName(BuildStructuredContext &ctx,
                             const std::string &semantic_label,
                             PerfValueType value_type) {
  std::string preferred_name;
  if (!semantic_label.empty()) {
    if (value_type == PerfValueType::kBool) {
      preferred_name = "is_" + semantic_label;
    } else if (value_type == PerfValueType::kInt64) {
      preferred_name = semantic_label + "_count";
    } else {
      const bool has_perf_suffix = semantic_label.size() >= std::string("_perf").size() &&
                                   semantic_label.compare(semantic_label.size() - std::string("_perf").size(),
                                                          std::string("_perf").size(), "_perf") == 0;
      preferred_name = has_perf_suffix ? semantic_label : semantic_label + "_perf";
    }
  } else if (value_type == PerfValueType::kBool) {
    preferred_name = "is_semantic";
  } else if (value_type == PerfValueType::kInt64) {
    preferred_name = "semantic_count";
  } else {
    preferred_name = "semantic_perf";
  }
  return ctx.namer.Allocate(SanitizeIdentifier(preferred_name, kSemanticNameMaxLen));
}

PerfValueType ToPerfValueType(SemanticExprValueType value_type) {
  return value_type == SemanticExprValueType::kInt64 ? PerfValueType::kInt64 : PerfValueType::kDouble;
}

std::string BuildBranchVarName(BuildStructuredContext &ctx,
                               const std::string &preferred_name) {
  return ctx.namer.Allocate(SanitizeIdentifier(preferred_name, kSemanticNameMaxLen));
}

Expr BuildResultExpr(const std::string &name) {
  return CreateExpr(name.c_str());
}

Expr BuildSemanticBreakdownExpr(const SemanticExprBreakdown &breakdown,
                              const std::vector<std::pair<std::string, std::string>> &semantic_var_names) {
  if (!breakdown.final_expr.IsValid()) {
    return CreateExpr("0");
  }
  std::string expr_text = Str(breakdown.final_expr);
  std::vector<std::pair<std::string, std::string>> sorted_var_names = semantic_var_names;
  std::sort(sorted_var_names.begin(), sorted_var_names.end(),
            [](const auto &lhs, const auto &rhs) { return lhs.first.size() > rhs.first.size(); });
  auto is_ident_char = [](char ch) {
    const unsigned char uch = static_cast<unsigned char>(ch);
    return std::isalnum(uch) != 0 || ch == '_';
  };
  for (const auto &semantic_var_name : sorted_var_names) {
    size_t pos = 0U;
    while ((pos = expr_text.find(semantic_var_name.first, pos)) != std::string::npos) {
      const bool left_ok = pos == 0U || !is_ident_char(expr_text[pos - 1U]);
      const size_t end = pos + semantic_var_name.first.size();
      const bool right_ok = end >= expr_text.size() || !is_ident_char(expr_text[end]);
      if (!left_ok || !right_ok) {
        pos = end;
        continue;
      }
      expr_text.replace(pos, semantic_var_name.first.size(), semantic_var_name.second);
      pos += semantic_var_name.second.size();
    }
  }
  return CreateExpr(expr_text.c_str());
}

bool IsSimpleInlineBranchBreakdown(const SemanticExprBreakdown &breakdown) {
  if (breakdown.semantic_kind == SemanticExprKind::kLinear) {
    return true;
  }
  if (breakdown.items.size() != 2U) {
    return false;
  }
  return breakdown.items[0].semantic_name == "dim_product" &&
         breakdown.items[0].kind == SemanticExprKind::kDimProduct &&
         breakdown.items[1].semantic_name == "base_cost" &&
         breakdown.items[1].kind == SemanticExprKind::kLinear;
}

bool HasMatchedSimpleLeafBranchSkeleton(const SemanticExprBreakdown &true_breakdown,
                                        const SemanticExprBreakdown &false_breakdown) {
  if (!true_breakdown.matched || !false_breakdown.matched ||
      true_breakdown.items.size() != false_breakdown.items.size() ||
      !IsSimpleInlineBranchBreakdown(true_breakdown) ||
      !IsSimpleInlineBranchBreakdown(false_breakdown)) {
    return false;
  }
  for (size_t i = 0U; i < true_breakdown.items.size(); ++i) {
    const auto &true_item = true_breakdown.items[i];
    const auto &false_item = false_breakdown.items[i];
    if (true_item.semantic_name != false_item.semantic_name || true_item.kind != false_item.kind ||
        true_item.value_type != false_item.value_type) {
      return false;
    }
  }
  return true;
}

bool ShouldPreferInlineBranchExprByCondName(const std::string &resolved_label,
                                            const std::string &cond_name) {
  if (ShouldPreferInlineBranchExpr(resolved_label)) {
    return true;
  }
  constexpr size_t kCondPrefixLen = 3U;
  if (cond_name.size() <= kCondPrefixLen || cond_name.rfind("is_", 0U) != 0U) {
    return false;
  }
  return ShouldPreferInlineBranchExpr(cond_name.substr(kCondPrefixLen));
}

bool IsSimpleNoMatchLeafBranchLabel(const std::string &resolved_label) {
  return ShouldPreferInlineBranchExpr(resolved_label);
}

bool TryFlattenNoMatchLeafBranches(const SemanticExprBreakdown &true_breakdown,
                                   const SemanticExprBreakdown &false_breakdown,
                                   const std::string &resolved_label,
                                   BuildStructuredContext &ctx,
                                   PerfBlock &block,
                                   const std::string &cond_name,
                                   const std::string &result_var_name) {
  if (true_breakdown.matched || false_breakdown.matched ||
      !IsSimpleNoMatchLeafBranchLabel(resolved_label)) {
    return false;
  }
  if (!true_breakdown.items.empty() || !false_breakdown.items.empty() ||
      !true_breakdown.final_expr.IsValid() || !false_breakdown.final_expr.IsValid()) {
    return false;
  }

  const std::string true_var_name = BuildBranchVarName(ctx, true_breakdown.branch_semantic);
  const std::string false_var_name = BuildBranchVarName(ctx, false_breakdown.branch_semantic);
  block.stmts.emplace_back(MakeDeclStmt(true_var_name, DeducePerfValueType(true_breakdown.final_expr),
                                        true_breakdown.final_expr));
  block.stmts.emplace_back(MakeDeclStmt(false_var_name, DeducePerfValueType(false_breakdown.final_expr),
                                        false_breakdown.final_expr));
  block.stmts.emplace_back(MakeInlineBranchStmt(result_var_name, cond_name,
                                                BuildResultExpr(true_var_name), BuildResultExpr(false_var_name)));
  return true;
}

bool TryFlattenMatchedLeafBranches(const SemanticExprBreakdown &true_breakdown,
                                   const SemanticExprBreakdown &false_breakdown,
                                   BuildStructuredContext &ctx,
                                   PerfBlock &block,
                                   const std::string &cond_name,
                                   const std::string &result_var_name) {
  if (!HasMatchedSimpleLeafBranchSkeleton(true_breakdown, false_breakdown)) {
    return false;
  }

  std::vector<std::pair<std::string, std::string>> true_var_names;
  std::vector<std::pair<std::string, std::string>> false_var_names;
  true_var_names.reserve(true_breakdown.items.size());
  false_var_names.reserve(false_breakdown.items.size());
  for (size_t i = 0U; i < true_breakdown.items.size(); ++i) {
    const auto &true_item = true_breakdown.items[i];
    const auto &false_item = false_breakdown.items[i];
    if (true_item.semantic_name != false_item.semantic_name || true_item.kind != false_item.kind ||
        true_item.value_type != false_item.value_type) {
      return false;
    }
    const std::string item_var_name = BuildBranchVarName(ctx, true_item.semantic_name);
    true_var_names.emplace_back(true_item.semantic_name, item_var_name);
    false_var_names.emplace_back(false_item.semantic_name, item_var_name);
    if (Str(true_item.expr) == Str(false_item.expr)) {
      block.stmts.emplace_back(MakeDeclStmt(item_var_name, ToPerfValueType(true_item.value_type), true_item.expr));
      continue;
    }
    block.stmts.emplace_back(MakeInlineBranchDeclStmt(item_var_name, ToPerfValueType(true_item.value_type), cond_name,
                                                      true_item.expr, false_item.expr));
  }

  const Expr true_expr = BuildSemanticBreakdownExpr(true_breakdown, true_var_names);
  const Expr false_expr = BuildSemanticBreakdownExpr(false_breakdown, false_var_names);
  if (Str(true_expr) == Str(false_expr)) {
    block.stmts.emplace_back(MakeAssignStmt(result_var_name, true_expr));
  } else {
    block.stmts.emplace_back(
        MakeAssignStmt(result_var_name, CreateExpr((cond_name + " ? " + Str(true_expr) + " : " + Str(false_expr)).c_str())));
  }
  return true;
}

Expr BuildLeafExpr(const Expr &leaf_expr,
                   BuildStructuredContext &ctx,
                   PerfBlock &block,
                   const std::string &semantic_label) {
  const SemanticExprBreakdown breakdown = TryBreakdownPerfExpr(leaf_expr, semantic_label);
  if (breakdown.matched) {
    std::vector<std::pair<std::string, std::string>> semantic_var_names;
    semantic_var_names.reserve(breakdown.items.size());
    for (const auto &item : breakdown.items) {
      const std::string item_var_name = BuildBranchVarName(ctx, item.semantic_name);
      semantic_var_names.emplace_back(item.semantic_name, item_var_name);
      block.stmts.emplace_back(MakeDeclStmt(item_var_name, ToPerfValueType(item.value_type), item.expr));
    }
    return BuildSemanticBreakdownExpr(breakdown, semantic_var_names);
  }

  if (Str(leaf_expr).length() <= kLeafExprMaxInlineLen) {
    return leaf_expr;
  }
  const PerfValueType leaf_type = DeducePerfValueType(leaf_expr);
  const std::string leaf_var_name = BuildLeafVarName(ctx, semantic_label, leaf_type);
  block.stmts.emplace_back(MakeDeclStmt(leaf_var_name, leaf_type, leaf_expr));
  return BuildResultExpr(leaf_var_name);
}

const IfCase *ResolveConstFoldedIfCase(const IfCase &node) {
  const IfCase *current = &node;
  while (!current->IsLeaf()) {
    bool const_result = false;
    if (!TryEvalConstCond(current->GetCondType(), current->GetCondLeft(), current->GetCondRight(), const_result)) {
      break;
    }
    current = const_result ? current->GetChoiceA().get() : current->GetChoiceB().get();
  }
  return current;
}

Expr BuildStructuredExpr(const IfCase &node,
                         BuildStructuredContext &ctx,
                         PerfBlock &block,
                         const std::string &result_var_name,
                         PerfValueType result_type,
                         bool is_root,
                         const std::string &semantic_label) {
  const IfCase *current_node = ResolveConstFoldedIfCase(node);
  if (current_node->IsLeaf()) {
    const Expr leaf_expr = BuildLeafExpr(current_node->GetExpr(), ctx, block, semantic_label);
    block.stmts.emplace_back(MakeAssignStmt(result_var_name, leaf_expr));
    return BuildResultExpr(result_var_name);
  }

  const std::string resolved_label = ResolveSemanticLabel(*current_node, is_root, semantic_label);
  const std::string cond_name = BuildBranchVarName(
      ctx,
      BuildConditionSemanticName(resolved_label, current_node->GetCondType(), current_node->GetCondLeft(),
                                 current_node->GetCondRight(), kSemanticNameMaxLen));
  const Expr cond_expr =
      CreateExpr(CondToStr(current_node->GetCondType(), current_node->GetCondLeft(), current_node->GetCondRight()).c_str());
  block.stmts.emplace_back(MakeDeclStmt(cond_name, PerfValueType::kBool, cond_expr));

  const auto branch_names = BuildBranchSemanticNames(resolved_label, current_node->GetCondType(), current_node->GetCondLeft(),
                                                     current_node->GetCondRight(), kSemanticNameMaxLen);
  const IfCase *true_branch = ResolveConstFoldedIfCase(*current_node->GetChoiceA());
  const IfCase *false_branch = ResolveConstFoldedIfCase(*current_node->GetChoiceB());
  const bool leaf_branch_pair = true_branch->IsLeaf() && false_branch->IsLeaf();
  if (leaf_branch_pair) {
    const SemanticExprBreakdown true_breakdown =
        TryBreakdownPerfExpr(true_branch->GetExpr(), branch_names.true_branch_name);
    const SemanticExprBreakdown false_breakdown =
        TryBreakdownPerfExpr(false_branch->GetExpr(), branch_names.false_branch_name);
    if (TryFlattenMatchedLeafBranches(true_breakdown, false_breakdown, ctx, block, cond_name, result_var_name) ||
        TryFlattenNoMatchLeafBranches(true_breakdown, false_breakdown, resolved_label, ctx, block,
                                      cond_name, result_var_name)) {
      return BuildResultExpr(result_var_name);
    }
  }

  const bool prefer_inline_branch = ShouldPreferInlineBranchExprByCondName(resolved_label, cond_name);
  if (prefer_inline_branch && leaf_branch_pair) {
    PerfBlock true_block;
    PerfBlock false_block;
    const Expr true_expr = BuildLeafExpr(true_branch->GetExpr(), ctx, true_block, branch_names.true_branch_name);
    const Expr false_expr = BuildLeafExpr(false_branch->GetExpr(), ctx, false_block, branch_names.false_branch_name);
    for (const auto &stmt : true_block.stmts) {
      block.stmts.emplace_back(stmt);
    }
    for (const auto &stmt : false_block.stmts) {
      block.stmts.emplace_back(stmt);
    }
    block.stmts.emplace_back(MakeInlineBranchStmt(result_var_name, cond_name, true_expr, false_expr));
    return BuildResultExpr(result_var_name);
  }

  auto if_stmt = std::make_shared<PerfIfStmt>();
  if_stmt->cond_name = cond_name;
  if_stmt->cond_expr = MakePerfExprRef(cond_expr);
  if_stmt->true_block = MakePerfBlock();
  if_stmt->false_block = MakePerfBlock();
  (void)BuildStructuredExpr(*true_branch, ctx, *if_stmt->true_block, result_var_name, result_type, false,
                            branch_names.true_branch_name);
  (void)BuildStructuredExpr(*false_branch, ctx, *if_stmt->false_block, result_var_name, result_type, false,
                            branch_names.false_branch_name);
  block.stmts.emplace_back(if_stmt);
  return BuildResultExpr(result_var_name);
}
}  // namespace

StructuredPerfDecl TernaryOp::BuildStructuredPerfDecl(const std::string &var_name) const {
  StructuredPerfDecl decl;
  decl.result_var_name = var_name;
  decl.result_type = DeducePerfValueType(variable_);
  BuildStructuredContext ctx;
  decl.block.stmts.emplace_back(MakeDeclStmt(var_name, decl.result_type));
  (void)BuildStructuredExpr(*ternary_op_, ctx, decl.block, var_name, decl.result_type, true, cond_label_);
  return decl;
}

std::string TernaryOp::GetStructuredPerfCanonicalKey(const StructuredPerfDecl &decl) const {
  return BuildStructuredPerfCanonicalKey(decl);
}
}  // namespace att
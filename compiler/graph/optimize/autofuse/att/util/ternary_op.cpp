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

PerfValueType DeducePerfValueType(const Expr &expr) {
  const std::string expr_str = Str(expr);
  if (expr_str == "True" || expr_str == "False") {
    return PerfValueType::kBool;
  }
  double dummy = 0.0;
  if (TryParseConstStr(expr_str, dummy) && expr_str.find('.') == std::string::npos) {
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

PerfStmt MakeAssignStmt(const std::string &var_name, const Expr &expr) {
  PerfAssignStmt stmt;
  stmt.var_name = var_name;
  stmt.expr = MakePerfExprRef(expr);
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
      preferred_name = semantic_label + "_perf";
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
  std::vector<std::pair<Expr, Expr>> replace_vars;
  replace_vars.reserve(semantic_var_names.size());
  for (const auto &semantic_var_name : semantic_var_names) {
    replace_vars.emplace_back(std::make_pair(CreateExpr(semantic_var_name.first.c_str()),
                                             CreateExpr(semantic_var_name.second.c_str())));
  }
  return breakdown.final_expr.Replace(replace_vars);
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

Expr BuildTernaryExpr(const std::string &cond_name, const Expr &true_expr, const Expr &false_expr) {
  const std::string ternary_str = "TernaryOp(" + cond_name + ", " + Str(true_expr) + ", " + Str(false_expr) + ")";
  return CreateExpr(ternary_str.c_str());
}

Expr BuildStructuredExpr(const IfCase &node, BuildStructuredContext &ctx, PerfBlock &block, bool is_root,
                         const std::string &semantic_label) {
  if (node.IsLeaf()) {
    return BuildLeafExpr(node.GetExpr(), ctx, block, semantic_label);
  }

  bool const_result = false;
  if (TryEvalConstCond(node.GetCondType(), node.GetCondLeft(), node.GetCondRight(), const_result)) {
    const IfCase &taken = const_result ? *node.GetChoiceA() : *node.GetChoiceB();
    return BuildStructuredExpr(taken, ctx, block, is_root, semantic_label);
  }

  const std::string resolved_label = ResolveSemanticLabel(node, is_root, semantic_label);
  const std::string cond_name = BuildBranchVarName(
      ctx,
      BuildConditionSemanticName(resolved_label, node.GetCondType(), node.GetCondLeft(), node.GetCondRight(),
                                 kSemanticNameMaxLen));
  const Expr cond_expr = CreateExpr(CondToStr(node.GetCondType(), node.GetCondLeft(), node.GetCondRight()).c_str());
  block.stmts.emplace_back(MakeDeclStmt(cond_name, PerfValueType::kBool, cond_expr));

  auto if_stmt = std::make_shared<PerfIfStmt>();
  if_stmt->cond_name = cond_name;
  if_stmt->cond_expr = MakePerfExprRef(cond_expr);
  if_stmt->true_block = MakePerfBlock();
  if_stmt->false_block = MakePerfBlock();

  const auto branch_names = BuildBranchSemanticNames(resolved_label, node.GetCondType(), node.GetCondLeft(),
                                                     node.GetCondRight(), kSemanticNameMaxLen);
  const Expr true_expr = BuildStructuredExpr(*node.GetChoiceA(), ctx, *if_stmt->true_block, false,
                                             branch_names.true_branch_name);
  const Expr false_expr = BuildStructuredExpr(*node.GetChoiceB(), ctx, *if_stmt->false_block, false,
                                              branch_names.false_branch_name);
  block.stmts.emplace_back(if_stmt);

  const Expr ternary_expr = BuildTernaryExpr(cond_name, true_expr, false_expr);
  if (is_root) {
    return ternary_expr;
  }

  const std::string branch_var_name =
      BuildBranchVarName(ctx, semantic_label.empty() ? "semantic_perf" : semantic_label);
  block.stmts.emplace_back(MakeDeclStmt(branch_var_name, PerfValueType::kDouble, ternary_expr));
  return BuildResultExpr(branch_var_name);
}

std::string PerfValueTypeToCppType(PerfValueType value_type) {
  switch (value_type) {
    case PerfValueType::kBool:
      return "bool";
    case PerfValueType::kInt64:
      return "int64_t";
    case PerfValueType::kDouble:
      return "double";
    default:
      return "double";
  }
}

void AppendIndent(std::string &out, int indent) {
  out.append(static_cast<size_t>(indent), ' ');
}

void RenderPerfBlock(const PerfBlock &block, std::string &out, int indent);

void RenderPerfStmt(const PerfStmt &stmt, std::string &out, int indent) {
  if (std::holds_alternative<PerfDeclStmt>(stmt)) {
    const auto &decl = std::get<PerfDeclStmt>(stmt);
    AppendIndent(out, indent);
    out += PerfValueTypeToCppType(decl.value_type) + " " + decl.var_name;
    if (decl.has_init) {
      out += " = " + Str(decl.init_expr.expr);
    }
    out += ";\n";
    return;
  }
  if (std::holds_alternative<PerfAssignStmt>(stmt)) {
    const auto &assign = std::get<PerfAssignStmt>(stmt);
    AppendIndent(out, indent);
    out += assign.var_name + " = " + Str(assign.expr.expr) + ";\n";
    return;
  }
  const auto &if_stmt = std::get<std::shared_ptr<PerfIfStmt>>(stmt);
  AppendIndent(out, indent);
  out += "if (" + if_stmt->cond_name + ") {\n";
  RenderPerfBlock(*if_stmt->true_block, out, indent + 2);
  AppendIndent(out, indent);
  out += "} else {\n";
  RenderPerfBlock(*if_stmt->false_block, out, indent + 2);
  AppendIndent(out, indent);
  out += "}\n";
}

void RenderPerfBlock(const PerfBlock &block, std::string &out, int indent) {
  for (const auto &stmt : block.stmts) {
    RenderPerfStmt(stmt, out, indent);
  }
}

std::string RenderStructuredPerfPreamble(const StructuredPerfDecl &decl) {
  std::string out;
  RenderPerfBlock(decl.block, out, 2);
  return out;
}
}  // namespace

StructuredPerfDecl TernaryOp::BuildStructuredPerfDecl(const std::string &var_name) const {
  StructuredPerfDecl decl;
  decl.result_var_name = var_name;
  decl.result_type = DeducePerfValueType(variable_);
  BuildStructuredContext ctx;
  const Expr result_expr = BuildStructuredExpr(*ternary_op_, ctx, decl.block, true, cond_label_);
  decl.block.stmts.emplace_back(MakeAssignStmt(var_name, result_expr));
  return decl;
}

std::string TernaryOp::GetStructuredPerfCanonicalKey(const StructuredPerfDecl &decl) const {
  return RenderStructuredPerfPreamble(decl) + "  " + decl.result_var_name + " = " + Str(variable_) + "\n";
}

void TernaryOp::DecomposeNamedVars(const std::string &var_prefix, std::string &preamble,
                                   std::string &tenary_expr) const {
  const StructuredPerfDecl decl = BuildStructuredPerfDecl(var_prefix);
  preamble = RenderStructuredPerfPreamble(decl);
  tenary_expr = Str(std::get<PerfAssignStmt>(decl.block.stmts.back()).expr.expr);
}
}  // namespace att
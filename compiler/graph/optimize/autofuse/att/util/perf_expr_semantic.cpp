/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "perf_expr_semantic.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>
#include "util/ternary_op.h"

namespace att {
namespace {
constexpr size_t kDefaultMaxNameLength = 40U;
constexpr size_t kMinTrimmedLength = 1U;
constexpr int64_t kUbStrideAlignSize = 32;
constexpr int64_t kPenaltyBase = 256;
constexpr int64_t kPenaltyDivisor = 512;

struct SemanticNameConfig {
  const char *label;
  SemanticFamily family;
  const char *true_branch_name;
  const char *false_branch_name;
};

const std::vector<SemanticNameConfig> &GetSemanticNameConfigs() {
  static const std::vector<SemanticNameConfig> kConfigs = {
      {"small_load", SemanticFamily::kLoadSize, "small_load_perf", "normal_load_perf"},
      {"vec_aligned", SemanticFamily::kAlignment, "aligned_perf", "unaligned_perf"},
      {"aligned_32b", SemanticFamily::kAlignment, "aligned_perf", "unaligned_perf"},
      {"lt_512b", SemanticFamily::kThreshold, "lt_512b_perf", "ge_512b_perf"},
      {"lt_32b", SemanticFamily::kThreshold, "lt_32b_perf", "ge_32b_perf"},
      {"small_mte2_head", SemanticFamily::kHead, "small_mte2_head_perf", "normal_mte2_head_perf"},
      {"non_continuous", SemanticFamily::kContinuity, "non_continuous_perf", "continuous_perf"},
      {"need_swap", SemanticFamily::kSwap, "swap_perf", "no_swap_perf"},
  };
  return kConfigs;
}

const SemanticNameConfig *FindSemanticNameConfig(const std::string &label) {
  for (const auto &config : GetSemanticNameConfigs()) {
    if (label == config.label) {
      return &config;
    }
  }
  return nullptr;
}

void ReplaceAll(std::string &text, const std::string &from, const std::string &to) {
  size_t pos = 0U;
  while ((pos = text.find(from, pos)) != std::string::npos) {
    text.replace(pos, from.size(), to);
    pos += to.size();
  }
}

std::string CondExprToSemantic(const std::string &cond_str) {
  std::string text = cond_str;
  ReplaceAll(text, "IsEqual(", "eq_");
  ReplaceAll(text, " <= ", "_le_");
  ReplaceAll(text, " >= ", "_ge_");
  ReplaceAll(text, " < ", "_lt_");
  ReplaceAll(text, " > ", "_gt_");
  ReplaceAll(text, ", ", "_");
  ReplaceAll(text, ",", "_");
  ReplaceAll(text, "(", "_");
  ReplaceAll(text, ")", "_");
  return SanitizeIdentifier(text, kDefaultMaxNameLength);
}

std::string BuildCondExprString(CondType cond_type, const Expr &cond_left, const Expr &cond_right) {
  if (cond_type == CondType::K_EQ) {
    return "IsEqual(" + Str(cond_left) + ", " + Str(cond_right) + ")";
  }
  if (cond_type == CondType::K_LT) {
    return Str(cond_left) + " < " + Str(cond_right);
  }
  if (cond_type == CondType::K_GT) {
    return Str(cond_left) + " > " + Str(cond_right);
  }
  if (cond_type == CondType::K_LE) {
    return Str(cond_left) + " <= " + Str(cond_right);
  }
  return Str(cond_left) + " >= " + Str(cond_right);
}

std::string BuildSemanticLabel(const std::string &explicit_label,
                               CondType cond_type,
                               const Expr &cond_left,
                               const Expr &cond_right,
                               size_t max_length) {
  if (!explicit_label.empty()) {
    return SanitizeIdentifier(explicit_label, max_length);
  }
  return CondExprToSemantic(BuildCondExprString(cond_type, cond_left, cond_right));
}

std::string TrimUnderscore(std::string text) {
  while (!text.empty() && text.front() == '_') {
    text.erase(text.begin());
  }
  while (!text.empty() && text.back() == '_') {
    text.pop_back();
  }
  return text;
}

std::string TruncateIdentifier(const std::string &name, size_t max_length) {
  if ((max_length == 0U) || (name.size() <= max_length)) {
    return name;
  }
  std::string truncated = name.substr(0U, max_length);
  truncated = TrimUnderscore(truncated);
  if (truncated.empty()) {
    truncated = name.substr(0U, std::min(max_length, kMinTrimmedLength));
  }
  return truncated;
}

std::string TrimSpaces(const std::string &text) {
  size_t begin = 0U;
  while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
    ++begin;
  }
  size_t end = text.size();
  while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1U])) != 0) {
    --end;
  }
  return text.substr(begin, end - begin);
}

bool IsBalancedOuterParens(const std::string &text) {
  if (text.size() < 2U || text.front() != '(' || text.back() != ')') {
    return false;
  }
  int32_t depth = 0;
  for (size_t i = 0U; i < text.size(); ++i) {
    const char ch = text[i];
    if (ch == '(') {
      ++depth;
      continue;
    }
    if (ch != ')') {
      continue;
    }
    --depth;
    if (depth == 0 && i + 1U != text.size()) {
      return false;
    }
  }
  return depth == 0;
}

std::string StripOuterParens(const std::string &text) {
  std::string stripped = TrimSpaces(text);
  while (IsBalancedOuterParens(stripped)) {
    stripped = TrimSpaces(stripped.substr(1U, stripped.size() - 2U));
  }
  return stripped;
}

bool IsNumericLiteral(const std::string &text, int64_t expected) {
  const std::string stripped = StripOuterParens(text);
  char *end_ptr = nullptr;
  const long long value = std::strtoll(stripped.c_str(), &end_ptr, 10);
  return end_ptr != nullptr && *end_ptr == '\0' && value == expected;
}

bool IsNumberLiteralText(const std::string &text) {
  const std::string stripped = StripOuterParens(text);
  if (stripped.empty()) {
    return false;
  }
  char *end_ptr = nullptr;
  (void)std::strtod(stripped.c_str(), &end_ptr);
  return end_ptr != nullptr && *end_ptr == '\0';
}

std::vector<std::string> SplitTopLevel(const std::string &text, const std::string &sep) {
  std::vector<std::string> parts;
  std::string stripped = StripOuterParens(text);
  if (stripped.empty()) {
    return parts;
  }

  int32_t depth = 0;
  size_t start = 0U;
  for (size_t i = 0U; i < stripped.size();) {
    const char ch = stripped[i];
    if (ch == '(') {
      ++depth;
      ++i;
      continue;
    }
    if (ch == ')') {
      --depth;
      ++i;
      continue;
    }
    if (depth == 0 && stripped.compare(i, sep.size(), sep) == 0) {
      parts.emplace_back(StripOuterParens(stripped.substr(start, i - start)));
      i += sep.size();
      start = i;
      continue;
    }
    ++i;
  }
  if (start == 0U) {
    parts.emplace_back(stripped);
    return parts;
  }
  parts.emplace_back(StripOuterParens(stripped.substr(start)));
  return parts;
}

void FlattenTopLevel(const std::string &text, const std::string &sep, std::vector<std::string> &parts) {
  const auto split = SplitTopLevel(text, sep);
  if (split.size() <= 1U) {
    parts.emplace_back(StripOuterParens(text));
    return;
  }
  for (const auto &part : split) {
    FlattenTopLevel(part, sep, parts);
  }
}

std::vector<std::string> FlattenTopLevel(const std::string &text, const std::string &sep) {
  std::vector<std::string> parts;
  FlattenTopLevel(text, sep, parts);
  return parts;
}

std::string JoinTopLevel(const std::vector<std::string> &parts, const std::string &sep) {
  if (parts.empty()) {
    return "";
  }
  std::string joined = parts[0];
  for (size_t i = 1U; i < parts.size(); ++i) {
    joined += sep + parts[i];
  }
  return joined;
}

Expr CreateExprFromText(const std::string &text) {
  return CreateExpr(StripOuterParens(text).c_str());
}

bool IsCommutativeExpr(const std::string &text, std::string &sep) {
  static const std::vector<std::string> kCommutativeSeps = {" + ", " * "};
  for (const auto &candidate : kCommutativeSeps) {
    if (SplitTopLevel(text, candidate).size() > 1U) {
      sep = candidate;
      return true;
    }
  }
  return false;
}

std::string BuildCanonicalExprText(const std::string &text,
                                   const std::unordered_map<std::string, std::string> &name_map);

std::string RenameCanonicalAtom(const std::string &text,
                                const std::unordered_map<std::string, std::string> &name_map) {
  const auto it = name_map.find(StripOuterParens(text));
  if (it != name_map.end()) {
    return it->second;
  }
  return StripOuterParens(text);
}

std::string BuildCanonicalFunctionText(const std::string &text,
                                       const std::unordered_map<std::string, std::string> &name_map) {
  const size_t left_paren = text.find('(');
  const size_t right_paren = text.rfind(')');
  if (left_paren == std::string::npos || right_paren == std::string::npos || left_paren >= right_paren) {
    return RenameCanonicalAtom(text, name_map);
  }
  const std::string func_name = TrimSpaces(text.substr(0U, left_paren));
  const std::string args_text = text.substr(left_paren + 1U, right_paren - left_paren - 1U);
  const auto args = SplitTopLevel(args_text, ", ");
  if (args.empty()) {
    return RenameCanonicalAtom(text, name_map);
  }
  std::vector<std::string> canonical_args;
  canonical_args.reserve(args.size());
  for (const auto &arg : args) {
    canonical_args.emplace_back(BuildCanonicalExprText(arg, name_map));
  }
  return func_name + "(" + JoinTopLevel(canonical_args, ", ") + ")";
}

std::string BuildCanonicalExprText(const std::string &text,
                                   const std::unordered_map<std::string, std::string> &name_map) {
  const std::string stripped = StripOuterParens(text);
  std::string commutative_sep;
  if (IsCommutativeExpr(stripped, commutative_sep)) {
    auto parts = SplitTopLevel(stripped, commutative_sep);
    std::vector<std::string> canonical_parts;
    canonical_parts.reserve(parts.size());
    for (const auto &part : parts) {
      canonical_parts.emplace_back(BuildCanonicalExprText(part, name_map));
    }
    std::sort(canonical_parts.begin(), canonical_parts.end());
    return "(" + JoinTopLevel(canonical_parts, commutative_sep) + ")";
  }

  static const std::vector<std::string> kOrderedSeps = {" / ", " - ", " <= ", " >= ", " < ", " > "};
  for (const auto &sep : kOrderedSeps) {
    const auto parts = SplitTopLevel(stripped, sep);
    if (parts.size() > 1U) {
      std::vector<std::string> canonical_parts;
      canonical_parts.reserve(parts.size());
      for (const auto &part : parts) {
        canonical_parts.emplace_back(BuildCanonicalExprText(part, name_map));
      }
      return "(" + JoinTopLevel(canonical_parts, sep) + ")";
    }
  }

  if (stripped.rfind("TernaryOp(", 0U) == 0U || stripped.rfind("Min(", 0U) == 0U || stripped.rfind("Max(", 0U) == 0U ||
      stripped.rfind("IsEqual(", 0U) == 0U) {
    return BuildCanonicalFunctionText(stripped, name_map);
  }
  return RenameCanonicalAtom(stripped, name_map);
}

std::string BuildCanonicalValueTypeText(PerfValueType type) {
  switch (type) {
    case PerfValueType::kBool:
      return "bool";
    case PerfValueType::kInt64:
      return "int64";
    case PerfValueType::kDouble:
    default:
      return "double";
  }
}

std::string StripNumericSuffix(const std::string &name) {
  size_t end = name.size();
  while (end > 0U && std::isdigit(static_cast<unsigned char>(name[end - 1U])) != 0) {
    --end;
  }
  if (end > 0U && end < name.size() && name[end - 1U] == '_') {
    --end;
  }
  return name.substr(0U, end);
}

std::string BuildSemanticTag(const std::string &name) {
  const std::string base_name = StripNumericSuffix(name);
  if (base_name.rfind("is_", 0U) == 0U) {
    return "cond:" + base_name;
  }
  if (base_name.size() > std::string("_perf").size() &&
      base_name.compare(base_name.size() - std::string("_perf").size(), std::string("_perf").size(), "_perf") == 0) {
    return "branch:" + base_name;
  }
  static const std::set<std::string> kSemanticLocals = {
      "block_count", "stride_used", "dim_product", "base_cost", "block_len", "data_size", "throughput",
      "cycles", "head_cost", "penalty", "store_a_slope", "store_a_base", "store_a", "store_b_slope",
      "store_b_base", "store_b", "per_byte_cost", "transfer_cost"};
  if (kSemanticLocals.count(base_name) > 0U) {
    return "local:" + base_name;
  }
  return "";
}

class CanonicalNameAllocator {
 public:
  std::string Get(const std::string &name) {
    const auto it = canonical_names_.find(name);
    if (it != canonical_names_.end()) {
      return it->second;
    }
    const std::string canonical = "v" + std::to_string(next_index_++);
    canonical_names_[name] = canonical;
    return canonical;
  }

 private:
  size_t next_index_{0U};
  std::unordered_map<std::string, std::string> canonical_names_;
};

struct CanonicalKeyContext {
  CanonicalNameAllocator allocator;
  std::unordered_map<std::string, std::string> name_map;
};

std::string GetOrAllocateCanonicalName(CanonicalKeyContext &ctx, const std::string &name) {
  const auto it = ctx.name_map.find(name);
  if (it != ctx.name_map.end()) {
    return it->second;
  }
  const std::string canonical = ctx.allocator.Get(name);
  ctx.name_map[name] = canonical;
  return canonical;
}

std::string BuildCanonicalStmtKey(const PerfStmt &stmt, CanonicalKeyContext &ctx);

std::string BuildCanonicalBlockKey(const PerfBlock &block, CanonicalKeyContext &ctx) {
  std::string key = "block[";
  for (const auto &stmt : block.stmts) {
    key += BuildCanonicalStmtKey(stmt, ctx) + ";";
  }
  key += "]";
  return key;
}

std::string BuildCanonicalStmtKey(const PerfStmt &stmt, CanonicalKeyContext &ctx) {
  if (std::holds_alternative<PerfDeclStmt>(stmt)) {
    const auto &decl = std::get<PerfDeclStmt>(stmt);
    const std::string canonical_var = GetOrAllocateCanonicalName(ctx, decl.var_name);
    const std::string semantic_tag = BuildSemanticTag(decl.var_name);
    std::string key = "decl(" + canonical_var + "," + semantic_tag + "," +
                      BuildCanonicalValueTypeText(decl.value_type);
    if (decl.has_init) {
      key += "," + BuildCanonicalExprText(Str(decl.init_expr.expr), ctx.name_map);
    }
    key += ")";
    return key;
  }
  if (std::holds_alternative<PerfInlineBranchDecl>(stmt)) {
    const auto &inline_decl = std::get<PerfInlineBranchDecl>(stmt);
    const std::string canonical_var = GetOrAllocateCanonicalName(ctx, inline_decl.var_name);
    const std::string var_semantic_tag = BuildSemanticTag(inline_decl.var_name);
    const std::string canonical_cond = GetOrAllocateCanonicalName(ctx, inline_decl.cond_name);
    const std::string cond_semantic_tag = BuildSemanticTag(inline_decl.cond_name);
    return "inline_decl(" + canonical_var + "," + var_semantic_tag + "," +
           BuildCanonicalValueTypeText(inline_decl.value_type) + "," + canonical_cond + "," + cond_semantic_tag + "," +
           BuildCanonicalExprText(Str(inline_decl.true_expr.expr), ctx.name_map) + "," +
           BuildCanonicalExprText(Str(inline_decl.false_expr.expr), ctx.name_map) + ")";
  }
  if (std::holds_alternative<PerfAssignStmt>(stmt)) {
    const auto &assign = std::get<PerfAssignStmt>(stmt);
    const std::string canonical_var = GetOrAllocateCanonicalName(ctx, assign.var_name);
    const std::string semantic_tag = BuildSemanticTag(assign.var_name);
    return "assign(" + canonical_var + "," + semantic_tag + "," +
           BuildCanonicalExprText(Str(assign.expr.expr), ctx.name_map) + ")";
  }
  if (std::holds_alternative<PerfInlineBranchExpr>(stmt)) {
    const auto &inline_branch = std::get<PerfInlineBranchExpr>(stmt);
    const std::string canonical_var = GetOrAllocateCanonicalName(ctx, inline_branch.var_name);
    const std::string var_semantic_tag = BuildSemanticTag(inline_branch.var_name);
    const std::string canonical_cond = GetOrAllocateCanonicalName(ctx, inline_branch.cond_name);
    const std::string cond_semantic_tag = BuildSemanticTag(inline_branch.cond_name);
    return "inline_branch(" + canonical_var + "," + var_semantic_tag + "," + canonical_cond + "," +
           cond_semantic_tag + "," + BuildCanonicalExprText(Str(inline_branch.true_expr.expr), ctx.name_map) + "," +
           BuildCanonicalExprText(Str(inline_branch.false_expr.expr), ctx.name_map) + ")";
  }
  const auto &if_stmt = std::get<std::shared_ptr<PerfIfStmt>>(stmt);
  const std::string canonical_cond = GetOrAllocateCanonicalName(ctx, if_stmt->cond_name);
  const std::string semantic_tag = BuildSemanticTag(if_stmt->cond_name);
  return "if(" + canonical_cond + "," + semantic_tag + "," +
         BuildCanonicalExprText(Str(if_stmt->cond_expr.expr), ctx.name_map) + "," +
         BuildCanonicalBlockKey(*if_stmt->true_block, ctx) + "," + BuildCanonicalBlockKey(*if_stmt->false_block, ctx) + ")";
}

SemanticExprItem BuildSemanticItem(SemanticExprKind kind,
                                   SemanticExprValueType value_type,
                                   const std::string &semantic_name,
                                   const std::string &expr_text) {
  SemanticExprItem item;
  item.kind = kind;
  item.value_type = value_type;
  item.semantic_name = semantic_name;
  item.expr = CreateExprFromText(expr_text);
  return item;
}

SemanticExprBreakdown BuildNoMatchBreakdown(const Expr &expr, const std::string &branch_semantic) {
  SemanticExprBreakdown breakdown;
  breakdown.matched = false;
  breakdown.branch_semantic = branch_semantic;
  breakdown.semantic_kind = SemanticExprKind::kUnknown;
  breakdown.final_expr = expr;
  return breakdown;
}

bool TryMatchPenalty(const std::string &penalty_text,
                     std::string &hl_text,
                     std::string &head_cost_text,
                     std::string &throughput_text) {
  const auto factors = FlattenTopLevel(penalty_text, " * ");
  if (factors.size() < 2U) {
    return false;
  }

  size_t penalty_inner_index = factors.size();
  for (size_t i = 0U; i < factors.size(); ++i) {
    const std::string factor = StripOuterParens(factors[i]);
    if (factor.rfind("256 - ", 0U) == 0U) {
      penalty_inner_index = i;
      break;
    }
  }
  if (penalty_inner_index >= factors.size()) {
    return false;
  }

  std::vector<std::string> hl_factors;
  for (size_t i = 0U; i < factors.size(); ++i) {
    if (i != penalty_inner_index) {
      hl_factors.emplace_back(factors[i]);
    }
  }
  hl_text = JoinTopLevel(hl_factors, " * ");
  if (hl_text.empty()) {
    return false;
  }

  std::string penalty_inner = StripOuterParens(factors[penalty_inner_index]);
  if (penalty_inner.rfind("256 - ", 0U) != 0U) {
    return false;
  }
  penalty_inner = StripOuterParens(penalty_inner.substr(std::string("256 - ").size()));
  const auto penalty_terms = FlattenTopLevel(penalty_inner, " + ");
  if (penalty_terms.size() != 2U) {
    return false;
  }

  for (const auto &term : penalty_terms) {
    const auto div_terms = SplitTopLevel(term, " / ");
    if (div_terms.size() == 2U && IsNumericLiteral(div_terms[0], kPenaltyDivisor)) {
      throughput_text = div_terms[1];
    } else {
      head_cost_text = term;
    }
  }
  return !head_cost_text.empty() && !throughput_text.empty();
}

bool TryParseBaseDataSize(const std::string &data_size_text,
                          std::string &dim_product_text,
                          std::string &data_type_size_text) {
  const auto mul_terms = FlattenTopLevel(data_size_text, " * ");
  if (mul_terms.size() < 2U) {
    return false;
  }
  data_type_size_text = mul_terms.back();
  dim_product_text = JoinTopLevel(std::vector<std::string>(mul_terms.begin(), mul_terms.end() - 1U), " * ");
  return !dim_product_text.empty() && !data_type_size_text.empty();
}

bool TryParseAdjustedDataSize(const std::string &data_size_text,
                              std::string &dim_product_text,
                              std::string &data_type_size_text,
                              std::string &block_len_text) {
  const auto mul_terms = FlattenTopLevel(data_size_text, " * ");
  if (mul_terms.size() != 2U) {
    return false;
  }

  std::string div_term;
  std::string align_term;
  if (IsNumericLiteral(mul_terms[0], kUbStrideAlignSize)) {
    align_term = mul_terms[0];
    div_term = mul_terms[1];
  } else if (IsNumericLiteral(mul_terms[1], kUbStrideAlignSize)) {
    align_term = mul_terms[1];
    div_term = mul_terms[0];
  } else {
    return false;
  }
  (void)align_term;

  const auto div_terms = SplitTopLevel(div_term, " / ");
  if (div_terms.size() != 2U) {
    return false;
  }
  block_len_text = div_terms[1];
  return TryParseBaseDataSize(div_terms[0], dim_product_text, data_type_size_text);
}

bool TryParseBlockDimLinear(const std::string &text,
                            std::string &k_text,
                            std::string &base_text) {
  const auto add_terms = FlattenTopLevel(text, " + ");
  if (add_terms.size() != 2U) {
    return false;
  }

  for (size_t i = 0U; i < add_terms.size(); ++i) {
    const size_t other_index = i == 0U ? 1U : 0U;
    const auto mul_terms = FlattenTopLevel(add_terms[i], " * ");
    if (mul_terms.size() != 2U) {
      continue;
    }

    if (StripOuterParens(mul_terms[0]) == "block_dim") {
      k_text = mul_terms[1];
      base_text = add_terms[other_index];
      return true;
    }
    if (StripOuterParens(mul_terms[1]) == "block_dim") {
      k_text = mul_terms[0];
      base_text = add_terms[other_index];
      return true;
    }
  }
  return false;
}

bool TryParseLinearExpr(const std::string &expr_text,
                        std::string &dim_product_text,
                        std::string &base_cost_text,
                        std::string &k_text) {
  const auto add_terms = FlattenTopLevel(expr_text, " + ");
  if (add_terms.size() != 2U) {
    return false;
  }

  for (size_t i = 0U; i < add_terms.size(); ++i) {
    const auto mul_terms = FlattenTopLevel(add_terms[i], " * ");
    if (mul_terms.size() != 2U) {
      continue;
    }
    if (IsNumberLiteralText(mul_terms[0])) {
      k_text = mul_terms[0];
      dim_product_text = mul_terms[1];
      base_cost_text = add_terms[i == 0U ? 1U : 0U];
      return !dim_product_text.empty() && !base_cost_text.empty();
    }
    if (IsNumberLiteralText(mul_terms[1])) {
      k_text = mul_terms[1];
      dim_product_text = mul_terms[0];
      base_cost_text = add_terms[i == 0U ? 1U : 0U];
      return !dim_product_text.empty() && !base_cost_text.empty();
    }
  }
  return false;
}

bool TryParseBlockDimMul(const std::string &text, std::string &coef_text) {
  const auto mul_terms = FlattenTopLevel(text, " * ");
  if (mul_terms.size() != 2U) {
    return false;
  }
  if (StripOuterParens(mul_terms[0]) == "block_dim") {
    coef_text = mul_terms[1];
    return true;
  }
  if (StripOuterParens(mul_terms[1]) == "block_dim") {
    coef_text = mul_terms[0];
    return true;
  }
  return false;
}

bool TryParseStoreLt32Expr(const std::string &expr_text,
                           std::string &data_size_text,
                           std::string &per_byte_cost_text,
                           std::string &base_cost_text) {
  const auto add_terms = FlattenTopLevel(expr_text, " + ");
  if (add_terms.size() != 3U) {
    return false;
  }

  size_t const_index = add_terms.size();
  size_t block_dim_cost_index = add_terms.size();
  for (size_t i = 0U; i < add_terms.size(); ++i) {
    if (IsNumberLiteralText(add_terms[i])) {
      const_index = i;
      continue;
    }
    std::string block_dim_coef_text;
    if (TryParseBlockDimMul(add_terms[i], block_dim_coef_text)) {
      block_dim_cost_index = i;
    }
  }
  if (const_index >= add_terms.size() || block_dim_cost_index >= add_terms.size() || const_index == block_dim_cost_index) {
    return false;
  }

  const size_t product_index = 3U - const_index - block_dim_cost_index;
  const auto product_terms = FlattenTopLevel(add_terms[product_index], " * ");
  if (product_terms.size() < 2U) {
    return false;
  }

  size_t per_byte_cost_index = product_terms.size();
  for (size_t i = 0U; i < product_terms.size(); ++i) {
    if (StripOuterParens(product_terms[i]).find("block_dim") != std::string::npos) {
      per_byte_cost_index = i;
      break;
    }
  }
  if (per_byte_cost_index >= product_terms.size()) {
    return false;
  }

  per_byte_cost_text = product_terms[per_byte_cost_index];
  std::vector<std::string> data_size_terms;
  data_size_terms.reserve(product_terms.size() - 1U);
  for (size_t i = 0U; i < product_terms.size(); ++i) {
    if (i != per_byte_cost_index) {
      data_size_terms.emplace_back(product_terms[i]);
    }
  }
  data_size_text = JoinTopLevel(data_size_terms, " * ");
  base_cost_text = add_terms[block_dim_cost_index] + " + " + add_terms[const_index];
  return !data_size_text.empty() && !per_byte_cost_text.empty() && !base_cost_text.empty();
}

bool TryParseLimitedStrideExpr(const std::string &stride_text,
                               std::string &stride_used_text) {
  const std::string stripped = StripOuterParens(stride_text);
  if (stripped.rfind("Min(", 0U) != 0U) {
    return false;
  }
  stride_used_text = stride_text;
  return true;
}

bool TryParseStrideProduct(const std::string &expr_text,
                           std::string &block_count_text,
                           std::string &stride_used_text,
                           std::string &k_text) {
  const auto mul_terms = FlattenTopLevel(expr_text, " * ");
  if (mul_terms.size() != 3U) {
    return false;
  }

  size_t const_index = mul_terms.size();
  for (size_t i = 0U; i < mul_terms.size(); ++i) {
    if (IsNumberLiteralText(mul_terms[i])) {
      const_index = i;
      break;
    }
  }
  if (const_index >= mul_terms.size()) {
    return false;
  }
  k_text = mul_terms[const_index];

  std::vector<std::string> remain_terms;
  remain_terms.reserve(2U);
  for (size_t i = 0U; i < mul_terms.size(); ++i) {
    if (i != const_index) {
      remain_terms.emplace_back(mul_terms[i]);
    }
  }
  if (remain_terms.size() != 2U) {
    return false;
  }

  std::string parsed_stride_text;
  if (TryParseLimitedStrideExpr(remain_terms[0], parsed_stride_text)) {
    stride_used_text = parsed_stride_text;
    block_count_text = remain_terms[1];
    return true;
  }
  if (TryParseLimitedStrideExpr(remain_terms[1], parsed_stride_text)) {
    stride_used_text = parsed_stride_text;
    block_count_text = remain_terms[0];
    return true;
  }
  return false;
}

bool TryParseStoreBody(const std::string &store_body_text,
                       std::string &a_text,
                       std::string &b_text,
                       std::string &block_len_text,
                       std::string &block_count_text) {
  const auto body_mul_terms = SplitTopLevel(store_body_text, " * ");
  if (body_mul_terms.size() != 2U) {
    return false;
  }

  block_count_text = body_mul_terms[0];
  std::string base_expr_text = body_mul_terms[1];
  if (SplitTopLevel(block_count_text, " * ").size() < 2U && SplitTopLevel(base_expr_text, " * ").size() >= 2U) {
    std::swap(block_count_text, base_expr_text);
  }

  const auto base_terms = SplitTopLevel(base_expr_text, " + ");
  if (base_terms.size() != 2U) {
    return false;
  }

  const auto base_mul_terms = SplitTopLevel(base_terms[0], " * ");
  if (base_mul_terms.size() != 2U) {
    return false;
  }
  a_text = base_mul_terms[0];
  block_len_text = base_mul_terms[1];
  b_text = base_terms[1];
  return true;
}

bool TryMatchStoreBreakdown(const Expr &expr,
                            const std::string &branch_semantic,
                            SemanticExprBreakdown &breakdown) {
  const std::string expr_text = StripOuterParens(Str(expr));
  const auto top_terms = FlattenTopLevel(expr_text, " + ");
  if (top_terms.size() == 3U) {
    std::string data_size_text;
    std::string per_byte_cost_text;
    std::string base_cost_text;
    if (TryParseStoreLt32Expr(expr_text, data_size_text, per_byte_cost_text, base_cost_text)) {
      SemanticExprBreakdown matched = BuildNoMatchBreakdown(expr, branch_semantic);
      matched.matched = true;
      matched.semantic_kind = SemanticExprKind::kCycles;
      matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kDataSize, SemanticExprValueType::kInt64,
                                                   "data_size", data_size_text));
      matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kLinear, SemanticExprValueType::kDouble,
                                                   "per_byte_cost", per_byte_cost_text));
      matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kCycles, SemanticExprValueType::kDouble,
                                                   "transfer_cost", data_size_text + " * " + per_byte_cost_text));
      matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kHeadCost, SemanticExprValueType::kDouble,
                                                   "base_cost", base_cost_text));
      matched.final_expr = CreateExpr("transfer_cost + base_cost");
      breakdown = matched;
      return true;
    }
  }
  if (top_terms.size() != 2U) {
    return false;
  }

  std::string a_text;
  std::string b_text;
  std::string block_len_text;
  std::string block_count_text;
  std::string head_cost_text;
  if (TryParseStoreBody(top_terms[0], a_text, b_text, block_len_text, block_count_text)) {
    head_cost_text = top_terms[1];
  } else if (TryParseStoreBody(top_terms[1], a_text, b_text, block_len_text, block_count_text)) {
    head_cost_text = top_terms[0];
  } else {
    return false;
  }

  std::string a_k_text;
  std::string a_base_text;
  std::string b_k_text;
  std::string b_base_text;
  if (!TryParseBlockDimLinear(a_text, a_k_text, a_base_text) ||
      !TryParseBlockDimLinear(b_text, b_k_text, b_base_text)) {
    return false;
  }

  SemanticExprBreakdown matched = BuildNoMatchBreakdown(expr, branch_semantic);
  matched.matched = true;
  matched.semantic_kind = SemanticExprKind::kHeadCost;
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kLinear, SemanticExprValueType::kDouble,
                                               "store_a_slope", a_k_text));
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kLinear, SemanticExprValueType::kDouble,
                                               "store_a_base", a_base_text));
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kThroughput, SemanticExprValueType::kDouble,
                                               "store_a", a_text));
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kLinear, SemanticExprValueType::kDouble,
                                               "store_b_slope", b_k_text));
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kLinear, SemanticExprValueType::kDouble,
                                               "store_b_base", b_base_text));
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kThroughput, SemanticExprValueType::kDouble,
                                               "store_b", b_text));
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kBlockLen, SemanticExprValueType::kInt64,
                                               "block_len", block_len_text));
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kBlockCountStride, SemanticExprValueType::kInt64,
                                               "block_count", block_count_text));
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kHeadCost, SemanticExprValueType::kDouble,
                                               "head_cost", head_cost_text));
  matched.final_expr = CreateExpr("((store_a * block_len + store_b) * block_count) + head_cost");
  breakdown = matched;
  return true;
}

bool TryMatchStrideBreakdown(const Expr &expr,
                             const std::string &branch_semantic,
                             SemanticExprBreakdown &breakdown) {
  std::string block_count_text;
  std::string stride_used_text;
  std::string k_text;
  if (!TryParseStrideProduct(Str(expr), block_count_text, stride_used_text, k_text)) {
    return false;
  }

  SemanticExprBreakdown matched = BuildNoMatchBreakdown(expr, branch_semantic);
  matched.matched = true;
  matched.semantic_kind = SemanticExprKind::kBlockCountStride;
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kBlockCountStride, SemanticExprValueType::kInt64,
                                               "block_count", block_count_text));
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kBlockCountStride, SemanticExprValueType::kInt64,
                                               "stride_used", stride_used_text));
  matched.final_expr = CreateExpr((k_text + " * block_count * stride_used").c_str());
  breakdown = matched;
  return true;
}

bool TryMatchStrideWithPenaltyBreakdown(const Expr &expr,
                                        const std::string &branch_semantic,
                                        SemanticExprBreakdown &breakdown) {
  const auto add_terms = FlattenTopLevel(Str(expr), " + ");
  if (add_terms.size() != 2U) {
    return false;
  }

  std::string block_count_text;
  std::string stride_used_text;
  std::string stride_k_text;
  std::string penalty_text;
  std::string penalty_k_text;
  bool has_stride = false;
  bool has_penalty = false;
  for (const auto &term : add_terms) {
    if (!has_stride && TryParseStrideProduct(term, block_count_text, stride_used_text, stride_k_text)) {
      has_stride = true;
      continue;
    }
    std::string penalty_block_count_text;
    std::string penalty_stride_used_text;
    if (!has_penalty && TryParseStrideProduct(term, penalty_block_count_text, penalty_stride_used_text, penalty_k_text)) {
      if (penalty_block_count_text == block_count_text || !has_stride) {
        penalty_text = term;
        has_penalty = true;
      }
    }
  }
  if (!has_stride || !has_penalty) {
    return false;
  }

  SemanticExprBreakdown matched = BuildNoMatchBreakdown(expr, branch_semantic);
  matched.matched = true;
  matched.semantic_kind = SemanticExprKind::kPenalty;
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kBlockCountStride, SemanticExprValueType::kInt64,
                                               "block_count", block_count_text));
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kBlockCountStride, SemanticExprValueType::kInt64,
                                               "stride_used", stride_used_text));
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kPenalty, SemanticExprValueType::kDouble,
                                               "penalty", penalty_text));
  matched.final_expr = CreateExpr((stride_k_text + " * block_count * stride_used + penalty").c_str());
  breakdown = matched;
  return true;
}

bool TryMatchLinearBreakdown(const Expr &expr,
                             const std::string &branch_semantic,
                             SemanticExprBreakdown &breakdown) {
  std::string dim_product_text;
  std::string base_cost_text;
  std::string k_text;
  if (!TryParseLinearExpr(Str(expr), dim_product_text, base_cost_text, k_text)) {
    return false;
  }

  SemanticExprBreakdown matched = BuildNoMatchBreakdown(expr, branch_semantic);
  matched.matched = true;
  matched.semantic_kind = SemanticExprKind::kLinear;
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kDimProduct, SemanticExprValueType::kInt64,
                                               "dim_product", dim_product_text));
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kLinear, SemanticExprValueType::kDouble,
                                               "base_cost", base_cost_text));
  matched.final_expr = CreateExpr((k_text + " * dim_product + base_cost").c_str());
  breakdown = matched;
  return true;
}

// Target LoadStore semantic sample:
// int64_t data_size = ...;
// double throughput = ...;
// double cycles = ...;
// double head_cost = ...;
// double penalty = ...;
// branch_perf = cycles + head_cost + penalty;
//
// Target LoadUbStride semantic sample (expand_data=true):
// int64_t block_len = ...;   // if recognizable from expression text
// int64_t data_size = ...;   // adjusted data size after stride expansion
// double throughput = ...;
// double cycles = ...;
// double head_cost = ...;
// double penalty = ...;
// branch_perf = cycles + head_cost + penalty;
//
// Target Store semantic sample:
// double store_a_slope = ...;
// double store_a_base = ...;
// double store_a = store_a_slope * block_dim + store_a_base;
// double store_b_slope = ...;
// double store_b_base = ...;
// double store_b = store_b_slope * block_dim + store_b_base;
// int64_t block_len = ...;
// int64_t block_count = ...;
// double head_cost = ...;
// branch_perf = (store_a * block_len + store_b) * block_count + head_cost;
bool TryMatchLoadStoreBreakdown(const Expr &expr,
                                const std::string &branch_semantic,
                                SemanticExprBreakdown &breakdown) {
  const std::string expr_text = StripOuterParens(Str(expr));
  const auto top_terms = FlattenTopLevel(expr_text, " + ");
  if (top_terms.size() != 3U) {
    return false;
  }

  std::string penalty_text;
  std::string hl_text;
  std::string head_cost_text;
  std::string throughput_text;
  size_t penalty_index = top_terms.size();
  for (size_t i = 0U; i < top_terms.size(); ++i) {
    if (TryMatchPenalty(top_terms[i], hl_text, head_cost_text, throughput_text)) {
      penalty_text = top_terms[i];
      penalty_index = i;
      break;
    }
  }
  if (penalty_index >= top_terms.size()) {
    return false;
  }

  std::vector<std::string> remain_terms;
  for (size_t i = 0U; i < top_terms.size(); ++i) {
    if (i != penalty_index) {
      remain_terms.emplace_back(top_terms[i]);
    }
  }

  std::string cycles_text;
  std::string data_size_text;
  bool has_head_cost = false;
  for (const auto &term : remain_terms) {
    if (StripOuterParens(term) == StripOuterParens(head_cost_text)) {
      has_head_cost = true;
      continue;
    }
    const auto div_terms = SplitTopLevel(term, " / ");
    if (div_terms.size() == 2U && StripOuterParens(div_terms[1]) == StripOuterParens(throughput_text)) {
      cycles_text = term;
      data_size_text = div_terms[0];
    }
  }
  if (!has_head_cost || cycles_text.empty() || data_size_text.empty()) {
    return false;
  }

  std::string dim_product_text;
  std::string data_type_size_text;
  std::string block_len_text;
  const bool is_adjusted_data =
      TryParseAdjustedDataSize(data_size_text, dim_product_text, data_type_size_text, block_len_text);
  if (!is_adjusted_data && !TryParseBaseDataSize(data_size_text, dim_product_text, data_type_size_text)) {
    return false;
  }
  (void)data_type_size_text;

  SemanticExprBreakdown matched = BuildNoMatchBreakdown(expr, branch_semantic);
  matched.matched = true;
  matched.semantic_kind = SemanticExprKind::kCycles;
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kDimProduct, SemanticExprValueType::kInt64,
                                               "dim_product", dim_product_text));
  if (is_adjusted_data && !block_len_text.empty()) {
    matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kBlockLen, SemanticExprValueType::kInt64,
                                                 "block_len", block_len_text));
  }
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kDataSize, SemanticExprValueType::kInt64,
                                               "data_size", data_size_text));
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kThroughput, SemanticExprValueType::kDouble,
                                               "throughput", throughput_text));
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kCycles, SemanticExprValueType::kDouble,
                                               "cycles", cycles_text));
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kHeadCost, SemanticExprValueType::kDouble,
                                               "head_cost", head_cost_text));
  matched.items.emplace_back(BuildSemanticItem(SemanticExprKind::kPenalty, SemanticExprValueType::kDouble,
                                               "penalty", penalty_text));
  matched.final_expr = CreateExpr("cycles + head_cost + penalty");
  breakdown = matched;
  return true;
}
}  // namespace

SemanticExprBreakdown TryBreakdownPerfExpr(const Expr &expr, const std::string &branch_semantic) {
  SemanticExprBreakdown breakdown = BuildNoMatchBreakdown(expr, branch_semantic);
  if (TryMatchLoadStoreBreakdown(expr, branch_semantic, breakdown)) {
    return breakdown;
  }
  if (TryMatchStoreBreakdown(expr, branch_semantic, breakdown)) {
    return breakdown;
  }
  if (TryMatchStrideWithPenaltyBreakdown(expr, branch_semantic, breakdown)) {
    return breakdown;
  }
  if (TryMatchStrideBreakdown(expr, branch_semantic, breakdown)) {
    return breakdown;
  }
  if (TryMatchLinearBreakdown(expr, branch_semantic, breakdown)) {
    return breakdown;
  }
  return breakdown;
}

std::string BuildStructuredPerfCanonicalKey(const StructuredPerfDecl &decl) {
  CanonicalKeyContext ctx;
  const std::string canonical_result = GetOrAllocateCanonicalName(ctx, decl.result_var_name);
  return "structured_decl(" + canonical_result + "," + BuildCanonicalValueTypeText(decl.result_type) + "," +
         BuildCanonicalBlockKey(decl.block, ctx) + ")";
}

std::string SanitizeIdentifier(const std::string &raw_name, size_t max_length) {
  std::string result;
  result.reserve(raw_name.size());
  bool prev_is_underscore = false;
  for (const char c : raw_name) {
    const unsigned char ch = static_cast<unsigned char>(c);
    if (std::isalnum(ch)) {
      result.push_back(static_cast<char>(std::tolower(ch)));
      prev_is_underscore = false;
      continue;
    }
    if (!prev_is_underscore) {
      result.push_back('_');
      prev_is_underscore = true;
    }
  }
  result = TrimUnderscore(result);
  if (result.empty()) {
    result = "semantic";
  }
  return TruncateIdentifier(result, max_length);
}

bool HasPerfSuffix(const std::string &name) {
  static const std::string kPerfSuffix = "_perf";
  return name.size() >= kPerfSuffix.size() &&
         name.compare(name.size() - kPerfSuffix.size(), kPerfSuffix.size(), kPerfSuffix) == 0;
}

std::string EnsurePerfSuffix(const std::string &name) {
  return HasPerfSuffix(name) ? name : name + "_perf";
}

std::string BuildConditionSemanticName(const std::string &explicit_label,
                                       CondType cond_type,
                                       const Expr &cond_left,
                                       const Expr &cond_right,
                                       size_t max_length) {
  const std::string semantic = BuildSemanticLabel(explicit_label, cond_type, cond_left, cond_right, max_length);
  return SanitizeIdentifier("is_" + semantic, max_length);
}

SemanticBranchNames BuildBranchSemanticNames(const std::string &explicit_label,
                                             CondType cond_type,
                                             const Expr &cond_left,
                                             const Expr &cond_right,
                                             size_t max_length) {
  const std::string semantic = BuildSemanticLabel(explicit_label, cond_type, cond_left, cond_right, max_length);
  if (const auto *config = FindSemanticNameConfig(semantic); config != nullptr) {
    return {SanitizeIdentifier(config->true_branch_name, max_length),
            SanitizeIdentifier(config->false_branch_name, max_length)};
  }
  if (HasPerfSuffix(semantic)) {
    return {SanitizeIdentifier(semantic, max_length),
            SanitizeIdentifier("non_" + semantic, max_length)};
  }
  return {SanitizeIdentifier(semantic + "_true_perf", max_length),
          SanitizeIdentifier("non_" + EnsurePerfSuffix(semantic), max_length)};
}

SemanticFamily GetSemanticFamily(const std::string &label) {
  if (const auto *config = FindSemanticNameConfig(label); config != nullptr) {
    return config->family;
  }
  return SemanticFamily::kUnknown;
}

bool IsKnownSemanticLabel(const std::string &label) {
  return FindSemanticNameConfig(label) != nullptr;
}

bool ShouldPreferInlineBranchExpr(const std::string &label) {
  const SemanticFamily family = GetSemanticFamily(label);
  return family == SemanticFamily::kLoadSize || family == SemanticFamily::kHead;
}

std::string ScopeNamer::Allocate(const std::string &preferred_name) {
  const std::string sanitized = SanitizeIdentifier(preferred_name, max_length_);
  if (used_names_.insert(sanitized).second) {
    return sanitized;
  }
  uint32_t suffix = 1U;
  while (true) {
    const std::string suffix_text = "_" + std::to_string(suffix++);
    size_t available_length = max_length_;
    if (available_length > suffix_text.size()) {
      available_length -= suffix_text.size();
    } else {
      available_length = kMinTrimmedLength;
    }
    std::string candidate = TruncateIdentifier(sanitized, available_length);
    candidate = TrimUnderscore(candidate);
    if (candidate.empty()) {
      candidate = "semantic";
    }
    candidate += suffix_text;
    if (used_names_.insert(candidate).second) {
      return candidate;
    }
  }
}
}  // namespace att

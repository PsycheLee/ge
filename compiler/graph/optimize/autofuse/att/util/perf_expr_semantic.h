/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ATT_PERF_EXPR_SEMANTIC_H_
#define ATT_PERF_EXPR_SEMANTIC_H_

#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <vector>
#include "base/base_types.h"

namespace att {
enum class CondType : int32_t;

enum class SemanticFamily : int32_t {
  kUnknown = 0,
  kLoadSize,
  kAlignment,
  kThreshold,
  kHead,
  kContinuity,
  kSwap,
};

struct SemanticBranchNames {
  std::string true_branch_name;
  std::string false_branch_name;
};

enum class SemanticExprKind : int32_t {
  kUnknown = 0,
  kDimProduct,
  kBlockLen,
  kDataSize,
  kThroughput,
  kCycles,
  kHeadCost,
  kPenalty,
  kBlockCountStride,
  kLinear,
};

enum class SemanticExprValueType : int32_t {
  kDouble = 0,
  kInt64,
};

struct SemanticExprItem {
  SemanticExprKind kind{SemanticExprKind::kUnknown};
  SemanticExprValueType value_type{SemanticExprValueType::kDouble};
  std::string semantic_name;
  Expr expr;
};

struct SemanticExprBreakdown {
  bool matched{false};
  std::string branch_semantic;
  SemanticExprKind semantic_kind{SemanticExprKind::kUnknown};
  std::vector<SemanticExprItem> items;
  Expr final_expr;
};

struct StructuredPerfDecl;

SemanticExprBreakdown TryBreakdownPerfExpr(const Expr &expr, const std::string &branch_semantic);
std::string BuildStructuredPerfCanonicalKey(const StructuredPerfDecl &decl);

std::string BuildConditionSemanticName(const std::string &explicit_label,
                                       CondType cond_type,
                                       const Expr &cond_left,
                                       const Expr &cond_right,
                                       size_t max_length = 40U);
SemanticBranchNames BuildBranchSemanticNames(const std::string &explicit_label,
                                             CondType cond_type,
                                             const Expr &cond_left,
                                             const Expr &cond_right,
                                             size_t max_length = 40U);
std::string SanitizeIdentifier(const std::string &raw_name, size_t max_length = 40U);
SemanticFamily GetSemanticFamily(const std::string &label);
bool IsKnownSemanticLabel(const std::string &label);
bool ShouldPreferInlineBranchExpr(const std::string &label);

class ScopeNamer {
 public:
  explicit ScopeNamer(size_t max_length = 40U) : max_length_(max_length) {}
  std::string Allocate(const std::string &preferred_name);

 private:
  size_t max_length_{40U};
  std::set<std::string> used_names_;
};
}  // namespace att
#endif  // ATT_PERF_EXPR_SEMANTIC_H_

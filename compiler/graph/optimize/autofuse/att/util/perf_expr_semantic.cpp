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
#include <utility>
#include <vector>
#include "util/ternary_op.h"

namespace att {
namespace {
constexpr size_t kDefaultMaxNameLength = 40U;
constexpr size_t kMinTrimmedLength = 1U;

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
}  // namespace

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
  return {SanitizeIdentifier(semantic + "_true_perf", max_length),
          SanitizeIdentifier("non_" + semantic + "_perf", max_length)};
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

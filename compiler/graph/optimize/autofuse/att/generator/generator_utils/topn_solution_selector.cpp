/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "generator_utils/topn_solution_selector.h"

#include <algorithm>
#include <sstream>
#include <unordered_set>

namespace att {
std::string TopnSolutionSelector::GenCompareCandidateSolutionInGroup() {
  std::stringstream ss;
  ss << "inline bool CompareCandidateSolutionInGroup(const CandidateSolution &lhs, "
        "const CandidateSolution &rhs) {" << std::endl;
  ss << "  if (lhs.tiling_case_score != rhs.tiling_case_score) {" << std::endl;
  ss << "    return lhs.tiling_case_score > rhs.tiling_case_score;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  return lhs.modeled_perf < rhs.modeled_perf;" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}

std::string TopnSolutionSelector::GenCompareCandidateSolutionAcrossScheduleResults() {
  std::stringstream ss;
  ss << "inline const std::string &GetCandidateSolutionReprKey(const CandidateSolution &candidate) {" << std::endl;
  ss << "  return candidate.canonical_repr;" << std::endl;
  ss << "}" << std::endl;
  ss << std::endl;
  ss << "inline bool CompareCandidateSolutionAcrossScheduleResults(const CandidateSolution &lhs, "
        "const CandidateSolution &rhs) {" << std::endl;
  ss << "  if (lhs.is_default != rhs.is_default) {" << std::endl;
  ss << "    return lhs.is_default;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  if (lhs.schedule_result_score != rhs.schedule_result_score) {" << std::endl;
  ss << "    return lhs.schedule_result_score > rhs.schedule_result_score;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  if (lhs.modeled_perf != rhs.modeled_perf) {" << std::endl;
  ss << "    return lhs.modeled_perf < rhs.modeled_perf;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  if (lhs.asc_graph_id != rhs.asc_graph_id) {" << std::endl;
  ss << "    return lhs.asc_graph_id < rhs.asc_graph_id;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  if (lhs.impl_graph_id != rhs.impl_graph_id) {" << std::endl;
  ss << "    return lhs.impl_graph_id < rhs.impl_graph_id;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  return GetCandidateSolutionReprKey(lhs) < GetCandidateSolutionReprKey(rhs);" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}

std::string TopnSolutionSelector::GenDeduplicateCandidateSolutions() {
  std::stringstream ss;
  ss << "inline void DeduplicateCandidateSolutions(std::vector<CandidateSolution> &solutions) {" << std::endl;
  ss << "  std::unordered_set<std::string> seen;" << std::endl;
  ss << "  std::vector<CandidateSolution> deduplicated;" << std::endl;
  ss << "  for (const auto &solution : solutions) {" << std::endl;
  ss << "    if (seen.insert(GetCandidateSolutionReprKey(solution)).second) {" << std::endl;
  ss << "      deduplicated.emplace_back(solution);" << std::endl;
  ss << "    }" << std::endl;
  ss << "  }" << std::endl;
  ss << "  solutions.swap(deduplicated);" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}

std::string TopnSolutionSelector::GenSelectTopnCandidateSolutions() {
  std::stringstream ss;
  ss << "inline void SelectTopnCandidateSolutions(std::vector<CandidateSolution> &solutions, int64_t topn) {" << std::endl;
  ss << "  DeduplicateCandidateSolutions(solutions);" << std::endl;
  ss << "  std::sort(solutions.begin(), solutions.end(), CompareCandidateSolutionAcrossScheduleResults);" << std::endl;
  ss << "  if (topn > 0 && static_cast<int64_t>(solutions.size()) > topn) {" << std::endl;
  ss << "    solutions.resize(static_cast<size_t>(topn));" << std::endl;
  ss << "  }" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}
}  // namespace att

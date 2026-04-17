/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "generator_utils/topn_solution_generator.h"

#include <sstream>

namespace att {
std::string TopnSolutionGenerator::GenCandidateSolutionStruct() {
  std::stringstream ss;
  ss << "struct CandidateSolution {" << std::endl;
  ss << "  AutofuseTilingData tiling_data;" << std::endl;
  ss << "  int64_t workspace = 0;" << std::endl;
  ss << "  int64_t block_dim = 0;" << std::endl;
  ss << "  double tiling_case_score = 0;" << std::endl;
  ss << "  double schedule_result_score = 0;" << std::endl;
  ss << "  double modeled_perf = 0;" << std::endl;
  ss << "  bool is_default = false;" << std::endl;
  ss << "  uint32_t asc_graph_id = 0;" << std::endl;
  ss << "  uint32_t impl_graph_id = 0;" << std::endl;
  ss << "  std::vector<int64_t> group_case_ids;" << std::endl;
  ss << "  std::map<std::string, std::string> input_config;" << std::endl;
  ss << "};" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenCandidateSolutionVectorDef(const std::string &var_name) {
  std::stringstream ss;
  ss << "std::vector<CandidateSolution> " << var_name << ";" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenAppendCandidateSolutionFunc() {
  std::stringstream ss;
  ss << "inline void AppendCandidateSolution(std::vector<CandidateSolution> &solutions, "
        "const CandidateSolution &candidate) {" << std::endl;
  ss << "  solutions.emplace_back(candidate);" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenBuildDefaultCandidateSolutionFunc() {
  std::stringstream ss;
  ss << "inline CandidateSolution BuildDefaultCandidateSolution(const AutofuseTilingData &tiling_data, "
        "int64_t workspace, int64_t block_dim) {" << std::endl;
  ss << "  CandidateSolution candidate;" << std::endl;
  ss << "  candidate.tiling_data = tiling_data;" << std::endl;
  ss << "  candidate.workspace = workspace;" << std::endl;
  ss << "  candidate.block_dim = block_dim;" << std::endl;
  ss << "  candidate.is_default = true;" << std::endl;
  ss << "  return candidate;" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenAppendCurrentCandidateSolutionFunc() {
  std::stringstream ss;
  ss << "inline void AppendCurrentCandidateSolution(std::vector<CandidateSolution> &candidate_solutions, "
        "const AutofuseTilingData &tiling_data, int64_t workspace, int64_t block_dim, "
        "double tiling_case_score, double schedule_result_score, double modeled_perf, "
        "bool is_default, uint32_t asc_graph_id, uint32_t impl_graph_id, "
        "const std::vector<int64_t> &group_case_ids) {" << std::endl;
  ss << "  CandidateSolution candidate;" << std::endl;
  ss << "  candidate.tiling_data = tiling_data;" << std::endl;
  ss << "  candidate.workspace = workspace;" << std::endl;
  ss << "  candidate.block_dim = block_dim;" << std::endl;
  ss << "  candidate.tiling_case_score = tiling_case_score;" << std::endl;
  ss << "  candidate.schedule_result_score = schedule_result_score;" << std::endl;
  ss << "  candidate.modeled_perf = modeled_perf;" << std::endl;
  ss << "  candidate.is_default = is_default;" << std::endl;
  ss << "  candidate.asc_graph_id = asc_graph_id;" << std::endl;
  ss << "  candidate.impl_graph_id = impl_graph_id;" << std::endl;
  ss << "  candidate.group_case_ids = group_case_ids;" << std::endl;
  ss << "  AppendCandidateSolution(candidate_solutions, candidate);" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenCollectCandidateSolutionFunc() {
  std::stringstream ss;
  ss << "inline void CollectCandidateSolution(std::vector<CandidateSolution> &candidate_solutions, "
        "const AutofuseTilingData &tiling_data, int64_t workspace, int64_t block_dim, "
        "double tiling_case_score, double schedule_result_score, double modeled_perf, "
        "uint32_t asc_graph_id, uint32_t impl_graph_id, int64_t group_case_id) {" << std::endl;
  ss << "  std::vector<int64_t> group_case_ids = {group_case_id};" << std::endl;
  ss << "  AppendCurrentCandidateSolution(candidate_solutions, tiling_data, workspace, block_dim, "
        "tiling_case_score, schedule_result_score, modeled_perf, false, asc_graph_id, impl_graph_id, group_case_ids);"
     << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenBuildDefaultCandidateCode(const std::string &tiling_var,
                                                                const std::string &workspace_var,
                                                                const std::string &block_dim_var,
                                                                const std::string &candidate_var) {
  std::stringstream ss;
  ss << "  CandidateSolution " << candidate_var << ";" << std::endl;
  ss << "  " << candidate_var << ".tiling_data = " << tiling_var << ";" << std::endl;
  ss << "  " << candidate_var << ".workspace = static_cast<int64_t>(" << workspace_var << ");" << std::endl;
  ss << "  " << candidate_var << ".block_dim = static_cast<int64_t>(" << block_dim_var << ");" << std::endl;
  ss << "  " << candidate_var << ".is_default = true;" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenGroupCandidateStruct(const std::string &tiling_data_type_name) {
  std::stringstream ss;
  ss << "struct GroupCandidate {" << std::endl;
  ss << "  int64_t tiling_case_id = 0;" << std::endl;
  ss << "  double tiling_case_score = 0;" << std::endl;
  ss << "  double modeled_perf = 0;" << std::endl;
  ss << "  std::string tiling_repr;" << std::endl;
  ss << "  int64_t workspace = 0;" << std::endl;
  ss << "  int64_t block_dim = 0;" << std::endl;
  ss << "  std::map<std::string, std::string> input_config;" << std::endl;
  ss << "  " << tiling_data_type_name << " tiling_data;" << std::endl;
  ss << "};" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenTopnSearchContextStruct(const std::string &tiling_data_type_name) {
  std::stringstream ss;
  ss << "struct TopnSearchContext {" << std::endl;
  ss << "  int64_t requested_topn = 1;" << std::endl;
  ss << "  std::map<std::string, std::string> input_config;" << std::endl;
  ss << "  std::vector<GroupCandidate> group_candidates;" << std::endl;
  ss << "  std::map<int64_t, std::vector<GroupCandidate>> per_group_candidates;" << std::endl;
  ss << "  std::string default_repr;" << std::endl;
  ss << "  " << tiling_data_type_name << " *parent_tiling_data = nullptr;" << std::endl;
  ss << "};" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenAppendGroupCandidateFunc() {
  std::stringstream ss;
  ss << "inline void AppendGroupCandidate(TopnSearchContext *ctx, int64_t group_idx, "
        "int64_t tiling_case_id, "
        "double tiling_case_score, double modeled_perf, "
        "const std::string &tiling_repr, int64_t workspace, int64_t block_dim, "
        "const std::map<std::string, std::string> &input_config) {" << std::endl;
  ss << "  if (ctx == nullptr) { return; }" << std::endl;
  ss << "  GroupCandidate gc;" << std::endl;
  ss << "  gc.tiling_case_id = tiling_case_id;" << std::endl;
  ss << "  gc.tiling_case_score = tiling_case_score;" << std::endl;
  ss << "  gc.modeled_perf = modeled_perf;" << std::endl;
  ss << "  gc.tiling_repr = tiling_repr;" << std::endl;
  ss << "  gc.workspace = workspace;" << std::endl;
  ss << "  gc.block_dim = block_dim;" << std::endl;
  ss << "  gc.input_config = input_config;" << std::endl;
  ss << "  if (ctx->parent_tiling_data != nullptr) {" << std::endl;
  ss << "    gc.tiling_data = *ctx->parent_tiling_data;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  OP_LOGD(OP_NAME, \"[TOPN] group_candidate: case_id=%ld, score=%.2f, perf=%.2f, ws=%ld, bd=%ld, \""
        " \"input_config=%s\", gc.tiling_case_id, gc.tiling_case_score, gc.modeled_perf, "
        "gc.workspace, gc.block_dim, InputConfigToString(gc.input_config).c_str());" << std::endl;
  ss << "  ctx->group_candidates.emplace_back(gc);" << std::endl;
  ss << "  ctx->per_group_candidates[group_idx].emplace_back(gc);" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenSortGroupCandidatesFunc() {
  std::stringstream ss;
  ss << "inline void SortGroupCandidates(std::vector<GroupCandidate> &candidates) {" << std::endl;
  ss << "  std::sort(candidates.begin(), candidates.end(), "
        "[](const GroupCandidate &a, const GroupCandidate &b) {" << std::endl;
  ss << "    if (a.tiling_case_score != b.tiling_case_score) {" << std::endl;
  ss << "      return a.tiling_case_score > b.tiling_case_score;" << std::endl;
  ss << "    }" << std::endl;
  ss << "    return a.modeled_perf < b.modeled_perf;" << std::endl;
  ss << "  });" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenInputConfigToStringFunc() {
  std::stringstream ss;
  ss << "inline std::string InputConfigToString(const std::map<std::string, std::string> &config) {" << std::endl;
  ss << "  if (config.empty()) { return \"{}\"; }" << std::endl;
  ss << "  std::string result = \"{\";" << std::endl;
  ss << "  for (auto it = config.begin(); it != config.end(); ++it) {" << std::endl;
  ss << "    if (it != config.begin()) { result += \",\"; }" << std::endl;
  ss << "    result += it->first + \"=\" + it->second;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  result += \"}\";" << std::endl;
  ss << "  return result;" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenBuildCandidatesFromSingleGroupFunc() {
  std::stringstream ss;
  ss << "inline std::vector<CandidateSolution> BuildCandidatesFromSingleGroup("
        "const std::vector<GroupCandidate> &group_candidates, "
        "const std::string &default_repr) {" << std::endl;
  ss << "  std::vector<CandidateSolution> solutions;" << std::endl;
  ss << "  for (const auto &gc : group_candidates) {" << std::endl;
  ss << "    CandidateSolution sol;" << std::endl;
  ss << "    sol.workspace = gc.workspace;" << std::endl;
  ss << "    sol.block_dim = gc.block_dim;" << std::endl;
  ss << "    sol.tiling_case_score = gc.tiling_case_score;" << std::endl;
  ss << "    sol.modeled_perf = gc.modeled_perf;" << std::endl;
  ss << "    sol.is_default = (gc.tiling_repr == default_repr);" << std::endl;
  ss << "    sol.group_case_ids.push_back(gc.tiling_case_id);" << std::endl;
  ss << "    sol.input_config = gc.input_config;" << std::endl;
  ss << "    solutions.emplace_back(sol);" << std::endl;
  ss << "  }" << std::endl;
  ss << "  return solutions;" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenBuildCandidatesFromMultiGroupFunc(
    const std::vector<std::string> &) {
  std::stringstream ss;
  ss << "inline std::vector<CandidateSolution> BuildCandidatesFromMultiGroup("
        "const std::vector<std::vector<GroupCandidate>> &per_group_candidates, "
        "const std::vector<std::pair<size_t, size_t>> &reuse_group_pairs, "
        "const std::string &default_repr) {" << std::endl;
  ss << "  if (per_group_candidates.empty()) { return {}; }" << std::endl;
  ss << "  if (per_group_candidates.size() == 1) { "
        "return BuildCandidatesFromSingleGroup(per_group_candidates[0], default_repr); }" << std::endl;
  ss << "  std::map<size_t, size_t> reuse_map;" << std::endl;
  ss << "  for (const auto &p : reuse_group_pairs) { reuse_map[p.first] = p.second; }" << std::endl;
  ss << "  auto combine_groups = [&](const std::vector<size_t> &indices) -> CandidateSolution {" << std::endl;
  ss << "    CandidateSolution sol;" << std::endl;
  ss << "    for (size_t g = 0; g < per_group_candidates.size(); ++g) {" << std::endl;
  ss << "      size_t actual_idx = indices[g];" << std::endl;
  ss << "      auto it = reuse_map.find(g);" << std::endl;
  ss << "      if (it != reuse_map.end()) { actual_idx = indices[it->second]; }" << std::endl;
  ss << "      const auto &gc = per_group_candidates[g][actual_idx];" << std::endl;
  ss << "      sol.group_case_ids.push_back(gc.tiling_case_id);" << std::endl;
  ss << "      sol.tiling_case_score = std::max(sol.tiling_case_score, gc.tiling_case_score);" << std::endl;
  ss << "      sol.modeled_perf = std::max(sol.modeled_perf, gc.modeled_perf);" << std::endl;
  ss << "      sol.workspace += gc.workspace;" << std::endl;
  ss << "      sol.block_dim = std::max(sol.block_dim, gc.block_dim);" << std::endl;
  ss << "      sol.input_config = gc.input_config;" << std::endl;
  ss << "      sol.is_default = sol.is_default || (gc.tiling_repr == default_repr);" << std::endl;
  ss << "    }" << std::endl;
  ss << "    return sol;" << std::endl;
  ss << "  };" << std::endl;
  ss << "  std::vector<size_t> default_indices(per_group_candidates.size(), 0);" << std::endl;
  ss << "  std::vector<CandidateSolution> solutions;" << std::endl;
  ss << "  solutions.push_back(combine_groups(default_indices));" << std::endl;
  ss << "  for (size_t g = 0; g < per_group_candidates.size(); ++g) {" << std::endl;
  ss << "    if (reuse_map.count(g) > 0) { continue; }" << std::endl;
  ss << "    for (size_t ci = 1; ci < per_group_candidates[g].size(); ++ci) {" << std::endl;
  ss << "      std::vector<size_t> indices(per_group_candidates.size(), 0);" << std::endl;
  ss << "      indices[g] = ci;" << std::endl;
  ss << "      solutions.push_back(combine_groups(indices));" << std::endl;
  ss << "    }" << std::endl;
  ss << "  }" << std::endl;
  ss << "  for (const auto &sol : solutions) {" << std::endl;
  ss << "    std::string group_case_ids_str;" << std::endl;
  ss << "    for (size_t i = 0; i < sol.group_case_ids.size(); ++i) {" << std::endl;
  ss << "      if (i > 0) group_case_ids_str += \",\";" << std::endl;
  ss << "      group_case_ids_str += std::to_string(sol.group_case_ids[i]);" << std::endl;
  ss << "    }" << std::endl;
  ss << "    OP_LOGD(OP_NAME, \"[TOPN] combine: groups=%s, aggregated_perf=%.2f, is_default=%d, \""
          " \"input_config=%s\", group_case_ids_str.c_str(), sol.modeled_perf, sol.is_default, "
          "InputConfigToString(sol.input_config).c_str());" << std::endl;
  ss << "  }" << std::endl;
  ss << "  return solutions;" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenGetTilingDataReprFunc(const std::string &tiling_type_name, bool is_uniq_group) {
  std::string tiling_key_getter = is_uniq_group ? "tiling_data->get_tiling_key()" : "tiling_data->get_graph0_tiling_key()";
  std::stringstream ss;
  ss << "std::string GetTilingDataRepr(const " << tiling_type_name << " *tiling_data) {" << std::endl;
  ss << "  if (tiling_data == nullptr) { return \"\"; }" << std::endl;
  ss << "  std::stringstream ss;" << std::endl;
  ss << "  ss << \"bd=\" << tiling_data->get_block_dim()" << std::endl;
  ss << "     << \",tk=\" << " << tiling_key_getter << ";" << std::endl;
  ss << "  return ss.str();" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}
}  // namespace att

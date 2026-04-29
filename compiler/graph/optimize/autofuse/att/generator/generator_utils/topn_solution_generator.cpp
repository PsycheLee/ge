/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
std::string TopnSolutionGenerator::GenGetTilingRequestStruct() {
  std::stringstream ss;
  ss << "struct GetTilingRequest {" << std::endl;
  ss << "  std::vector<int64_t> symbol_values;" << std::endl;
  ss << "  const std::map<std::string, std::string> *input_config = nullptr;" << std::endl;
  ss << "  ResLimit *res_limit = nullptr;" << std::endl;
  ss << "  int64_t topn = 1;" << std::endl;
  ss << "};" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenCandidateSolutionStruct() {
  std::stringstream ss;
  ss << "struct CandidateSolution {" << std::endl;
  ss << "  AutofuseTilingData tiling_data;" << std::endl;
  ss << "  int64_t workspace = 0;" << std::endl;
  ss << "  int64_t block_dim = 0;" << std::endl;
  ss << "  double tiling_case_score = 0.0;" << std::endl;
  ss << "  double schedule_result_score = 0.0;" << std::endl;
  ss << "  double modeled_perf = 0.0;" << std::endl;
  ss << "  bool is_default = false;" << std::endl;
  ss << "  uint32_t asc_graph_id = 0;" << std::endl;
  ss << "  uint32_t schedule_result_key = 0;" << std::endl;
  ss << "  std::vector<uint32_t> group_case_ids;" << std::endl;
  ss << "  std::map<std::string, std::string> input_config;" << std::endl;
  ss << "};" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenGetTilingResponseStruct() {
  std::stringstream ss;
  ss << "struct GetTilingResponse {" << std::endl;
  ss << "  std::vector<CandidateSolution> candidate_solutions;" << std::endl;
  ss << "};" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenScheduleResultContextStruct() {
  std::stringstream ss;
  ss << "struct ScheduleResultContext {" << std::endl;
  ss << "  const GetTilingRequest *request = nullptr;" << std::endl;
  ss << "  uint32_t schedule_result_key = 0;" << std::endl;
  ss << "};" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenGroupTilingContextStruct() {
  std::stringstream ss;
  ss << "struct GroupTilingContext {" << std::endl;
  ss << "  const ScheduleResultContext *schedule_ctx = nullptr;" << std::endl;
  ss << "  uint32_t group_id = 0;" << std::endl;
  ss << "  int32_t tiling_case_id = -1;" << std::endl;
  ss << "};" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenGroupCandidateSolutionStruct(const std::string &tiling_data_type_name) {
  std::stringstream ss;
  ss << "struct GroupCandidateSolution {" << std::endl;
  ss << "  int64_t tiling_case_id = 0;" << std::endl;
  ss << "  double tiling_case_score = 0.0;" << std::endl;
  ss << "  double modeled_perf = 0.0;" << std::endl;
  ss << "  int64_t workspace = 0;" << std::endl;
  ss << "  int64_t block_dim = 0;" << std::endl;
  ss << "  std::map<std::string, std::string> input_config;" << std::endl;
  ss << "  " << tiling_data_type_name << " tiling_data;" << std::endl;
  ss << "};" << std::endl;
  return ss.str();
}

std::string TopnSolutionGenerator::GenGetTilingDataReprFunc(const std::string &tiling_type_name, bool is_uniq_group) {
  std::string tiling_key_getter =
      is_uniq_group ? "tiling_data->get_tiling_key()" : "tiling_data->get_graph0_tiling_key()";
  std::stringstream ss;
  ss << "inline std::string GetTilingDataRepr(const " << tiling_type_name << " *tiling_data) {" << std::endl;
  ss << "  if (tiling_data == nullptr) { return \"\"; }" << std::endl;
  ss << "  std::stringstream ss;" << std::endl;
  ss << "  ss << \"bd=\" << tiling_data->get_block_dim()" << std::endl;
  ss << "     << \",tk=\" << " << tiling_key_getter << ";" << std::endl;
  ss << "  return ss.str();" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}
}  // namespace att

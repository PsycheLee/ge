/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ATT_TOPN_SOLUTION_GENERATOR_H_
#define ATT_TOPN_SOLUTION_GENERATOR_H_

#include <string>
#include <utility>
#include <vector>

#include "ascendc_ir/ascendc_ir_core/ascendc_ir.h"
#include "code_printer.h"

namespace att {
struct CandidateSolutionView {
  std::string tiling_data_expr;
  std::string workspace_expr;
  std::string block_dim_expr;
  std::string tiling_case_score_expr;
  std::string schedule_result_score_expr;
  std::string modeled_perf_expr;
  bool is_default{false};
  std::pair<size_t, size_t> schedule_result_key{0U, 0U};
  std::vector<int64_t> group_case_ids;
  std::string canonical_repr_expr;
};

class TopnSolutionGenerator {
 public:
  static std::string GenCandidateSolutionStruct();
  static std::string GenCandidateSolutionVectorDef(const std::string &var_name);
  static std::string GenAppendCandidateSolutionFunc();
  static std::string GenBuildDefaultCandidateSolutionFunc();
  static std::string GenCollectCandidateSolutionFunc();
  static std::string GenAppendCurrentCandidateSolutionFunc();
  static std::string GenBuildDefaultCandidateCode(const std::string &tiling_var, const std::string &workspace_var,
                                                  const std::string &block_dim_var,
                                                  const std::string &candidate_var);
  static std::string GenGroupCandidateStruct(const std::string &tiling_data_type_name);
  static std::string GenTopnSearchContextStruct(const std::string &tiling_data_type_name);
  static std::string GenAppendGroupCandidateFunc();
  static std::string GenSortGroupCandidatesFunc();
  static std::string GenInputConfigToStringFunc();
  static std::string GenBuildCandidatesFromSingleGroupFunc();
  static std::string GenBuildCandidatesFromMultiGroupFunc(const std::vector<std::string> &group_tiling_fields = {});
  static std::string GenGetTilingDataReprFunc(const std::string &tiling_type_name, bool is_uniq_group);
};
}  // namespace att

#endif  // ATT_TOPN_SOLUTION_GENERATOR_H_

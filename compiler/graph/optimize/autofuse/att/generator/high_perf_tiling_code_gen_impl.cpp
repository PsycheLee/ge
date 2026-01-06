/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "high_perf_tiling_code_gen_impl.h"
#include <regex>
#include "args_manager.h"
#include "solver_pass_manager.h"
#include "common/checker.h"
#include "autofuse_config/auto_fuse_config.h"

namespace att {
namespace {
constexpr ge::char_t kDefaultConfigMaxIterHeader[] = "cfg_iterations = ";
constexpr ge::char_t kDefaultConfigMaxIterValue[] = "100";
}
ge::Status HighPerfTilingCodeGenImpl::GenExternFuncDef() {
  GE_ASSERT_SUCCESS(TilingCodeGenImpl::GenExternFuncDef(), "Generate extern func definition failed.");
  return ge::SUCCESS;
}

ge::Status HighPerfTilingCodeGenImpl::GenTilingImplPublicFunc() {
  std::string data_type = config_.tiling_data_type_name;
  GE_ASSERT_SUCCESS(TilingCodeGenImpl::GenTilingImplPublicFunc(), "Generate tiling public func failed.");
  tiling_func_.AddLine("  virtual void GetTilingData(TilingDataCopy &from_tiling, " + data_type + " &to_tiling) {};");
  tiling_func_.AddLine("  virtual void SetTilingData(" + data_type + " &from_tiling, TilingDataCopy &to_tiling) {};");
  tiling_func_.AddLine("  virtual void SetWorkspaceSize(" + data_type +
      " &tiling_data, std::unordered_map<int64_t, uint64_t> &workspace_map) {};");
  return ge::SUCCESS;
}

ge::Status HighPerfTilingCodeGenImpl::GenToolFuncs() {
  GE_ASSERT_SUCCESS(TilingCodeGenImpl::GenToolFuncs(), "Generate tool funcs.");
  GE_ASSERT_SUCCESS(TilingCodeGenImpl::GenStructCopyDef(), "Generate struct copy.");
  GE_ASSERT_SUCCESS(TilingCodeGenImpl::GenCacheHashMapDef(), "Generate cache hash map.");
  return ge::SUCCESS;
}

ge::Status HighPerfTilingCodeGenImpl::GenSolverBaseClass() {
  std::vector<ArgsManager> total_models;
  for (const auto &model_info : tiling_model_info_) {
    ArgsManager args_manager(model_info);
    GE_ASSERT_TRUE(args_manager.Process(false), "Args manager process failed.");
    total_models.emplace_back(args_manager);
  }
  std::string basic_solvers_head;
  std::string basic_solvers_func;
  basic_solvers_head = SolverPassManager::GenCommonBaseClassesHead(total_models);
  basic_solvers_func = SolverPassManager::GenCommonBaseClassesFunc(total_models);
  std::regex pattern(std::string(kDefaultConfigMaxIterHeader) + std::string(kDefaultConfigMaxIterValue));
  std::string result_head = std::regex_replace(
      basic_solvers_head, pattern,
      kDefaultConfigMaxIterHeader + std::to_string(AutoFuseConfig::GetAttStrategyConfig().max_iter_num));
  std::string result_func = std::regex_replace(
      basic_solvers_func, pattern,
      kDefaultConfigMaxIterHeader + std::to_string(AutoFuseConfig::GetAttStrategyConfig().max_iter_num));
  tiling_head_.AddLine(result_head);
  tiling_func_.AddLine(result_func);
  return ge::SUCCESS;
}

ge::Status HighPerfTilingCodeGenImpl::GenSolverTiling(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  SolverPassManager solver_pass_manager(args_manager, {args_manager.GetTilingCaseId()}, config_.tiling_data_type_name);
  tiling_func_.AddLine(solver_pass_manager.GenClassPass());
  return ge::SUCCESS;
}

ge::Status HighPerfTilingCodeGenImpl::GenDoTiling(const ModelInfo &model_info) {
  ArgsManager manager(model_info);
  GE_ASSERT_TRUE(manager.Process(false), "Args manager process failed.");
  SolverPassManager solver_pass_manager(manager, {manager.GetTilingCaseId()}, config_.tiling_data_type_name);
  GE_ASSERT_SUCCESS(GenGetSetTilingImpl(model_info), "Gen get set tiling impl failed, group[%s], case[%u,%s].",
                    model_info.schedule_group_ident.GetItemPrefix().c_str(), model_info.tiling_case_id,
                    model_info.sub_case_tag.c_str());
  return GenDoTilingCommon(model_info, solver_pass_manager.GenFuncPass());
}
}  // namespace att

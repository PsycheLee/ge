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
#include "args_manager.h"
#include "solver_pass_manager.h"
#include "log.h"
#ifdef API_TILING_GEN
#include "gen_model_info/api_tiling_gen/gen_api_tiling.h"
#endif

namespace att {
Status HighPerfTilingCodeGenImpl::GenTilingSolver(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  SolverPassManager solver_pass_manager(args_manager, args_manager.GetTilingCaseId());
  const auto codes = solver_pass_manager.GenPass();
  #ifdef API_TILING_GEN
  for (auto api_func : ApiTilingMgr::Instance().GetApiTilingFunc(model_info.tiling_case_id)) {
    tiling_func_.AddLine(api_func.second);
  }
  #endif
  tiling_func_.AddLine(codes.first);
  GenDerivedTilingCaseImplBefore(model_info);
  tiling_func_.AddLine(codes.second);
  #ifdef API_TILING_GEN
  for (auto api_func : ApiTilingMgr::Instance().GetApiTilingFunc(model_info.tiling_case_id)) {
    tiling_func_.AddLine("\t" + api_func.first + ";");
  }
  #endif
  GenDerivedTilingCaseImplAfter();
  return SUCCESS;
}

void HighPerfTilingCodeGenImpl::GenCommonSolver(const TilingModelInfo &tiling_model_info)
{
  std::vector<ArgsManager> total_models;
  for (const auto &model_info : tiling_model_info) {
    ArgsManager args_manager(model_info);
    args_manager.Process(false);
    total_models.emplace_back(args_manager);
  }
  auto basic_solvers = SolverPassManager::GenCommonBaseClasses(total_models);
  tiling_func_.AddLine(basic_solvers);
}

void HighPerfTilingCodeGenImpl::GenDerivedTilingCaseImplBefore(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  tiling_func_.AddLine(std::string("class TilingCase") + std::to_string(args_manager.GetTilingCaseId())
    + "Impl : public TilingCaseImpl {");
  tiling_func_.AddLine(" public:");
  tiling_func_.AddLine("  Status DoTiling(TilingData &tiling_data) override {");
}

void HighPerfTilingCodeGenImpl::GenDerivedTilingCaseImplAfter() {
    tiling_func_.AddLine("    return SUCCESS;");
    tiling_func_.AddLine("  }");
    tiling_func_.AddLine("};");
}
}

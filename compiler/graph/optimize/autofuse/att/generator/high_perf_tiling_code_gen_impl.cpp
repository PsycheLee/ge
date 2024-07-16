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

namespace att {
Status HighPerfTilingCodeGenImpl::GenTilingSolver(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  auto status = args_manager.Process();
  if (status != SUCCESS) {
    ATTLOGE(status, "Args manager process failed.");
    return status;
  }
  SolverPassManager solver_pass_manager(args_manager);
  const auto codes = solver_pass_manager.Gen();
  tiling_func_.Print(codes.first);
  status = GenDerivedTilingCaseImplBefore(model_info);
  if (status != SUCCESS) {
    ATTLOGE(status, "Generate derived tiling case impl before failed.");
    return status;
  }
  tiling_func_.Print(codes.second);
  status = GenDerivedTilingCaseImplAfter(model_info);
  return status;
}

Status HighPerfTilingCodeGenImpl::GenDerivedTilingCaseImplBefore(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  const auto status = args_manager.Process();
  if (status != SUCCESS) {
    ATTLOGE(status, "Args manager process failed.");
    return status;
  }
  tiling_func_.Print(std::string("class TilingCase") + std::to_string(args_manager.GetTilingCaseId())
    + "Impl : public TilingCaseImpl {");
  tiling_func_.Print(" public:");
  tiling_func_.Print("  Status DoTiling(TilingData &tilingData) override {");
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenDerivedTilingCaseImplAfter(const ModelInfo &model_info) {
    tiling_func_.Print("    return SUCCESS;");
    tiling_func_.Print("  }");
    tiling_func_.Print("};");
    return SUCCESS;
}
}
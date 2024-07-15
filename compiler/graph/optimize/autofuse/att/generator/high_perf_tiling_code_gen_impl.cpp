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
Status HighPerfTilingCodeGenImpl::GenTilingSolver(const ModelInfo &modelInfo) {
  ArgsManager argsManager(modelInfo);
  auto status = argsManager.Process();
  if (status != SUCCESS) {
    ATTLOGE(status, "Args manager process failed.");
    return status;
  }
  SolverPassManager solverPassManager(argsManager);
  const auto codes = solverPassManager.Gen();
  tilingFunc_.Print(codes.first);
  status = GenDerivedTilingCaseImplBefore(modelInfo);
  if (status != SUCCESS) {
    ATTLOGE(status, "Generate derived tiling case impl before failed.");
    return status;
  }
  tilingFunc_.Print(codes.second);
  status = GenDerivedTilingCaseImplAfter(modelInfo);
  return status;
}

Status HighPerfTilingCodeGenImpl::GenDerivedTilingCaseImplBefore(const ModelInfo &modelInfo) {
  ArgsManager argsManager(modelInfo);
  const auto status = argsManager.Process();
  if (status != SUCCESS) {
    ATTLOGE(status, "Args manager process failed.");
    return status;
  }
  tilingFunc_.Print(std::string("class TilingCase") + std::to_string(argsManager.GetTilingCaseId())
    + "Impl : public TilingCaseImpl {");
  tilingFunc_.Print(" public:");
  tilingFunc_.Print("  Status DoTiling(TilingData &tilingData) override {");
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenDerivedTilingCaseImplAfter(const ModelInfo &modelInfo) {
    tilingFunc_.Print("    return SUCCESS;");
    tilingFunc_.Print("  }");
    tilingFunc_.Print("};");
    return SUCCESS;
}
}
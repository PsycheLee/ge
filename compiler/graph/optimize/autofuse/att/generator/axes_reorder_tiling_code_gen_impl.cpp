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

#include "axes_reorder_tiling_code_gen_impl.h"
#include "args_manager.h"
#include "solver_pass_manager.h"
#include "log.h"
#include "util/duration.h"

namespace att {
Status AxesReorderTilingCodeGenImpl::GenSolverBaseClass() {
  std::string basic_solvers = SolverPassManager::GenAxesReorderBaseClasses();
  tiling_func_.AddLine(basic_solvers);
  return SUCCESS;
}

Status AxesReorderTilingCodeGenImpl::GenSolverTiling(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  SolverPassManager solver_pass_manager(args_manager, args_manager.GetTilingCaseId(), config_.tiling_data_type_name);
  tiling_func_.AddLine(solver_pass_manager.GenAxesReorderClass());
  return SUCCESS;
}

Status AxesReorderTilingCodeGenImpl::GenDoTiling(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  SolverPassManager solver_pass_manager(args_manager, args_manager.GetTilingCaseId(), config_.tiling_data_type_name, config_.open_dt, config_.training_phase);
  const auto codes = solver_pass_manager.GenAxesReorderFunc();
  tiling_func_.AddLine(codes.first);
  tiling_func_.AddLine("  bool DoTiling(" + config_.tiling_data_type_name + " &tiling_data) {");
  tiling_func_.AddLine(codes.second);
  tiling_func_.AddLine("    return true;");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("");
  return SUCCESS;
}

Status AxesReorderTilingCodeGenImpl::GenGetTilingKey() {
  std::string params = config_.tiling_data_type_name + " &tiling_data"
          + (config_.with_tiling_ctx ? ", gert::TilingContext *context" : "") + ", int32_t tilingCaseId = -1";
  tiling_func_.AddLine("bool GetTilingKey(" + params + ") {");
  auto corenum = BaseTypeUtils::DumpHardware(HardwareDef::CORENUM);
  tiling_func_.AddLine("  uint32_t corenum = tiling_data.get_" + corenum + "();");
  tiling_func_.AddLine("  if (tilingCaseId == -1) {");
  ATT_CHK_STATUS_RET(GenGetTilingbyCaseId(), "Gen GetTilingbyCaseId failed.");
  tiling_func_.AddLine("  } else {");
  tiling_func_.AddLine("    OP_LOGI(OP_NAME, \"Calculating the tiling data for tilingCaseId %u.\", tilingCaseId);");
  tiling_func_.AddLine("    TilingCaseImplPtr tilingCaseImplPtr = GetTilingImplPtr(tilingCaseId, corenum);");
  ATT_CHK_STATUS_RET(CheckImplPtr("    "), "Generate implptr check failed!");
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("    if (tilingCaseImplPtr->GetTiling(tiling_data, context)) {");
  } else {
    tiling_func_.AddLine("    if (tilingCaseImplPtr->GetTiling(tiling_data)) {");
  }
  tiling_func_.AddLine("      tiling_data.set_tiling_key(tilingCaseId);");
  tiling_func_.AddLine("      return true;");
  tiling_func_.AddLine("    }");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  return false;");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("");
  return SUCCESS;
}

Status AxesReorderTilingCodeGenImpl::GenToolFuncs() {
  ATT_CHK_STATUS_RET(TilingCodeGenImpl::GenToolFuncs(), "GenToolFuncs failed!");
  tiling_func_.AddLine("inline int32_t CeilDiv(int32_t a, int32_t b)");
  tiling_func_.AddLine("{");
  tiling_func_.AddLine("    int32_t res = a / b;");
  tiling_func_.AddLine("    return (res * b == a) ? res : (res + 1);");
  tiling_func_.AddLine("}");
  return SUCCESS;
}

Status AxesReorderTilingCodeGenImpl::GenTilingImplPublicFunc() {
  ATT_CHK_STATUS_RET(TilingCodeGenImpl::GenTilingImplPublicFunc(), "Generate tiling public func failed.");
  return SUCCESS;
}

Status AxesReorderTilingCodeGenImpl::GenGetTilingbyCaseId() {
  int idx = 0;
  std::string tilingkeys;
  for (const auto &model_info : tiling_model_info_) {
    tilingkeys += (idx++ > 0 ? ", " : "") + std::to_string(model_info.tiling_case_id) + "u";
  }
  tiling_func_.AddLine("    OP_LOGI(OP_NAME, \"The user didn't specify tilingCaseId, iterate all templates.\");");
  tiling_func_.AddLine("    uint32_t tilingKeys[" + std::to_string(tiling_model_info_.size()) + "] = {"
                 + tilingkeys + "};");
  tiling_func_.AddLine("    for (const auto &tilingKey : tilingKeys) {");
  tiling_func_.AddLine("      TilingCaseImplPtr tilingCaseImplPtr = GetTilingImplPtr(tilingKey, corenum);");
  ATT_CHK_STATUS_RET(CheckImplPtr("      "), "Generate implptr check failed!");
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("      if (tilingCaseImplPtr->GetTiling(tiling_data, context)) {");
  } else {
    tiling_func_.AddLine("      if (tilingCaseImplPtr->GetTiling(tiling_data)) {");
  }
  tiling_func_.AddLine("        OP_LOGD(OP_NAME, \"Finish calculating the tiling data for tilingCaseId %u.\""
                ", tilingKey);");
  tiling_func_.AddLine("        tiling_data.set_tiling_key(tilingKey);");
  tiling_func_.AddLine("        return true;");
  tiling_func_.AddLine("      }");
  tiling_func_.AddLine("    }");
  tiling_func_.AddLine("    OP_LOGE(OP_NAME, \"No solution found in all templates.\");");
  return SUCCESS;
}

Status AxesReorderTilingCodeGenImpl::GenExtraEvalFunc(const ModelInfo &model_info) {
  return SUCCESS;
}

Status AxesReorderTilingCodeGenImpl::GenExtraSummaryInfo(const ArgsManager &args_manager) {
  return SUCCESS;
}
}
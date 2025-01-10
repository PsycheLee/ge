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
#include "util/duration.h"
#ifdef API_TILING_GEN
#include "gen_model_info/api_tiling_gen/gen_api_tiling.h"
#endif

namespace att {
Status HighPerfTilingCodeGenImpl::GenExternFuncDef() {
  ATT_CHK_STATUS_RET(TilingCodeGenImpl::GenExternFuncDef(), "Generate extern func definition failed.");
  if (config_.open_dt && config_.training_phase) {
    tiling_data_.AddLine("extern \"C\" bool GetTiling(std::vector<uint64_t> input_features, "
                    "std::vector<uint64_t> &output_tilings, uint64_t tiling_case_id);");
  }
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenTilingImplPublicFunc() {
  std::string data_type = config_.tiling_data_type_name;
  ATT_CHK_STATUS_RET(TilingCodeGenImpl::GenTilingImplPublicFunc(), "Generate tiling public func failed.");
  tiling_func_.AddLine("  virtual void GetTilingData(TilingDataCopy &from_tiling, " + data_type + " &to_tiling) {};");
  tiling_func_.AddLine("  virtual void SetTilingData(" + data_type + " &from_tiling, TilingDataCopy &to_tiling) {};");
  if (config_.open_dt && config_.training_phase) {
    tiling_func_.AddLine("  virtual bool GetDtTiling(std::vector<uint64_t> input_features, "
                    "std::vector<uint64_t> &output_tilings) = 0;");
  }
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenToolFuncs() {
  ATT_CHK_STATUS_RET(TilingCodeGenImpl::GenToolFuncs(), "Generate tool funcs.");
  ATT_CHK_STATUS_RET(TilingCodeGenImpl::GenStructCopyDef(), "Generate struct copy.");
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenSolverBaseClass() {
  std::vector<ArgsManager> total_models;
  for (const auto &model_info : tiling_model_info_) {
    ArgsManager args_manager(model_info);
    const auto status = args_manager.Process(false);
    if (!status) {
      ATTLOGE(FAILED, "Args manager process failed.");
      return FAILED;
    }
    total_models.emplace_back(args_manager);
  }
  std::string basic_solvers;
  if (config_.open_dt && !config_.training_phase) {
    basic_solvers = SolverPassManager::GenCommonBaseClasses(total_models, true);
  } else {
    basic_solvers = SolverPassManager::GenCommonBaseClasses(total_models);
  }
  
  tiling_func_.AddLine(basic_solvers);
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenSolverTiling(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  SolverPassManager solver_pass_manager(args_manager, args_manager.GetTilingCaseId(), config_.tiling_data_type_name);
  tiling_func_.AddLine(solver_pass_manager.GenClassPass());
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenDoTiling(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  SolverPassManager solver_pass_manager(args_manager, args_manager.GetTilingCaseId(), config_.tiling_data_type_name, config_.open_dt, config_.training_phase);
  GenGetSetTilingImpl(model_info);
  const auto codes = solver_pass_manager.GenFuncPass();
  tiling_func_.AddLine(codes.first);
  tiling_func_.AddLine("  bool DoTiling(" + config_.tiling_data_type_name + " &tiling_data) {");
  ATT_CHK_STATUS_RET(TilingCodeGenImpl::GenHardwareSummary(model_info), "Generate hardware summary failed.");
  tiling_func_.AddLine(codes.second);
  tiling_func_.AddLine("    return true;");
  tiling_func_.AddLine("  }");
  if (config_.open_dt && config_.training_phase) {
    ATT_CHK_STATUS_RET(GenDoDtTiling(model_info), "Generate do dt tiling failed.");
  }
  tiling_func_.AddLine("");
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenExtraEvalFunc(const ModelInfo &model_info) {
  ATT_CHK_STATUS_RET(GenPipeTypeObj(model_info), "Generate PipeTypeObj failed.");
  ATT_CHK_STATUS_RET(GenGetObj(model_info), "Generate GetObj failed.");
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenExtraTilingData(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  for (auto &axes_tiling_data_impl :
      tiling_data_manager_.GetTilingFuncImpl(model_info.tiling_case_id, TilingDataGenType::GENERAL_TILING_DATA_GEN)) {
    tiling_func_.AddLine(axes_tiling_data_impl);
  }
  ATT_CHK_STATUS_RET(GenExtraTilingFuncImpl(model_info), "Gen extra tiling func failed.");
  ATT_CHK_STATUS_RET(GenOptionParamCode(model_info), "Gen optional param code failed.");
  std::string buf_occupy;
  extra_info_generator_.GenExtraTilingData(args_manager, buf_occupy);
  tiling_func_.AddLine(buf_occupy);
  
  std::string param = config_.tiling_data_type_name + " &tiling_data"
         + (config_.with_tiling_ctx ? ", gert::TilingContext *context" : "");
  tiling_func_.AddLine("  void ExtraTilingData(" + param + ") {");
  tiling_func_.AddLine("    OP_LOGD(OP_NAME, \"Start executing extra tiling for tilingCaseId " +
                    std::to_string(model_info.tiling_case_id) + ".\");");
  tiling_func_.AddLine(
      tiling_data_manager_.GetTilingFuncInvoke(model_info.tiling_case_id, TilingDataGenType::GENERAL_TILING_DATA_GEN));
  ATT_CHK_STATUS_RET(GenExtraTilingFuncInvoke(model_info), "Gen extra tiling invoke failed.");
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("    AssignAttAndOutputSize(tiling_data, context);");
  }
  tiling_func_.AddLine("    OP_LOGD(OP_NAME, \"Execute extra tiling for tilingCaseId " +
                         std::to_string(model_info.tiling_case_id) + " successfully.\");");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("");
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenExtraSummaryInfo(const ArgsManager &args_manager) {
  for (const auto &pair : args_manager.GetObjectFunc()) {
    auto iter = g_pipetype_name_map.find(pair.first);
    if (iter != g_pipetype_name_map.end()) {
      tiling_func_.AddLine("    OP_LOGI(OP_NAME, \"The value of " + iter->second + " is %f.\", Get"
                         + iter->second + "(tiling_data));");
    }
  }
  tiling_func_.AddLine("    OP_LOGI(OP_NAME, \"The objective value of the tiling data is %f.\""
                  ", GetPerf(tiling_data));");
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenGetTilingKey() {
  ATT_CHK_STATUS_RET(GenFindPerfBetterTilingbyCaseId(), "Gen FindPerfBetterTilingbyCaseId failed.");
  std::string params = config_.tiling_data_type_name + " &tiling_data"
          + (config_.with_tiling_ctx ? ", gert::TilingContext *context" : "") + ", int32_t tilingCaseId = -1";
  tiling_func_.AddLine("bool GetTilingKey(" + params + ") {");
  tiling_func_.AddLine("  bool ret = false;");
  tiling_func_.AddLine("  double obj = -1;");
  auto corenum = BaseTypeUtils::DumpHardware(HardwareDef::CORENUM);
  tiling_func_.AddLine("  uint32_t corenum = tiling_data.get_" + corenum + "();");
  ATT_CHK_STATUS_RET(GenGetTilingbyCaseId(), "Gen GetTilingbyCaseId failed.");
  tiling_func_.AddLine("  if (!ret) {");
  tiling_func_.AddLine("    OP_LOGE(OP_NAME, \"Failed to execute tiling func.\");");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  return ret;");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("");
  if (config_.open_dt && config_.training_phase) {
    ATT_CHK_STATUS_RET(GenGetDtTiling(), "Gen Get dt tiling failed.");
  }
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenPipeTypeObj(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  auto tiling_id_str = std::to_string(args_manager.GetTilingCaseId());
  const auto status = args_manager.Process(false);
  if (!status) {
    ATTLOGE(FAILED, "Args manager process failed.");
    return FAILED;
  }
  for (const auto &pair : args_manager.GetObjectFunc()) {
    auto iter = g_pipetype_name_map.find(pair.first);
    if (iter == g_pipetype_name_map.end()) {
      continue;
    }
    tiling_func_.AddLine("  double Get" + iter->second + "(" + config_.tiling_data_type_name +
                           "& tiling_data) {");
    tiling_func_.AddLine(GenRelatedVars({pair.second}));
    tiling_func_.AddLine("    return " + pair.second->Str() + ";");
    tiling_func_.AddLine("  }");
    tiling_func_.AddLine("");
  }
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenGetObj(const ModelInfo &model_info) {
  Expr expression;
  std::vector<Expr> funcs;
  Expr expr;
  std::string codes;
  ArgsManager args_manager(model_info);
  const auto status = args_manager.Process(false);
  if (!status) {
    ATTLOGE(FAILED, "Args manager process failed.");
    return FAILED;
  }
  tiling_func_.AddLine("  double GetPerf(" + config_.tiling_data_type_name + "& tiling_data) {");
  for (const auto &pair : args_manager.GetObjectFunc()) {
    auto iter = g_pipetype_name_map.find(pair.first);
    if (iter != g_pipetype_name_map.end()) {
      funcs.emplace_back(pair.second);
      expression = CreateExpr(iter->second);
      codes += "    double " + expression->Str() + " = " + pair.second->Str() + ";\n";
      expr = (expr == nullptr) ? expression : Max(expr, expression);
    }
  }
  tiling_func_.AddLine(GenRelatedVars(funcs));
  tiling_func_.AddLine(codes);
  if (expr == nullptr) {
    tiling_func_.AddLine("    return 0;");
  } else {
    tiling_func_.AddLine("    return " + expr->Str() + ";");
  }
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("");
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenExtraParamCode(const ModelInfo &model_info, std::string &pass_code) {
  std::set<std::string> tiling_vars;
  auto extra_tiling_data_ret = extra_info_generator_.GetExtraTilingVars(model_info.tiling_case_id, tiling_vars);
  if (extra_tiling_data_ret == SUCCESS) {
    for (const auto &var : tiling_vars) {
      pass_code += "    to_tiling.set_" + var + "(from_tiling.get_" + var + "());\n";
    }
  }
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenGetSetTilingImpl(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  args_manager.Process(false);
  std::string set_codes;
  std::string data_type = config_.tiling_data_type_name;
  for (const auto &arg : args_manager.GetInputVars()) {
    set_codes += "    to_tiling.set_" + arg->Str() + "(from_tiling.get_" + arg->Str() + "());\n";
  }
  for (const auto &pair : args_manager.GetConstVars()) {
    set_codes += "    to_tiling.set_" + pair.first->GetName() + "(" + std::to_string(pair.second) + ");\n";
  }
  for (const auto &arg : args_manager.GetSearchableVars()) {
    set_codes += "    to_tiling.set_" + arg->Str() + "(from_tiling.get_" + arg->Str() + "());\n";
  }
  if (config_.gen_extra_infos) {
    std::string additional_code;
    ATT_CHK_STATUS_RET(GenExtraParamCode(model_info, additional_code), "Gen ExtraParamCode failed.");
    auto corenum = BaseTypeUtils::DumpHardware(HardwareDef::CORENUM);
    set_codes += "    to_tiling.set_" + corenum + "(from_tiling.get_" + corenum + "());\n";
    set_codes += additional_code;
    if (config_.with_tiling_ctx) {
      set_codes += "    to_tiling.set_workspaceSize(from_tiling.get_workspaceSize());\n";
    }
  }
  set_codes += "    to_tiling.set_tiling_key(from_tiling.get_tiling_key());\n";

  tiling_func_.AddLine("  void GetTilingData(TilingDataCopy &from_tiling, " + data_type + " &to_tiling) {");
  tiling_func_.AddLine(set_codes);
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  void SetTilingData(" + data_type + " &from_tiling, TilingDataCopy &to_tiling) {");
  tiling_func_.AddLine(set_codes);
  tiling_func_.AddLine("  }");
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenFindPerfBetterTilingbyCaseId() {
  tiling_func_.AddLine("bool FindPerfBetterTilingbyCaseId(TilingCaseImpl *tilingCaseImplPtr, double &obj, TilingDataCopy &tmp_tiling, "
                 + config_.tiling_data_type_name + " &tiling_data"
                 + (config_.with_tiling_ctx ? ", gert::TilingContext *context" : "")
                 + ", uint32_t tilingCaseId) {");
  tiling_func_.AddLine("  double cur_obj;");
  ATT_CHK_STATUS_RET(CheckImplPtr("  "), "Generate implptr check failed!");
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("  if (tilingCaseImplPtr->GetTiling(tiling_data, context)) {");
  } else {
    tiling_func_.AddLine("  if (tilingCaseImplPtr->GetTiling(tiling_data)) {");
  }
  tiling_func_.AddLine("    cur_obj = tilingCaseImplPtr->GetPerf(tiling_data);");
  tiling_func_.AddLine(
      "    OP_LOGD(OP_NAME, \"The optimal objection for tilingCaseId %u is %f.\", tilingCaseId, cur_obj);");
  tiling_func_.AddLine("    if (obj < 0 || cur_obj < obj) {");
  tiling_func_.AddLine("      OP_LOGD(OP_NAME, \"The solution for tilingCaseId %u is better, "
      "updating the tiling data.\", tilingCaseId);");
  tiling_func_.AddLine("      tiling_data.set_tiling_key(tilingCaseId);");
  tiling_func_.AddLine("      tilingCaseImplPtr->SetTilingData(tiling_data, tmp_tiling);");
  tiling_func_.AddLine("      OP_LOGD(OP_NAME, \"Set the output tiling data.\");");
  tiling_func_.AddLine("      obj = cur_obj;");
  tiling_func_.AddLine("      OP_LOGD(OP_NAME, \"Updated the best tilingCaseId to %u.\", tilingCaseId);");
  tiling_func_.AddLine("    } else {");
  tiling_func_.AddLine("      tilingCaseImplPtr->GetTilingData(tmp_tiling, tiling_data);");
  tiling_func_.AddLine("    }");
  tiling_func_.AddLine("    return true;");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  return false;");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("");
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenGetTilingbyCaseId() {
  int idx = 0;
  tiling_func_.AddLine("  if (tilingCaseId == -1) {");
  tiling_func_.AddLine("    OP_LOGI(OP_NAME, \"The user didn't specify tilingCaseId, iterate all templates.\");");
  tiling_func_.AddLine("    TilingDataCopy tmp_tiling;");
  tiling_func_.AddLine("    size_t malloc_size = 0;");
  for (const auto &model_info : tiling_model_info_) {
    tiling_func_.AddLine("    malloc_size = Max(malloc_size, sizeof(TilingCase"
       + std::to_string(model_info.tiling_case_id) + "Impl));");
  }
  tiling_func_.AddLine("    void* memory = malloc(malloc_size);");
  tiling_func_.AddLine("    TilingCaseImpl *tilingCaseImplPtr;");
  for (const auto &model_info : tiling_model_info_) {
    std::string tiling_id_str = std::to_string(model_info.tiling_case_id);
    tiling_func_.AddLine("    tilingCaseImplPtr = new (memory) TilingCase" + std::to_string(model_info.tiling_case_id) + "Impl(corenum);");
    tiling_func_.AddLine("    OP_LOGD(OP_NAME, \"Calculating the tiling data for tilingCaseId " + tiling_id_str + ".\");");
    if (config_.with_tiling_ctx) {
      tiling_func_.AddLine("    ret = (FindPerfBetterTilingbyCaseId(tilingCaseImplPtr, obj, tmp_tiling, tiling_data"
                  ", context, " + tiling_id_str + "u) || ret);");
    } else {
      tiling_func_.AddLine("    ret = (FindPerfBetterTilingbyCaseId(tilingCaseImplPtr, obj, tmp_tiling, tiling_data, " + tiling_id_str + "u) || ret);");
    }
    tiling_func_.AddLine("    OP_LOGD(OP_NAME, \"Finish calculating the tiling data for tilingCaseId " + tiling_id_str + ".\");");
    tiling_func_.AddLine("    tilingCaseImplPtr->~TilingCaseImpl();");
  }
  tiling_func_.AddLine("    if (ret) {");
  tiling_func_.AddLine("      OP_LOGI(OP_NAME, \"Among the templates, tiling case %u is the best choice.\""
                ", tiling_data.get_tiling_key());");
  tiling_func_.AddLine("    }");
  tiling_func_.AddLine("    free(memory);");
  tiling_func_.AddLine("  } else {");
  tiling_func_.AddLine("    OP_LOGD(OP_NAME, \"Calculating the tiling data for tilingCaseId %u.\", tilingCaseId);");
  tiling_func_.AddLine("    TilingCaseImplPtr tilingCaseImplPtr = GetTilingImplPtr(tilingCaseId, corenum);");
  ATT_CHK_STATUS_RET(CheckImplPtr("    "), "Generate implptr check failed!");
  ATT_CHK_STATUS_RET(GenDurationBeginCode(TilingFuncDurationType::TILING_FUNC_DURATION_DOTILING, "    "),
    "Generate begin code!");
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("    ret = tilingCaseImplPtr->GetTiling(tiling_data, context);");
  } else {
    tiling_func_.AddLine("    ret = tilingCaseImplPtr->GetTiling(tiling_data);");
  }
  tiling_func_.AddLine("    OP_LOGD(OP_NAME, \"Finish calculating the tiling data for tilingCaseId %u.\", tilingCaseId);");
  ATT_CHK_STATUS_RET(GenDurationEndCode(TilingFuncDurationType::TILING_FUNC_DURATION_DOTILING, "    "),
    "Generate end code!");
  tiling_func_.AddLine("  }");
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenOptionParamCode(const ModelInfo &model_info) {
  std::string func_call_code;
  std::string func_define_code;
  std::set<std::string> var_names;
  for (const auto &line :
       tiling_data_manager_.GetTilingFuncImpl(model_info.tiling_case_id, TilingDataGenType::MEMORY_TILING_DATA_GEN)) {
    tiling_func_.AddLine(line);
  }
  tiling_func_.AddLine("  void ComputeOptionParam(" + config_.tiling_data_type_name + " &tiling_data) {");
  tiling_func_.AddLine(tiling_data_manager_.GetTilingFuncInvoke(model_info.tiling_case_id, TilingDataGenType::MEMORY_TILING_DATA_GEN));
  tiling_func_.AddLine("  }");
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenExtraTilingFuncInvoke(const ModelInfo &model_info) {
  tiling_func_.AddLine("    ComputeOptionParam(tiling_data);");
#ifdef API_TILING_GEN
  if (config_.with_tiling_ctx) {
    for (auto api_func : ApiTilingMgr::Instance().GetApiTilingFunc(model_info.tiling_case_id)) {
      tiling_func_.AddLine("\t" + api_func.first + ";");
    }
  }
#endif
  tiling_func_.AddLine(tiling_data_manager_.GetTilingFuncInvoke(model_info.tiling_case_id, TilingDataGenType::AXES_TILING_DATA_GEN));
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenExtraTilingFuncImpl(const ModelInfo &model_info) {
#ifdef API_TILING_GEN
  if (config_.with_tiling_ctx) {
    for (auto api_func : ApiTilingMgr::Instance().GetApiTilingFunc(model_info.tiling_case_id)) {
      tiling_func_.AddLine(api_func.second);
    }
  }
#endif
  for (auto &axes_tiling_data_impl :
        tiling_data_manager_.GetTilingFuncImpl(model_info.tiling_case_id, TilingDataGenType::AXES_TILING_DATA_GEN)) {
    tiling_func_.AddLine(axes_tiling_data_impl);
  }
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenDoDtTiling(const ModelInfo &model_info) {
  uint32_t input_id = 0u;
  ArgsManager args_manager(model_info);
  args_manager.Process(false);
  SolverPassManager solver_pass_manager(args_manager, args_manager.GetTilingCaseId(),
                config_.tiling_data_type_name, config_.open_dt, config_.training_phase);
  auto input_vars = args_manager.GetInputVars();
  auto hardware_cons = args_manager.GetTotalHardwareCons();
  auto codes = solver_pass_manager.GenDtPass();
  tiling_func_.AddLine(codes.first);
  tiling_func_.AddLine("  bool GetDtTiling(std::vector<uint64_t> input_features, "
                "std::vector<uint64_t> &output_tilings) {");
  tiling_func_.AddLine("    "+config_.tiling_data_type_name+" tiling_data;");
  for (auto input_var : input_vars) {
    tiling_func_.AddLine("    tiling_data.set_" + input_var->Str() + "(input_features["
                 + std::to_string(input_id++) + "]);");
  }
  for (auto scope : hardware_cons) {
    std::string scope_name = BaseTypeUtils::DumpHardware(scope.first);
    auto soc_iter = hardware_default_size_map.find(config_.soc_version);
    if (soc_iter == hardware_default_size_map.end()) {
      return FAILED;
    }
    auto iter = soc_iter->second.find(scope_name);
    if (iter == soc_iter->second.end()) {
      return FAILED;
    }
    tiling_func_.AddLine("    tiling_data.set_" + scope_name + "(" + std::to_string(iter->second) + ");");
  }
  tiling_func_.AddLine(codes.second);
  tiling_func_.AddLine("    return true;");
  tiling_func_.AddLine("  }");
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenGetDtTiling() {
  tiling_func_.AddLine("extern \"C\" bool GetTiling(std::vector<uint64_t> input_features, "
                "std::vector<uint64_t> &output_tilings, uint64_t tiling_case_id) {");
  auto soc_iter = hardware_default_size_map.find(config_.soc_version);
  if (soc_iter == hardware_default_size_map.end()) {
    return FAILED;
  }
  auto iter = soc_iter->second.find("block_dim");
  if (iter == soc_iter->second.end()) {
    return FAILED;
  }
  tiling_func_.AddLine("  TilingCaseImplPtr tilingCaseImplPtr = GetTilingImplPtr(tiling_case_id, " + std::to_string(iter->second) + ");");
  ATT_CHK_STATUS_RET(CheckImplPtr("  "), "Generate implptr check failed!");
  tiling_func_.AddLine("  return tilingCaseImplPtr->GetDtTiling(input_features, output_tilings);");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("");
  return SUCCESS;
}
}  // namespace att

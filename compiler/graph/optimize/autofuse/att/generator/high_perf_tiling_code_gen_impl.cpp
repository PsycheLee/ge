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
  ATT_CHK_STATUS_RET(TilingCodeGenImpl::GenGetTilingKey(), "Gen GetTilingKey failed.");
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
    tiling_func_.AddLine("    return " + Str(pair.second) + ";");
    tiling_func_.AddLine("  }");
    tiling_func_.AddLine("");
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
    tiling_func_.AddLine("    tiling_data.set_" + Str(input_var) + "(input_features["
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

Status HighPerfTilingCodeGenImpl::ObtainInnerParams(std::map<std::string, std::set<std::string>> &hardware_map, std::map<size_t, std::map<size_t, std::pair<std::string, std::string>>> &namespace_map) {
  std::string obj_name;
  for (const auto &model_info : tiling_model_info_) {
    obj_name = model_info.schedule_group_ident.GetItemPrefix();
    namespace_map[model_info.schedule_group_ident.impl_graph_id_][model_info.schedule_group_ident.group_id_]
      = std::make_pair(model_info.schedule_group_ident.GetGroupPrefix(), obj_name);
    ArgsManager args_manager(model_info);
    if (!args_manager.Process(false)) {
      ATTLOGE(FAILED, "Args manager process failed.");
      return FAILED;
    }
    for (const auto &hardware : args_manager.GetTotalHardwareCons()) {
      hardware_map[obj_name].insert(BaseTypeUtils::DumpHardware(hardware.first));
    }
  }
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenSetSummary(const std::map<size_t, std::map<size_t, std::pair<std::string, std::string>>> &namespace_map) {
  int32_t idx = 0;
  std::string check_cond;
  tiling_func_.AddLine("  if (IsEqual(best_pref, -1)) {");
  tiling_func_.AddLine("    OP_LOGE(OP_NAME, \"GetTiling Failed.\");");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  OP_LOGD(OP_NAME, \"Among all schedule results, %lu is the best choice.\", tiling_data.get_tiling_key());");
  for (const auto &graph_info : namespace_map) {
    check_cond = "tiling_data.get_tiling_key() == " + std::to_string(graph_info.first);
    if (idx == 0) {
      tiling_func_.AddLine("  if (" + check_cond + ") {");
    } else {
      tiling_func_.AddLine("  } else if (" + check_cond + ") {");
    }
    for (const auto &group_info : graph_info.second) {
      tiling_func_.AddLine("    OP_LOGD(OP_NAME, \"Group " + std::to_string(group_info.first) + "\");");
      tiling_func_.AddLine("    " + group_info.second.first + "::GetSummary(" + group_info.second.second + "_tiling_data);");
    }
    ++idx;
  }
  tiling_func_.AddLine("  }");
  return SUCCESS;
}

Status HighPerfTilingCodeGenImpl::GenGetTilingForAll() {
  std::string cur_block;
  std::map<std::string, std::set<std::string>> hardware_map;
  std::map<size_t, std::map<size_t, std::pair<std::string, std::string>>> namespace_map;  
  ObtainInnerParams(hardware_map, namespace_map);
  tiling_func_.AddLine("bool GetTiling(" + config_.tiling_data_type_name + " &tiling_data, "
     + (config_.with_tiling_ctx ? "gert::TilingContext *context, " : "") + "int32_t tilingCaseId) {");
  tiling_func_.AddLine("  double cur_perf;");
  tiling_func_.AddLine("  double best_pref = -1;");
  for (const auto &graph_info : namespace_map) {
    std::string check_cond;
    std::string cal_perf;
    std::string block_num;
    for (const auto &group_info : graph_info.second) {
      tiling_func_.AddLine("  auto &" + group_info.second.second
        + "_tiling_data = tiling_data." + group_info.second.second + "_tiling_data;");
      for (const auto &hardware_name : hardware_map[group_info.second.second]) {
        tiling_func_.AddLine("  " + group_info.second.second + "_tiling_data.set_" + hardware_name + "(tiling_data.get_" + hardware_name + "());");
      }
      check_cond += (check_cond.size() > 0 ? " && " : "") + group_info.second.first + "::GetTiling(" + group_info.second.second
           + "_tiling_data, " + (config_.with_tiling_ctx ? "context, " : "") + "tilingCaseId)"; 
      cal_perf += (cal_perf.size() > 0 ? " + " : "") + group_info.second.first + "::GetPerf(" + group_info.second.second + "_tiling_data)";
      cur_block = group_info.second.second + "_tiling_data.get_block_dim()";
      block_num = block_num.size() > 0 ? ("Max(" + cur_block + ", " + block_num + ")") : cur_block;
    }
    tiling_func_.AddLine("  if (" + check_cond + ") {"); 
    tiling_func_.AddLine("    cur_perf = " + cal_perf + ";"); 
    tiling_func_.AddLine("    if (IsEqual(best_pref, -1) || cur_perf < best_pref) {");
    tiling_func_.AddLine("      best_pref = cur_perf;");
    tiling_func_.AddLine("      tiling_data.set_block_dim(" + block_num + ");");
    tiling_func_.AddLine("      tiling_data.set_tiling_key(" + std::to_string(graph_info.first) + ");");
    tiling_func_.AddLine("    }");
    tiling_func_.AddLine("  }"); 
  }
  ATT_CHK_STATUS_RET(GenSetSummary(namespace_map), "Gen SetSummary failed.");
  tiling_func_.AddLine("  return true;");
  tiling_func_.AddLine("}");
  return SUCCESS;
}
}  // namespace att

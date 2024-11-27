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
#include "tiling_data_gen/tiling_data_generator.h"

namespace att {
Status HighPerfTilingCodeGenImpl::GenOptionParamCode(const ModelInfo &model_info) {
  std::string func_call_code;
  std::string func_define_code;
  std::set<std::string> var_names;
  tiling_func_.AddLine(" private:");
  for (const auto &line :
       tiling_data_manager_.GetTilingFuncImpl(model_info.tiling_case_id, TilingDataGenType::MEMORY_TILING_DATA_GEN)) {
    tiling_func_.AddLine(line);
  }
  tiling_func_.AddLine("  void ComputeOptionParam(" + config_.tiling_data_type_name + " &tiling_data) {");
  tiling_func_.AddLine(
      tiling_data_manager_.GetTilingFuncInvoke(model_info.tiling_case_id, TilingDataGenType::MEMORY_TILING_DATA_GEN));
  tiling_func_.AddLine("  }");
  return SUCCESS;
}

void HighPerfTilingCodeGenImpl::GenConfig() {
  tiling_func_.AddLine("namespace optiling {");
  std::string strs = "";
  strs += "(可修改变量)用于控制通用求解器求解质量的超参数\n";
  strs += "cfg_top_num:保留目标函数最优的前top_num个解,用户可以打印这些解并从中选取较优项(默认值为5)\n";
  strs += "cfg_search_length:在可行域内执行局部搜索的搜索范围,当搜索范围内存在更优的解时会将该解视为候选\n";
  strs += "  搜索范围越大,越有可能获取更优的解,但求解耗时更长(默认值为1)\n";
  strs += "cfg_iterations:启发式求解算法的迭代轮次上限,算法最多执行iterations次,并在满足早停逻辑时提前退出\n";
  strs += "  在不满足早停逻辑的前提下,设置更大的iterations算法有机会取得更好的解,但求解耗时更长(默认值为500)\n";
  strs += "cfg_simple_ver:用户可以选择使用的求解器版本(高效率版/高性能版)\n";
  strs += "  高效率版采用二分搜索逻辑搜索更优解,变量求解顺序相对简单\n";
  strs += "  高性能版会检查搜索范围内所有的可行解,同时采用更精细的变量求解顺序\n";
  strs += "  高性能版的耗时相对更长,但是可能取到比高效率版更优的解(默认采用高效率版)\n";
  strs += "cfg_momentum_factor:更新变量信息时所采用的动量因子\n";
  strs += "  在选取变量时,变量的动量值为momentum * momentum_factor + update_value * (1 - momentum_factor)\n";
  strs += "  动量因子越大,求解器越可能反复选取同一个变量进行更新(默认值为0.9)\n";
  strs += "  当用户取大于1的数时取1,取小于0的数时取0\n";
  tiling_func_.AddLine(AddAnotationBlock(strs));
  tiling_func_.AddLine("static const uint64_t cfg_top_num = 5;");
  tiling_func_.AddLine("static const uint64_t cfg_search_length = 1;");
  tiling_func_.AddLine("static const uint64_t cfg_iterations = 100;");
  tiling_func_.AddLine("static const bool cfg_simple_ver = true;");
  tiling_func_.AddLine("static const double cfg_momentum_factor = 0.9;");
  tiling_func_.AddLine("}");
}

void HighPerfTilingCodeGenImpl::GenExtraTilingFuncInvoke(const ModelInfo &model_info) {
  if (config_.gen_extra_infos) {
    tiling_func_.AddLine("    OP_LOGD(OP_NAME, \"Start executing extra tiling for tilingCaseId " +
                         std::to_string(model_info.tiling_case_id) + ".\");");
    tiling_func_.AddLine("    ComputeOptionParam(tiling_data);");
#ifdef API_TILING_GEN
    if (config_.with_tiling_ctx) {
      for (auto api_func : ApiTilingMgr::Instance().GetApiTilingFunc(model_info.tiling_case_id)) {
        tiling_func_.AddLine("\t" + api_func.first + ";");
      }
    }
#endif
    tiling_func_.AddLine(
        tiling_data_manager_.GetTilingFuncInvoke(model_info.tiling_case_id, TilingDataGenType::AXES_TILING_DATA_GEN));
    tiling_func_.AddLine("    OP_LOGD(OP_NAME, \"Execute extra tiling for tilingCaseId " +
                         std::to_string(model_info.tiling_case_id) + " successfully.\");");
  }
}

void HighPerfTilingCodeGenImpl::GenExtraTilingFuncImpl(const ModelInfo &model_info) {
  if (config_.gen_extra_infos) {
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
  }
}

void HighPerfTilingCodeGenImpl::GenDoTiling(const ModelInfo &model_info, const std::string &invoke_codes) {
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("  bool DoTiling(" + config_.tiling_data_type_name +
                         " &tiling_data, gert::TilingContext *context) override {");
  } else {
    tiling_func_.AddLine("  bool DoTiling(" + config_.tiling_data_type_name + " &tiling_data) override {");
  }
  tiling_func_.AddLine(invoke_codes);
  tiling_func_.AddLine(
      tiling_data_manager_.GetTilingFuncInvoke(model_info.tiling_case_id, TilingDataGenType::GENERAL_TILING_DATA_GEN));
  GenExtraTilingFuncInvoke(model_info);
  tiling_func_.AddLine("    return true;");
  tiling_func_.AddLine("  }");
}

void HighPerfTilingCodeGenImpl::GenEvaluateTiling(int tilingId) {
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("  bool EvaluateTiling(double &obj, " + config_.tiling_data_type_name +
                         " &tiling_data, gert::TilingContext *context) {");
    tiling_func_.AddLine("    if (!DoTiling(tiling_data, context)) {");
  } else {
    tiling_func_.AddLine("  bool EvaluateTiling(double &obj, " + config_.tiling_data_type_name + " &tiling_data) {");
    tiling_func_.AddLine("    if (!DoTiling(tiling_data)) {");
  }
  tiling_func_.AddLine("      return false;");
  tiling_func_.AddLine("    }");
  tiling_func_.AddLine("    obj = GetObjfor" + std::to_string(tilingId) + "(tiling_data);");
  tiling_func_.AddLine("    return true;");
  tiling_func_.AddLine("  }");
}

void HighPerfTilingCodeGenImpl::GenPassExtraCode(const ModelInfo &model_info, std::string &pass_code) {
  std::set<std::string> tiling_vars;
  auto extra_tiling_data_ret = extra_info_generator_.GetExtraTilingVars(model_info.tiling_case_id, tiling_vars);
  if (extra_tiling_data_ret == SUCCESS) {
    for (const auto &var : tiling_vars) {
      pass_code += "    tiling_data.set_" + var + "(from_tiling.get_" + var + "());\n";
    }
  }
}

void HighPerfTilingCodeGenImpl::GenGetSetTilingImpl(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  args_manager.Process(false);
  std::string data_type = config_.tiling_data_type_name;
  tiling_func_.AddLine(" void GetTilingData(" + data_type + " &tiling_data, " + data_type + " &to_tiling) {");
  for (const auto &arg : args_manager.GetInputVars()) {
    tiling_func_.AddLine("    to_tiling.set_" + arg->Str() + "(tiling_data.get_" + arg->Str() + "());");
  }
  for (const auto &pair : args_manager.GetTotalHardwareCons()) {
    auto iter = g_hardware_name_map.find(pair.first);
    if (iter != g_hardware_name_map.end()) {
      if (pair.first != HardwareDef::CORENUM) {
        tiling_func_.AddLine("    to_tiling.set_" + iter->second + "(tiling_data.get_" + iter->second + "());");
      } else {
        tiling_func_.AddLine("    to_tiling.set_" + iter->second + "(tiling_data.get_corenum());");
      }
    }
  }
  tiling_func_.AddLine("    to_tiling.set_corenum(tiling_data.get_corenum());");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  void SetTilingData(" + data_type + " &from_tiling, " + data_type + " &tiling_data) {");
  for (const auto &arg : args_manager.GetSearchableVars()) {
    tiling_func_.AddLine("    tiling_data.set_" + arg->Str() + "(from_tiling.get_" + arg->Str() + "());");
  }
  if (config_.gen_extra_infos) {
    std::string additional_code;
    GenPassExtraCode(model_info, additional_code);
    auto iter = g_hardware_name_map.find(HardwareDef::CORENUM);
    if (iter != g_hardware_name_map.end()) {
      tiling_func_.AddLine("    tiling_data.set_" + iter->second + "(from_tiling.get_" + iter->second + "());");
    }
    tiling_func_.AddLine(additional_code);
  }
  tiling_func_.AddLine("  }");
}

void HighPerfTilingCodeGenImpl::GenDTEntrance() {
  tiling_func_.AddLine("extern \"C\" bool GetTiling(std::vector<uint64_t> input_features, std::vector<uint64_t> &output_tilings, uint64_t tiling_case_id) {");
  tiling_func_.AddLine("  "+config_.tiling_data_type_name+" tiling_data;");
  tiling_func_.AddLine("  switch (tiling_case_id) {");
  for (const auto &model_info : tiling_model_info_) {
    ArgsManager args_manager(model_info);
    args_manager.Process(false);
    auto tiling_id_str = std::to_string(args_manager.GetTilingCaseId());
    tiling_func_.AddLine(std::string("    case ") + tiling_id_str + std::string("u:"));
    auto input_vars = args_manager.GetInputVars();
    uint32_t input_id=0u;
    for (auto input_var : input_vars) {
      tiling_func_.AddLine("      tiling_data.set_" + input_var->Str() + "(input_features[" + std::to_string(input_id++) + "]);");
    }
    auto hardware_cons = args_manager.GetTotalHardwareCons();
    for (auto scope : hardware_cons) {
      std::string scope_name = BaseTypeUtils::DumpHardware(scope.first);
      uint64_t hardware_spec = hardware_default_size_map[scope_name];
      tiling_func_.AddLine("      tiling_data.set_" + scope_name + "("+std::to_string(hardware_spec)+");");
    }
    SolverPassManager solver_pass_manager(args_manager, args_manager.GetTilingCaseId(), config_.tiling_data_type_name, config_.open_dt, config_.training_phase);
    std::string invoke_codes = solver_pass_manager.GenDTInvokeCodes();
    tiling_func_.AddLine(invoke_codes);
    tiling_func_.AddLine("      break;");
  }
  tiling_func_.AddLine("    default:");
  tiling_func_.AddLine("      return false;");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  return true;");
  tiling_func_.AddLine("}");
}

Status HighPerfTilingCodeGenImpl::GenTilingSolver(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  SolverPassManager solver_pass_manager(args_manager, args_manager.GetTilingCaseId(), config_.tiling_data_type_name, config_.open_dt, config_.training_phase);
  const auto codes = solver_pass_manager.GenPass();
  for (auto &axes_tiling_data_impl :
       tiling_data_manager_.GetTilingFuncImpl(model_info.tiling_case_id, TilingDataGenType::GENERAL_TILING_DATA_GEN)) {
    tiling_func_.AddLine(axes_tiling_data_impl);
  }
  GenExtraTilingFuncImpl(model_info);
  tiling_func_.AddLine(codes.first);
  tiling_func_.AddLine(std::string("class TilingCase") + std::to_string(args_manager.GetTilingCaseId()) +
                       "Impl : public TilingCaseImpl {");
  tiling_func_.AddLine(" public:");
  GenGetSetTilingImpl(model_info);
  GenDoTiling(model_info, codes.second);
  GenEvaluateTiling(args_manager.GetTilingCaseId());
  if (config_.gen_extra_infos) {
    ATT_CHK_STATUS_RET(GenOptionParamCode(model_info), "Gen optional param code failed.");
  }
  tiling_func_.AddLine("};");
  return SUCCESS;
}

void HighPerfTilingCodeGenImpl::GenAdditionalFunc() {
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("  virtual bool EvaluateTiling(double &obj, " + config_.tiling_data_type_name +
                         " &tiling_data, gert::TilingContext *context) = 0;");
  } else {
    tiling_func_.AddLine("  virtual bool EvaluateTiling(double &obj, " + config_.tiling_data_type_name +
                         " &tiling_data) = 0;");
  }
  tiling_func_.AddLine("  virtual void SetTilingData(" + config_.tiling_data_type_name + " &tiling_data, " +
                       config_.tiling_data_type_name + " &to_tiling) = 0;");
  tiling_func_.AddLine("  virtual void GetTilingData(" + config_.tiling_data_type_name + " &from_tiling, " +
                       config_.tiling_data_type_name + " &tiling_data) = 0;");
}

void HighPerfTilingCodeGenImpl::GenCommonSolver() {
  std::vector<ArgsManager> total_models;
  for (const auto &model_info : tiling_model_info_) {
    ArgsManager args_manager(model_info);
    args_manager.Process(false);
    total_models.emplace_back(args_manager);
  }
  auto basic_solvers = SolverPassManager::GenCommonBaseClasses(total_models, config_.open_dt && !config_.training_phase);
  tiling_func_.AddLine(basic_solvers);
}

void HighPerfTilingCodeGenImpl::EvaluateOpTilingFunc() {
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("bool EvaluateOpTiling(double &obj, " + config_.tiling_data_type_name +
                         " &tiling_data, gert::TilingContext *context, int32_t tilingCaseId) {");
  } else {
    tiling_func_.AddLine("bool EvaluateOpTiling(double &obj, " + config_.tiling_data_type_name +
                         " &tiling_data, int32_t tilingCaseId) {");
  }
  GenImplPtr();
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("  return tilingCaseImplPtr->EvaluateTiling(obj, tiling_data, context);");
  } else {
    tiling_func_.AddLine("  return tilingCaseImplPtr->EvaluateTiling(obj, tiling_data);");
  }
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("\n");
}

void HighPerfTilingCodeGenImpl::ReadWriteOpTilingFunc() {
  tiling_func_.AddLine("bool GetInputTilingData(" + config_.tiling_data_type_name + " &tiling_data, " +
                       config_.tiling_data_type_name + " &to_tiling, int32_t tilingCaseId) {");
  GenImplPtr();
  tiling_func_.AddLine("  tilingCaseImplPtr->GetTilingData(tiling_data, to_tiling);");
  tiling_func_.AddLine("  return true;");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("\n");

  tiling_func_.AddLine("bool SetOutputTilingData(" + config_.tiling_data_type_name + " &from_tiling, " +
                       config_.tiling_data_type_name + " &tiling_data, int32_t tilingCaseId) {");
  GenImplPtr();
  tiling_func_.AddLine("  tilingCaseImplPtr->SetTilingData(from_tiling, tiling_data);");
  tiling_func_.AddLine("  return true;");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("\n");
}

void HighPerfTilingCodeGenImpl::GenFindPerfBetterTilingbyCaseId() {
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("bool FindPerfBetterTilingbyCaseId(double &obj, " + config_.tiling_data_type_name +
                         " &tiling_data, gert::TilingContext *context, uint32_t tilingCaseId) {");
  } else {
    tiling_func_.AddLine("bool FindPerfBetterTilingbyCaseId(double &obj, " + config_.tiling_data_type_name +
                         " &tiling_data, uint32_t tilingCaseId) {");
  }
  tiling_func_.AddLine("  bool ret;");
  tiling_func_.AddLine("  double cur_obj;");
  tiling_func_.AddLine("  " + config_.tiling_data_type_name + " tmp_tiling;");
  tiling_func_.AddLine("  if (!GetInputTilingData(tiling_data, tmp_tiling, tilingCaseId)){");
  tiling_func_.AddLine("    OP_LOGW(OP_NAME, \"Failed to construct a backup for tilingCaseId %u.\", tilingCaseId);");
  tiling_func_.AddLine("    return false;");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  OP_LOGD(OP_NAME, \"Construct a backup for tilingCaseId %u.\", tilingCaseId);");
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("  ret = EvaluateOpTiling(cur_obj, tmp_tiling, context, tilingCaseId);");
  } else {
    tiling_func_.AddLine("  ret = EvaluateOpTiling(cur_obj, tmp_tiling, tilingCaseId);");
  }
  tiling_func_.AddLine("  if (ret) {");
  tiling_func_.AddLine("    OP_LOGD(OP_NAME, \"The optimal objection for tilingCaseId %u is %f.\", tilingCaseId, cur_obj);");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  if (ret && (obj < 0 || cur_obj < obj)) {");
  tiling_func_.AddLine(
      "    OP_LOGD(OP_NAME, \"The solution for tilingCaseId %u is better, updating the tiling data.\", tilingCaseId);");
  tiling_func_.AddLine("    if (!SetOutputTilingData(tmp_tiling, tiling_data, tilingCaseId)){");
  tiling_func_.AddLine("      OP_LOGW(OP_NAME, \"Failed to set the output for tilingCaseId %u.\", tilingCaseId);");
  tiling_func_.AddLine("      return false;");
  tiling_func_.AddLine("    }");
  tiling_func_.AddLine("    OP_LOGD(OP_NAME, \"Set the output tiling data.\");");
  tiling_func_.AddLine("    obj = cur_obj;");
  tiling_func_.AddLine("    tiling_data.set_tiling_key(tilingCaseId);");
  tiling_func_.AddLine("    OP_LOGD(OP_NAME, \"Updated the best tilingCaseId to %u.\", tilingCaseId);");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  return ret;");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("\n");
}

void HighPerfTilingCodeGenImpl::GenSelectBestTiling() {
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("bool SelectBestTiling(" + config_.tiling_data_type_name +
                         " &tiling_data, gert::TilingContext *context) {");
  } else {
    tiling_func_.AddLine("bool SelectBestTiling(" + config_.tiling_data_type_name + " &tiling_data) {");
  }
  tiling_func_.AddLine("  bool ret = false;");
  tiling_func_.AddLine("  double obj = -1;");
  tiling_func_.AddLine("  OP_LOGI(OP_NAME, \"The user didn't specify tilingCaseId, iterate all templates.\");");
  for (const auto &model_info : tiling_model_info_) {
    ArgsManager args_manager(model_info);
    auto tiling_id_str = std::to_string(args_manager.GetTilingCaseId());
    tiling_func_.AddLine("  OP_LOGD(OP_NAME, \"Calculate the tiling data for tilingCaseId " + tiling_id_str + ".\");");
    if (config_.with_tiling_ctx) {
      if (config_.gen_extra_infos) {
        tiling_func_.AddLine("  if (CheckandSetInput(tiling_data, context, " + tiling_id_str + ")) {");
        tiling_func_.AddLine("    ret = (FindPerfBetterTilingbyCaseId(obj, tiling_data, context, " + tiling_id_str +
                             ") || ret);");
        tiling_func_.AddLine("  }");
      } else {
        tiling_func_.AddLine("  ret = (FindPerfBetterTilingbyCaseId(obj, tiling_data, context, " + tiling_id_str +
                             ") || ret);");
      }
    } else {
      tiling_func_.AddLine("  ret = (FindPerfBetterTilingbyCaseId(obj, tiling_data, " + tiling_id_str + ") || ret);");
    }
    tiling_func_.AddLine("  OP_LOGD(OP_NAME, \"Finish calculating the tiling data for tilingCaseId " + tiling_id_str + ".\");");
  }
  tiling_func_.AddLine("  if (ret) {");
  tiling_func_.AddLine(
      "    OP_LOGI(OP_NAME, \"Among the templates, tiling case %u is the best choice.\", tiling_data.get_tiling_key());");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  return ret;");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("\n");
}

void HighPerfTilingCodeGenImpl::GenEntranceFunc() {
  auto iter = g_hardware_name_map.find(HardwareDef::CORENUM);
  if (iter != g_hardware_name_map.end()) {
    tiling_func_.AddLine("  tiling_data.set_corenum(tiling_data.get_" + iter->second + "());");
  }
  tiling_func_.AddLine("  if (tilingCaseId == -1)");
  tiling_func_.AddLine("  {");
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("    ret = SelectBestTiling(tiling_data, context);");
  } else {
    tiling_func_.AddLine("    ret = SelectBestTiling(tiling_data);");
  }
  tiling_func_.AddLine("  } else {");
  tiling_func_.AddLine("    OP_LOGD(OP_NAME, \"Calculate the tiling data for tilingCaseId %d.\", tilingCaseId);");
  const auto duration_begin_code = DurationBeginGenCode(TilingFuncDurationType::TILING_FUNC_DURATION_DOTILING);
  const auto duration_end_code = DurationEndGenCode(TilingFuncDurationType::TILING_FUNC_DURATION_DOTILING);
  if (config_.with_tiling_ctx) {
    if (config_.gen_extra_infos) {
      tiling_func_.AddLine("    if (CheckandSetInput(tiling_data, context, tilingCaseId)) {");
      if (!duration_begin_code.empty()) {
        tiling_func_.AddLine(std::string("      ") + duration_begin_code);
      }
      tiling_func_.AddLine("      ret = DoOpTiling(tiling_data, context, tilingCaseId);");
      if (!duration_end_code.empty()) {
        tiling_func_.AddLine(std::string("      ") + duration_end_code);
      }
      tiling_func_.AddLine("    }");
    } else {
      if (!duration_begin_code.empty()) {
        tiling_func_.AddLine(std::string("    ") + duration_begin_code);
      }
      tiling_func_.AddLine("    ret = DoOpTiling(tiling_data, context, tilingCaseId);");
      if (!duration_end_code.empty()) {
        tiling_func_.AddLine(std::string("    ") + duration_end_code);
      }
    }
  } else {
    if (!duration_begin_code.empty()) {
      tiling_func_.AddLine(std::string("    ") + duration_begin_code);
    }
    tiling_func_.AddLine("    ret = DoOpTiling(tiling_data, tilingCaseId);");
    if (!duration_end_code.empty()) {
      tiling_func_.AddLine(std::string("    ") + duration_end_code);
    }
  }
  tiling_func_.AddLine("    tiling_data.set_tiling_key(tilingCaseId);");
  tiling_func_.AddLine("    OP_LOGD(OP_NAME, \"Finish calculating the tiling data for tilingCaseId %d.\", tilingCaseId);");
  tiling_func_.AddLine("  }");
}

void HighPerfTilingCodeGenImpl::GenSelectTiling() {
  ReadWriteOpTilingFunc();
  EvaluateOpTilingFunc();
  GenFindPerfBetterTilingbyCaseId();
  GenSelectBestTiling();
}
}  // namespace att

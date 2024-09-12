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
#ifdef TILING_DATA_GEN
#include "gen_model_info/tiling_data_gen/tiling_data_manager.h"
#endif

namespace att {
Status HighPerfTilingCodeGenImpl::GenContainerOrTensorOccupyCode(std::string &func_call_code,
                                                                 std::string &func_define_code,
                                                                 const std::map<std::string, Expr> &expr_map,
                                                                 std::set<std::string> &var_names) {
  for (const auto &container_expr_item : expr_map) {
    const auto &var_name = container_expr_item.first;
    const auto &var_expr = container_expr_item.second;
    ATT_CHECK_NOTNULL(var_expr, "Container[%s] expr does't exist.", var_name.c_str());
    if (var_names.find(var_name) == var_names.end()) {
      func_call_code += std::string("    Set") + var_name + "(tiling_data);\n";
      func_define_code += "  void Set" + var_name + "(" + config_.tiling_data_type_name + " &tiling_data) {\n";
      std::set<std::string> define_vars;
      for (const auto &origin_var : var_expr->GetPrimaryArgs()) {
        ATT_CHECK_NOTNULL(origin_var, "Primary args of container[%s] expr does't exist.", var_name.c_str());
        if ((origin_var->GetExprType() == ExprType::EXPR_CONSTANT) ||
            (define_vars.find(origin_var->Str()) != define_vars.end())) {
          continue;
        }
        func_define_code +=
            std::string("    const auto " + origin_var->Str() + " = tiling_data.get_") + origin_var->Str() + "();\n";
        define_vars.insert(origin_var->Str());
      }
      func_define_code += std::string("    tiling_data.set_") + var_name + "(" + var_expr->Str() + ");\n";
      func_define_code += "  }\n";
      var_names.insert(var_name);
    }
  }
  return SUCCESS;
}
Status HighPerfTilingCodeGenImpl::GenOptionParamCode(const ModelInfo &model_info) {
  std::string func_call_code;
  std::string func_define_code;
  std::set<std::string> var_names;
  ATT_CHK_STATUS_RET(GenContainerOrTensorOccupyCode(func_call_code, func_define_code,
                                                    model_info.container_exprs, var_names),
                                                    "Gen container occupy code failed.");
  ATT_CHK_STATUS_RET(GenContainerOrTensorOccupyCode(func_call_code, func_define_code,
                                                    model_info.tensor_exprs, var_names),
                                                    "Gen tensor occupy code failed.");
  const auto iter = model_info.hardware_cons.find(HardwareDef::GM);
  if (iter != model_info.hardware_cons.end()) {
    std::map<std::string, Expr> hardware_expr;
    hardware_expr["gm_size"] = iter->second;
    ATT_CHK_STATUS_RET(GenContainerOrTensorOccupyCode(func_call_code, func_define_code,
                                                      hardware_expr, var_names),
                                                      "Gen gm_size code failed.");
  }
  tiling_func_.AddLine(" private:");
  tiling_func_.AddLine(func_define_code);
  tiling_func_.AddLine("  void ComputeOptionParam(" + config_.tiling_data_type_name + " &tiling_data) {");
  tiling_func_.AddLine(func_call_code);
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
  strs += "cfg_get_log:在每轮循环时输出tiling_data当前状态信息\n";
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
  tiling_func_.AddLine("static const uint64_t cfg_iterations = 20;");
  tiling_func_.AddLine("static const bool cfg_get_log = false;");
  tiling_func_.AddLine("static const bool cfg_simple_ver = false;");
  tiling_func_.AddLine("static const double cfg_momentum_factor = 0.9;");
  tiling_func_.AddLine("}");
}

void HighPerfTilingCodeGenImpl::GenExtraTilingFuncInvoke(const ModelInfo &model_info) {
  if (config_.gen_extra_infos) {
    tiling_func_.AddLine("    ComputeOptionParam(tiling_data);");
#ifdef API_TILING_GEN
    if (config_.with_tiling_ctx) {
      for (auto api_func : ApiTilingMgr::Instance().GetApiTilingFunc(model_info.tiling_case_id)) {
        tiling_func_.AddLine("\t" + api_func.first + ";");
      }
    }
#endif
#ifdef TILING_DATA_GEN
    tiling_func_.AddLine(TilingDataManager::Instance().GetTilingFuncInvoke(model_info.tiling_case_id));
#endif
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
#ifdef TILING_DATA_GEN
    for (auto &axes_tiling_data_impl :
         TilingDataManager::Instance().GetTilingFuncImpl(model_info.tiling_case_id, config_.tiling_data_type_name)) {
      tiling_func_.AddLine(axes_tiling_data_impl);
    }
#endif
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
#ifdef TILING_DATA_GEN
  tiling_func_.AddLine(TilingDataManager::Instance().GetGeneralPostTilingFuncInvoke(model_info.tiling_case_id));
#endif
  GenExtraTilingFuncInvoke(model_info);
  tiling_func_.AddLine("    return true;");
  tiling_func_.AddLine("  }");
}

void HighPerfTilingCodeGenImpl::GenEvaluateTiling(const std::string &invoke_codes) {
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("  bool EvaluateTiling(double& obj, " + config_.tiling_data_type_name +
                         " &tiling_data, gert::TilingContext *context) {");
    tiling_func_.AddLine("    if (!DoTiling(tiling_data, context)) {");
  } else {
    tiling_func_.AddLine("  bool EvaluateTiling(double& obj, " + config_.tiling_data_type_name + " &tiling_data) {");
    tiling_func_.AddLine("    if (!DoTiling(tiling_data)) {");
  }
  tiling_func_.AddLine("      return false;");
  tiling_func_.AddLine("    }");
  tiling_func_.AddLine(invoke_codes);
  tiling_func_.AddLine("    return true;");
  tiling_func_.AddLine("  }");
}

void HighPerfTilingCodeGenImpl::GenPassExtraCode(const ModelInfo &model_info, std::string &pass_code) {
  std::set<std::string> tiling_vars;
  ExtraInfoGenerator extra_info_generator(extra_info_config_);
  auto extra_tiling_data_ret = extra_info_generator.GetExtraTilingVars(model_info, tiling_vars);
  if (extra_tiling_data_ret == SUCCESS) {
    for (const auto &var : tiling_vars) {
      pass_code += "    tiling_data.set_" + var + "(from_tiling.get_" + var + "());\n";
    }
  }
}

void HighPerfTilingCodeGenImpl::GenReadWriteTilingImpl(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  args_manager.Process(false);
  std::string data_type = config_.tiling_data_type_name;
  tiling_func_.AddLine("  bool ReadTilingData(" + data_type + " &tiling_data, " + data_type + " &to_tiling) {");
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
  tiling_func_.AddLine("    return true;");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  bool WriteTilingData(" + data_type + " &from_tiling, " + data_type + " &tiling_data) {");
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
  tiling_func_.AddLine("    return true;");
  tiling_func_.AddLine("  }");
}

Status HighPerfTilingCodeGenImpl::GenTilingSolver(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  SolverPassManager solver_pass_manager(args_manager, args_manager.GetTilingCaseId(), config_.tiling_data_type_name);
  const auto codes = solver_pass_manager.GenPass();
  const auto eval_codes = solver_pass_manager.GenObjPass();
#ifdef TILING_DATA_GEN
  for (auto &axes_tiling_data_impl : TilingDataManager::Instance().GetGeneralPostTilingFuncImpl(
           model_info.tiling_case_id, config_.tiling_data_type_name)) {
    tiling_func_.AddLine(axes_tiling_data_impl);
  }
#endif
  GenExtraTilingFuncImpl(model_info);
  tiling_func_.AddLine(eval_codes.first);
  tiling_func_.AddLine(codes.first);
  tiling_func_.AddLine(std::string("class TilingCase") + std::to_string(args_manager.GetTilingCaseId()) +
                       "Impl : public TilingCaseImpl {");
  tiling_func_.AddLine(" public:");
  GenReadWriteTilingImpl(model_info);
  GenDoTiling(model_info, codes.second);
  GenEvaluateTiling(eval_codes.second);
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
  tiling_func_.AddLine("  virtual bool ReadTilingData(" + config_.tiling_data_type_name + " &tiling_data, " +
                       config_.tiling_data_type_name + " &to_tiling) = 0;");
  tiling_func_.AddLine("  virtual bool WriteTilingData(" + config_.tiling_data_type_name + " &from_tiling, " +
                       config_.tiling_data_type_name + " &tiling_data) = 0;");
}

void HighPerfTilingCodeGenImpl::GenCommonSolver(const TilingModelInfo &tiling_model_info) {
  std::vector<ArgsManager> total_models;
  for (const auto &model_info : tiling_model_info) {
    ArgsManager args_manager(model_info);
    args_manager.Process(false);
    total_models.emplace_back(args_manager);
  }
  auto basic_solvers = SolverPassManager::GenCommonBaseClasses(total_models);
  tiling_func_.AddLine(basic_solvers);
}

void HighPerfTilingCodeGenImpl::EvaluateOpTilingFunc(const TilingModelInfo &tiling_model_info) {
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("bool EvaluateOpTiling(double &obj, " + config_.tiling_data_type_name +
                         " &tiling_data, gert::TilingContext *context, int32_t tilingCaseId) {");
  } else {
    tiling_func_.AddLine("bool EvaluateOpTiling(double &obj, " + config_.tiling_data_type_name +
                         " &tiling_data, int32_t tilingCaseId) {");
  }
  GenImplPtr(tiling_model_info);
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("  return tilingCaseImplPtr->EvaluateTiling(obj, tiling_data, context);");
  } else {
    tiling_func_.AddLine("  return tilingCaseImplPtr->EvaluateTiling(obj, tiling_data);");
  }
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("\n");
}

void HighPerfTilingCodeGenImpl::ReadWriteOpTilingFunc(const TilingModelInfo &tiling_model_info) {
  tiling_func_.AddLine("bool ReadOpTiling(" + config_.tiling_data_type_name + " &tiling_data, " +
                       config_.tiling_data_type_name + " &to_tiling, int32_t tilingCaseId) {");
  GenImplPtr(tiling_model_info);
  tiling_func_.AddLine("  return tilingCaseImplPtr->ReadTilingData(tiling_data, to_tiling);");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("\n");

  tiling_func_.AddLine("bool WriteOpTiling(" + config_.tiling_data_type_name + " &from_tiling, " +
                       config_.tiling_data_type_name + " &tiling_data, int32_t tilingCaseId) {");
  GenImplPtr(tiling_model_info);
  tiling_func_.AddLine("  return tilingCaseImplPtr->WriteTilingData(from_tiling, tiling_data);");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("\n");
}

void HighPerfTilingCodeGenImpl::GenRecordTilingPerf(const TilingModelInfo &tiling_model_info) {
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("bool RecordTilingPerf(double &obj, " + config_.tiling_data_type_name +
                         " &tiling_data, gert::TilingContext *context, uint32_t tilingCaseId)");
  } else {
    tiling_func_.AddLine("bool RecordTilingPerf(double &obj, " + config_.tiling_data_type_name +
                         " &tiling_data, uint32_t tilingCaseId)");
  }
  tiling_func_.AddLine("{");
  tiling_func_.AddLine("  bool ret;");
  tiling_func_.AddLine("  double cur_obj;");
  tiling_func_.AddLine("  " + config_.tiling_data_type_name + " tmp_tiling;");
  tiling_func_.AddLine("  if (!ReadOpTiling(tiling_data, tmp_tiling, tilingCaseId)){");
  tiling_func_.AddLine("    return false;");
  tiling_func_.AddLine("  }");
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("  ret = EvaluateOpTiling(cur_obj, tmp_tiling, context, tilingCaseId);");
  } else {
    tiling_func_.AddLine("  ret = EvaluateOpTiling(cur_obj, tmp_tiling, tilingCaseId);");
  }
  tiling_func_.AddLine("  if (ret) {");
  tiling_func_.AddLine("    ATT_LOG(\"Evaluate tilingCaseId:\" + std::to_string(tilingCaseId) + \", cur_obj:\" + std::to_string(cur_obj));");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  if (ret && (obj < 0 || cur_obj < obj)) {");
  tiling_func_.AddLine("    if (!WriteOpTiling(tmp_tiling, tiling_data, tilingCaseId)){");
  tiling_func_.AddLine("      return false;");
  tiling_func_.AddLine("    }");
  tiling_func_.AddLine("    obj = cur_obj;");
  tiling_func_.AddLine("    tiling_data.set_tiling_key(tilingCaseId);");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  return ret;");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("\n");
}

void HighPerfTilingCodeGenImpl::GenSelectBestTiling(const TilingModelInfo &tiling_model_info) {
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("bool SelectBestTiling(" + config_.tiling_data_type_name +
                         " &tiling_data, gert::TilingContext *context) {");
    tiling_func_.AddLine("  bool ret;");
    tiling_func_.AddLine("  double obj = -1;");
    for (const auto &model_info : tiling_model_info) {
      ArgsManager args_manager(model_info);
      auto tiling_id_str = std::to_string(args_manager.GetTilingCaseId());
      tiling_func_.AddLine("  ret = (RecordTilingPerf(obj, tiling_data, context, " + tiling_id_str + ") || ret);");
    }
    tiling_func_.AddLine("  return ret;");
    tiling_func_.AddLine("}");
  } else {
    tiling_func_.AddLine("bool SelectBestTiling(" + config_.tiling_data_type_name + " &tiling_data) {");
    tiling_func_.AddLine("  bool ret;");
    tiling_func_.AddLine("  double obj = -1;");
    for (const auto &model_info : tiling_model_info) {
      ArgsManager args_manager(model_info);
      auto tiling_id_str = std::to_string(args_manager.GetTilingCaseId());
      tiling_func_.AddLine("  ret = (RecordTilingPerf(obj, tiling_data, " + tiling_id_str + ") || ret);");
    }
    tiling_func_.AddLine("  return ret;");
    tiling_func_.AddLine("}");
  }
  tiling_func_.AddLine("\n");
}

void HighPerfTilingCodeGenImpl::GenEntranceFunc() {
  tiling_func_.AddLine("  if (tilingCaseId == -1)");
  tiling_func_.AddLine("  {");
  auto iter = g_hardware_name_map.find(HardwareDef::CORENUM);
  if (iter != g_hardware_name_map.end()) {
    tiling_func_.AddLine("      tiling_data.set_corenum(tiling_data.get_" + iter->second + "());");
  }
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("      ret = SelectBestTiling(tiling_data, context);");
  } else {
    tiling_func_.AddLine("      ret = SelectBestTiling(tiling_data);");
  }
  tiling_func_.AddLine("  } else {");
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("      ret = DoOpTiling(tiling_data, context, tilingCaseId);");
  } else {
    tiling_func_.AddLine("      ret = DoOpTiling(tiling_data, tilingCaseId);");
  }
  tiling_func_.AddLine("      tiling_data.set_tiling_key(tilingCaseId);");
  tiling_func_.AddLine("  }");
}

void HighPerfTilingCodeGenImpl::GenSelectTiling(const TilingModelInfo &tiling_model_info) {
  ReadWriteOpTilingFunc(tiling_model_info);
  EvaluateOpTilingFunc(tiling_model_info);
  GenRecordTilingPerf(tiling_model_info);
  GenSelectBestTiling(tiling_model_info);
}
}  // namespace att

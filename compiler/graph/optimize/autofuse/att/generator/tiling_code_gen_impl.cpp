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

#include "tiling_code_gen_impl.h"
#include <set>
#include "args_manager.h"
#include "log.h"
#include "util/duration.h"
#include "base_types_printer.h"
#include "solver_pass_manager.h"
#include "base/att_const_values.h"
#include "generator_utils/tilingdata_gen_utils.h"
#include "tiling_data_gen/tiling_data_generator.h"

namespace att {
namespace {
void SetTilingDefinition(const std::set<std::string> &var_names, const std::string &param_name,
                         std::set<std::string> &tiling_data_vars,
                         std::map<std::string, std::string> &type_name_to_definition) {
  CodePrinter dumper;
  if (TilingDataGenUtils::NeedWrittenTilingData(var_names, tiling_data_vars)) {
    TilingDataGenUtils::WriteTilingDataElement(dumper, tiling_data_vars, var_names);
    type_name_to_definition[param_name] += dumper.GetOutputStr();
  }
}
}
TilingCodeGenImpl::TilingCodeGenImpl(const std::string &op_name, const TilingCodeGenConfig &config,
                                     const TilingModelInfo &tiling_model_info)
    : op_name_(op_name),
      config_(config),
      tiling_data_manager_(tiling_model_info, extra_info_config_),
      extra_info_generator_(extra_info_config_, tiling_model_info, tiling_data_manager_),
      tiling_model_info_(tiling_model_info) {
  extra_info_config_.tiling_data_type_name = config_.tiling_data_type_name;
  if (config_.gen_extra_infos) {
    extra_info_config_.do_axes_calc = true;
    extra_info_config_.do_buf_use_calc = true;
    extra_info_config_.do_input_args_proc = true;
    extra_info_config_.do_api_tiling = true;
    extra_info_config_.with_tiling_ctx = config_.with_tiling_ctx;
  }
  ATTLOGI("Get tiling code gen config(%s)", config.Debug().c_str());
}

Status TilingCodeGenImpl::GenExtraInfoImpl() {
  if (!(config_.gen_extra_infos)) {
    return SUCCESS;
  }
  std::vector<std::string> impl_codes;
  for (const auto &model_info : tiling_model_info_) {
    ArgsManager args_manager(model_info);
    const auto status = args_manager.Process(false);
    if (!status) {
      ATTLOGE(FAILED, "Args manager process failed.");
      return FAILED;
    }
    if (config_.gen_extra_infos) {
      impl_codes.clear();
      std::map<std::string, std::string> tiling_name_to_impl;
      ATT_CHK_STATUS_RET(
          extra_info_generator_.GetExtraTilingFuncDef(model_info.tiling_case_id, args_manager, tiling_name_to_impl),
          "Generate extra tiling func failed.");

      for (const auto &tiling_name : tiling_name_to_impl) {
        tiling_func_.AddLine(tiling_name.second);
      }

      ATT_CHK_STATUS_RET(extra_info_generator_.GetAttrCheck(args_manager, impl_codes), "Generate attr check failed.");
      ATT_CHK_STATUS_RET(extra_info_generator_.GetExtraCheckFuncDef(args_manager, impl_codes),
                         "Generate extra check failed.");
      for (auto code : impl_codes) {
        tiling_func_.AddLine(code);
      }

      std::string impl_code;
      ATT_CHK_STATUS_RET(extra_info_generator_.TilingBackAxisFuncDef(args_manager, impl_code),
                         "Generate tiling back failed.");
      tiling_func_.AddLine(impl_code);
    }
  }

  std::string workspace_code;
  ATT_CHK_STATUS_RET(extra_info_generator_.GenWorkSpacePass(workspace_code), "Generate workspacepass failed.");
  tiling_func_.AddLine(workspace_code);

  return SUCCESS;
}

void TilingCodeGenImpl::GenIncludeMacro() {
  if (!(config_.open_dt && config_.training_phase)) {
    tiling_func_.AddLine("#include \"op_log.h\"");
  }
  tiling_func_.AddLine("#include <memory>");
  tiling_func_.AddLine("#include <cmath>");
  tiling_func_.AddLine("#include <cstdlib>");
  tiling_func_.AddLine("#include <memory.h>");
  tiling_func_.AddLine("#include <iostream>");
  tiling_func_.AddLine("#include <algorithm>");
  tiling_func_.AddLine("#include <chrono>");
  tiling_func_.AddLine("#include <cstdint>");
  tiling_func_.AddLine("#include <string>");
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("#include \"runtime2_util.h\"");
  }
  if (config_.open_dt && !config_.training_phase) {
    tiling_func_.AddLine("#include \"decision_tree.h\"");
  }
  if (config_.open_dt && config_.training_phase) {
    tiling_func_.AddLine("#define OP_LOGD(OP_NAME, info, ...)  ");
    tiling_func_.AddLine("#define OP_LOGI(OP_NAME, info, ...)  ");
    tiling_func_.AddLine("#define OP_LOGW(OP_NAME, info, ...)  ");
    tiling_func_.AddLine("#define OP_LOGE(OP_NAME, info, ...)  ");
  }
}

void TilingCodeGenImpl::GenDurationCommonCode() {
  const auto duration_common_code = DurationGenCommonCode();
  if (!duration_common_code.empty()) {
   tiling_func_.AddLine(duration_common_code);
  }
}

Status TilingCodeGenImpl::GenSummary() {
  std::string codes;
  std::string tiling_case_id;
  codes += "bool Summary(" + config_.tiling_data_type_name + " &tiling_data) {\n";
  codes += "  switch(tiling_data.get_tiling_key()) {\n";
  for (const auto &model_info : tiling_model_info_) {
    ArgsManager args_manager(model_info);
    if (!args_manager.Process(false)) {
      ATTLOGE(FAILED, "Args manager process failed.");
      return FAILED;
    }
    tiling_case_id = std::to_string(args_manager.GetTilingCaseId());
    codes += "    case " + tiling_case_id + "u:\n";
    codes += "      OP_LOGI(OP_NAME, \"Set the tiling key to %u.\", tiling_data.get_tiling_key());\n";
    for (const auto &arg : args_manager.GetSearchableVars()) {
      codes += "      OP_LOGI(OP_NAME, \"Set " + arg->Str() + " to %u.\", tiling_data.get_" + arg->Str() + "());\n";
    }
    for (const auto &pair : args_manager.GetObjectFunc()) {
      auto iter = g_pipetype_name_map.find(pair.first);
      if (iter != g_pipetype_name_map.end()) {
        codes += "      OP_LOGI(OP_NAME, \"The value of " + iter->second + " is %f.\", Get" + iter->second + "for" +
                 tiling_case_id + "(tiling_data));\n";
      }
    }
    for (const auto &pair : args_manager.GetTotalHardwareCons()) {
      auto iter = g_hardware_name_map.find(pair.first);
      if (iter != g_hardware_name_map.end()) {
        codes += "      OP_LOGI(OP_NAME, \"The value of " + iter->second + " is %d.\", Get" + iter->second + "for" +
                 tiling_case_id + "(tiling_data));\n";
      }
    }
    codes += "      OP_LOGI(OP_NAME, \"The objective value of the tiling data is %f.\", GetObjfor" + tiling_case_id +
             "(tiling_data));\n";
    if (config_.gen_extra_infos) {
      codes += "      GetWorkSpaceSize" + std::to_string(args_manager.GetTilingCaseId()) + "(tiling_data);\n";
    }
    codes += "      break;\n";
  }
  codes += "    default:\n";
  codes += "      return false;\n";
  codes += "  }\n";
  codes += "  return true;\n";
  codes += "}\n";
  tiling_func_.AddLine(codes);
  return SUCCESS;
}

Status TilingCodeGenImpl::GenCtxTemplate() {
  if (config_.with_tiling_ctx) {
    GenCheckPlatform();
    if (GenCtxPreTiling() != SUCCESS) {
      return FAILED;
    }
    GenPostTiling();
    GenCtxTiling();
    GenParseInfo();
    tiling_func_.AddLine("IMPL_OP(" + op_name_ + ").Tiling(GetCtxTiling).TilingParse<" + op_name_ +
                         "CompileInfo>(TilingPrepare4" + op_name_ + ");");
  }
  return SUCCESS;
}

Status TilingCodeGenImpl::GenTiling(std::map<std::string, std::string> &tiling_res) {
  ATT_CHK_STATUS_RET(tiling_data_manager_.Init());
  auto status = SUCCESS;
  if (config_.gen_tiling_data) {
    std::string tiling_data_def;
    status = GenTilingData(tiling_model_info_, tiling_data_def);
    tiling_res[config_.tiling_data_type_name] = tiling_data_def;
    if (status != SUCCESS) {
      ATTLOGE(status, "Generate tiling data failed.");
      return status;
    }
    // 如果是自己生成的tilingdata定义，需要在实现里面include 该头文件
    tiling_func_.AddLine("#include \"tiling_data.h\"");
  }
  GenIncludeMacro();
  tiling_func_.AddLine("#define OP_NAME \"" + op_name_ + "\"");
  GenDurationCommonCode();
  GenConfig();
  GenCommonSolver();
  tiling_func_.AddLine("namespace optiling {");
  tiling_func_.AddLine("using namespace std;");
  ATT_CHK_STATUS_RET(GenHardwareCons(), "Generate HardwareCons failed.");
  ATT_CHK_STATUS_RET(GenPipeTypeObj(), "Generate PipeTypeObj failed.");
  ATT_CHK_STATUS_RET(GenGetObj(), "Generate GetObj failed.");
  GenCommonCode();
  for (const auto &model_info : tiling_model_info_) {
    ATT_CHK_STATUS_RET(GenTilingSolver(model_info), "Generate solver code failed.");
  }
  (void)GenExtraInfoImpl();
  if (config_.gen_extra_infos) {
    GenCheckImpl();
    GenSetTilingImpl();
  }
  ATT_CHK_STATUS_RET(GenSummary(), "Generate summary failed.");
  GenDoOpTiling();
  GenSelectTiling();
  GenEntrance();
  if (config_.open_dt && config_.training_phase) {
    GenDTEntrance();
  }
  ATT_CHK_STATUS_RET(GenCtxTemplate(), "Generate context template failed.");
  tiling_func_.AddLine("} // namespace optiling");
  tiling_res[kTilingFuncIdentify] = tiling_func_.GetOutputStr();
  return SUCCESS;
}

// -----------------------以下函数生成tilingdata------------------------

inline std::vector<std::string> GetVarsNames(const std::vector<Expr> &vars) {
  std::vector<std::string> var_names;
  for (const auto &var : vars) {
    var_names.emplace_back(var->Str());
  }
  return var_names;
}

inline std::string GenRelatedVars(const std::vector<Expr> &funcs) {
  std::string ret;
  std::string core_num;
  std::set<std::string> arg_names;
  auto iter = g_hardware_name_map.find(HardwareDef::CORENUM);
  if (iter != g_hardware_name_map.end()) {
    core_num = iter->second;
  }
  for (const auto &func : funcs) {
    for (const auto &arg : func->GetPrimaryArgs()) {
      if (arg->GetExprType() == ge::expression::ExprType::EXPR_VARIABLE) {
        arg_names.insert(arg->Str());
      }
    }
  }
  for (const auto &arg_name : arg_names) {
    if (arg_name == core_num) {
      ret += "    double " + arg_name + " = tiling_data.get_corenum();\n";
    } else {
      ret += "    double " + arg_name + " = tiling_data.get_" + arg_name + "();\n";
    }
  }
  return ret;
}

inline std::vector<std::string> GetHardwareNames(const std::map<HardwareDef, Expr> &scopes) {
  std::vector<std::string> scope_names;
  for (const auto &scope : scopes) {
    scope_names.emplace_back(BaseTypeUtils::DumpHardware(scope.first));
  }
  return scope_names;
}

inline std::vector<std::string> GetConstVarNames(const std::map<Expr, uint32_t> &const_vars) {
  std::vector<std::string> const_var_names;
  for (const auto &const_var : const_vars) {
    const_var_names.emplace_back(const_var.first->GetName());
  }
  return const_var_names;
}

void TilingCodeGenImpl::GenTilingDataHead() {
  tiling_data_.AddLine("#ifndef ATT_TILING_DATA_H_");
  tiling_data_.AddLine("#define ATT_TILING_DATA_H_");
  tiling_data_.AddLine("#include <stdint.h>");
  tiling_data_.AddLine("#include <vector>");
  tiling_data_.AddLine("#include \"register/tilingdata_base.h\"");
  tiling_data_.AddLine("#include \"tiling/tiling_api.h\"");
  if (config_.with_tiling_ctx) {
    tiling_data_.AddLine("#include \"exe_graph/runtime/tiling_context.h\"");
  }
  tiling_data_.AddLine("namespace optiling {");
}

void TilingCodeGenImpl::GenTilingDataTail() {
  tiling_data_.AddLine("REGISTER_TILING_DATA_CLASS(" + op_name_ + ", " + config_.tiling_data_type_name + ")");
  if (config_.with_tiling_ctx) {
    tiling_data_.AddLine("bool GetTiling(" + config_.tiling_data_type_name +
                         " &tiling_data, gert::TilingContext *context, int32_t tilingCaseId = -1);");
  } else {
    tiling_data_.AddLine("bool GetTiling(" + config_.tiling_data_type_name +
                         " &tiling_data, int32_t tilingCaseId = -1);");
  }
  if (config_.open_dt && config_.training_phase) {
    tiling_data_.AddLine("extern \"C\" bool GetTiling(std::vector<uint64_t> input_features, std::vector<uint64_t> &output_tilings, uint64_t tiling_case_id);");
  }
  tiling_data_.AddLine("} // namespace optiling");
  tiling_data_.AddLine("#endif");
}

Status TilingCodeGenImpl::GenBaseTilingData(const std::vector<ModelInfo> &model_info_list,
                                            std::map<std::string, std::string> &type_name_to_definition) {
  std::set<std::string> tiling_data_vars;
  std::set<std::string> input_vars_set;
  std::set<std::string> searchable_vars_set;
  std::set<std::string> const_vars_set;
  std::set<std::string> hardware_vars_set;
  std::set<std::string> general_post_var_set;

  for (const auto &model_info : model_info_list) {
    ArgsManager args_manager(model_info);
    const auto status = args_manager.Process(false);
    if (!status) {
      ATTLOGE(FAILED, "Args manager process failed.");
      return FAILED;
    }
    auto input_vars = GetVarsNames(args_manager.GetInputVars());
    input_vars_set.insert(input_vars.begin(), input_vars.end());
    auto scope_names = GetHardwareNames(args_manager.GetTotalHardwareCons());
    hardware_vars_set.insert(scope_names.begin(), scope_names.end());

    // 预留一个变量接口corenum，用于记录输入的核数信息
    std::string corenum_str = "corenum";
    hardware_vars_set.insert(corenum_str);

    // 预留一个变量接口workspacesize，用于记录workspace信息
    std::string workspace_str = "workspaceSize";
    hardware_vars_set.insert(workspace_str);

    // const vars 如果没有出现在searchable vars中，那么归为InputParams。否则归为baseParams
    auto const_vars = GetConstVarNames(args_manager.GetConstVars());
    const_vars_set.insert(const_vars.begin(), const_vars.end());
    auto search_vars = GetVarsNames(args_manager.GetSearchableVars());
    searchable_vars_set.insert(search_vars.begin(), search_vars.end());
    const auto &post_datas = tiling_data_manager_.GetTilingDataWithAnnotation(
        model_info.tiling_case_id, TilingDataGenType::GENERAL_TILING_DATA_GEN);
    for (const auto &data_pair : post_datas) {
      general_post_var_set.insert(data_pair.first);
    }
  }
  for (auto &const_var : const_vars_set) {
    if (hardware_vars_set.count(const_var) == 0u) {
      input_vars_set.insert(const_var);
    }
  }
  SetTilingDefinition(input_vars_set, "InputParams", tiling_data_vars, type_name_to_definition);
  SetTilingDefinition(hardware_vars_set, "HardWareParams", tiling_data_vars, type_name_to_definition);
  SetTilingDefinition(searchable_vars_set, "BaseParams", tiling_data_vars, type_name_to_definition);
  SetTilingDefinition(general_post_var_set, "GeneralParams", tiling_data_vars, type_name_to_definition);
  return SUCCESS;
}

inline std::string DumpTilingData(const std::map<std::string, std::string> &tiling_data_elements) {
  std::string tiling_data_def;
  for (auto &tiling : tiling_data_elements) {
    if (tiling.second.empty()) {
      continue;
    }
    tiling_data_def += "  // definitions of " + tiling.first + "\n";
    tiling_data_def += tiling.second + "\n";
  }
  return tiling_data_def;
}

Status TilingCodeGenImpl::GenTilingData(const TilingModelInfo &tiling_model_info, std::string &tiling_data_definition) {
  GenTilingDataHead();
  std::string tiling_data_def;
  std::map<std::string, std::string> base_tiling_data;
  auto ret = GenBaseTilingData(tiling_model_info, base_tiling_data);
  if (ret != SUCCESS) {
    ATTLOGE(FAILED, "Generate base tiling data failed.");
    return FAILED;
  }
  tiling_data_def += DumpTilingData(base_tiling_data);
  tiling_data_def += "\n";
  std::map<std::string, std::string> extra_tiling_data;
  if (config_.gen_extra_infos) {
    auto extra_tiling_data_ret = extra_info_generator_.GetExtraTilingDataDef(extra_tiling_data);
    if (extra_tiling_data_ret != SUCCESS) {
      ATTLOGE(FAILED, "Generate extra tiling data failed.");
      return FAILED;
    }
  }
  tiling_data_def += DumpTilingData(extra_tiling_data);
  // 增加一个tiling_key的param
  CodePrinter tiling_key_dumper;
  TilingDataGenUtils::AddElementDefinition(tiling_key_dumper, "uint32_t", "tiling_key");
  std::map<std::string, std::string> tiling_key_def = {{"TilingKeyParms", tiling_key_dumper.GetOutputStr()}};
  tiling_data_def += DumpTilingData(tiling_key_def);
  tiling_data_def += "\n";
  tiling_data_.AddLine(TilingDataGenUtils::StructElementDefine(config_.tiling_data_type_name, tiling_data_def));
  GenTilingDataTail();
  tiling_data_definition = tiling_data_.GetOutputStr();
  return SUCCESS;
}

// ---------------------------- 以下函数生成tilingfunc --------------------------------
void TilingCodeGenImpl::GenCommonCode() {
  tiling_func_.AddLine("class TilingCaseImpl {");
  tiling_func_.AddLine(" public:");
  tiling_func_.AddLine("  virtual ~TilingCaseImpl() = default;");
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("  virtual bool DoTiling(" + config_.tiling_data_type_name +
                         " &tiling_data, gert::TilingContext *context) = 0;");
  } else {
    tiling_func_.AddLine("  virtual bool DoTiling(" + config_.tiling_data_type_name + " &tiling_data) = 0;");
  }
  GenAdditionalFunc();
  tiling_func_.AddLine("};");
  tiling_func_.AddLine("using TilingCaseImplPtr = std::shared_ptr<TilingCaseImpl>;");
  tiling_func_.AddLine("\n");
}

void TilingCodeGenImpl::GenCheckImpl() {
  tiling_func_.AddLine("bool CheckandSetInput(" + config_.tiling_data_type_name +
                       " &tiling_data, gert::TilingContext *context, int32_t tilingCaseId) {");
  tiling_func_.AddLine("  OP_LOGD(OP_NAME, \"Check and set input for tilingCaseId %u\", tilingCaseId);");
  tiling_func_.AddLine("  switch (tilingCaseId) {");
  for (const auto &model_info : tiling_model_info_) {
    ArgsManager args_manager(model_info);
    auto tiling_id_str = std::to_string(args_manager.GetTilingCaseId());
    tiling_func_.AddLine(std::string("    case ") + tiling_id_str + std::string("u:"));

    if (config_.with_tiling_ctx) {
      tiling_func_.AddLine("      if (TilingInputVarsCheck" + tiling_id_str + "(context) != true) {");
      tiling_func_.AddLine("        return false;");
      tiling_func_.AddLine("      }");
      tiling_func_.AddLine("      if (TilingAttrCheck" + tiling_id_str + "(context) != true) {");
      tiling_func_.AddLine("        return false;");
      tiling_func_.AddLine("      }");
      tiling_func_.AddLine("      SetAxisSize" + tiling_id_str + "(tiling_data, context);");
    }
    tiling_func_.AddLine("      if (TilingVarsValidCheck" + tiling_id_str + "(tiling_data) != true) {");
    tiling_func_.AddLine("        return false;");
    tiling_func_.AddLine("      }");
    tiling_func_.AddLine("      break;");
  }
  tiling_func_.AddLine("    default:");
  tiling_func_.AddLine("      return false;");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  OP_LOGD(OP_NAME, \"Check and set input successfully.\");");
  tiling_func_.AddLine("  return true;");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("\n");
}

Status TilingCodeGenImpl::GenPipeTypeObj() {
  for (const auto &model_info : tiling_model_info_) {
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
      tiling_func_.AddLine("double Get" + iter->second + "for" + tiling_id_str + "(" + config_.tiling_data_type_name +
                           "& tiling_data) {");
      tiling_func_.AddLine(GenRelatedVars({pair.second}));
      tiling_func_.AddLine("    return " + pair.second->Str() + ";");
      tiling_func_.AddLine("}");
      tiling_func_.AddLine("");
    }
  }
  return SUCCESS;
}

Status TilingCodeGenImpl::GenGetObj() {
  Expr expression;
  std::vector<Expr> funcs;
  for (const auto &model_info : tiling_model_info_) {
    Expr expr;
    std::string codes;
    ArgsManager args_manager(model_info);
    auto tiling_id_str = std::to_string(args_manager.GetTilingCaseId());
    const auto status = args_manager.Process(false);
    if (!status) {
      ATTLOGE(FAILED, "Args manager process failed.");
      return FAILED;
    }
    tiling_func_.AddLine("double GetObjfor" + tiling_id_str + "(" + config_.tiling_data_type_name + "& tiling_data) {");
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
    tiling_func_.AddLine("}");
    tiling_func_.AddLine("");
  }
  return SUCCESS;
}

Status TilingCodeGenImpl::GenHardwareCons() {
  for (const auto &model_info : tiling_model_info_) {
    ArgsManager args_manager(model_info);
    auto tiling_id_str = std::to_string(args_manager.GetTilingCaseId());
    const auto status = args_manager.Process(false);
    if (!status) {
      ATTLOGE(FAILED, "Args manager process failed.");
      return FAILED;
    }
    for (const auto &pair : args_manager.GetTotalHardwareCons()) {
      auto iter = g_hardware_name_map.find(pair.first);
      if (iter == g_hardware_name_map.end()) {
        continue;
      }
      tiling_func_.AddLine("int Get" + iter->second + "for" + tiling_id_str + "(" + config_.tiling_data_type_name +
                           "& tiling_data) {");
      tiling_func_.AddLine(GenRelatedVars({pair.second}));
      tiling_func_.AddLine("    return " + pair.second->Str() + ";");
      tiling_func_.AddLine("}");
      tiling_func_.AddLine("");
    }
  }
  return SUCCESS;
}

void TilingCodeGenImpl::GenSetTilingImpl() {
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("bool SetAxisSize(uint32_t tilingCaseId, " + config_.tiling_data_type_name +
                         " &tiling_data, gert::TilingContext *context) {");
    tiling_func_.AddLine("  switch (tilingCaseId) {");
    for (const auto &model_info : tiling_model_info_) {
      ArgsManager args_manager(model_info);
      auto tiling_id_str = std::to_string(args_manager.GetTilingCaseId());
      tiling_func_.AddLine(std::string("    case ") + tiling_id_str + std::string("u:"));
      tiling_func_.AddLine("      SetAxisSize" + tiling_id_str + "(tiling_data, context);");
      tiling_func_.AddLine("      break;");
    }
    tiling_func_.AddLine("    default:");
    tiling_func_.AddLine("      return false;");
    tiling_func_.AddLine("  }");
    tiling_func_.AddLine("  return true;");
    tiling_func_.AddLine("}");
    tiling_func_.AddLine("\n");
  }
}

void TilingCodeGenImpl::GenImplPtr() {
  tiling_func_.AddLine("  TilingCaseImplPtr tilingCaseImplPtr;");
  tiling_func_.AddLine("  switch (tilingCaseId) {");
  for (const auto &model_info : tiling_model_info_) {
    ArgsManager args_manager(model_info);
    auto tiling_id_str = std::to_string(args_manager.GetTilingCaseId());
    tiling_func_.AddLine(std::string("    case ") + tiling_id_str + std::string("u:"));
    tiling_func_.AddLine("      tilingCaseImplPtr = std::make_shared<TilingCase" + tiling_id_str + "Impl>();");
    tiling_func_.AddLine("      break;");
  }
  tiling_func_.AddLine("    default:");
  tiling_func_.AddLine("      return false;");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  if (tilingCaseImplPtr == nullptr) {");
  tiling_func_.AddLine("    OP_LOGE(OP_NAME, \"Pointer tilingCaseImplPtr for tilingCaseId [%u] is null.\", tilingCaseId);");
  tiling_func_.AddLine("    return false;");
  tiling_func_.AddLine("  }");
}

void TilingCodeGenImpl::GenDoOpTiling() {
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("bool DoOpTiling(" + config_.tiling_data_type_name +
                         " &tiling_data, gert::TilingContext *context, int32_t tilingCaseId) {");
  } else {
    tiling_func_.AddLine("bool DoOpTiling(" + config_.tiling_data_type_name + " &tiling_data, int32_t tilingCaseId) {");
  }
  GenImplPtr();
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("  return tilingCaseImplPtr->DoTiling(tiling_data, context);");
  } else {
    tiling_func_.AddLine("  return tilingCaseImplPtr->DoTiling(tiling_data);");
  }
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("\n");
}

void TilingCodeGenImpl::GenEntranceFunc() {
  tiling_func_.AddLine("  OP_LOGD(OP_NAME, \"Calculate the tiling data for tilingCaseId %d.\", tilingCaseId);");
  if (config_.with_tiling_ctx) {
    if (config_.gen_extra_infos) {
      tiling_func_.AddLine("  if (CheckandSetInput(tiling_data, context, tilingCaseId)) {");
      tiling_func_.AddLine("    ret = DoOpTiling(obj, tiling_data, context, tilingCaseId);");
      tiling_func_.AddLine("  }");
    } else {
      tiling_func_.AddLine("  ret = DoOpTiling(obj, tiling_data, context, tilingCaseId);");
    }
  } else {
    tiling_func_.AddLine("  ret = DoOpTiling(obj, tiling_data, tilingCaseId);");
  }
  tiling_func_.AddLine("  tiling_data.set_tiling_key(tilingCaseId);");
  tiling_func_.AddLine("  OP_LOGD(OP_NAME, \"Finish calculating the tiling data for tilingCaseId %d.\", tilingCaseId);");
}

void TilingCodeGenImpl::GenEntrance() {
  if (config_.with_tiling_ctx) {
    tiling_func_.AddLine("bool GetTiling(" + config_.tiling_data_type_name +
                         " &tiling_data, gert::TilingContext *context, int32_t tilingCaseId) {");
  } else {
    tiling_func_.AddLine("bool GetTiling(" + config_.tiling_data_type_name + " &tiling_data, int32_t tilingCaseId) {");
  }
  auto duration_code = DurationGuardGenCode(TilingFuncDurationType::TILING_FUNC_DURATION_TOTAL);
  if (!duration_code.empty()) {
    tiling_func_.AddLine(std::string("  ") + duration_code);
  }
  tiling_func_.AddLine("  OP_LOGI(OP_NAME, \"Start calculate tiling.\");");
  tiling_func_.AddLine("  bool ret = false;");
  GenEntranceFunc();
  tiling_func_.AddLine("  if (ret != true) {");
  tiling_func_.AddLine("    OP_LOGE(OP_NAME, \"Failed to execute tiling func.\");");
  tiling_func_.AddLine("    return ret;");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  if (!Summary(tiling_data)) {");
  tiling_func_.AddLine("    OP_LOGE(OP_NAME, \"Generate summary failed.\");");
  tiling_func_.AddLine("    return false;");
  tiling_func_.AddLine("  }");
  if (config_.with_tiling_ctx && config_.gen_extra_infos) {
    tiling_func_.AddLine("  uint32_t cur_tiling_key = tiling_data.get_tiling_key();");
    tiling_func_.AddLine("  SetAxisSize(cur_tiling_key, tiling_data, context);");
    tiling_func_.AddLine("  switch(cur_tiling_key) {");
    for (const auto &model_info : tiling_model_info_) {
      auto tiling_id_str = std::to_string(model_info.tiling_case_id);
      tiling_func_.AddLine(std::string("    case ") + tiling_id_str + std::string("u:"));
      tiling_func_.AddLine("      AssignAttAndOutputSize" + tiling_id_str + "(tiling_data, context);");
      tiling_func_.AddLine("      break;");
    }
    tiling_func_.AddLine("    default:");
    tiling_func_.AddLine("      OP_LOGE(OP_NAME, \"Invalid tiling case id.\");");
    tiling_func_.AddLine("      return false;");
    tiling_func_.AddLine("  }");
  }
  tiling_func_.AddLine("  OP_LOGI(OP_NAME, \"End calculate tiling.\");");
  tiling_func_.AddLine("  return ret;");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("");
}

Status TilingCodeGenImpl::GetRelatedHardware(std::map<std::string, std::string> &hardware_info) {
  std::string cur_code;
  for (const auto &model_info : tiling_model_info_) {
    ArgsManager args_manager(model_info);
    const auto status = args_manager.Process(false);
    if (!status) {
      ATTLOGE(FAILED, "Args manager process failed.");
      return FAILED;
    }
    auto scope_names = GetHardwareNames(args_manager.GetTotalHardwareCons());
    for (const auto &scope : scope_names) {
      if (hardware_info.find(scope) != hardware_info.end()) {
        continue;
      }
      auto iter = core_memsize_map.find(scope);
      if (iter != core_memsize_map.end()) {
        cur_code.clear();
        cur_code += "  uint64_t " + scope + ";\n";
        cur_code +=
            "  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::" + iter->second + ", " + scope + ");";
        hardware_info[scope] = cur_code;
      }
    }
  }
  return SUCCESS;
}

Status TilingCodeGenImpl::GenCheckPlatform() {
  tiling_func_.AddLine("bool CheckPlatformInfo(gert::TilingContext *context) {");
  tiling_func_.AddLine("  auto platformInfoPtr = context->GetPlatformInfo();");
  tiling_func_.AddLine("  if (platformInfoPtr == nullptr) {");
  tiling_func_.AddLine("    OP_LOGE(OP_NAME, \"Pointer platformInfoPtr is null.\");");
  tiling_func_.AddLine("    return false;");
  tiling_func_.AddLine("  }");

  tiling_func_.AddLine("  auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);");
  tiling_func_.AddLine("  auto aivNum = ascendcPlatform.GetCoreNumAiv();");
  tiling_func_.AddLine("  auto aicNum = ascendcPlatform.GetCoreNumAic();");

  std::string check_cond = "(aivNum == 0) || (aicNum == 0)";
  std::map<std::string, std::string> hardware_info;
  if (GetRelatedHardware(hardware_info) != SUCCESS) {
    ATTLOGE(FAILED, "Get related hardware failed.");
    return FAILED;
  }

  for (const auto &pair : hardware_info) {
    check_cond += " || (" + pair.first + " == 0)";
    tiling_func_.AddLine(pair.second);
  }

  tiling_func_.AddLine("  if (" + check_cond + ") {");
  tiling_func_.AddLine("    OP_LOGE(OP_NAME, \"Get incorrect platform value.\");");
  tiling_func_.AddLine("    return false;");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  return true;");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("");
  return SUCCESS;
}

Status TilingCodeGenImpl::GenCtxPreTiling() {
  tiling_func_.AddLine("bool PreTiling(" + config_.tiling_data_type_name +
                       " &tiling_data, gert::TilingContext *context) {");
  tiling_func_.AddLine("  if (!CheckPlatformInfo(context)) {");
  tiling_func_.AddLine("    OP_LOGE(OP_NAME, \"CheckPlatformInfo failed.\");");
  tiling_func_.AddLine("    return false;");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  OP_LOGD(OP_NAME, \"PlatformInfo is valid.\");");
  tiling_func_.AddLine("  auto platformInfoPtr = context->GetPlatformInfo();");
  tiling_func_.AddLine("  auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);");
  tiling_func_.AddLine("  tiling_data.set_block_dim(ascendcPlatform.GetCoreNumAiv());");
  tiling_func_.AddLine("  OP_LOGD(OP_NAME, \"Set block dim to %d.\", tiling_data.get_block_dim());");

  std::map<std::string, std::string> hardware_info;
  if (GetRelatedHardware(hardware_info) != SUCCESS) {
    ATTLOGE(FAILED, "Get related hardware failed.");
    return FAILED;
  }
  for (const auto &pair : hardware_info) {
    tiling_func_.AddLine(pair.second);
    tiling_func_.AddLine("  tiling_data.set_" + pair.first + "(" + pair.first + ");");
    tiling_func_.AddLine("  OP_LOGD(OP_NAME, \"Set " + pair.first + " to %d.\", tiling_data.get_" + pair.first + "());");
  }

  tiling_func_.AddLine("  return true;");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("");
  return SUCCESS;
}
void TilingCodeGenImpl::GenPostTiling() {
  tiling_func_.AddLine("bool PostTiling(" + config_.tiling_data_type_name +
                       " &tiling_data, gert::TilingContext *context) {");
  tiling_func_.AddLine("// 用户可以自定义函数以修改tiling_data数据与回填的tiling数据");

  tiling_func_.AddLine("  int64_t workspaceSize = tiling_data.get_workspaceSize();");
  tiling_func_.AddLine("  int64_t RESERVED_WORKSPACE_SIZE_910B = 16 * 1024 * 1024;");
  tiling_func_.AddLine("  context->SetTilingKey(tiling_data.get_tiling_key());");

  tiling_func_.AddLine(
      "  tiling_data.SaveToBuffer(context->GetRawTilingData()->GetData(), "
      "context->GetRawTilingData()->GetCapacity());");
  tiling_func_.AddLine("  context->GetRawTilingData()->SetDataSize(tiling_data.GetDataSize());");
  tiling_func_.AddLine("  size_t* currentWorkSpace = context->GetWorkspaceSizes(1);");
  tiling_func_.AddLine("  size_t sysWorkspaceSize = RESERVED_WORKSPACE_SIZE_910B;");
  tiling_func_.AddLine("  currentWorkSpace[0] = workspaceSize + sysWorkspaceSize;");
  tiling_func_.AddLine("  return true;");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("");
}

void TilingCodeGenImpl::GenParseInfo() {
  tiling_func_.AddLine("static ge::graphStatus TilingPrepare4" + op_name_ + "(gert::TilingParseContext*) {");
  tiling_func_.AddLine("  return ge::GRAPH_SUCCESS;");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("struct " + op_name_ + "CompileInfo {};");
  tiling_func_.AddLine("");
}

void TilingCodeGenImpl::GenCtxTiling() {
  tiling_func_.AddLine("ge::graphStatus GetCtxTiling(gert::TilingContext *context) {");
  tiling_func_.AddLine("  " + config_.tiling_data_type_name + " tiling_data;");
  tiling_func_.AddLine("  OP_LOGI(OP_NAME, \"Start context tiling.\");");
  tiling_func_.AddLine("  OP_LOGI(OP_NAME, \"Filing the context in the tiling data.\");");
  tiling_func_.AddLine("  if (PreTiling(tiling_data, context) != true) {");
  tiling_func_.AddLine("    OP_LOGE(OP_NAME, \"PreTiling Failed.\");");
  tiling_func_.AddLine("    return ge::GRAPH_FAILED;");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  OP_LOGI(OP_NAME, \"Calculating the tiling data.\");");
  tiling_func_.AddLine("  if (GetTiling(tiling_data, context) != true) {");
  tiling_func_.AddLine("    OP_LOGE(OP_NAME, \"GetTiling Failed.\");");
  tiling_func_.AddLine("    return ge::GRAPH_FAILED;");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  OP_LOGI(OP_NAME, \"Filing the calculated tiling data in the context.\");");
  tiling_func_.AddLine("  if (PostTiling(tiling_data, context) != true) {");
  tiling_func_.AddLine("    OP_LOGE(OP_NAME, \"PostTiling Failed.\");");
  tiling_func_.AddLine("    return ge::GRAPH_FAILED;");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  OP_LOGI(OP_NAME, \"End context tiling.\");");
  tiling_func_.AddLine("  return ge::GRAPH_SUCCESS;");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("");
}
}  // namespace att

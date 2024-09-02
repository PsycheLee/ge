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
#include "base_types_printer.h"
#include "solver_pass_manager.h"
#include "base/att_const_values.h"
#include "generator_utils/tilingdata_gen_utils.h"

namespace att {
TilingCodeGenImpl::TilingCodeGenImpl(const TilingCodeGenConfig &config) : config_(config) {
  if (config_.gen_extra_infos) {
    extra_info_config_.tiling_data_type_name = config_.tiling_data_type_name;
    extra_info_config_.do_axes_calc = true;
    extra_info_config_.do_buf_use_calc = true;
    extra_info_config_.do_input_args_proc = true;
    extra_info_config_.do_api_tiling = true;
  }
}

void TilingCodeGenImpl::GenConfig() {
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
  tiling_func_.AddLine("static const uint64_t cfg_iterations = 3;");
  tiling_func_.AddLine("static const bool cfg_get_log = false;");
  tiling_func_.AddLine("static const bool cfg_simple_ver = false;");
  tiling_func_.AddLine("static const double cfg_momentum_factor = 0.9;");
  tiling_func_.AddLine("}");
}

Status TilingCodeGenImpl::GenExtraInfoImpl(const TilingModelInfo &tiling_model_info) {
  if (!(config_.gen_extra_infos)) {
    return SUCCESS;
  }
  ExtraInfoGenerator extra_info_generator(extra_info_config_);
  for (const auto &model_info : tiling_model_info) {
    ArgsManager args_manager(model_info);
    const auto status = args_manager.Process(false);
    if (!status) {
      ATTLOGE(FAILED, "Args manager process failed.");
      return FAILED;
    }
    if (config_.gen_extra_infos) {
      std::map<std::string, std::string> tiling_name_to_impl;
      if (extra_info_generator.GetExtraTilingFuncDef(model_info, args_manager,
                                                      tiling_name_to_impl) != SUCCESS) {
        ATTLOGE(FAILED, "Generate extra tiling func failed.");
        return FAILED;
      }
      for (auto tiling_name : tiling_name_to_impl) {
        tiling_func_.AddLine(tiling_name.second);
      }
    }
  }
  return SUCCESS;
}

Status TilingCodeGenImpl::GenTiling(const TilingModelInfo &tiling_model_info,
                                    std::map<std::string, std::string> &tiling_res) {
  auto status = SUCCESS;
  if (config_.gen_tiling_data) {
    std::string tiling_data_def;
    status = GenTilingData(tiling_model_info, tiling_data_def);
    tiling_res[config_.tiling_data_type_name] = tiling_data_def;
    if (status != SUCCESS) {
      ATTLOGE(status,"Generate tiling data failed.");
      return status;
    }
    // 如果是自己生成的tilingdata定义，需要在实现里面include 该头文件
    tiling_func_.AddLine("#include \"tiling_data.h\"");
  }
  tiling_func_.AddLine("#include <memory>");
  tiling_func_.AddLine("#include <cmath>");
  tiling_func_.AddLine("#include <cstdlib>");
  tiling_func_.AddLine("#include <memory.h>");
  tiling_func_.AddLine("#include <iostream>");
  tiling_func_.AddLine("#include <algorithm>");
  tiling_func_.AddLine("#ifdef OPEN_TILING_CTX");
  tiling_func_.AddLine("#include \"exe_graph/runtime/tiling_context.h\"");
  tiling_func_.AddLine("#endif");
  tiling_func_.AddLine("#ifdef DEBUG");
  tiling_func_.AddLine("#define ATT_LOG(log)");
  tiling_func_.AddLine("  do {");
  tiling_func_.AddLine("    std::cout << \"[ERROR]\" << log << std::endl;");
  tiling_func_.AddLine("  } while (0)");
  tiling_func_.AddLine("#else");
  tiling_func_.AddLine("#define ATT_LOG(log)");
  tiling_func_.AddLine("#endif");
  GenConfig();
  GenCommonSolver(tiling_model_info);
  tiling_func_.AddLine("namespace optiling {");
  tiling_func_.AddLine("using namespace std;");
  GenCommonCode();
  for (const auto &model_info : tiling_model_info) {
    status = GenTilingSolver(model_info);
    if (status != SUCCESS) {
      ATTLOGE(status, "Generate solver code failed.");
      return status;
    }
  }
  (void)GenExtraInfoImpl(tiling_model_info);
  GenCalTiling(tiling_model_info);
  GenTryTiling(tiling_model_info);
  GenEntrance(tiling_model_info);
  tiling_func_.AddLine("} // namespace optiling");
  tiling_res[kTilingFuncIdentify] = tiling_func_.GetOutputStr();
  return SUCCESS;
}

// -----------------------以下函数生成tilingdata------------------------

inline std::vector<std::string> GetVarsNames(const std::vector<Expr> &vars)
{
  std::vector<std::string> var_names;
  for (const auto &var : vars) {
    var_names.emplace_back(var->Str());
  }
  return var_names;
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
    const_var_names.emplace_back(const_var.first->Str());
  }
  return const_var_names;
}

void TilingCodeGenImpl::GenTilingDataHead() {
  tiling_data_.AddLine("#ifndef ATT_TILING_DATA_H_");
  tiling_data_.AddLine("#define ATT_TILING_DATA_H_");
  tiling_data_.AddLine("#include <stdint.h>");
  tiling_data_.AddLine("#include \"register/tilingdata_base.h\"");
  tiling_data_.AddLine("#include \"tiling/tiling_api.h\"");
  tiling_data_.AddLine("namespace optiling {");
}

void TilingCodeGenImpl::GenTilingDataTail() {
  tiling_data_.AddLine("bool GetTiling(" + config_.tiling_data_type_name +
                       " &tiling_data, int32_t tilingCaseId = -1);");
  tiling_data_.AddLine("} // namespace optiling");
  tiling_data_.AddLine("#endif");
}

Status GenBaseTilingData(const std::vector<ModelInfo> &model_info_list,
  std::map<std::string, std::string> &type_name_to_definition) {
  std::set<std::string> tiling_data_vars;
  std::set<std::string> input_vars_set;
  std::set<std::string> searchable_vars_set;
  std::set<std::string> const_vars_set;
  std::set<std::string> hardware_vars_set;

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
    // const vars 如果没有出现在searchable vars中，那么归为InputParams。否则归为baseParams
    auto const_vars = GetConstVarNames(args_manager.GetConstVars());
    const_vars_set.insert(const_vars.begin(), const_vars.end());
    auto search_vars = GetVarsNames(args_manager.GetSearchableVars());
    searchable_vars_set.insert(search_vars.begin(), search_vars.end());
  }
  for (auto &const_var : const_vars_set) {
    if (hardware_vars_set.count(const_var) == 0u) {
      input_vars_set.insert(const_var);
    }
  }
  CodePrinter dumper;
  TilingDataGenUtils::WriteTilingDataElement(dumper, tiling_data_vars, input_vars_set);
  type_name_to_definition["InputParams"] += dumper.GetOutputStr();
  dumper.Reset();
  TilingDataGenUtils::WriteTilingDataElement(dumper, tiling_data_vars, hardware_vars_set);
  type_name_to_definition["HardWareParams"] += dumper.GetOutputStr();
  dumper.Reset();
  TilingDataGenUtils::WriteTilingDataElement(dumper, tiling_data_vars, searchable_vars_set);
  type_name_to_definition["BaseParams"] += dumper.GetOutputStr();
  return SUCCESS;
}

inline std::string DumpTilingData(const std::map<std::string, std::string> &tiling_data_elements) {
  std::string tiling_data_def;
  for (auto &tiling : tiling_data_elements) {
    tiling_data_def += "  // definitions of " + tiling.first + "\n";
    tiling_data_def += tiling.second + "\n";
  }
  return tiling_data_def;
} 

Status TilingCodeGenImpl::GenTilingData(const TilingModelInfo &tiling_model_info,
                                        std::string &tiling_data_definition) {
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
    ExtraInfoGenerator extra_info_generator(extra_info_config_);
    auto extra_tiling_data_ret = extra_info_generator.GetExtraTilingDataDef(tiling_model_info, extra_tiling_data);
    if (extra_tiling_data_ret != SUCCESS) {
      ATTLOGE(FAILED, "Generate extra tiling data failed.");
      return FAILED;
    }
  }
  tiling_data_def += DumpTilingData(extra_tiling_data);
  //增加一个tiling_key的param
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
  tiling_func_.AddLine("#ifdef OPEN_TILING_CTX\n");
  tiling_func_.AddLine("  virtual bool DoTiling(double &obj, " +
                       config_.tiling_data_type_name + " &tiling_data, gert::TilingContext *context) = 0;");
  tiling_func_.AddLine("#else");
  tiling_func_.AddLine("  virtual bool DoTiling(double &obj, " + config_.tiling_data_type_name +
                       " &tiling_data) = 0;");
  tiling_func_.AddLine("#endif");
  tiling_func_.AddLine("};");
  tiling_func_.AddLine("using TilingCaseImplPtr = std::shared_ptr<TilingCaseImpl>;");
}

void TilingCodeGenImpl::GenEntranceHead() {
  tiling_func_.AddLine("#ifdef OPEN_TILING_CTX");
  tiling_func_.AddLine("bool GetTiling(" + config_.tiling_data_type_name +
                       " &tiling_data, gert::TilingContext *context, int32_t tilingCaseId)");
  tiling_func_.AddLine("#else");
  tiling_func_.AddLine("bool GetTiling(" + config_.tiling_data_type_name +
                       " &tiling_data, int32_t tilingCaseId)");
  tiling_func_.AddLine("#endif");
  tiling_func_.AddLine("{");
  tiling_func_.AddLine("  bool ret;");
  tiling_func_.AddLine("  double obj = -1;");
  tiling_func_.AddLine("  switch(tilingCaseId) {");
}

void TilingCodeGenImpl::GenEntranceTail() {
  tiling_func_.AddLine("    default:");
  tiling_func_.AddLine("      return false;");

  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("#endif");
  tiling_func_.AddLine("  return true;");

  tiling_func_.AddLine("}");
}

inline void GenDefaultBranchAndCheckInner(CodePrinter &code_printer) {
  code_printer.AddLine("    default:");
  code_printer.AddLine("      return false;");
  code_printer.AddLine("  }");
  code_printer.AddLine("  if (tilingCaseImplPtr == nullptr) {");
  code_printer.AddLine("    return false;");
  code_printer.AddLine("  }");
}

void TilingCodeGenImpl::GenCalTiling(const TilingModelInfo &tiling_model_info) {
  tiling_func_.AddLine("#ifdef OPEN_TILING_CTX");
  tiling_func_.AddLine("bool CalTiling(double &obj, " + config_.tiling_data_type_name +
                       " &tiling_data, gert::TilingContext *context, int32_t tilingCaseId) {");
  tiling_func_.AddLine("  TilingCaseImplPtr tilingCaseImplPtr;");
  tiling_func_.AddLine("  switch (tilingCaseId) {");
  for (const auto &model_info : tiling_model_info) {
    ArgsManager args_manager(model_info);
    auto tiling_id_str = std::to_string(args_manager.GetTilingCaseId());
    tiling_func_.AddLine(std::string("    case ") + tiling_id_str + std::string("u:"));
    if (config_.gen_extra_infos) {
      tiling_func_.AddLine("      if (TilingVarsValidCheck" + tiling_id_str + "(tiling_data, context) != true) {");
      tiling_func_.AddLine("        return false;");
      tiling_func_.AddLine("      }");
    }
    tiling_func_.AddLine("      tilingCaseImplPtr = std::make_shared<TilingCase" +
      tiling_id_str + "Impl>();");
    tiling_func_.AddLine("      break;");
  }
  GenDefaultBranchAndCheckInner(tiling_func_);
  tiling_func_.AddLine("  return tilingCaseImplPtr->DoTiling(obj, tiling_data, context);");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("#endif");
  tiling_func_.AddLine("\n");

  tiling_func_.AddLine("bool CalTiling(double &obj, " + config_.tiling_data_type_name +
                       " &tiling_data, int32_t tilingCaseId) {");
  tiling_func_.AddLine("  TilingCaseImplPtr tilingCaseImplPtr;");
  tiling_func_.AddLine("  switch (tilingCaseId) {");
  for (const auto &model_info : tiling_model_info) {
    ArgsManager args_manager(model_info);
    auto tiling_id_str = std::to_string(args_manager.GetTilingCaseId());
    tiling_func_.AddLine(std::string("    case ") + tiling_id_str + std::string("u:"));
    if (config_.gen_extra_infos) {
      tiling_func_.AddLine("      if (TilingVarsValidCheck" + tiling_id_str + "(tiling_data) != true) {");
      tiling_func_.AddLine("        return false;");
      tiling_func_.AddLine("      }");
    }
    tiling_func_.AddLine("      tilingCaseImplPtr = std::make_shared<TilingCase" +
      tiling_id_str + "Impl>();");
    tiling_func_.AddLine("      break;");
  }
  GenDefaultBranchAndCheckInner(tiling_func_);
  tiling_func_.AddLine("  return tilingCaseImplPtr->DoTiling(obj, tiling_data);");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("\n");
}

void TilingCodeGenImpl::GenTryTiling(const TilingModelInfo &tiling_model_info) {
  tiling_func_.AddLine("#ifdef OPEN_TILING_CTX");
  tiling_func_.AddLine("bool TryTiling(double &obj, " + config_.tiling_data_type_name +
                       " &tiling_data, gert::TilingContext *context, uint32_t tilingCaseId)");
  tiling_func_.AddLine("#else");
  tiling_func_.AddLine("bool TryTiling(double &obj, " + config_.tiling_data_type_name +
                       " &tiling_data, uint32_t tilingCaseId)");
  tiling_func_.AddLine("#endif");
  tiling_func_.AddLine("{");
  tiling_func_.AddLine("  bool ret{false};");
  tiling_func_.AddLine("  double cur_obj;");
  tiling_func_.AddLine("  " + config_.tiling_data_type_name + " tmp_tiling = tiling_data;");
  tiling_func_.AddLine("#ifdef OPEN_TILING_CTX");
  tiling_func_.AddLine("  ret = CalTiling(cur_obj, tmp_tiling, context, tilingCaseId);");
  tiling_func_.AddLine("#else");
  tiling_func_.AddLine("  ret = CalTiling(cur_obj, tmp_tiling, tilingCaseId);");
  tiling_func_.AddLine("#endif");
  tiling_func_.AddLine("  if (ret == true && (obj < 0 || cur_obj < obj)) {");
  tiling_func_.AddLine("    tiling_data = tmp_tiling;");
  tiling_func_.AddLine("    obj = cur_obj;");
  tiling_func_.AddLine("    tiling_data.set_tiling_key(tilingCaseId);");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  return ret;");
  tiling_func_.AddLine("}");
  tiling_func_.AddLine("\n");
}

void TilingCodeGenImpl::GenEntrance(const TilingModelInfo &tiling_model_info) {
  GenEntranceHead();
  for (const auto &model_info : tiling_model_info) {
    ArgsManager args_manager(model_info);
    auto tiling_id_str = std::to_string(args_manager.GetTilingCaseId());
    tiling_func_.AddLine("    case " + tiling_id_str + ":");
  }
  tiling_func_.AddLine("#ifdef OPEN_TILING_CTX");
  tiling_func_.AddLine("      ret = CalTiling(obj, tiling_data, context, tilingCaseId);");
  tiling_func_.AddLine("#else");
  tiling_func_.AddLine("      ret = CalTiling(obj, tiling_data, tilingCaseId);");
  tiling_func_.AddLine("#endif");
  tiling_func_.AddLine("      tiling_data.set_tiling_key(tilingCaseId);");
  tiling_func_.AddLine("      break;");
  tiling_func_.AddLine("    default:");
  tiling_func_.AddLine("    ret = true;");
  tiling_func_.AddLine("#ifdef OPEN_TILING_CTX");
  for (const auto &model_info : tiling_model_info) {
    ArgsManager args_manager(model_info);
    auto tiling_id_str = std::to_string(args_manager.GetTilingCaseId());
    tiling_func_.AddLine("      ret = TryTiling(obj, tiling_data, context, " + tiling_id_str + ") || ret;");
  }
  tiling_func_.AddLine("#else");
  for (const auto &model_info : tiling_model_info) {
    ArgsManager args_manager(model_info);
    auto tiling_id_str = std::to_string(args_manager.GetTilingCaseId());
    tiling_func_.AddLine("      ret = TryTiling(obj, tiling_data, " + tiling_id_str + ") || ret;");
  }
  tiling_func_.AddLine("#endif");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  if (ret != true) {");
  tiling_func_.AddLine("    return ret;");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("#ifdef OPEN_TILING_CTX");
  tiling_func_.AddLine("  switch(tilingCaseId) {");
  if (config_.gen_extra_infos) {
    for (const auto &model_info : tiling_model_info) {
      auto tiling_id_str = std::to_string(model_info.tiling_case_id);
      tiling_func_.AddLine(std::string("    case ") + tiling_id_str + std::string("u:"));
      tiling_func_.AddLine("      AssignAttAndOutputSize" + tiling_id_str + "(tiling_data, context);");
      tiling_func_.AddLine("      break;");
    }
  }
  GenEntranceTail();
}
}  // namespace att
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

#include "extra_info_gen/extra_info_generator.h"
#include <set>
#include "code_printer.h"
#include "generator_utils/tilingdata_gen_utils.h"
#ifdef TILING_DATA_GEN
#include "gen_model_info/tiling_data_gen/tiling_data_manager.h"
#endif
#ifdef API_TILING_GEN
#include "gen_model_info/api_tiling_gen/gen_api_tiling.h"
#endif

namespace att {
// ------------------------------以下为tilingfunc实现------------------------------
// 返回值 std::map<std::string, std::string> 调用实现 -- 函数；函数返回值bool

void WritePlatformFunc(CodePrinter &printer) {
  printer.AddLine("  auto platformInfoPtr = context->GetPlatformInfo();");
  printer.AddLine("  if (platformInfoPtr == nullptr) {");
  printer.AddLine("    ATT_LOG(\"platformInfoPtr is nullptr!\");");
  printer.AddLine("    return false;");
  printer.AddLine("  }");
  printer.AddLine("  auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);");
  printer.AddLine("  auto aivNum = ascendcPlatform.GetCoreNumAiv();");
  printer.AddLine("  auto aicNum = ascendcPlatform.GetCoreNumAic();");
  printer.AddLine("  auto ubSize;");
  printer.AddLine("  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);");
  printer.AddLine("  auto l1Size;");
  printer.AddLine("  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);");
  printer.AddLine("  auto l0cSize;");
  printer.AddLine("  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize);");
  printer.AddLine("  if ((aivNum == 0) || (aicNum == 0) || (ubSize == 0) || (l1Size == 0) || (l0cSize == 0)) {");
  printer.AddLine("    ATT_LOG(\"platform info get failed!\");");
  printer.AddLine("    return false;");
  printer.AddLine("  }");
  printer.AddLine("  auto attrs = context->GetAttrs();");
  printer.AddLine("  if (attrs == nullptr) {");
  printer.AddLine("    ATT_LOG(\"attrs is nullptr!\");");
  printer.AddLine("    return false;");
  printer.AddLine("  }");
}

inline std::vector<std::string> GetVarsValidCond(
    const std::vector<std::pair<Expr, std::pair<int64_t, int64_t>>> &vars_range) {
  std::vector<std::string> var_cond;
  for (const auto &var : vars_range) {
    if ((var.second.first != -1) && (var.second.first <= var.second.second)) {
      auto var_name = "tiling_data.get_" + var.first->Str() + "()";
      auto valid_cond = "(" + var_name + " < " + std::to_string(var.second.first) + ") || (" + var_name + " > " +
                        std::to_string(var.second.second) + ")";
      var_cond.emplace_back(valid_cond);
    }
  }
  return var_cond;
}

void ExtraInfoGenerator::WriteCheckFunc(const ArgsManager &args_manager,
                                        std::pair<std::string, std::string> &func_call_to_def) {
  // 获取输入数据有效值
  CodePrinter printer;
  auto input_vars_cond = GetVarsValidCond(args_manager.GetInputVarsRange());
  uint32_t tiling_id = args_manager.GetTilingCaseId();
  auto optional_atts = args_manager.GetOptionalAtts();

  if (config_.with_tiling_ctx) {
    printer.AddLine("bool TilingVarsValidCheck" + std::to_string(tiling_id) + "(" + config_.tiling_data_type_name +
                    " &tiling_data, gert::TilingContext *context)");
  } else {
    printer.AddLine("bool TilingVarsValidCheck" + std::to_string(tiling_id) + "(" + config_.tiling_data_type_name +
                    " &tiling_data)");
  }
  printer.AddLine("{");
  if (config_.with_tiling_ctx) {
    WritePlatformFunc(printer);
    for (const auto &optional_att : optional_atts) {
      auto var_name = optional_att.second.optional_name + "_ptr";
      printer.AddLine("  auto " + var_name + " = attrs->GetAttrPointer<" + optional_att.second.data_type + ">(" +
                      std::to_string(optional_att.first) + "U);");
      printer.AddLine("  if (" + var_name + " == nullptr) {");
      printer.AddLine("    ATT_LOG(\"" + var_name + " is nullptr!\");");
      printer.AddLine("    return false;");
      printer.AddLine("  }");
      printer.AddLine("  " + optional_att.second.data_type + " " + optional_att.second.optional_name +
                      " = *" + var_name + ";");
      auto valid_cond = "(" + optional_att.second.optional_name + " < " + optional_att.second.min_value + ") || (" +
                        optional_att.second.optional_name + " > " + optional_att.second.max_value + ")";
      printer.AddLine("  if (" + valid_cond + ") {");
      printer.AddLine("    ATT_LOG(\"" + valid_cond + ", invalid optional att!\");");
      printer.AddLine("    return false;");
      printer.AddLine("  }");
    }
  }
  for (const auto &var_cond : input_vars_cond) {
    printer.AddLine("  if (" + var_cond + ") {");
    printer.AddLine("    ATT_LOG(\"" + var_cond + ", invalid input var!\");");
    printer.AddLine("    return false;");
    printer.AddLine("  }");
  }
  printer.AddLine("  return true;");
  printer.AddLine("}");
  CodePrinter func_caller;
  if (config_.with_tiling_ctx) {
    func_caller.AddLine("  TilingVarsValidCheck" + std::to_string(tiling_id) + "(tiling_data, context);");
  } else {
    func_caller.AddLine("  TilingVarsValidCheck" + std::to_string(tiling_id) + "(tiling_data)");
  }
  func_call_to_def = std::make_pair(func_caller.GetOutputStr(), printer.GetOutputStr());
}

void ExtraInfoGenerator::WriteAssignAttAndOutputSize(const ModelInfo &model_info,
                                                     std::pair<std::string, std::string> &func_call_to_def) {
  CodePrinter printer;
  // 获取输入数据有效值
  uint32_t tiling_id = model_info.tiling_case_id;
  auto optional_atts = model_info.graph_input_infos.optional_atts;

  if (config_.with_tiling_ctx) {
    printer.AddLine("void AssignAttAndOutputSize" + std::to_string(tiling_id) + "(" + config_.tiling_data_type_name +
                    " &tiling_data, gert::TilingContext *context)");
    printer.AddLine("{");
    printer.AddLine("  auto attrs = context->GetAttrs();");
    for (const auto &optional_att : optional_atts) {
      auto var_name = optional_att.second.optional_name + "_ptr";
      printer.AddLine("  auto " + var_name + " = attrs->GetAttrPointer<" + optional_att.second.data_type + ">(" +
                      std::to_string(optional_att.first) + "U);");
      printer.AddLine("  " + optional_att.second.data_type + " " + optional_att.second.optional_name +
                      " = *" + var_name + ";");
      printer.AddLine("  tiling_data.set_" + optional_att.second.optional_name + 
                      "(" + optional_att.second.optional_name + ");");
    }
    for (uint32_t output_index = 0U; output_index < model_info.output_size; output_index++) {
      printer.AddLine("  tiling_data.set_" + std::string("output") + std::to_string(output_index) +
                      "_total_size(context->GetOutputShape(" + std::to_string(output_index) +
                      ")->GetStorageShape().GetShapeSize());");
      printer.AddLine("  tiling_data.set_" + std::string("output") + std::to_string(output_index) +
                      "_single_core_size(context->GetOutputShape(" + std::to_string(output_index) +
                      ")->GetStorageShape().GetShapeSize() / tiling_data.CORENUM);");
    }
    printer.AddLine("}");
  }
  CodePrinter func_caller;
  if (config_.with_tiling_ctx) {
    func_caller.AddLine("  AssignAttAndOutputSize" + std::to_string(tiling_id) + "(tiling_data, context);");
  }
  func_call_to_def = std::make_pair(func_caller.GetOutputStr(), printer.GetOutputStr());
}

//  --------------------------------以下为tilingdata定义---------------------------
//  返回值std::string tilingdata定义

std::string WriteOptionalAtt(std::set<std::string> &tiling_data_vars, const std::map<uint32_t, Optional> &optionals) {
  CodePrinter printer;
  for (const auto &optional : optionals) {
    const std::string var_name = optional.second.optional_name.empty()
                                     ? std::string("optional_att") + std::to_string(optional.first)
                                     : optional.second.optional_name;
    const auto iter = tiling_data_vars.find(var_name);
    if (iter == tiling_data_vars.end()) {
      TilingDataGenUtils::AddElementDefinition(printer, optional.second.data_type, var_name);
      tiling_data_vars.insert(var_name);
    }
  }
  return printer.GetOutputStr();
}

#ifdef TILING_DATA_GEN
std::string WriteCoreParamData(const ModelInfo &model_info, std::set<std::string> &tiling_data_vars) {
  CodePrinter printer;
  const auto &tiling_datas = TilingDataManager::Instance().GetTilingDataWithAnnotation(model_info.tiling_case_id);
  for (const auto &tiling_data_name : tiling_datas) {
    printer.AddLine(tiling_data_name.second);
    std::vector<std::string> tiling_data_name_vec{tiling_data_name.first};
    TilingDataGenUtils::WriteTilingDataElement(printer, tiling_data_vars, tiling_data_name_vec);
    ATTLOGD("Write tiling data: name[%s]", tiling_data_name.first.c_str());
  }
  return printer.GetOutputStr();
}
#endif

void GenTensorParam(CodePrinter &printer, const ModelInfo &model_info, std::set<std::string> &tiling_data_vars) {
  std::vector<std::string> tensors_name;
  for (const auto &tensor : model_info.tensor_exprs) {
    tensors_name.emplace_back(tensor.first);
  }
  TilingDataGenUtils::WriteTilingDataElement(printer, tiling_data_vars, tensors_name);
}

void GenContainerParam(CodePrinter &printer, const ModelInfo &model_info, std::set<std::string> &tiling_data_vars) {
  std::vector<std::string> containers_name;
  for (const auto &container : model_info.container_exprs) {
    containers_name.emplace_back(container.first);
  }
  TilingDataGenUtils::WriteTilingDataElement(printer, tiling_data_vars, containers_name);
}

std::string GenOptionParam(const ModelInfo &model_info, std::set<std::string> &tiling_data_vars) {
  CodePrinter printer;
  GenContainerParam(printer, model_info, tiling_data_vars);
  GenTensorParam(printer, model_info, tiling_data_vars);
  return printer.GetOutputStr();
}

std::string GenGMSizeParam(const ModelInfo &model_info, std::set<std::string> &tiling_data_vars) {
  std::vector<std::string> gm_size_tiling_data;
  gm_size_tiling_data.emplace_back("gm_size");
  for (uint32_t output_index = 0; output_index < model_info.output_size; output_index++) {
    std::string output_total_size_name = std::string("output") + std::to_string(output_index) + "_total_size";
    std::string output_single_core_size_name =
        std::string("output") + std::to_string(output_index) + "_single_core_size";
    gm_size_tiling_data.emplace_back(output_total_size_name);
    gm_size_tiling_data.emplace_back(output_single_core_size_name);
  }
  CodePrinter dumper;
  TilingDataGenUtils::WriteTilingDataElement(dumper, tiling_data_vars, gm_size_tiling_data);
  return dumper.GetOutputStr();
}

#ifdef API_TILING_GEN
std::string GenApiTilingParam(const uint32_t tiling_case_id, std::set<std::string> &tiling_data_vars) {
  auto api_tiling_data = ApiTilingMgr::Instance().GetApiTilingDataType(tiling_case_id);
  return TilingDataGenUtils::WriteTilingDataElement(tiling_data_vars, api_tiling_data);
}
#endif

Status ExtraInfoGenerator::GetExtraTilingDataDef(const std::vector<ModelInfo> &model_info_list,
                                                 std::map<std::string, std::string> &type_name_to_definition) {
  std::set<std::string> tiling_data_vars;
  for (const auto &model_info : model_info_list) {
    if (config_.do_axes_calc) {
#ifdef TILING_DATA_GEN
      // 轴对应的TilingData相关参数
      type_name_to_definition["CoreParams"] += WriteCoreParamData(model_info, tiling_data_vars);
#endif
    }
    if (config_.do_buf_use_calc) {
      type_name_to_definition["BufParams"] += GenOptionParam(model_info, tiling_data_vars);
      type_name_to_definition["GMSize"] += GenGMSizeParam(model_info, tiling_data_vars);
      type_name_to_definition["AttrParams"] += WriteOptionalAtt(tiling_data_vars,
                                               model_info.graph_input_infos.optional_atts);
    }
    if (config_.do_api_tiling) {
#ifdef API_TILING_GEN
      type_name_to_definition["ApiParams"] += GenApiTilingParam(model_info.tiling_case_id, tiling_data_vars);
#endif
    }
  }
  return SUCCESS;
}

Status ExtraInfoGenerator::GetExtraTilingVars(const ModelInfo &model_info, std::set<std::string> &tiling_vars) {
  if (config_.do_axes_calc) {
#ifdef TILING_DATA_GEN
    // 轴对应的TilingData相关参数
    WriteCoreParamData(model_info, tiling_vars);
#endif
  }
  if (config_.do_buf_use_calc) {
    GenOptionParam(model_info, tiling_vars);
    GenGMSizeParam(model_info, tiling_vars);
    WriteOptionalAtt(tiling_vars, model_info.graph_input_infos.optional_atts);
  }
  if (config_.do_api_tiling) {
#ifdef API_TILING_GEN
    GenApiTilingParam(model_info.tiling_case_id, tiling_vars);
#endif
  }
  return SUCCESS;
}

Status ExtraInfoGenerator::GetExtraTilingFuncDef(const ModelInfo &model_info, const ArgsManager &args_manager,
                                                 std::map<std::string, std::string> &tiling_call_to_impl) {
  if (config_.do_input_args_proc) {
    std::pair<std::string, std::string> input_check;
    WriteCheckFunc(args_manager, input_check);
    tiling_call_to_impl.emplace(input_check);
  }
  if (config_.do_buf_use_calc) {
    std::pair<std::string, std::string> buf_occupy;
    WriteAssignAttAndOutputSize(model_info, buf_occupy);
    tiling_call_to_impl.emplace(buf_occupy);
  }
  return SUCCESS;
}
}  // namespace att
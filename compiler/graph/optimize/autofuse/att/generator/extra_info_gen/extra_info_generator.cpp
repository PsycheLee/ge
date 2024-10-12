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
#include <iostream>
#include "code_printer.h"
#include "generator_utils/tilingdata_gen_utils.h"
#include "tiling_data_gen/tiling_data_generator.h"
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
  printer.AddLine("  uint64_t ubSize;");
  printer.AddLine("  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);");
  printer.AddLine("  uint64_t l1Size;");
  printer.AddLine("  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);");
  printer.AddLine("  uint64_t l0cSize;");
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

std::string GetIdx(int32_t input_idx, int32_t axis_idx) {
  if (axis_idx >= 0) {
    return std::to_string(axis_idx);
  } else {
    return "input" + std::to_string(input_idx) + "_size - " + std::to_string(-axis_idx);
  }
}

std::string GetInputSize(const ArgsManager &args_manager) {
  std::string ret;
  uint32_t var_num = args_manager.GetInputAtts().size();
  for (uint32_t i = 0; i < var_num; ++i) {
    ret += "  uint64_t input" + std::to_string(i) + "_size = context->GetInputShape(" + std::to_string(i) +
           ")->GetStorageShape().GetDimNum();\n";
  }
  return ret;
}

std::string GetCurSize(uint64_t input_idx, std::vector<int> idx_interval) {
  std::string ret;
  if (idx_interval.size() == 1) {
    ret += "  cur_size = context->GetInputShape(" + std::to_string(input_idx) + ")->GetStorageShape().GetDim(" +
           GetIdx(input_idx, idx_interval[0]) + ");\n";
  } else {
    ret += "  cur_size = 1;\n";
    ret += "  for (size_t i = " + GetIdx(input_idx, idx_interval[0]) + "; i <= " + GetIdx(input_idx, idx_interval[1]) +
           "; i++) {\n";
    ret += "    cur_size *= context->GetInputShape(" + std::to_string(input_idx) + ")->GetStorageShape().GetDim(i);\n";
    ret += "  }\n";
  }
  return ret;
}

bool SameSymbol(int32_t left_value, int32_t right_value) {
  int32_t l_sign = left_value >= 0 ? 1 : -1;
  int32_t r_sign = right_value >= 0 ? 1 : -1;
  return l_sign * r_sign > 0;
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

void ExtraInfoGenerator::WriteCheckNumFunc(const ArgsManager &args_manager, std::vector<std::string> &def_func,
                                           std::vector<std::string> &call_func) {
  uint32_t tiling_id = args_manager.GetTilingCaseId();
  uint32_t var_num = args_manager.GetInputAtts().size();
  CodePrinter printer;
  printer.AddLine("bool TilingVarsNumCheck" + std::to_string(tiling_id) + "(gert::TilingContext *context) {");
  std::string valid_cond = "context->GetComputeNodeInfo()->GetInputsNum() != " + std::to_string(var_num);
  printer.AddLine("  if (" + valid_cond + ") {");
  printer.AddLine("    ATT_LOG(\"" + valid_cond + ", invalid input num!\");");
  printer.AddLine("    return false;");
  printer.AddLine("  }");
  printer.AddLine("  return true;");
  printer.AddLine("}");
  def_func.emplace_back(printer.GetOutputStr());
  call_func.emplace_back("TilingVarsNumCheck" + std::to_string(tiling_id) + "(context)");
}

void ExtraInfoGenerator::WriteCheckDtypeFunc(const ArgsManager &args_manager, std::vector<std::string> &def_func,
                                             std::vector<std::string> &call_func) {
  uint32_t tiling_id = args_manager.GetTilingCaseId();
  auto input_atts = args_manager.GetInputAtts();
  CodePrinter printer;
  std::string valid_cond;
  printer.AddLine("bool TilingVarsDtypeCheck" + std::to_string(tiling_id) + "(gert::TilingContext *context) {");
  for (auto pair : input_atts) {
    valid_cond = "static_cast<uint32_t>(context->GetInputTensor(" + std::to_string(pair.first) +
                 ")->GetDataType()) != " + std::to_string(pair.second.data_type);
    printer.AddLine("  if (" + valid_cond + ") {");
    printer.AddLine("    ATT_LOG(\"" + valid_cond + ", invalid input dtype!\");");
    printer.AddLine("    return false;");
    printer.AddLine("  }");
  }
  printer.AddLine("  return true;");
  printer.AddLine("}");
  def_func.emplace_back(printer.GetOutputStr());
  call_func.emplace_back("TilingVarsDtypeCheck" + std::to_string(tiling_id) + "(context)");
}

void ExtraInfoGenerator::WriteCheckFormatFunc(const ArgsManager &args_manager, std::vector<std::string> &def_func,
                                              std::vector<std::string> &call_func) {
  uint32_t tiling_id = args_manager.GetTilingCaseId();
  auto input_atts = args_manager.GetInputAtts();
  CodePrinter printer;
  std::string valid_cond;
  printer.AddLine("bool TilingVarsFormatCheck" + std::to_string(tiling_id) + "(gert::TilingContext *context) {");
  for (auto pair : input_atts) {
    valid_cond = "static_cast<uint32_t>(context->GetInputTensor(" + std::to_string(pair.first) +
                 ")->GetStorageFormat()) != " + std::to_string(pair.second.format);
    printer.AddLine("  if (" + valid_cond + ") {");
    printer.AddLine("    ATT_LOG(\"" + valid_cond + ", invalid input format!\");");
    printer.AddLine("    return false;");
    printer.AddLine("  }");
  }
  printer.AddLine("  return true;");
  printer.AddLine("}");
  def_func.emplace_back(printer.GetOutputStr());
  call_func.emplace_back("TilingVarsFormatCheck" + std::to_string(tiling_id) + "(context)");
}

void UpdateMaxDim(std::map<uint32_t, uint32_t>& max_dim, uint32_t idx, int32_t value) {
  uint32_t real_idx = value >= 0 ? (value + 1) : (-value);
  auto iter = max_dim.find(idx);
  if (max_dim.end() != iter) {
    max_dim[idx] = real_idx > max_dim[idx] ? real_idx : max_dim[idx];
  } else {
    max_dim[idx] = real_idx;
  }
}

Status GetDimCheckCode(std::string &check_codes, std::map<std::string, std::map<uint32_t, std::vector<int32_t>>> axis_map) {
  std::string left_value;
  std::string right_value;
  std::map<uint32_t, uint32_t> max_dim;
  std::map<uint32_t, std::vector<std::pair<int32_t, int32_t>>> idx_map;
  for (const auto pair : axis_map) {
    for (const auto shape : pair.second) {
      for (const auto item : shape.second) {
        UpdateMaxDim(max_dim, shape.first, item);
      }
      if (shape.second.size() > 1) {
        idx_map[shape.first].emplace_back(std::make_pair(shape.second[0], shape.second[1]));
      }
    }
  }
  for (const auto pair : max_dim) {
    check_codes += "  if (input" + std::to_string(pair.first) + "_size != " + std::to_string(pair.second) + ") {\n";
    check_codes += "    ATT_LOG(\"invalid shape dim!\");\n";
    check_codes += "    return false;\n";
    check_codes += "  }\n";
  }
  for (const auto pair : idx_map) {
    for (const auto elem : pair.second) {
      if (SameSymbol(elem.first, elem.second)) {
        if (elem.first > elem.second) {
          return FAILED;
        }
      } else {
        left_value = elem.first < 0 ? GetIdx(pair.first, elem.first) : GetIdx(pair.first, elem.second);
        right_value = elem.first < 0 ? GetIdx(pair.first, elem.second) : GetIdx(pair.first, elem.first);
        check_codes += "  if (" + left_value + " <= " + right_value + ") {\n";
        check_codes += "    ATT_LOG(\"invalid shape dim!\");\n";
        check_codes += "    return false;\n";
        check_codes += "  }\n";
      }
    }
  }
  return SUCCESS;
}

Status ExtraInfoGenerator::WriteCheckShapeDimFunc(const ArgsManager &args_manager, std::vector<std::string> &def_func,
                                                  std::vector<std::string> &call_func) {
  uint32_t tiling_id = args_manager.GetTilingCaseId();
  auto axis_map = args_manager.GetAxisMap();
  CodePrinter printer;
  printer.AddLine("bool TilingVarsShapeDimCheck" + std::to_string(tiling_id) + "(gert::TilingContext *context) {");
  std::string check_codes;
  if (GetDimCheckCode(check_codes, axis_map) != SUCCESS) {
    return FAILED;
  }
  printer.AddLine(GetInputSize(args_manager));
  printer.AddLine(check_codes);
  printer.AddLine("  return true;");
  printer.AddLine("}");
  def_func.emplace_back(printer.GetOutputStr());
  call_func.emplace_back("TilingVarsShapeDimCheck" + std::to_string(tiling_id) + "(context)");
  return SUCCESS;
}

void ExtraInfoGenerator::WriteCheckShapeFunc(const ArgsManager &args_manager, std::vector<std::string> &def_func,
                                             std::vector<std::string> &call_func) {
  uint32_t tiling_id = args_manager.GetTilingCaseId();
  auto axis_map = args_manager.GetAxisMap();
  CodePrinter printer;
  std::string var_name;
  std::string used_codes;
  bool is_first;
  printer.AddLine("bool TilingVarsShapeCheck" + std::to_string(tiling_id) + "(gert::TilingContext *context) {");
  for (const auto pair : axis_map) {
    if (pair.second.size() > 1) {
      var_name = pair.first + "_size";
      used_codes += "  int64_t " + var_name + " = 1;\n";
      is_first = true;
      for (const auto shape : pair.second) {
        used_codes += GetCurSize(shape.first, shape.second);
        if (is_first) {
          used_codes += "  " + var_name + " = cur_size;\n";
          is_first = false;
        } else {
          used_codes += "  if (" + var_name + " != cur_size) {\n";
          used_codes += "    ATT_LOG(\"invalid shape!\");\n";
          used_codes += "    return false;\n";
          used_codes += "  }\n";
        }
      }
      used_codes += "\n";
    }
  }
  if (used_codes.size() > 0) {
    printer.AddLine("  int64_t cur_size;");
    printer.AddLine(GetInputSize(args_manager));
    printer.AddLine(used_codes);
  }
  printer.AddLine("  return true;");
  printer.AddLine("}");
  def_func.emplace_back(printer.GetOutputStr());
  call_func.emplace_back("TilingVarsShapeCheck" + std::to_string(tiling_id) + "(context)");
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
                    " &tiling_data, gert::TilingContext *context) {");
  } else {
    printer.AddLine("bool TilingVarsValidCheck" + std::to_string(tiling_id) + "(" + config_.tiling_data_type_name +
                    " &tiling_data) {");
  }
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
      printer.AddLine("  " + optional_att.second.data_type + " " + optional_att.second.optional_name + " = *" +
                      var_name + ";");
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
                    " &tiling_data, gert::TilingContext *context) {");
    printer.AddLine("  auto attrs = context->GetAttrs();");
    for (const auto &optional_att : optional_atts) {
      auto var_name = optional_att.second.optional_name + "_ptr";
      printer.AddLine("  auto " + var_name + " = attrs->GetAttrPointer<" + optional_att.second.data_type + ">(" +
                      std::to_string(optional_att.first) + "U);");
      printer.AddLine("  " + optional_att.second.data_type + " " + optional_att.second.optional_name + " = *" +
                      var_name + ";");
      printer.AddLine("  tiling_data.set_" + optional_att.second.optional_name + "(" +
                      optional_att.second.optional_name + ");");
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
std::string ExtraInfoGenerator::WriteCoreParamData(const ModelInfo &model_info,
                                                   const TilingDataGenType tiling_data_gen_type,
                                                   std::set<std::string> &tiling_data_vars) {
  CodePrinter printer;
  const auto &tiling_datas =
      tiling_data_generator_.GetTilingDataWithAnnotation(model_info.tiling_case_id, tiling_data_gen_type);
  for (const auto &tiling_data_name : tiling_datas) {
    printer.AddLine(tiling_data_name.second);
    std::vector<std::string> tiling_data_name_vec{tiling_data_name.first};
    TilingDataGenUtils::WriteTilingDataElement(printer, tiling_data_vars, tiling_data_name_vec);
    ATTLOGD("Write tiling data: name[%s]", tiling_data_name.first.c_str());
  }
  return printer.GetOutputStr();
}

#ifdef API_TILING_GEN
std::string GenApiTilingParam(const uint32_t tiling_case_id, std::set<std::string> &tiling_data_vars) {
  auto api_tiling_data = ApiTilingMgr::Instance().GetApiTilingDataType(tiling_case_id);
  return TilingDataGenUtils::WriteTilingDataElement(tiling_data_vars, api_tiling_data);
}
#endif

Status ExtraInfoGenerator::GetExtraTilingDataDef(std::map<std::string, std::string> &type_name_to_definition) {
  std::set<std::string> tiling_data_vars;
  for (const auto &model_info : model_info_list_) {
    // 轴对应的TilingData相关参数
    type_name_to_definition["CoreParams"] +=
        WriteCoreParamData(model_info, TilingDataGenType::AXES_TILING_DATA_GEN, tiling_data_vars);
    type_name_to_definition["MemoryParams"] +=
        WriteCoreParamData(model_info, TilingDataGenType::MEMORY_TILING_DATA_GEN, tiling_data_vars);
    type_name_to_definition["AttrParams"] +=
        WriteCoreParamData(model_info, TilingDataGenType::ATTR_TILING_DATA_GEN, tiling_data_vars);
    if (config_.do_api_tiling) {
#ifdef API_TILING_GEN
      type_name_to_definition["ApiParams"] += GenApiTilingParam(model_info.tiling_case_id, tiling_data_vars);
#endif
    }
  }
  return SUCCESS;
}

Status ExtraInfoGenerator::GetExtraTilingVars(const uint32_t tiling_key, std::set<std::string> &tiling_vars) {
  const auto model_info = GetModelInfo(tiling_key);
  ATT_CHECK_NOTNULL(model_info);
  // 轴对应的TilingData相关参数
  WriteCoreParamData(*model_info, TilingDataGenType::AXES_TILING_DATA_GEN, tiling_vars);
  WriteCoreParamData(*model_info, TilingDataGenType::MEMORY_TILING_DATA_GEN, tiling_vars);
  WriteCoreParamData(*model_info, TilingDataGenType::ATTR_TILING_DATA_GEN, tiling_vars);
  if (config_.do_api_tiling) {
#ifdef API_TILING_GEN
    GenApiTilingParam(model_info.tiling_case_id, tiling_vars);
#endif
  }
  return SUCCESS;
}

Status ExtraInfoGenerator::GetExtraTilingFuncDef(const uint32_t tiling_key, const ArgsManager &args_manager,
                                                 std::map<std::string, std::string> &tiling_call_to_impl) {
  const auto model_info = GetModelInfo(tiling_key);
  ATT_CHECK_NOTNULL(model_info);
  if (config_.do_input_args_proc) {
    std::pair<std::string, std::string> input_check;
    WriteCheckFunc(args_manager, input_check);
    tiling_call_to_impl.emplace(input_check);
  }
  if (config_.do_buf_use_calc) {
    std::pair<std::string, std::string> buf_occupy;
    WriteAssignAttAndOutputSize(*model_info, buf_occupy);
    tiling_call_to_impl.emplace(buf_occupy);
  }
  return SUCCESS;
}

const ModelInfo *ExtraInfoGenerator::GetModelInfo(const uint32_t tiling_key) const {
  for (const auto &model_info : model_info_list_) {
    if (model_info.tiling_case_id == tiling_key) {
      return &model_info;
    }
  }
  return nullptr;
}
Status ExtraInfoGenerator::GetExtraCheckFuncDef(const ModelInfo &model_info, const ArgsManager &args_manager,
                                                std::vector<std::string> &impl_codes) {
  if (config_.with_tiling_ctx) {
    uint32_t tiling_id = args_manager.GetTilingCaseId();
    CodePrinter printer;
    std::vector<std::string> call_func;
    WriteCheckNumFunc(args_manager, impl_codes, call_func);
    WriteCheckDtypeFunc(args_manager, impl_codes, call_func);
    WriteCheckFormatFunc(args_manager, impl_codes, call_func);
    if (WriteCheckShapeDimFunc(args_manager, impl_codes, call_func) == FAILED) {
      return FAILED;
    }
    WriteCheckShapeFunc(args_manager, impl_codes, call_func);

    printer.AddLine("bool TilingInputVarsCheck" + std::to_string(tiling_id) + "(gert::TilingContext *context) {");
    for (auto const func : call_func) {
      printer.AddLine("  if (!" + func + ") {");
      printer.AddLine("    return false;");
      printer.AddLine("  }");
    }
    printer.AddLine("  return true;");
    printer.AddLine("}");
    impl_codes.emplace_back(printer.GetOutputStr());
  }
  return SUCCESS;
}

Status ExtraInfoGenerator::TilingBackAxisFuncDef(const ModelInfo &model_info, const ArgsManager &args_manager,
                                                 std::string &impl_code) {
  if (config_.with_tiling_ctx) {
    uint32_t tiling_id = args_manager.GetTilingCaseId();
    auto axis_map = args_manager.GetAxisMap();
    CodePrinter printer;
    std::string used_code;
    printer.AddLine("bool SetAxisSize" + std::to_string(tiling_id) +
                    "(TilingData& tilingData, gert::TilingContext *context) {");
    for (const auto pair : axis_map) {
      for (const auto shape : pair.second) {
        if (shape.second.size() == 1) {
          used_code += "  uint32_t " + pair.first + "_size = context->GetInputShape(" + std::to_string(shape.first) +
                       ")->GetStorageShape().GetDim(" + GetIdx(shape.first, shape.second[0]) + ");\n";
        } else {
          used_code += "  uint32_t " + pair.first + "_size = 1;\n";
          used_code += "  for (size_t i = " + GetIdx(shape.first, shape.second[0]) +
                       "; i <= " + GetIdx(shape.first, shape.second[1]) + "; i++) {\n";
          used_code += "    " + pair.first + "_size *= context->GetInputShape(" + std::to_string(shape.first) +
                       ")->GetStorageShape().GetDim(i);\n";
          used_code += "  }\n";
        }
        used_code += "  tilingData.set_" + pair.first + "(" + pair.first + "_size);\n";
        break;
      }
    }
    if (used_code.size() > 0) {
      printer.AddLine(GetInputSize(args_manager));
      printer.AddLine(used_code);
    }
    printer.AddLine("  return true;");
    printer.AddLine("}");
    impl_code = printer.GetOutputStr();
  }
  return SUCCESS;
}
}  // namespace att

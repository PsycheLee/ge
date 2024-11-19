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
std::string GetIdx(int32_t input_idx, int32_t axis_idx) {
  if (axis_idx >= 0) {
    return std::to_string(axis_idx);
  } else {
    return "input" + std::to_string(input_idx) + "_size - " + std::to_string(-axis_idx);
  }
}

std::string ConstructAttLog(std::string var_name) {
  return "  OP_LOGD(OP_NAME, \"Set " + var_name + " to %u.\", tiling_data.get_" + var_name + "());";
}

std::string GetInputSize(const ArgsManager &args_manager) {
  std::string ret;
  uint32_t var_num = args_manager.GetInputAtts().size();
  for (uint32_t i = 0u; i < var_num; ++i) {
    ret += "  uint64_t input" + std::to_string(i) + "_size = context->GetInputShape(" + std::to_string(i) +
           ")->GetStorageShape().GetDimNum();\n";
  }
  return ret;
}

std::string GetCurSize(uint64_t input_idx, std::vector<int64_t> idx_interval) {
  std::string ret;
  if (idx_interval.size() == 1u) {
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
  return (l_sign * r_sign) > 0;
}

std::string GetInputIndex(int64_t axis_idx) {
  if (axis_idx >= 0) {
    return std::to_string(axis_idx);
  } else {
    return "input_size - " + std::to_string(-axis_idx);
  }
}

std::string GenCheckInputCoverFunc(uint32_t tiling_id, uint32_t input_idx,
                                   std::vector<std::vector<int64_t>> intervals) {
  std::string codes;
  codes += "bool CheckInput" + std::to_string(input_idx) + "Cover" + std::to_string(tiling_id) +
           "(gert::TilingContext *context) {\n";
  codes += "  uint64_t input_size = context->GetInputShape(" + std::to_string(input_idx) +
           ")->GetStorageShape().GetDimNum();\n";
  codes += "  uint32_t cover_cnt = 0;\n";
  codes += "  bool *axis_map = new(std::nothrow) bool(input_size);\n";
  codes += "  if (axis_map == nullptr) {\n";
  codes += "    OP_LOGW(OP_NAME, \"Create axis_map for input " + std::to_string(input_idx) + " failed.\");\n";
  codes += "    return false;\n";
  codes += "  }\n";
  codes += "  for (uint32_t i = 0; i < input_size; ++i) {\n";
  codes += "    axis_map[i] = false;\n";
  codes += "  }\n";
  for (const auto interval : intervals) {
    if (interval.size() == 1u) {
      codes += "  axis_map[" + GetInputIndex(interval[0]) + "] = true;\n";
    } else {
      codes +=
          "  for (uint32_t i = " + GetInputIndex(interval[0]) + "; i <= " + GetInputIndex(interval[1]) + "; ++i) {\n";
      codes += "    axis_map[i] = true;\n";
      codes += "  }\n";
    }
  }
  codes += "  for (uint32_t i = 0; i < input_size; ++i) {\n";
  codes += "    cover_cnt += axis_map[i] ? 1 : 0;\n";
  codes += "  }\n";
  codes += "  delete[] axis_map;\n";
  codes += "  return cover_cnt == input_size;\n";
  codes += "}\n";
  codes += "\n";
  return codes;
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
  return std::move(var_cond);
}

void ExtraInfoGenerator::WriteCheckNumFunc(const ArgsManager &args_manager, std::vector<std::string> &def_func,
                                           std::vector<std::string> &call_func) {
  const uint32_t tiling_id = args_manager.GetTilingCaseId();
  uint32_t var_num = args_manager.GetInputAtts().size();
  CodePrinter printer;
  printer.AddLine("bool TilingVarsNumCheck" + std::to_string(tiling_id) + "(gert::TilingContext *context) {");
  std::string valid_cond = "context->GetComputeNodeInfo()->GetInputsNum() != " + std::to_string(var_num);
  printer.AddLine("  if (" + valid_cond + ") {");
  printer.AddLine("    OP_LOGW(OP_NAME, \"" + valid_cond +
                  ", current value is [%lu], invalid input num.\", context->GetComputeNodeInfo()->GetInputsNum());");
  printer.AddLine("    return false;");
  printer.AddLine("  }");
  printer.AddLine("  OP_LOGD(OP_NAME, \"TilingVarsNumCheck success.\");");
  printer.AddLine("  return true;");
  printer.AddLine("}");
  def_func.emplace_back(printer.GetOutputStr());
  call_func.emplace_back("TilingVarsNumCheck" + std::to_string(tiling_id) + "(context)");
}

void ExtraInfoGenerator::WriteCheckDtypeFunc(const ArgsManager &args_manager, std::vector<std::string> &def_func,
                                             std::vector<std::string> &call_func) {
  const uint32_t tiling_id = args_manager.GetTilingCaseId();
  auto input_atts = args_manager.GetInputAtts();
  CodePrinter printer;
  std::string valid_cond;
  printer.AddLine("bool TilingVarsDtypeCheck" + std::to_string(tiling_id) + "(gert::TilingContext *context) {");
  for (auto pair : input_atts) {
    valid_cond = "static_cast<uint32_t>(context->GetInputTensor(" + std::to_string(pair.first) +
                 ")->GetDataType()) != " + std::to_string(pair.second.data_type);
    printer.AddLine("  if (" + valid_cond + ") {");
    printer.AddLine("    OP_LOGW(OP_NAME, \"" + valid_cond +
                    ", current value is [%u], invalid input dtype.\", context->GetInputTensor(" +
                    std::to_string(pair.first) + ")->GetDataType());");
    printer.AddLine("    return false;");
    printer.AddLine("  }");
  }
  printer.AddLine("  OP_LOGD(OP_NAME, \"TilingVarsDtypeCheck success.\");");
  printer.AddLine("  return true;");
  printer.AddLine("}");
  def_func.emplace_back(printer.GetOutputStr());
  call_func.emplace_back("TilingVarsDtypeCheck" + std::to_string(tiling_id) + "(context)");
}

void ExtraInfoGenerator::WriteCheckFormatFunc(const ArgsManager &args_manager, std::vector<std::string> &def_func,
                                              std::vector<std::string> &call_func) {
  const uint32_t tiling_id = args_manager.GetTilingCaseId();
  auto input_atts = args_manager.GetInputAtts();
  CodePrinter printer;
  std::string valid_cond;
  printer.AddLine("bool TilingVarsFormatCheck" + std::to_string(tiling_id) + "(gert::TilingContext *context) {");
  for (auto pair : input_atts) {
    valid_cond = "static_cast<uint32_t>(context->GetInputTensor(" + std::to_string(pair.first) +
                 ")->GetStorageFormat()) != " + std::to_string(pair.second.format);
    printer.AddLine("  if (" + valid_cond + ") {");
    printer.AddLine("    OP_LOGW(OP_NAME, \"" + valid_cond +
                    ", current value is [%u], invalid input format.\", context->GetInputTensor(" +
                    std::to_string(pair.first) + ")->GetStorageFormat());");
    printer.AddLine("    return false;");
    printer.AddLine("  }");
  }
  printer.AddLine("  OP_LOGD(OP_NAME, \"TilingVarsFormatCheck success.\");");
  printer.AddLine("  return true;");
  printer.AddLine("}");
  def_func.emplace_back(printer.GetOutputStr());
  call_func.emplace_back("TilingVarsFormatCheck" + std::to_string(tiling_id) + "(context)");
}

void UpdateMaxDim(std::map<uint32_t, uint32_t> &max_dim, uint32_t idx, int32_t value) {
  uint32_t real_idx = value >= 0 ? (value + 1) : (-value);
  auto iter = max_dim.find(idx);
  if (max_dim.end() != iter) {
    max_dim[idx] = real_idx > max_dim[idx] ? real_idx : max_dim[idx];
  } else {
    max_dim[idx] = real_idx;
  }
}

Status GetDimCheckCode(std::string &check_codes,
                       std::map<std::string, std::map<uint32_t, std::vector<int64_t>>> axis_map) {
  std::string left_value;
  std::string right_value;
  std::string symbol;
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
  for (const auto &dim_info : max_dim) {
    check_codes +=
        "  if (input" + std::to_string(dim_info.first) + "_size < " + std::to_string(dim_info.second) + ") {\n";
    check_codes += "    OP_LOGW(OP_NAME, \"Shape dim for input" + std::to_string(dim_info.first) + " is too small.\");\n";
    check_codes += "    return false;\n";
    check_codes += "  }\n";
  }
  for (const auto &map_info : idx_map) {
    for (const auto elem : map_info.second) {
      if (SameSymbol(elem.first, elem.second)) {
        if (elem.first > elem.second) {
          ATTLOGW("Irrational shape dim for continous axis map!");
          return FAILED;
        }
      } else {
        left_value = "input" + std::to_string(map_info.first) + "_size";
        right_value = std::to_string(elem.first < 0 ? (elem.second - elem.first) : (elem.first - elem.second));
        symbol = elem.first < 0 ? " > " : " < ";
        check_codes += "  if (" + left_value + symbol + right_value + ") {\n";
        check_codes += "    OP_LOGW(OP_NAME, \"Irrational shape dim for continous axis map.\");\n";
        check_codes += "    return false;\n";
        check_codes += "  }\n";
      }
    }
  }
  return SUCCESS;
}

Status ExtraInfoGenerator::WriteCheckShapeDimFunc(const ArgsManager &args_manager, std::vector<std::string> &def_func,
                                                  std::vector<std::string> &call_func) {
  const uint32_t tiling_id = args_manager.GetTilingCaseId();
  auto axis_map = args_manager.GetAxisMap();
  CodePrinter printer;
  printer.AddLine("bool TilingVarsShapeDimCheck" + std::to_string(tiling_id) + "(gert::TilingContext *context) {");
  std::string check_codes;
  ATT_CHK_STATUS_RET(GetDimCheckCode(check_codes, axis_map), "Generate dim check code failed.");
  printer.AddLine(GetInputSize(args_manager));
  printer.AddLine(check_codes);
  printer.AddLine("  OP_LOGD(OP_NAME, \"TilingVarsShapeDimCheck success.\");");
  printer.AddLine("  return true;");
  printer.AddLine("}");
  def_func.emplace_back(printer.GetOutputStr());
  call_func.emplace_back("TilingVarsShapeDimCheck" + std::to_string(tiling_id) + "(context)");
  return SUCCESS;
}

void ExtraInfoGenerator::WriteCheckShapeFunc(const ArgsManager &args_manager, std::vector<std::string> &def_func,
                                             std::vector<std::string> &call_func) {
  const uint32_t tiling_id = args_manager.GetTilingCaseId();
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
          used_codes += "    OP_LOGW(OP_NAME, \"Inconsistent shape for " + var_name + " from input0 and input" +
                        std::to_string(shape.first) + ".\");\n";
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
  printer.AddLine("  OP_LOGD(OP_NAME, \"TilingVarsShapeCheck success.\");");
  printer.AddLine("  return true;");
  printer.AddLine("}");
  def_func.emplace_back(printer.GetOutputStr());
  call_func.emplace_back("TilingVarsShapeCheck" + std::to_string(tiling_id) + "(context)");
}

void ExtraInfoGenerator::WriteCheckCoverFunc(const ArgsManager &args_manager, std::vector<std::string> &def_func,
                                             std::vector<std::string> &call_func) {
  const uint32_t tiling_id = args_manager.GetTilingCaseId();
  auto axis_map = args_manager.GetAxisContinousMap();
  CodePrinter printer;
  std::string func_code;
  func_code += "bool TilingVarsCoverCheck" + std::to_string(tiling_id) + "(gert::TilingContext *context) {\n";
  for (const auto pair : axis_map) {
    printer.AddLine(GenCheckInputCoverFunc(tiling_id, pair.first, pair.second));
    func_code +=
        "  if (!CheckInput" + std::to_string(pair.first) + "Cover" + std::to_string(tiling_id) + "(context)) {\n";
    func_code += "    OP_LOGW(OP_NAME, \"Map for input " + std::to_string(pair.first) + " cannot cover all axis.\");\n";
    func_code += "    return false;\n";
    func_code += "  }\n";
  }
  func_code += "  OP_LOGD(OP_NAME, \"TilingVarsCoverCheck success.\");\n";
  func_code += "  return true;\n";
  func_code += "}\n";
  printer.AddLine(func_code);
  def_func.emplace_back(printer.GetOutputStr());
  call_func.emplace_back("TilingVarsCoverCheck" + std::to_string(tiling_id) + "(context)");
}

void ExtraInfoGenerator::WriteCheckFunc(const ArgsManager &args_manager,
                                        std::pair<std::string, std::string> &func_call_to_def) {
  CodePrinter printer;
  auto input_vars_cond = GetVarsValidCond(args_manager.GetInputVarsRange());
  const uint32_t tiling_id = args_manager.GetTilingCaseId();

  printer.AddLine("bool TilingVarsValidCheck" + std::to_string(tiling_id) + "(" + config_.tiling_data_type_name +
                  " &tiling_data) {");
  for (const auto &var_cond : input_vars_cond) {
    printer.AddLine("  if (" + var_cond + ") {");
    printer.AddLine("    OP_LOGW(OP_NAME, \"" + var_cond + ", invalid input var.\");");
    printer.AddLine("    return false;");
    printer.AddLine("  }");
  }
  printer.AddLine("  OP_LOGD(OP_NAME, \"TilingVarsValidCheck success.\");");
  printer.AddLine("  return true;");
  printer.AddLine("}");
  CodePrinter func_caller;
  func_caller.AddLine("  TilingVarsValidCheck" + std::to_string(tiling_id) + "(tiling_data)");
  func_call_to_def = std::make_pair(func_caller.GetOutputStr(), printer.GetOutputStr());
}

void ExtraInfoGenerator::WriteAssignAttAndOutputSize(const ModelInfo &model_info,
                                                     std::pair<std::string, std::string> &func_call_to_def) {
  std::string add_log = "\n";
  CodePrinter printer;
  // 获取输入数据有效值
  const uint32_t tiling_id = model_info.tiling_case_id;
  auto optional_atts = model_info.graph_input_infos.optional_atts;

  if (config_.with_tiling_ctx) {
    printer.AddLine("void AssignAttAndOutputSize" + std::to_string(tiling_id) + "(" + config_.tiling_data_type_name +
                    " &tiling_data, gert::TilingContext *context) {");
    printer.AddLine("  OP_LOGD(OP_NAME, \"Start assigning attr and output size for tiling case " + std::to_string(tiling_id) +
                    ".\");");
    printer.AddLine("  auto attrs = context->GetAttrs();");
    for (const auto &optional_att : optional_atts) {
      auto att_info = optional_att.second;
      auto var_name = att_info.optional_name + "_ptr";
      printer.AddLine("  auto " + var_name + " = attrs->GetAttrPointer<" + att_info.data_type + ">(" +
                      std::to_string(optional_att.first) + "U);");
      printer.AddLine("  " + att_info.data_type + " " + att_info.optional_name + " = *" + var_name + ";");
      printer.AddLine("  tiling_data.set_" + att_info.optional_name + "(" + att_info.optional_name + ");");
      add_log += ConstructAttLog(att_info.optional_name) + "\n";
    }
    for (uint32_t output_index = 0U; output_index < model_info.output_size; output_index++) {
      printer.AddLine("  tiling_data.set_" + std::string("output") + std::to_string(output_index) +
                      "_total_size(context->GetOutputShape(" + std::to_string(output_index) +
                      ")->GetStorageShape().GetShapeSize());");
      printer.AddLine("  tiling_data.set_" + std::string("output") + std::to_string(output_index) +
                      "_single_core_size(context->GetOutputShape(" + std::to_string(output_index) +
                      ")->GetStorageShape().GetShapeSize() / tiling_data.get_corenum());");
      add_log += ConstructAttLog("output" + std::to_string(output_index) + "_single_core_size") + "\n";
      add_log += ConstructAttLog("output" + std::to_string(output_index) + "_total_size") + "\n";
    }
    printer.AddLine(add_log);
    printer.AddLine("  OP_LOGD(OP_NAME, \"Assigned attr and output size for tiling case " + std::to_string(tiling_id) +
                    " successfully.\");");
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
    std::vector<std::string> tiling_data_name_vec{tiling_data_name.first};
    if (TilingDataGenUtils::NeedWrittenTilingData(tiling_data_name_vec, tiling_data_vars)) {
      printer.AddLine(tiling_data_name.second);
      TilingDataGenUtils::WriteTilingDataElement(printer, tiling_data_vars, tiling_data_name_vec);
      ATTLOGD("Write tiling data: name[%s]", tiling_data_name.first.c_str());
    }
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
Status ExtraInfoGenerator::GetExtraCheckFuncDef(const ArgsManager &args_manager, std::vector<std::string> &impl_codes) {
  if (config_.with_tiling_ctx) {
    const uint32_t tiling_id = args_manager.GetTilingCaseId();
    CodePrinter printer;
    std::vector<std::string> call_func;
    WriteCheckNumFunc(args_manager, impl_codes, call_func);
    WriteCheckDtypeFunc(args_manager, impl_codes, call_func);
    WriteCheckFormatFunc(args_manager, impl_codes, call_func);
    ATT_CHK_STATUS_RET(WriteCheckShapeDimFunc(args_manager, impl_codes, call_func),
                       "Write check shape dim func failed.");
    WriteCheckShapeFunc(args_manager, impl_codes, call_func);
    WriteCheckCoverFunc(args_manager, impl_codes, call_func);

    printer.AddLine("bool TilingInputVarsCheck" + std::to_string(tiling_id) + "(gert::TilingContext *context) {");
    for (auto const func : call_func) {
      printer.AddLine("  if (!" + func + ") {");
      printer.AddLine("    OP_LOGW(OP_NAME, \"TilingInputVarsCheck failed.\");");
      printer.AddLine("    return false;");
      printer.AddLine("  }");
    }
    printer.AddLine("  OP_LOGD(OP_NAME, \"TilingInputVarsCheck success.\");");
    printer.AddLine("  return true;");
    printer.AddLine("}");
    impl_codes.emplace_back(printer.GetOutputStr());
  }
  return SUCCESS;
}

Status ExtraInfoGenerator::GetAttrCheck(const ArgsManager &args_manager, std::vector<std::string> &impl_codes) {
  if (config_.with_tiling_ctx) {
    CodePrinter printer;
    auto &optional_atts = args_manager.GetOptionalAtts();
    const uint32_t tiling_id = args_manager.GetTilingCaseId();
    printer.AddLine("bool TilingAttrCheck" + std::to_string(tiling_id) + "(gert::TilingContext *context) {");

    printer.AddLine("  auto attrs = context->GetAttrs();");
    printer.AddLine("  if (attrs == nullptr) {");
    printer.AddLine("    OP_LOGE(OP_NAME, \"Pointer context->GetAttrs() is null.\");");
    printer.AddLine("    return false;");
    printer.AddLine("  }");
    for (const auto &optional_att : optional_atts) {
      auto var_name = optional_att.second.optional_name + "_ptr";
      printer.AddLine("  auto " + var_name + " = attrs->GetAttrPointer<" + optional_att.second.data_type + ">(" +
                      std::to_string(optional_att.first) + "U);");
      printer.AddLine("  if (" + var_name + " == nullptr) {");
      printer.AddLine("    OP_LOGW(OP_NAME, \"Attr for " + var_name + " is null.\");");
      printer.AddLine("    return false;");
      printer.AddLine("  }");
      printer.AddLine("  " + optional_att.second.data_type + " " + optional_att.second.optional_name + " = *" +
                      var_name + ";");
      auto valid_cond = "(" + optional_att.second.optional_name + " < " + optional_att.second.min_value + ") || (" +
                        optional_att.second.optional_name + " > " + optional_att.second.max_value + ")";
      printer.AddLine("  if (" + valid_cond + ") {");
      printer.AddLine("    OP_LOGW(OP_NAME, \"" + valid_cond + ", invalid optional att.\");");
      printer.AddLine("    return false;");
      printer.AddLine("  }");
    }
    printer.AddLine("  OP_LOGD(OP_NAME, \"TilingAttrCheck success.\");");
    printer.AddLine("  return true;");
    printer.AddLine("}");
    impl_codes.emplace_back(printer.GetOutputStr());
  }
  return SUCCESS;
}

Status ExtraInfoGenerator::TilingBackAxisFuncDef(const ArgsManager &args_manager, std::string &impl_code) {
  if (config_.with_tiling_ctx) {
    const uint32_t tiling_id = args_manager.GetTilingCaseId();
    auto axis_map = args_manager.GetAxisMap();
    CodePrinter printer;
    std::string used_code;
    printer.AddLine("bool SetAxisSize" + std::to_string(tiling_id) + "(" + config_.tiling_data_type_name +
                    " &tiling_data, gert::TilingContext *context) {");
    printer.AddLine("  OP_LOGD(OP_NAME, \"Start setting axis size for " + std::to_string(tiling_id) + ".\");");
    for (const auto pair : axis_map) {
      for (const auto shape : pair.second) {
        if (shape.second.size() == 1u) {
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
        used_code += "  tiling_data.set_" + pair.first + "(" + pair.first + "_size);\n";
        used_code += "  OP_LOGD(OP_NAME, \"Initiate " + pair.first + " to %d.\", tiling_data.get_" + pair.first + "());\n";
        break;
      }
    }
    if (used_code.size() > 0u) {
      printer.AddLine(GetInputSize(args_manager));
      printer.AddLine(used_code);
    }
    printer.AddLine("  OP_LOGD(OP_NAME, \"End setting axis size for " + std::to_string(tiling_id) + ".\");");
    printer.AddLine("  return true;");
    printer.AddLine("}");
    impl_code = printer.GetOutputStr();
  }
  return SUCCESS;
}

Status ExtraInfoGenerator::GenWorkSpacePass(std::string &impl_code) {
  Expr workspace_size;
  std::string tiling_case_id;
  std::set<std::string> arg_names;
  for (const auto &model_info : model_info_list_) {
    std::string tiling_case_id = std::to_string(model_info.tiling_case_id);
    workspace_size = model_info.workspace_size;
    if (workspace_size == nullptr) {
      workspace_size = CreateExpr(0);
    }
    impl_code += "bool GetWorkSpaceSize" + tiling_case_id + "(" + config_.tiling_data_type_name + "& tiling_data)\n";
    impl_code += "{\n";
    impl_code += "  OP_LOGD(OP_NAME, \"Start setting workspace for case " + tiling_case_id + ".\");\n";
    for (const auto &arg : workspace_size->GetPrimaryArgs()) {
      if (arg->GetExprType() == ge::expression::ExprType::EXPR_VARIABLE) {
        arg_names.insert(arg->Str());
      }
    }
    for (const auto &arg : arg_names) {
      impl_code += "  double " + arg + " = static_cast<double>(tiling_data.get_" + arg + "());\n";
    }
    impl_code += "  tiling_data.set_workspaceSize(static_cast<uint32_t>(" + workspace_size->Str() + "));\n";
    impl_code += "  OP_LOGD(OP_NAME, \"Setting workspace to %u for case " + tiling_case_id + ".\", tiling_data.get_workspaceSize());\n";
    impl_code += "  return true;\n";
    impl_code += "}\n";
    impl_code += "\n";
  }
  return SUCCESS;
}
}  // namespace att

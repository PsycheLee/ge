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
#ifdef API_TILING_GEN
#include "gen_model_info/api_tiling_gen/gen_api_tiling.h"
#endif
#ifdef AXES_TILING_DATA_GEN
#include "gen_model_info/axes_tiling_gen/axes_tiling_data_manager.h"
#endif

namespace att {
namespace {
const std::string kTilingDataFileName = "tiling_data.h";
const std::string kTilingFuncFileName = "tiling_func.cpp";
}

TilingCodeGenImpl::TilingCodeGenImpl(const std::string &tiling_path) :
  tiling_data_(), tiling_func_(), output_path_(tiling_path) {}

Status TilingCodeGenImpl::GenTiling(const TilingModelInfo &tiling_model_info) {
  auto status = GenTilingData(tiling_model_info);
  if (status != SUCCESS) {
    ATTLOGE(status,"Generate tiling data failed.");
    return status;
  }
  tiling_func_.AddLine("#include \"tiling_data.h\"");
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
  tiling_func_.AddLine(tiling_data_check_func_.GetOutputStr());
  GenEntrance(tiling_model_info);
  tiling_func_.AddLine("} // namespace att");
  tiling_func_.SaveToFile(output_path_ + kTilingFuncFileName);
  return SUCCESS;
}

inline void DefineSetValue(CodePrinter& printer, const std::string& var_name,
                           const std::string& type_name = "")
{
  const std::string real_type_name = type_name.empty() ? "uint32_t" : type_name;
  printer.DefineFuncBegin("void", "set_" + var_name, "const " + real_type_name + " value");
  printer.AddLine(var_name + " = value;");
  printer.DefineFuncEnd();
}

inline void DefineGetValue(CodePrinter& printer, const std::string& var_name,
                           const std::string& type_name = "")
{
  const std::string real_type_name = type_name.empty() ? "uint32_t" : type_name;
  printer.AddLine(real_type_name + " get_" + var_name + "() const");
  printer.AddLine("{");
  printer.AddLine("  return " + var_name + ";");
  printer.AddLine("}");
}

inline std::vector<std::string> GetVarsNames(const std::vector<Expr>& vars)
{
  std::vector<std::string> var_names;
  for (const auto& var : vars) {
    var_names.emplace_back(var->Str());
  }
  return var_names;
}

inline std::vector<std::string> GetVarsValidCond(const std::vector<std::pair<Expr,
                                                                             std::pair<int64_t, int64_t>>> &vars_range)
{
  std::vector<std::string> var_cond;
  for (const auto &var : vars_range) {
    if ((var.second.first != -1) && (var.second.first <= var.second.second)) {
      auto var_name = "tiling_data." + var.first->Str();
      auto valid_cond = "(" + var_name + " < " + std::to_string(var.second.first) + ") || (" +
                        var_name + " > " + std::to_string(var.second.second) + ")";
      var_cond.emplace_back(valid_cond);
    }
  }
  return var_cond;
}

inline std::vector<std::string> GetHardwareNames(const std::map<HardwareDef, Expr>& scopes)
{
  std::vector<std::string> scope_names;
  for (const auto& scope : scopes) {
    scope_names.emplace_back(BaseTypeUtils::DumpHardware(scope.first));
  }
  return scope_names;
}

inline std::vector<std::string> GetConstVarNames(const std::map<Expr, uint32_t>& const_vars)
{
  std::vector<std::string> const_var_names;
  for (const auto& const_var : const_vars) {
    const_var_names.emplace_back(const_var.first->Str());
  }
  return const_var_names;
}

void WriteTilingDataELement(CodePrinter& printer, std::set<std::string>& tiling_data_vars,
                            const std::vector<std::string>& var_names)
{
  for (const auto& var_name : var_names) {
    const auto iter = tiling_data_vars.find(var_name);
    if (iter == tiling_data_vars.end()) {
      printer.AddLine(std::string("  uint32_t ") + var_name + ";");
      DefineSetValue(printer, var_name);
      DefineGetValue(printer, var_name);
      tiling_data_vars.insert(var_name);
    }
  }
}

void WriteOptionalAtt(CodePrinter& printer, std::set<std::string>& tiling_data_vars,
                      const std::vector<Optional>& optionals)
{
  for (const auto& optional : optionals) {
    const std::string var_name = optional.optional_name.empty() ? std::string("optional_att") +
      std::to_string(optional.idx) : optional.optional_name;
    const auto iter = tiling_data_vars.find(var_name);
    if (iter == tiling_data_vars.end()) {
      printer.AddLine(std::string("  " + optional.data_type + " ") + var_name + ";");
      DefineSetValue(printer, var_name, optional.data_type);
      DefineGetValue(printer, var_name, optional.data_type);
      tiling_data_vars.insert(var_name);
    }
  }
}
#ifdef API_TILING_GEN
void WriteTilingDataELement(CodePrinter& printer, std::set<std::string>& tiling_data_vars,
                            const std::map<std::string, std::pair<std::string, std::string>>& var_names)
{
  for (const auto& var_name : var_names) {
    const auto iter = tiling_data_vars.find(var_name.second.second);
    if (iter == tiling_data_vars.end()) {
      printer.AddLine(var_name.second.second + " " + var_name.second.first + ";");
      tiling_data_vars.insert(var_name.second.first);
    }
  }
}
#endif

void WritePlatformFunc(CodePrinter &printer) {
  printer.AddLine("  auto platformInfoPtr = context->GetPlatformInfo();");
  printer.AddLine("  if (platformInfoPtr == nullptr) {");
  printer.AddLine("    ATT_LOG(\"platformInfoPtr is nullptr!\");");
  printer.AddLine("    return FAILED;");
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
}

void WriteCheckFunc(CodePrinter &printer, ArgsManager &args_manager) {
  // 获取输入数据有效值
  auto input_vars_cond = GetVarsValidCond(args_manager.GetInputVarsRange());
  uint32_t tiling_id = args_manager.GetTilingCaseId();
  auto optional_atts = args_manager.GetOptionalAtts();

  printer.AddLine("#ifdef OPEN_TILING_CTX");
  printer.AddLine("Status TilingVarsValidCheck" + std::to_string(tiling_id) + "(TilingData &tiling_data, gert::TilingContext *context)");
  printer.AddLine("#else");
  printer.AddLine("Status TilingVarsValidCheck" + std::to_string(tiling_id) + "(TilingData &tiling_data)");
  printer.AddLine("#endif");
  printer.AddLine("{");
  printer.AddLine("#ifdef OPEN_TILING_CTX");
  WritePlatformFunc(printer);
  printer.AddLine("  auto attrs = context->GetAttrs();");
  for (const auto &optional_att : optional_atts) {
    auto var_name = optional_att.optional_name + "_ptr";
    printer.AddLine("  auto " + var_name + " = attrs->GetAttrPointer<" +
                    optional_att.data_type + ">(" + std::to_string(optional_att.idx) + "U);");
    printer.AddLine("  if (" + var_name + " == nullptr) {");
    printer.AddLine("    ATT_LOG(\"" + var_name + " is nullptr!\");");
    printer.AddLine("    return FAILED;");
    printer.AddLine("  }");
    printer.AddLine("  " + optional_att.data_type + " " + optional_att.optional_name + " = *" + var_name + ";");
    auto valid_cond = "(" + optional_att.optional_name + " < " + optional_att.min_value + ") || (" +
                      optional_att.optional_name + " > " + optional_att.max_value + ")";
    printer.AddLine("  if (" + valid_cond + ") {");
    printer.AddLine("    ATT_LOG(\"" + valid_cond + ", invalid optional att!\");");
    printer.AddLine("    return FAILED;");
    printer.AddLine("  }");
  }
  printer.AddLine("#endif");
  for (const auto &var_cond : input_vars_cond) {
    printer.AddLine("  if (" + var_cond + ") {");
    printer.AddLine("    ATT_LOG(\"" + var_cond + ", invalid input var!\");");
    printer.AddLine("    return FAILED;");
    printer.AddLine("  }");
  }
  printer.AddLine("  return SUCCESS;");
  printer.AddLine("}");
}

void WriteAssignAttAndOutputSize(CodePrinter &printer, const ModelInfo &model_info) {
  // 获取输入数据有效值
  uint32_t tiling_id = model_info.tiling_case_id;
  auto optional_atts = model_info.optional_atts;

  printer.AddLine("#ifdef OPEN_TILING_CTX");
  printer.AddLine("void AssignAttAndOutputSize" + std::to_string(tiling_id) + "(TilingData &tiling_data, gert::TilingContext *context)");
  printer.AddLine("{");
  printer.AddLine("  auto attrs = context->GetAttrs();");
  for (const auto &optional_att : optional_atts) {
    auto var_name = optional_att.optional_name + "_ptr";
    printer.AddLine("  auto " + var_name + " = attrs->GetAttrPointer<" +
                    optional_att.data_type + ">(" + std::to_string(optional_att.idx) + "U);");
    printer.AddLine("  " + optional_att.data_type + " " + optional_att.optional_name + " = *" + var_name + ";");
    printer.AddLine("  tiling_data." + optional_att.optional_name + " = " + optional_att.optional_name + ";");
  }
  for (uint32_t output_index = 0U; output_index < model_info.output_size; output_index++) {
    printer.AddLine("  tiling_data." + std::string("output") + std::to_string(output_index)
        + "_total_size = context->GetOutputShape(" + std::to_string(output_index)
        + ")->GetStorageShape().GetShapeSize();");
    printer.AddLine("  tiling_data." + std::string("output") + std::to_string(output_index)
        + "_single_core_size = context->GetOutputShape(" + std::to_string(output_index)
        + ")->GetStorageShape().GetShapeSize() / tiling_data.CORENUM;");
  }
  printer.AddLine("}");
  printer.AddLine("#endif");
}

void TilingCodeGenImpl::GenContainerParam(const ModelInfo &model_info,
                                          std::set<std::string> &tiling_data_vars) {
  std::vector<std::string> containers_name;
  for (const auto &container : model_info.container_exprs) {
    containers_name.emplace_back(container.first);
  }
  WriteTilingDataELement(tiling_data_, tiling_data_vars, containers_name);
}

#ifdef AXES_TILING_DATA_GEN
void WriteCoreParamData(const ModelInfo &model_info, CodePrinter &printer, std::set<std::string> &tiling_data_vars) {
  // TODO add struct
  const auto &tling_args = AxesTilingDataManager::Instance().GetAxesTilingDataNames(model_info.tiling_case_id);
  for (const auto &tiling_data_name : tling_args) {
    printer.AddLine(tiling_data_name.second);
    WriteTilingDataELement(printer, tiling_data_vars, {tiling_data_name.first});
    ATTLOGD("Write tiling data: name[%s]", tiling_data_name.first.c_str());
  }
}
#endif

void TilingCodeGenImpl::GenTensorParam(const ModelInfo &model_info,
                                       std::set<std::string> &tiling_data_vars) {
  std::vector<std::string> tensors_name;
  for (const auto &tensor : model_info.tensor_exprs) {
    tensors_name.emplace_back(tensor.first);
  }
  WriteTilingDataELement(tiling_data_, tiling_data_vars, tensors_name);
}

void TilingCodeGenImpl::GenOptionParam(const ModelInfo &model_info,
                                       std::set<std::string> &tiling_data_vars) {
  GenContainerParam(model_info, tiling_data_vars);
  GenTensorParam(model_info, tiling_data_vars);
}

void TilingCodeGenImpl::GenTilingDataHead() {
  tiling_data_.AddLine("#ifndef ATT_TILING_DATA_H_");
  tiling_data_.AddLine("#define ATT_TILING_DATA_H_");
  tiling_data_.AddLine("#include <stdint.h>");
  tiling_data_.AddLine("namespace optiling {");
  tiling_data_.AddLine("#define Status uint64_t");
  tiling_data_.AddLine("#define SUCCESS 0U");
  tiling_data_.AddLine("#define FAILED 1U");
  tiling_data_.AddLine("struct TilingData {");
}

void TilingCodeGenImpl::GenTilingDataTail() {
  tiling_data_.AddLine("};");
  tiling_data_.AddLine("Status GetTiling(TilingData &tiling_data, uint32_t tilingCaseId);");
  tiling_data_.AddLine("} // namespace att");
  tiling_data_.AddLine("#endif");
}

Status TilingCodeGenImpl::GenTilingData(const TilingModelInfo &tiling_model_info) {
  GenTilingDataHead();
  std::set<std::string> tiling_data_vars;
  for (const auto &model_info : tiling_model_info) {
    ArgsManager args_manager(model_info);
    const auto status = args_manager.Process(false);
    if (!status) {
      ATTLOGE(FAILED, "Args manager process failed.");
      return FAILED;
    }
    tiling_data_.AddLine(std::string("  // input of tiling_data") +
      std::to_string(args_manager.GetTilingCaseId()));
    auto input_vars = GetVarsNames(args_manager.GetInputVars());
    WriteTilingDataELement(tiling_data_, tiling_data_vars, input_vars);
    tiling_data_.AddLine(std::string("  // output of tiling_data") +
      std::to_string(args_manager.GetTilingCaseId()));
    auto search_vars = GetVarsNames(args_manager.GetSearchableVars());
    WriteTilingDataELement(tiling_data_, tiling_data_vars, search_vars);
    auto scope_names = GetHardwareNames(args_manager.GetTotalHardwareCons());
    WriteTilingDataELement(tiling_data_, tiling_data_vars, scope_names);
    auto const_vars = GetConstVarNames(args_manager.GetConstVars());
    WriteTilingDataELement(tiling_data_, tiling_data_vars, const_vars);
#ifdef API_TILING_GEN
    auto api_tiling_data = ApiTilingMgr::Instance().GetApiTilingDataType(model_info.tiling_case_id);
    WriteTilingDataELement(tiling_data_, tiling_data_vars, api_tiling_data);
#endif
#ifdef AXES_TILING_DATA_GEN
    // 轴对应的TilingData相关参数
    WriteCoreParamData(model_info, tiling_data_, tiling_data_vars);
#endif
    WriteCheckFunc(tiling_data_check_func_, args_manager);
    WriteAssignAttAndOutputSize(tiling_data_check_func_, model_info);
    GenOptionParam(model_info, tiling_data_vars);
    std::vector<std::string> gm_size_tiling_data;
    gm_size_tiling_data.emplace_back("gm_size");
    for (uint32_t output_index = 0; output_index < model_info.output_size; output_index++) {
      std::string output_total_size_name = std::string("output") + std::to_string(output_index)
        + "_total_size";
      std::string output_single_core_size_name = std::string("output") + std::to_string(output_index)
        + "_single_core_size";
      gm_size_tiling_data.emplace_back(output_total_size_name);
      gm_size_tiling_data.emplace_back(output_single_core_size_name);
    }
    WriteTilingDataELement(tiling_data_, tiling_data_vars, gm_size_tiling_data);
    WriteOptionalAtt(tiling_data_, tiling_data_vars, model_info.optional_atts);
  }
  GenTilingDataTail();
  tiling_data_.SaveToFile(output_path_ + kTilingDataFileName);
  return SUCCESS;
}

void TilingCodeGenImpl::GenCommonCode() {
  tiling_func_.AddLine("class TilingCaseImpl {");
  tiling_func_.AddLine(" public:");
  tiling_func_.AddLine("#ifdef OPEN_TILING_CTX\n");
  tiling_func_.AddLine("  virtual Status DoTiling(TilingData &tiling_data, gert::TilingContext *context) = 0;");
  tiling_func_.AddLine("#else");
  tiling_func_.AddLine("  virtual Status DoTiling(TilingData &tiling_data) = 0;");
  tiling_func_.AddLine("#endif");
  tiling_func_.AddLine("};");
  tiling_func_.AddLine("using TilingCaseImplPtr = std::shared_ptr<TilingCaseImpl>;");
}

void TilingCodeGenImpl::GenEntranceHead() {
  tiling_func_.AddLine("#ifdef OPEN_TILING_CTX");
  tiling_func_.AddLine("Status GetTiling(TilingData &tiling_data, gert::TilingContext *context, uint32_t tilingCaseId) {");
  tiling_func_.AddLine("#else");
  tiling_func_.AddLine("Status GetTiling(TilingData &tiling_data, uint32_t tilingCaseId) {");
  tiling_func_.AddLine("#endif");
  tiling_func_.AddLine("  TilingCaseImplPtr tilingCaseImplPtr;");
  tiling_func_.AddLine("  switch(tilingCaseId) {");
}

void TilingCodeGenImpl::GenEntranceTail() {
  tiling_func_.AddLine("    default:");
  tiling_func_.AddLine("      return FAILED;");

  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("#endif");
  tiling_func_.AddLine("  return SUCCESS;");

  tiling_func_.AddLine("}");
}

void TilingCodeGenImpl::GenEntrance(const TilingModelInfo &tiling_model_info) {
  GenEntranceHead();
  for (const auto &model_info : tiling_model_info) {
    ArgsManager args_manager(model_info);
    auto tiling_id_str = std::to_string(args_manager.GetTilingCaseId());
    tiling_func_.AddLine(std::string("    case ") + tiling_id_str + std::string("u:"));
    tiling_func_.AddLine("#ifdef OPEN_TILING_CTX");
    tiling_func_.AddLine("      if (TilingVarsValidCheck" + tiling_id_str + "(tiling_data, context) != SUCCESS) {");
    tiling_func_.AddLine("#else");
    tiling_func_.AddLine("      if (TilingVarsValidCheck" + tiling_id_str + "(tiling_data) != SUCCESS) {");
    tiling_func_.AddLine("#endif");
    tiling_func_.AddLine("        return FAILED;");
    tiling_func_.AddLine("      }");
    tiling_func_.AddLine("      tilingCaseImplPtr = std::make_shared<TilingCase" +
      tiling_id_str + "Impl>();");
    tiling_func_.AddLine("      break;");
  }
  tiling_func_.AddLine("    default:");
  tiling_func_.AddLine("      return FAILED;");

  tiling_func_.AddLine("  }");

  tiling_func_.AddLine("  if (tilingCaseImplPtr == nullptr) {");
  tiling_func_.AddLine("    return FAILED;");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("#ifdef OPEN_TILING_CTX");
  tiling_func_.AddLine("  const auto ret = tilingCaseImplPtr->DoTiling(tiling_data, context);");
  tiling_func_.AddLine("#else");
  tiling_func_.AddLine("  const auto ret = tilingCaseImplPtr->DoTiling(tiling_data);");
  tiling_func_.AddLine("#endif");
  tiling_func_.AddLine("  if (ret != SUCCESS) {");
  tiling_func_.AddLine("    return ret;");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("#ifdef OPEN_TILING_CTX");
  tiling_func_.AddLine("  switch(tilingCaseId) {");
  for (const auto &model_info : tiling_model_info) {
    auto tiling_id_str = std::to_string(model_info.tiling_case_id);
    tiling_func_.AddLine(std::string("    case ") + tiling_id_str + std::string("u:"));
    tiling_func_.AddLine("      AssignAttAndOutputSize" + tiling_id_str + "(tiling_data, context);");
    tiling_func_.AddLine("      break;");
  }
  GenEntranceTail();
}
} // namespace att

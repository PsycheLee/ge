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
#include "gen_exec_tiling_utils.h"
#include "graph/ascend_ir.h"
#include <map>
#include "code_printer.h"
#include "user_input_parser.h"
#include "graph/graph.h"
namespace att {
namespace {
constexpr char kTilingDataType[] = "TilingData";
inline std::string GetTilingDataType(const std::string &graph_name) {
  return "optiling::" + graph_name + kTilingDataType;
}
inline std::string SettingFuncName(const std::string &graph_name) {
  return graph_name + kTilingDataType + "SettingFunc";
}
inline std::string GetTilingDataSettingFunc(const std::string &graph_name) {
  return "Get" + SettingFuncName(graph_name);
}

void GenLicense(CodePrinter &code_printer) {
  code_printer.AddLine("/**");
  code_printer.AddLine(" * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.");
  code_printer.AddLine(" *");
  code_printer.AddLine(" * Licensed under the Apache License, Version 2.0 (the \"License\");");
  code_printer.AddLine(" * you may not use this file except in compliance with the License.");
  code_printer.AddLine(" * You may obtain a copy of the License at");
  code_printer.AddLine(" *");
  code_printer.AddLine(" * http://www.apache.org/licenses/LICENSE-2.0");
  code_printer.AddLine(" *");
  code_printer.AddLine(" * Unless required by applicable law or agreed to in writing, software");
  code_printer.AddLine(" * distributed under the License is distributed on an \"AS IS\" BASIS,");
  code_printer.AddLine(" * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.");
  code_printer.AddLine(" * See the License for the specific language governing permissions and");
  code_printer.AddLine(" * limitations under the License.");
  code_printer.AddLine(" */");
}

void GenSTHead(const std::map<uint32_t, std::map<std::string, std::vector<std::string>>> &keys_to_axes_names,
               CodePrinter &code_printer) {
  GenLicense(code_printer);
  code_printer.AddInclude("functional");
  code_printer.AddInclude("map");
  code_printer.AddInclude("checker.h");
  code_printer.AddInclude("tiling_data.h");
  code_printer.AddInclude("user_input_parser.h");
  code_printer.AddLine("using namespace att;");
  for (const auto &iter1 : keys_to_axes_names) {
    for (const auto &iter2 : iter1.second) {
      code_printer.AddLine("using TilingFunction = std::function<void(const uint32_t, optiling::" + iter2.first +
                           std::string(kTilingDataType) + " &)>;");
    }
  }
}

void GenGetSettingFunc(const std::map<uint32_t, std::map<std::string, std::vector<std::string>>> &keys_to_axes_names,
                       CodePrinter &code_printer) {
  for (const auto &iter1 : keys_to_axes_names) {
    const auto &key = iter1.first;
    for (const auto &iter2 : iter1.second) {
      const auto &graph_name = iter2.first;
      code_printer.AddLine("TilingFunction " + GetTilingDataSettingFunc(graph_name) +
                           "(const uint32_t key, const std::string &axis_name) {");
      code_printer.AddLine("  const auto iter = g_" + graph_name +
                           "_tiling_data_setting_func.find(std::to_string(key) + axis_name);");
      code_printer.AddLine("  if (iter == g_" + graph_name + "_tiling_data_setting_func.cend()) {");
      code_printer.AddLine("    return nullptr;");
      code_printer.AddLine("  }");
      code_printer.AddLine("  return iter->second;");
      code_printer.AddLine("}");
    }
  }
}

void GenMainEntrance(CodePrinter &code_printer) {
  code_printer.AddLine("int main(int32_t argc, char *argv[]) {");
  code_printer.AddLine("  ST_ASSERT_TRUE(argc == 2, \"Get argc[%d] is invalid, valid range is 2.\", argc);");
  code_printer.AddLine("  // get json name");
  code_printer.AddLine("  const std::string input_file = argv[1];");
  code_printer.AddLine("  ST_ASSERT_TRUE(UserInputParser::CheckInputValid(input_file), \"Input file is invalid.\");");
  code_printer.AddLine("  const auto &file_context = UserInputParser::ReadFileToString(input_file);");
  code_printer.AddLine("  UserInput user_input;");
  code_printer.AddLine("  ST_ASSERT_SUCCESS(UserInputParser::FromJson(file_context, user_input),");
  code_printer.AddLine(
      "                     \"Parser user input failed, input_file[%s], file_context[%s].\", input_file.c_str(),"
      "                                file_context.c_str());");
}

void GenHardwareInfo(CodePrinter &code_printer) {
  code_printer.AddLine("      // TODO hardware info can be modified by user");
  code_printer.AddLine("      tiling_data.set_block_dim(48);");
  code_printer.AddLine("      tiling_data.set_ub_size(184 * 1024);");
  code_printer.AddLine("      tiling_data.set_hbm_size(180 * 1024 * 1024);");
}

void GenSetTilingData(const std::string &graph_name, CodePrinter &code_printer) {
  code_printer.AddLine("      for (const auto &axis : input_shape.axes) {");
  code_printer.AddLine("        const auto &axis_name = axis.first;");
  code_printer.AddLine("        const uint32_t axis_size = axis.second;");
  code_printer.AddLine("        const auto set_tiling_data = " + GetTilingDataSettingFunc(graph_name) +
                       "(input_shape.tiling_key, axis_name);");
  code_printer.AddLine("        if (set_tiling_data != nullptr) {");
  code_printer.AddLine("          set_tiling_data(axis_size, tiling_data);");
  code_printer.AddLine("        } else {");
  code_printer.AddLine(
      "          ATTLOGE(FAILED, \"Error:failed to get tiling data setting func, axis name[%s]\", axis_name.c_str());");
  code_printer.AddLine("          return FAILED;");
  code_printer.AddLine("        }");
  code_printer.AddLine("      }");
}

void GenGetTiling(CodePrinter &code_printer) {
  code_printer.AddLine("      if (optiling::GetTiling(tiling_data, input_shape.tiling_key)) {");
  code_printer.AddLine(
      "        ATTLOGI(\"Get tiling info successfully, you can print some data what you want to see.\");");
  code_printer.AddLine("        // TODO output can be modified by user");
  code_printer.AddLine("        ATTLOGI(\"Get tiling data info of tiling key[%u]\", input_shape.tiling_key);");
  code_printer.AddLine("      } else {");
  code_printer.AddLine(
      "        ATTLOGE(FAILED, \"Error:failed to get tiling, tiling_key[%u]!\", input_shape.tiling_key);");
  code_printer.AddLine(
      "        return FAILED;");
  code_printer.AddLine("      }");
}

void GenMainFunc(const std::map<uint32_t, std::map<std::string, std::vector<std::string>>> &keys_to_axes_names,
                 CodePrinter &code_printer) {
  GenMainEntrance(code_printer);
  code_printer.AddLine("  for (const auto &input_shape : user_input.input_shapes) {");
  size_t tiling_id = keys_to_axes_names.size();
  for (const auto &iter1 : keys_to_axes_names) {
    const uint32_t key = iter1.first;
    if (tiling_id == keys_to_axes_names.size()) {
      code_printer.AddLine("    if (input_shape.tiling_key == " + std::to_string(key) + ") {");
    } else {
      code_printer.AddLine("    } else if (input_shape.tiling_key == " + std::to_string(key) + ") {");
    }
    for (const auto &iter2 : iter1.second) {
      const auto &graph_name = iter2.first;
      code_printer.AddLine("      " + GetTilingDataType(graph_name) + " tiling_data;");
      GenHardwareInfo(code_printer);
      GenSetTilingData(graph_name, code_printer);
      GenGetTiling(code_printer);
    }
    tiling_id--;
    if (tiling_id == 0UL) {
      code_printer.AddLine("    } else {");
      code_printer.AddLine("      ATTLOGE(-1, \"Error:failed to get tiling key[%u]!\", input_shape.tiling_key);");
      code_printer.AddLine("      return FAILED;");
      code_printer.AddLine("    }");
    }
  }
  code_printer.AddLine("  }");
  code_printer.AddLine("  return SUCCESS;");
  code_printer.AddLine("}");
}

void GenSetTilingAxisFunc(const std::map<uint32_t, std::map<std::string, std::vector<std::string>>> &keys_to_axes_names,
                          CodePrinter &code_printer) {
  int32_t count = 0;
  for (const auto &key_to_axes_names : keys_to_axes_names) {
    const auto key = key_to_axes_names.first;
    for (const auto &graph_name_to_axes_names : key_to_axes_names.second) {
      const auto &graph_name = graph_name_to_axes_names.first;
      for (const auto &axis_name : graph_name_to_axes_names.second) {
        const auto uniq_name = std::to_string(key) + axis_name;
        std::string func_define("void " + SettingFuncName(graph_name));
        func_define.append(uniq_name).append("(const uint32_t axis_size, " + GetTilingDataType(graph_name) +
                                             " &tiling_data) {");
        code_printer.AddLine(func_define);
        std::string func_impl("  tiling_data.set_" + axis_name + "(axis_size);");
        code_printer.AddLine(func_impl);
        code_printer.AddLine("}");
        count++;
      }
    }
  }
  for (const auto &key_to_axes_names : keys_to_axes_names) {
    const auto key = key_to_axes_names.first;
    for (const auto &graph_name_to_axes_names : key_to_axes_names.second) {
      const auto &graph_name = graph_name_to_axes_names.first;
      code_printer.AddLine("static std::map<std::string, TilingFunction> g_" + graph_name +
                           "_tiling_data_setting_func = {");
      for (const auto &axis_name : graph_name_to_axes_names.second) {
        std::string uniq_name = std::to_string(key) + axis_name;
        std::string key_value_define("  {\"" + uniq_name + "\", " + SettingFuncName(graph_name) + uniq_name + "}");
        count--;
        if (count != 0) {
          key_value_define.append(",");
        }
        code_printer.AddLine(key_value_define);
      }
    }
  }
  code_printer.AddLine("};");
}

std::map<int64_t, std::string> GetIdsToVarNames(const ge::AscGraph &graph) {
  std::map<int64_t, std::string> id_to_var_name;
  for (const auto &var : graph.GetAllSizeVar()) {
    id_to_var_name[var->id] = var->name;
  }
  return id_to_var_name;
}

std::map<uint32_t, std::map<std::string, std::vector<std::string>>> GetKeysToOriginalAxisNames(
    const std::vector<std::pair<uint32_t, ge::AscGraph>> &keys_to_graphs) {
  std::map<uint32_t, std::map<std::string, std::vector<std::string>>> keys_to_axes_names;
  for (const auto &key_to_graph : keys_to_graphs) {
    const auto tiling_key = key_to_graph.first;
    const auto &graph = key_to_graph.second;
    const std::map<int64_t, std::string> id_to_var_name = GetIdsToVarNames(graph);
    for (auto &axis_info : graph.GetAllAxis()) {
      if (axis_info->type == static_cast<int32_t>(ascir::Axis::AXIS_TYPE_ORIGINAL)) {
        const auto &iter = id_to_var_name.find(axis_info->id);
        if (iter != id_to_var_name.cend()) {
          keys_to_axes_names[tiling_key][graph.GetName()].emplace_back(iter->second);
        }
      }
    }
  }
  return keys_to_axes_names;
}
}  // namespace

Status GenExecTilingUtils::GenInputJson(const std::vector<std::pair<uint32_t, ge::AscGraph>> &keys_to_graphs,
                                        const std::string &output_path) {
  constexpr int32_t kAxisDefaultSize = 1;
  UserInput user_input;
  for (const auto &key_to_graph : keys_to_graphs) {
    const auto &graph = key_to_graph.second;
    InputShape input_shape;
    input_shape.tiling_key = key_to_graph.first;
    const std::map<int64_t, std::string> id_to_var_name = GetIdsToVarNames(graph);
    for (auto &axis_info : graph.GetAllAxis()) {
      if (axis_info->type == static_cast<int32_t>(ascir::Axis::AXIS_TYPE_ORIGINAL)) {
        const auto &iter = id_to_var_name.find(axis_info->id);
        if (iter != id_to_var_name.cend()) {
          input_shape.axes.emplace_back(iter->second, kAxisDefaultSize);
        }
      }
    }
    user_input.input_shapes.emplace_back(input_shape);
  }
  const auto output_json = UserInputParser::ToJson(user_input);
  CodePrinter code_printer;
  code_printer.AddLine(output_json);
  constexpr char kInputJsonName[] = "input_shapes.json";
  code_printer.SaveToFile(output_path + kInputJsonName);
  return SUCCESS;
}

Status GenExecTilingUtils::GenExecFunc(const std::vector<std::pair<uint32_t, ge::AscGraph>> &keys_to_graphs,
                                       const std::string &output_path) {
  CodePrinter code_printer;
  const auto &keys_to_axes_names = GetKeysToOriginalAxisNames(keys_to_graphs);
  GenSTHead(keys_to_axes_names, code_printer);
  GenSetTilingAxisFunc(keys_to_axes_names, code_printer);
  GenGetSettingFunc(keys_to_axes_names, code_printer);
  GenMainFunc(keys_to_axes_names, code_printer);
  constexpr char kTilingFuncStName[] = "tiling_func_st.cpp";
  code_printer.SaveToFile(output_path + kTilingFuncStName);
  return SUCCESS;
}
}  // namespace att

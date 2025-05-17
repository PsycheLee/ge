/**
 * Copyright (C) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed unde the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the license is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */
#include "base_types_printer.h"

namespace ge {
void to_json(nlohmann::json &j, const Expression &arg) {
  auto expr = arg.IsValid() ? "" : std::string(arg.Str().get());
  j = nlohmann::json{
      {expr},
  };
}
}
namespace att {
const std::string AddAnotationBlock(std::string strs, std::string indent) {
  std::string str = indent + "/*\n" + strs + indent + "*/\n";
  return str;
}
const std::string AddAnotationLine(std::string strs, std::string indent) {
  std::string str = indent + "// " + strs;
  return str;
}

const std::string GenCheckNull(const std::string var, const std::string indent, bool return_ptr) {
  std::string general_solver = "";
  general_solver += indent + "if (" + var + " == nullptr)\n";
  general_solver += indent + "{\n";
  general_solver += indent + "    OP_LOGW(OP_NAME, \"Create " + var + " failed.\");\n";
  if (return_ptr) {
    general_solver += indent + "    return nullptr;\n";
  } else {
    general_solver += indent + "    return false;\n";
  }
  general_solver += indent + "}\n";
  return general_solver;
}

const std::string GenNullThrow(const std::string var, const std::string indent) {
  std::string general_solver = "";
  general_solver += indent + "if (" + var + " == nullptr)\n";
  general_solver += indent + "{\n";
  general_solver += indent + "    throw \"Create " + var + " failed.\";\n";
  general_solver += indent + "}\n";
  return general_solver;
}

void ScanContainer(const Expr &container, const Expr &container_expr, std::set<std::string> &arg_names, ExprExprMap &param_map) {
  for (const auto &arg : container_expr.FreeSymbols()) {
    arg_names.insert(Str(arg));
  }
  param_map[container] = container_expr;
}

void AnalysisArg(const Expr &arg, const ExprExprMap &container_expr, std::set<std::string> &arg_names, ExprExprMap &param_map) {
  if (arg.GetExprType() == ge::ExprType::kExprVariable) {
    auto iter1 = container_expr.find(arg);
    if (iter1 != container_expr.end()) {
      ScanContainer(arg, iter1->second, arg_names, param_map);
    } else {
      arg_names.insert(Str(arg));
    }
  }
}

const std::string GenRelatedVars(const std::vector<Expr> &funcs, const ExprExprMap &container_expr) {
  std::string ret;
  std::set<std::string> arg_names;
  ExprExprMap params_map;
  std::string core_num = BaseTypeUtils::DumpHardware(HardwareDef::CORENUM);
  for (const auto &func : funcs) {
    for (const auto &arg : func.FreeSymbols()) {
      AnalysisArg(arg, container_expr, arg_names, params_map);
    }
  }
  for (const auto &arg_name : arg_names) {
    ret += "    double " + arg_name + " = tiling_data.get_" + arg_name + "();\n";
  }
  for (const auto &pair : params_map) {
    ret += "    double " + Str(pair.first) + " = " + Str(pair.second) + ";\n";
  }
  return ret;
}
}  // namespace att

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
void HighPerfTilingCodeGenImpl::GenContainerOrTensorOccupyCode(
  std::string &func_call_code, std::string &func_define_code,
  const std::map<std::string, Expr> &expr_map,
  std::set<std::string> &var_names) {
  for (const auto &container_expr_item : expr_map) {
    const auto &var_name = container_expr_item.first;
    const auto &var_expr = container_expr_item.second;
    if (var_names.find(var_name) == var_names.end()) {
        func_call_code += std::string("    Set") + var_name + "(tiling_data);\n";
        func_define_code += "  void Set" + var_name + "(" + config_.tiling_data_type_name + " &tiling_data) {\n";
        std::set<std::string> define_vars;
        for (const auto &origin_var : var_expr->GetPrimaryArgs()) {
          if ((origin_var->GetExprType() == ExprType::EXPR_CONSTANT) ||
              (define_vars.find(origin_var->Str()) != define_vars.end())) {
            continue;
          }
          func_define_code += std::string("    const auto " + origin_var->Str() +
            " = tiling_data.get_") + origin_var->Str() + "();\n";
          define_vars.insert(origin_var->Str());
        }
        func_define_code += std::string("    tiling_data.set_") + var_name + "(" + var_expr->Str() + ");\n";
        func_define_code += "  }\n";
        var_names.insert(var_name);
    }
  }
}
void HighPerfTilingCodeGenImpl::GenOptionParamCode(const ModelInfo &model_info) {
  std::string func_call_code;
  std::string func_define_code;
  std::set<std::string> var_names;
  GenContainerOrTensorOccupyCode(func_call_code, func_define_code,
                                 model_info.container_exprs, var_names);
  GenContainerOrTensorOccupyCode(func_call_code, func_define_code,
                                 model_info.tensor_exprs, var_names);
  const auto iter = model_info.hardware_cons.find(HardwareDef::GM);
  if (iter != model_info.hardware_cons.end()) {
    std::map<std::string, Expr> hardware_expr;
    hardware_expr["gm_size"] = iter->second;
    GenContainerOrTensorOccupyCode(func_call_code, func_define_code,
                                   hardware_expr, var_names);
  }
  tiling_func_.AddLine(" private:");
  tiling_func_.AddLine(func_define_code);
  tiling_func_.AddLine("  void ComputeOptionParam(" + config_.tiling_data_type_name + " &tiling_data) {");
  tiling_func_.AddLine(func_call_code);
  tiling_func_.AddLine("  }");
}

Status HighPerfTilingCodeGenImpl::GenTilingSolver(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  SolverPassManager solver_pass_manager(args_manager, args_manager.GetTilingCaseId(),
                                        config_.tiling_data_type_name);
  const auto codes = solver_pass_manager.GenPass();
  if (config_.gen_extra_infos) {
  #ifdef API_TILING_GEN
    tiling_func_.AddLine("#ifdef OPEN_TILING_CTX");
    for (auto api_func : ApiTilingMgr::Instance().GetApiTilingFunc(model_info.tiling_case_id)) {
      tiling_func_.AddLine(api_func.second);
    }
    tiling_func_.AddLine("#endif");
  #endif
  #ifdef TILING_DATA_GEN
    for (auto &axes_tiling_data_impl :
        TilingDataManager::Instance().GetTilingFuncImpl(model_info.tiling_case_id)) {
      tiling_func_.AddLine(axes_tiling_data_impl);
    }
  #endif
  }
  tiling_func_.AddLine(codes.first);
  GenDerivedTilingCaseImplBefore(model_info);
  tiling_func_.AddLine(codes.second);
  if (config_.gen_extra_infos) {
    tiling_func_.AddLine("    ComputeOptionParam(tiling_data);");
  #ifdef API_TILING_GEN
    tiling_func_.AddLine("#ifdef OPEN_TILING_CTX");
    for (auto api_func : ApiTilingMgr::Instance().GetApiTilingFunc(model_info.tiling_case_id)) {
      tiling_func_.AddLine("\t" + api_func.first + ";");
    }
    tiling_func_.AddLine("#endif");
  #endif
  #ifdef  TILING_DATA_GEN
    tiling_func_.AddLine(TilingDataManager::Instance().GetTilingFuncInvoke(model_info.tiling_case_id));
  #endif
  }
  GenDerivedTilingCaseImplAfter();
  if (config_.gen_extra_infos) {
    GenOptionParamCode(model_info);
  }
  tiling_func_.AddLine("};");
  return SUCCESS;
}

void HighPerfTilingCodeGenImpl::GenCommonSolver(const TilingModelInfo &tiling_model_info)
{
  std::vector<ArgsManager> total_models;
  for (const auto &model_info : tiling_model_info) {
    ArgsManager args_manager(model_info);
    args_manager.Process(false);
    total_models.emplace_back(args_manager);
  }
  auto basic_solvers = SolverPassManager::GenCommonBaseClasses(total_models);
  tiling_func_.AddLine(basic_solvers);
}

void HighPerfTilingCodeGenImpl::GenDerivedTilingCaseImplBefore(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  tiling_func_.AddLine(std::string("class TilingCase") + std::to_string(args_manager.GetTilingCaseId())
    + "Impl : public TilingCaseImpl {");
  tiling_func_.AddLine(" public:");
  tiling_func_.AddLine("#ifdef OPEN_TILING_CTX");
  tiling_func_.AddLine("  bool DoTiling(double& obj, " + config_.tiling_data_type_name +
                       " &tiling_data, gert::TilingContext *context) override {");
  tiling_func_.AddLine("#else");
  tiling_func_.AddLine("  bool DoTiling(double& obj, " + config_.tiling_data_type_name +
                       " &tiling_data) override {");
  tiling_func_.AddLine("#endif");
}

void HighPerfTilingCodeGenImpl::GenDerivedTilingCaseImplAfter() {
    tiling_func_.AddLine("    return true;");
    tiling_func_.AddLine("  }");
}
}

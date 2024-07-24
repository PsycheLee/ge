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

namespace att {
namespace {
const std::string kTilingDataFileName = "tiling_data.h";
const std::string kTilingFuncFileName = "tiling_func.cpp";
}

TilingCodeGenImpl::TilingCodeGenImpl(const std::string &tiling_path) :
  tiling_data_(tiling_path + kTilingDataFileName), tiling_func_(tiling_path + kTilingFuncFileName) {}

Status TilingCodeGenImpl::GenTiling(const TilingModelInfo &tiling_model_info) {
  auto status = GenTilingData(tiling_model_info);
  if (status != SUCCESS) {
    ATTLOGE(status,"Generate tiling data failed.");
    return status;
  }
  tiling_func_.AddLine("#include \"tiling_data.h\"");
  tiling_func_.AddLine("#include <memory>");
  tiling_func_.AddLine("namespace att {");
  status = GenCommonCode();
  if (status != SUCCESS) {
    ATTLOGE(status, "Generate common code failed.");
    return status;
  }
  for (const auto &model_info : tiling_model_info) {
    status = GenTilingSolver(model_info);
    if (status != SUCCESS) {
      ATTLOGE(status, "Generate solver code failed.");
      return status;
    }
  }
  status = GenEntrance(tiling_model_info);
  if (status != SUCCESS) {
    ATTLOGE(status, "Generate entrance code failed.");
    return status;
  }
  tiling_func_.AddLine("} // namespace att");
  return SUCCESS;
}

Status TilingCodeGenImpl::GenTilingData(const TilingModelInfo &tiling_model_info) {
  tiling_data_.AddLine("#ifndef ATT_TILING_DATA_H_");
  tiling_data_.AddLine("#define ATT_TILING_DATA_H_");
  tiling_data_.AddLine("#include <stdint.h>");
  tiling_data_.AddLine("namespace att {");
  tiling_data_.AddLine("#define Status uint64_t");
  tiling_data_.AddLine("#define SUCCESS 0U");
  tiling_data_.AddLine("#define FAILED 1U");
  tiling_data_.AddLine("struct TilingData {");
  std::set<std::string> tiling_data_vars;
  for (const auto &model_info : tiling_model_info) {
    ArgsManager args_manager(model_info);
    const auto status = args_manager.Process();
    if (status != true) {
      ATTLOGE(status, "Args manager process failed.");
      return FAILED;
    }
    tiling_data_.AddLine(std::string("  // input of tilingData") +
      std::to_string(args_manager.GetTilingCaseId()));
    for (const auto &var : args_manager.GetInputVars()) {
      const auto iter = tiling_data_vars.find(var->Str());
      if (iter == tiling_data_vars.end()) {
        tiling_data_.AddLine(std::string("  uint32_t ") + var->Str() + ";");
        tiling_data_vars.insert(var->Str());
      }
    }
    tiling_data_.AddLine(std::string("  // output of tilingData") +
      std::to_string(args_manager.GetTilingCaseId()));
    for (const auto &var : args_manager.GetSearchableVars()) {
      const auto iter = tiling_data_vars.find(var->Str());
      if (iter == tiling_data_vars.end()) {
        tiling_data_.AddLine(std::string("  uint32_t ") + var->Str() + ";");
        tiling_data_vars.insert(var->Str());
      }
    }
  }
  tiling_data_.AddLine("};");
  tiling_data_.AddLine("Status GetTiling(TilingData &tilingData, uint32_t tilingCaseId);");
  tiling_data_.AddLine("} // namespace att");
  tiling_data_.AddLine("#endif");
  return SUCCESS;
}

Status TilingCodeGenImpl::GenCommonCode() {
  tiling_func_.AddLine("class TilingCaseImpl {");
  tiling_func_.AddLine(" public:");
  tiling_func_.AddLine("  virtual Status DoTiling(TilingData &tilingData) = 0;");
  tiling_func_.AddLine("};");
  tiling_func_.AddLine("using TilingCaseImplPtr = std::shared_ptr<TilingCaseImpl>;");
  return SUCCESS;
}

Status TilingCodeGenImpl::GenEntrance(const TilingModelInfo &tiling_model_info) {
  tiling_func_.AddLine("Status GetTiling(TilingData &tilingData, uint32_t tilingCaseId) {");
  tiling_func_.AddLine("  TilingCaseImplPtr tilingCaseImplPtr;");
  tiling_func_.AddLine("  switch(tilingCaseId) {");
  for (const auto &model_info : tiling_model_info) {
    ArgsManager args_manager(model_info);
    const auto status = args_manager.Process();
    if (status != true) {
      ATTLOGE(status, "Args manager process failed.");
      return FAILED;
    }
    tiling_func_.AddLine(std::string("    case ") + std::to_string(args_manager.GetTilingCaseId()) + std::string("u:"));
    tiling_func_.AddLine("      tilingCaseImplPtr = std::make_shared<TilingCase" +
      std::to_string(args_manager.GetTilingCaseId()) + "Impl>();");
    tiling_func_.AddLine("      break;");
  }
  tiling_func_.AddLine("    default:");
  tiling_func_.AddLine("      return FAILED;");

  tiling_func_.AddLine("  }");

  tiling_func_.AddLine("  if (tilingCaseImplPtr == nullptr) {");
  tiling_func_.AddLine("    return FAILED;");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  const auto ret = tilingCaseImplPtr->DoTiling(tilingData);");
  tiling_func_.AddLine("  if (ret != SUCCESS) {");
  tiling_func_.AddLine("    return ret;");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("  return SUCCESS;");

  tiling_func_.AddLine("}");
  return SUCCESS;
}
} // namespace att
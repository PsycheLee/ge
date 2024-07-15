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
const std::string tilingDataFileName = "tiling_data.h";
const std::string tilingFuncFileName = "tiling_func.cpp";
}

TilingCodeGenImpl::TilingCodeGenImpl(const std::string &tilingPath) :
  tilingData_(tilingPath + tilingDataFileName), tilingFunc_(tilingPath + tilingFuncFileName) {}

Status TilingCodeGenImpl::GenTiling(const TilingModelInfo &tilingModelInfo) {
  auto status = GenTilingData(tilingModelInfo);
  if (status != SUCCESS) {
    ATTLOGE(status,"Generate tiling data failed.");
    return status;
  }
  tilingFunc_.Print("#include \"tiling_data.h\"");
  tilingFunc_.Print("#include <memory>");
  tilingFunc_.Print("namespace att {");
  status = GenCommonCode();
  if (status != SUCCESS) {
    ATTLOGE(status, "Generate common code failed.");
    return status;
  }
  for (const auto &modelInfo : tilingModelInfo) {
    status = GenTilingSolver(modelInfo);
    if (status != SUCCESS) {
      ATTLOGE(status, "Generate solver code failed.");
      return status;
    }
  }
  status = GenEntrance(tilingModelInfo);
  if (status != SUCCESS) {
    ATTLOGE(status, "Generate entrance code failed.");
    return status;
  }
  tilingFunc_.Print("} // namespace att");
  return SUCCESS;
}

Status TilingCodeGenImpl::GenTilingData(const TilingModelInfo &tilingModelInfo) {
  tilingData_.Print("#ifndef ATT_TILING_DATA_H_");
  tilingData_.Print("#define ATT_TILING_DATA_H_");
  tilingData_.Print("#include <stdint.h>");
  tilingData_.Print("namespace att {");
  tilingData_.Print("#define Status uint64_t");
  tilingData_.Print("#define SUCCESS 0U");
  tilingData_.Print("#define FAILED 1U");
  tilingData_.Print("struct TilingData {");
  std::set<std::string> tilingDataVars;
  tilingData_.Print("// input of tilingData");
  for (const auto &modelInfo : tilingModelInfo) {
    ArgsManager argsManager(modelInfo);
    const auto status = argsManager.Process();
    if (status != SUCCESS) {
      ATTLOGE(status, "Args manager process failed.");
      return status;
    }
    for (const auto &var : argsManager.GetInputVars()) {
      const auto iter = tilingDataVars.find(var.Str());
      if (iter == tilingDataVars.end()) {
        tilingData_.Print(std::string("uint32_t ") + var.Str() + ";");
        tilingDataVars.insert(var.Str());
      }
    }
  }
  tilingData_.Print("// output of tilingData");
  for (const auto &modelInfo : tilingModelInfo) {
    ArgsManager argsManager(modelInfo);
    const auto status = argsManager.Process();
    if (status != SUCCESS) {
      ATTLOGE(status, "Args manager process failed");
      return status;
    }
    for (const auto &var : argsManager.GetSearchableVars()) {
      const auto iter = tilingDataVars.find(var.Str());
      if (iter == tilingDataVars.end()) {
        tilingData_.Print(std::string("uint32_t ") + var.Str() + ";");
        tilingDataVars.insert(var.Str());
      }
    }
  }
  tilingData_.Print("};");
  tilingData_.Print("Status GetTiling(TilingData &tilingData, uint32_t tilingCaseId);");
  tilingData_.Print("} // namespace att");
  tilingData_.Print("#endif");
  return SUCCESS;
}

Status TilingCodeGenImpl::GenCommonCode() {
  tilingFunc_.Print("class TilingCaseImpl {");
  tilingFunc_.Print(" public:");
  tilingFunc_.Print("  virtual Status DoTiling(TilingData &tilingData) = 0;");
  tilingFunc_.Print("};");
  tilingFunc_.Print("using TilingCaseImplPtr = std::shared_ptr<TilingCaseImpl>;");
  return SUCCESS;
}

Status TilingCodeGenImpl::GenEntrance(const TilingModelInfo &tilingModelInfo) {
  tilingFunc_.Print("Status GetTiling(TilingData &tilingData, uint32_t tilingCaseId) {");
  tilingFunc_.Print("  TilingCaseImplPtr tilingCaseImplPtr;");
  tilingFunc_.Print("  switch(tilingCaseId) {");
  for (const auto &modelInfo : tilingModelInfo) {
    ArgsManager argsManager(modelInfo);
    const auto status = argsManager.Process();
    if (status != SUCCESS) {
      ATTLOGE(status, "Args manager process failed.");
      return status;
    }
    tilingFunc_.Print(std::string("    case ") + std::to_string(argsManager.GetTilingCaseId()) + std::string("u:"));
    tilingFunc_.Print("      tilingCaseImplPtr = std::make_shared<TilingCase" +
      std::to_string(argsManager.GetTilingCaseId()) + "Impl>();");
    tilingFunc_.Print("      break;");
  }
  tilingFunc_.Print("    default:");
  tilingFunc_.Print("      return FAILED;");

  tilingFunc_.Print("  }");

  tilingFunc_.Print("  if (tilingCaseImplPtr == nullptr) {");
  tilingFunc_.Print("    return FAILED;");
  tilingFunc_.Print("  }");
  tilingFunc_.Print("  const auto ret = tilingCaseImplPtr->DoTiling(tilingData);");
  tilingFunc_.Print("  if (ret != SUCCESS) {");
  tilingFunc_.Print("    return ret;");
  tilingFunc_.Print("  }");
  tilingFunc_.Print("  return SUCCESS;");

  tilingFunc_.Print("}");
  return SUCCESS;
}
} // namespace att
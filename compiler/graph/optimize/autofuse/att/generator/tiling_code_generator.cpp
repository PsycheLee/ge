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

#include "tiling_code_generator.h"
#include <nlohmann/json.hpp>
#include "log.h"
#include "base/att_const_values.h"
#include "tiling_data_gen/tiling_data_generator.h"

inline std::string EnsureTrailingSlash(const std::string& path) {
  return path.back() == '/' ? path : path + "/";
}

namespace att {

Status TilingCodeGenerator::GenTilingCode(const std::string &op_type, const TilingModelInfo &model_infos,
                                          const TilingCodeGenConfig &config) {
  std::map<std::string, std::string> tiling_res;
  if (GenTilingCode(op_type, model_infos, config, tiling_res) != SUCCESS) {
    ATTLOGE(FAILED, "Gen tiling impl code failed.");
    return FAILED;
  }
  CodePrinter tiling_dumper;
  if (config.gen_tiling_data) {
    if (tiling_res.find(config.tiling_data_type_name) == tiling_res.end()) {
      ATTLOGE(FAILED, "Generate tiling data [%s] failed.", config.tiling_data_type_name.c_str());
      return FAILED;
    }
    tiling_dumper.AddLine(tiling_res.at(config.tiling_data_type_name));
    if (!config.path.empty()) {
      tiling_dumper.SaveToFile(EnsureTrailingSlash(config.path) + op_type + "_" + kDefaultTilingDataFileName);
    }
  }
  tiling_dumper.Reset();
  tiling_dumper.AddLine(tiling_res.at(kTilingFuncIdentify));
  if (!config.path.empty()) {
    tiling_dumper.SaveToFile(EnsureTrailingSlash(config.path) + op_type + "_" + kDefaultTilingFuncFileName);
  }
  return SUCCESS;
}

Status TilingCodeGenerator::GenTilingCode(const std::string &op_type, const TilingModelInfo &model_infos,
                                          const TilingCodeGenConfig &config,
                                          std::map<std::string, std::string> &tiling_res) {
  ATTLOGI("Start to gen tiling code.");
  TilingCodeGenImplPtr impl = CreateTilingCodeGenImpl(op_type, config, model_infos);
  if (impl == nullptr) {
    ATTLOGE(FAILED, "Create tiling code gen impl failed, type[%d].", static_cast<int32_t>(config.type));
    return FAILED;
  }
  if (impl->GenTiling(tiling_res) != SUCCESS) {
    ATTLOGE(FAILED, "Gen tiling code impl failed, type[%d].", static_cast<int32_t>(config.type));
    return FAILED;
  }
  if (tiling_res.find(kTilingFuncIdentify) == tiling_res.end()) {
    ATTLOGE(FAILED, "Generate tiling func failed.");
    return FAILED;
  }
  return SUCCESS;
}

TilingCodeGenImplPtr TilingCodeGenerator::CreateTilingCodeGenImpl(const std::string &op_name,
                                                                  const TilingCodeGenConfig &config,
                                                                  const TilingModelInfo &model_infos) {
  TilingCodeGenImplPtr impl;
  if (config.type == TilingImplType::HIGH_PERF) {
    impl = std::shared_ptr<HighPerfTilingCodeGenImpl>(MakeShared<HighPerfTilingCodeGenImpl>(op_name, config, model_infos));
  } else if (config.type == TilingImplType::AXES_REORDER) {
    impl = std::shared_ptr<AxesReorderTilingCodeGenImpl>(MakeShared<AxesReorderTilingCodeGenImpl>(op_name, config, model_infos));
  }
  return impl;
}
}  // namespace att

// just for compile task, delete after
#if !defined(RUN_TEST)
int32_t main(int32_t argc, char *argv[]) {
  (void)argc;
  (void)argv;
  std::string op_name = "OpTest";
  att::TilingModelInfo model_infos;
  att::TilingCodeGenConfig config;
  att::TilingCodeGenerator tiling_code_generator;
  (void)tiling_code_generator.GenTilingCode(op_name, model_infos, config);
  return 0;
}
#endif
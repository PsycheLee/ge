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

#include "gen_tiling_impl.h"
#include "base/att_const_values.h"
#include "common_utils/log.h"
#include "common_utils/error_code.h"
#include "gen_model_info/gen_model_info.h"
#include "tiling_code_generator.h"
namespace att {
bool GenTilingImpl(const std::vector<ascir::Graph> &graphs, std::map<std::string, std::string> &options) {
  ATTLOGI("Gen tiling for total [%zu] graphs.", graphs.size());
  if (graphs.empty()) {
    return false;
  }
  if (options.find(kOutputFilePath) == options.end()) {
    options[kOutputFilePath] = kDefaultFilePath;
  }
  if (options.find(kTilingDataTypeName) == options.end()) {
    ge::AscendString graph_name;
    (void)graphs[0].GetName(graph_name);
    options[kTilingDataTypeName] = std::string(graph_name.GetString()) + "TilingData";
  }
  if (options.find(kGenTilingDataDef) == options.end()) {
    options[kGenTilingDataDef] = kIsTrue;
  }
  std::vector<ModelInfo> model_info_list;
  if (GeneralModelInfo(graphs, model_info_list, options) != SUCCESS) {
    ATTLOGE_NO_RETURN("Get model info failed.");
    return false;
  }
  TilingCodeGenConfig generator_config;
  generator_config.type = TilingImplType::HIGH_PERF;
  generator_config.path = options[kOutputFilePath];
  generator_config.tiling_data_type_name = options[kTilingDataTypeName];
  generator_config.gen_tiling_data = (options[kGenTilingDataDef] == kIsTrue);
  if ((options.find(kGenExtraInfo) != options.end()) && (options[kGenExtraInfo] == kIsTrue)) {
    generator_config.gen_extra_infos = true;
  }
  TilingCodeGenerator generator;
  if (generator.GenTilingCode(model_info_list, generator_config) != SUCCESS) {
    ATTLOGE_NO_RETURN("Get tiling func failed.");
    return false;
  }
  return true;
}

bool GenTilingImplAutoFuse(const std::vector<ascir::Graph> &graphs, std::map<std::string, std::string> &options,
                           std::string &tiling_func) {
  ATTLOGI("Gen tiling for total [%zu] graphs.", graphs.size());
  if (graphs.empty()) {
    return false;
  }
  if (options.find(kTilingDataTypeName) == options.end()) {
    ge::AscendString graph_name;
    (void)graphs[0].GetName(graph_name);
    options[kTilingDataTypeName] = std::string(graph_name.GetString()) + "TilingData";
  }
  std::vector<ModelInfo> model_info_list;
  if (GeneralModelInfo(graphs, model_info_list, options) != SUCCESS) {
    ATTLOGE_NO_RETURN("Get model info failed.");
    return false;
  }
  TilingCodeGenConfig generator_config;
  generator_config.type = TilingImplType::HIGH_PERF;
  generator_config.path = "";
  generator_config.tiling_data_type_name = options[kTilingDataTypeName];
  generator_config.gen_tiling_data = false;
  generator_config.gen_extra_infos = false;
  std::map<std::string, std::string> tiling_res;
  TilingCodeGenerator generator;
  if ((generator.GenTilingCode(model_info_list, generator_config, tiling_res) != SUCCESS) ||
      (tiling_res.find(kTilingFuncIdentify) == tiling_res.end())) {
    ATTLOGE_NO_RETURN("Get tiling func failed.");
    return false;
  }
  tiling_func = tiling_res[kTilingFuncIdentify];
  return true;
}
}  // namespace att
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
#include "util/duration.h"
#include "gen_model_info/gen_model_info.h"
#include "tiling_code_generator.h"
#include "decision_tree/decision_tree_gen.h"
#include "util/option_register.h"

namespace att {
namespace {
uint32_t GetDurationLevel(const std::map<std::string, std::string> &options) {
  uint32_t duration_level = 0U;
  const auto iter_duration_level = options.find(kDurationLevelName);
  if (iter_duration_level != options.end()) {
    try {
      duration_level =
        static_cast<uint32_t>(std::stoi(iter_duration_level->second));
    } catch (...) {
      ATTLOGW("Invalid %s[%s], set default value[0].", kDurationLevelName.c_str(),
        iter_duration_level->second.c_str());
    }
  }
  return duration_level;
}
}

static void InitialzeConfig(TilingCodeGenConfig &generator_config, std::map<std::string, std::string> &options) {
    if (options[kGenConfigType] == "AxesReorder") {
      generator_config.type = TilingImplType::AXES_REORDER;
    } else if (options[kGenConfigType] == "HighPerf") {
      generator_config.type = TilingImplType::HIGH_PERF;
    } else {
      generator_config.type = TilingImplType::UNKNOWN;
    }
    generator_config.path = options[kOutputFilePath];
    generator_config.tiling_data_type_name = options[kTilingDataTypeName];
    generator_config.gen_tiling_data = (options[kGenTilingDataDef] == kIsTrue);
    generator_config.with_tiling_ctx = (options[kWithTilingContext] == kIsTrue);
    generator_config.debug_mode = (options[kDTDebug] == kIsTrue);
    generator_config.high_precision = (options[kHighPrecision] == kIsTrue);
    generator_config.gen_extra_infos =
            (options.find(kGenExtraInfo) != options.end() && options[kGenExtraInfo] == kIsTrue);
    if (options[kOpenDT] == kIsTrue) {
        generator_config.open_dt = true;
        generator_config.training_phase = true;
        generator_config.with_tiling_ctx = false;
        generator_config.gen_extra_infos = false;
        generator_config.soc_version = (options.find(kSocVersion) != options.end() && options[kSocVersion] == "Ascend910D")
                                       ? SocVersion::Ascend910D
                                       : SocVersion::Ascend910B;
    }
}

static bool GenDecisionTree(std::vector<ModelInfo> &model_info_list, TilingCodeGenerator &generator,
                            TilingCodeGenConfig &generator_config, const std::string &op_name, std::map<std::string, std::string> &options) {
  DecisionTreeGenerator dt_gen(model_info_list, generator_config.path, generator_config.debug_mode, generator_config.high_precision);
  if (dt_gen.GenDecisionTree() == FAILED) {
    ATTLOGE(FAILED, "Gen decision tree failed. Turn to original version.");
    generator_config.open_dt = false;
  } else {
    generator_config.open_dt = true;
    generator_config.training_phase = false;
  }
  generator_config.with_tiling_ctx = (options[kWithTilingContext] == kIsTrue) ? true : false;
  generator_config.gen_extra_infos = (options.find(kGenExtraInfo) != options.end() && options[kGenExtraInfo] == kIsTrue) ? true : false;
  return generator.GenTilingCode(op_name, model_info_list, generator_config) == SUCCESS;
}

static bool ValidateAndSetDefaultValue(std::map<std::string, std::string> &options, const std::vector<ge::AscGraph> &graphs){
    OptionRegister option_register = OptionRegister();
    // RegisterOption( option名称， option默认值（空字符串视为无默认值）， 校验函数 ）
    // bool类型
    option_register.RegisterOption(kGenTilingDataDef    , kIsTrue                           , ValidateBoolOption);
    option_register.RegisterOption(kOpenDT              , kIsFalse                          , ValidateBoolOption);
    option_register.RegisterOption(kDTDebug             , kIsFalse                          , ValidateBoolOption);
    option_register.RegisterOption(kWithTilingContext   , kIsFalse                          , ValidateBoolOption);
    option_register.RegisterOption(kHighPrecision       , kIsFalse                          , ValidateBoolOption);
    option_register.RegisterOption(kGenExtraInfo        , kIsFalse                          , ValidateBoolOption);
    // 路径信息
    option_register.RegisterOption(kDumpDebugInfo       , kRegisterNoDefault                , ValidatePathOption);
    option_register.RegisterOption(kOutputFilePath      , kDefaultFilePath                  , ValidatePathOption);
    // 命名信息
    option_register.RegisterOption(kTilingDataTypeName  , graphs[0].GetName() + "TilingData", ValidateNotEmptyOption);
    // 版本号
    option_register.RegisterOption(kSocVersion          , kRegisterNoDefault                , ValidateNotEmptyOption);
    // DurationLevel
    option_register.RegisterOption(kDurationLevelName   , kDurationLevelDefault             , ValidateNotEmptyOption);
    // SolverType
    option_register.RegisterOption(kGenConfigType       , kGenConfigTypeDefault             , ValidateNotValidType);
    return option_register.ValidateOptionAndSetDefaultValue(options);
}

bool GenTilingImpl(const std::string &op_name, const std::vector<ge::AscGraph> &graphs,
                   std::map<std::string, std::string> &options) {
  try {
    ATTLOGI("Gen tiling for total [%zu] graphs.", graphs.size());
    if (graphs.empty()) {
      return false;
    }
    for (const auto &graph : graphs) {
      if (!graph.CheckValid()) {
        return false;
      }
    }
    if(!ValidateAndSetDefaultValue(options, graphs)){
        return false;
    }
    const auto duration_level = GetDurationLevel(options);
    DurationInitGuard duration_init_guard(duration_level);
    std::vector<ModelInfo> model_info_list;
    if (GenerateModelInfo(graphs, model_info_list, options) != SUCCESS) {
      ATTLOGE_NO_RETURN("Get model info failed.");
      return false;
    }
    TilingCodeGenConfig generator_config;
    InitialzeConfig(generator_config, options);
    TilingCodeGenerator generator;
    if (generator.GenTilingCode(op_name, model_info_list, generator_config) != SUCCESS) {
      ATTLOGE_NO_RETURN("Get tiling func failed.");
      return false;
    }
    if (generator_config.open_dt && generator_config.training_phase) {
      if (!GenDecisionTree(model_info_list, generator, generator_config, op_name, options)) {
        return false;
      }
    }
    return true;
  } catch (const ge::AscIRException &e) {
    ATTLOGE(FAILED, "Gen tiling failed, exception:%d", static_cast<int32_t>(e.GetInfo().error_code));
    return false;
  }
}

bool GenTilingImplAutoFuse(const std::string &op_name, const std::vector<ge::AscGraph> &graphs,
                           std::map<std::string, std::string> &options, std::string &tiling_func) {
  try {
    ATTLOGI("Gen tiling for total [%zu] graphs.", graphs.size());
    if (graphs.empty()) {
      return false;
    }
    for (const auto &graph : graphs) {
      if (!graph.CheckValid()) {
        return false;
      }
    }
    const auto duration_level = GetDurationLevel(options);
    DurationInitGuard duration_init_guard(duration_level);
    if (options.find(kTilingDataTypeName) == options.end()) {
      std::string graph_name = graphs[0].GetName();
      options[kTilingDataTypeName] = graph_name + "TilingData";
    }
    std::vector<ModelInfo> model_info_list;
    if (GenerateModelInfo(graphs, model_info_list, options) != SUCCESS) {
      ATTLOGE_NO_RETURN("Get model info failed.");
      return false;
    }
    TilingCodeGenConfig generator_config;
    if (options[kGenConfigType] == "AxesReorder") {
      generator_config.type = TilingImplType::AXES_REORDER;
    } else if (options[kGenConfigType] == "HighPerf") {
      generator_config.type = TilingImplType::HIGH_PERF;
    } else {
      generator_config.type = TilingImplType::UNKNOWN;
    }
    generator_config.tiling_data_type_name = options[kTilingDataTypeName];
    generator_config.gen_tiling_data = false;
    generator_config.gen_extra_infos = false;
    std::map<std::string, std::string> tiling_res;
    TilingCodeGenerator generator;
    if ((generator.GenTilingCode(op_name, model_info_list, generator_config, tiling_res) != SUCCESS) ||
        (tiling_res.find(kTilingFuncIdentify) == tiling_res.end())) {
      ATTLOGE_NO_RETURN("Get tiling func failed.");
      return false;
    }
    tiling_func = tiling_res[kTilingFuncIdentify];
    return true;
  } catch (const ge::AscIRException &e) {
    ATTLOGE(FAILED, "Gen tiling failed, exception:%d", static_cast<int32_t>(e.GetInfo().error_code));
    return false;
  }
}
}  // namespace att
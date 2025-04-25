/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "auto_fuse_config.h"
#include "auto_fuse_config_parser.h"
namespace ge {
namespace {
const int32_t kBaseOfIntegerValue = 10;
}
AutoFuseConfig &AutoFuseConfig::Instance() {
  static AutoFuseConfig config;
  return config;
}

const AutoFuseConfig &AutoFuseConfig::Config() {
  return Instance();
}

AutoFuseConfig &AutoFuseConfig::MutableConfig() {
  return Instance();
}

Status AttStrategyConfig::Init(const std::string &path) {
  // TTODO 由于当前前端未配置Option，当前不支持ini类型的解析
  AutoFuseIniConfigParser init_config_parser(path);
  auto ini_configs = init_config_parser.Parse();
  AutoFuseEnvConfigParser env_config_parser({kExperimentalAutofusionAttTilingAlgorithm,
                                             kExperimentalAutofusionAttMaxIterNum,
                                             kExperimentalAutofusionAttSolutionAccuracyLevel,
                                             kExperimentalAutofusionAttUbRatio,
                                             kExperimentalAutofusionAttEnableSmallShapeStrategy});
  auto env_configs = env_config_parser.Parse();
  if (ini_configs.empty() && env_configs.empty()) {
    GELOGI("No configs found, use default configs");
    return ge::NOT_CHANGED;
  }
  // 环境变量的配置属于进程级别，ini的配置属于全局级别，所以环境变量的配置优先级较高
  std::unordered_map<std::string, std::string> merged_configs(ini_configs);
  for (auto &env_config : env_configs) {
    GELOGI("Update config of env, config name=%s, config value=%s\n", env_config.first.c_str(),
           env_config.second.c_str());
    merged_configs[env_config.first] = env_config.second;
  }
  AutoFuseConfigValue<std::string> tiling_algorithm_config_val(
      std::string("HighPerf"),
      std::vector<std::string>({std::string("AxesReorder"), std::string("HighPerf"), std::string("Golden")}));
  constexpr int64_t kMaxIterNum = 2000;
  constexpr int64_t kMaxUbRatio = 100;
  AutoFuseConfigValue<int64_t> max_iter_num_config_val(100L, std::vector<int64_t>({1, kMaxIterNum}));
  AutoFuseConfigValue<int64_t> solution_accuracy_level_config_val(0L, std::vector<int64_t>({0, 1}));
  AutoFuseConfigValue<int64_t> ub_ratio_config_val(80L, std::vector<int64_t>({0, kMaxUbRatio}));
  AutoFuseConfigValue<int64_t> enable_small_shape_strategy_config_val(0L, std::vector<int64_t>({0, 1}));
  // 解析具体的配置
  GE_ASSERT_SUCCESS(tiling_algorithm_config_val.SetVal(merged_configs[kExperimentalAutofusionAttTilingAlgorithm]));
  GE_ASSERT_SUCCESS(solution_accuracy_level_config_val.SetVal(std::strtol(
      merged_configs[kExperimentalAutofusionAttSolutionAccuracyLevel].c_str(), nullptr, kBaseOfIntegerValue)));
  auto val = std::strtol(
merged_configs[std::string(kExperimentalAutofusionAttMaxIterNum)].c_str(), nullptr, kBaseOfIntegerValue);
  GE_ASSERT_SUCCESS(max_iter_num_config_val.SetVal(val));
  val = std::strtol(merged_configs[std::string(kExperimentalAutofusionAttUbRatio)].c_str(), nullptr, kBaseOfIntegerValue);
  GE_ASSERT_SUCCESS(ub_ratio_config_val.SetVal(val));
  val = std::strtol(merged_configs[std::string(kExperimentalAutofusionAttEnableSmallShapeStrategy)].c_str(), nullptr, kBaseOfIntegerValue);
  GE_ASSERT_SUCCESS(enable_small_shape_strategy_config_val.SetVal(val));
  tiling_algorithm = tiling_algorithm_config_val.GetVal();
  max_iter_num = max_iter_num_config_val.GetVal();
  solution_accuracy_level = solution_accuracy_level_config_val.GetVal();
  ub_ratio = ub_ratio_config_val.GetVal();
  enable_small_shape_strategy = enable_small_shape_strategy_config_val.GetVal();
  GELOGI("Init config [%s=%s], [%s=%d], [%s=%d], [%s=%d], [%s=%d]", kExperimentalAutofusionAttTilingAlgorithm, tiling_algorithm.c_str(),
         kExperimentalAutofusionAttSolutionAccuracyLevel, solution_accuracy_level, kExperimentalAutofusionAttMaxIterNum,
         max_iter_num, kExperimentalAutofusionAttUbRatio, ub_ratio, kExperimentalAutofusionAttEnableSmallShapeStrategy, enable_small_shape_strategy);
  return SUCCESS;
}
}  // namespace ge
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
template <typename T>
inline Status TrySetVal(const std::unordered_map<std::string, std::string> &config, const std::string &key,
                        AutoFuseConfigValue<T> &config_val, T &result_val, bool &is_set) {
  if (config.find(key) != config.end()) {
    // 分离整数和字符串类型的处理
    if constexpr (std::is_same_v<T, int64_t>) {
      auto set_val = std::strtol(config.at(key).c_str(), nullptr, kBaseOfIntegerValue);
      GE_ASSERT_SUCCESS(config_val.SetVal(static_cast<int64_t>(set_val)));
    } else if constexpr (std::is_same_v<T, std::string>) {
      const auto &set_val = config.at(key);
      GE_ASSERT_SUCCESS(config_val.SetVal(set_val));
    }
    result_val = config_val.GetVal();
    is_set = true;
  }
  return SUCCESS;
}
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

Status AttStrategyConfig::SetEnvVal(std::unordered_map<std::string, std::string> &merged_configs) {
  constexpr int64_t kMaxIterNum = 2000;
  constexpr int64_t kMaxUbRatio = 100;
  constexpr int64_t kMaxUbThreshold = 100;
  constexpr int64_t kMaxCorenumThreshold = 100;
  AutoFuseConfigValue<std::string> tiling_algorithm_config_val(std::string("HighPerf"),
    std::vector<std::string>({std::string("AxesReorder"), std::string("HighPerf"), std::string("Golden")}));
  AutoFuseConfigValue<int64_t> max_iter_num_config_val(100L, std::vector<int64_t>({1, kMaxIterNum}));
  AutoFuseConfigValue<int64_t> solution_accuracy_level_config_val(0L, std::vector<int64_t>({0, 1}));
  AutoFuseConfigValue<int64_t> ub_ratio_config_val(50L, std::vector<int64_t>({0, kMaxUbRatio}));
  AutoFuseConfigValue<int64_t> enable_small_shape_strategy_config_val(0L, std::vector<int64_t>({0, 1}));
  AutoFuseConfigValue<int64_t> enable_multicore_ub_tradeoff_val(0L, std::vector<int64_t>({0, 1}));
  AutoFuseConfigValue<int64_t> ub_threshold_config_val(20L, std::vector<int64_t>({0, kMaxUbThreshold}));
  AutoFuseConfigValue<int64_t> corenum_threshold_config_val(80L, std::vector<int64_t>({0, kMaxCorenumThreshold}));
  AutoFuseConfigValue<int64_t> enable_score_func_config_val(0L, std::vector<int64_t>({0, 1}));

  // 解析具体的配置
  GE_ASSERT_SUCCESS(TrySetVal(merged_configs, kExperimentalAutofusionAttTilingAlgorithm, tiling_algorithm_config_val, tiling_algorithm, set_env_tiling_algorithm));
  GE_ASSERT_SUCCESS(TrySetVal(merged_configs, kExperimentalAutofusionAttSolutionAccuracyLevel,
    solution_accuracy_level_config_val, solution_accuracy_level, set_env_solution_accuracy_level));
  GE_ASSERT_SUCCESS(TrySetVal(merged_configs, kExperimentalAutofusionAttMaxIterNum,
    max_iter_num_config_val, max_iter_num, set_env_max_iter_num));
  GE_ASSERT_SUCCESS(TrySetVal(merged_configs, kExperimentalAutofusionAttUbRatio,
    ub_ratio_config_val, ub_ratio, set_env_ub_ratio));
  GE_ASSERT_SUCCESS(TrySetVal(merged_configs, kExperimentalAutofusionAttEnableSmallShapeStrategy,
    enable_small_shape_strategy_config_val, enable_small_shape_strategy, set_env_enable_small_shape_strategy));
  GE_ASSERT_SUCCESS(TrySetVal(merged_configs, kExperimentalAutofusionAttUbThreshold,
      ub_threshold_config_val, ub_threshold, set_env_ub_threshold));
  GE_ASSERT_SUCCESS(TrySetVal(merged_configs, kExperimentalAutofusionAttCorenumThreshold,
      corenum_threshold_config_val, corenum_threshold, set_env_corenum_threshold));
  GE_ASSERT_SUCCESS(TrySetVal(merged_configs, kExperimentalAutofusionAttEnableMulticoreUBTradeoff,
      enable_multicore_ub_tradeoff_val, enable_multicore_ub_tradeoff, set_env_enable_multicore_ub_tradeoff));
  GE_ASSERT_SUCCESS(TrySetVal(merged_configs, kExperimentalAutofusionAttEnableScoreFunc,
      enable_score_func_config_val, enable_score_func, set_env_enable_score_func));
  return SUCCESS;
}

Status AttStrategyConfig::Init(const std::string &path) {
  // TTODO 由于当前前端未配置Option，当前不支持ini类型的解析
  AutoFuseIniConfigParser init_config_parser(path);
  auto ini_configs = init_config_parser.Parse();
  AutoFuseEnvConfigParser env_config_parser({kExperimentalAutofusionAttTilingAlgorithm,
                                             kExperimentalAutofusionAttMaxIterNum,
                                             kExperimentalAutofusionAttSolutionAccuracyLevel,
                                             kExperimentalAutofusionAttUbRatio,
                                             kExperimentalAutofusionAttUbThreshold,
                                             kExperimentalAutofusionAttCorenumThreshold,
                                             kExperimentalAutofusionAttEnableSmallShapeStrategy,
                                             kExperimentalAutofusionAttEnableMulticoreUBTradeoff,
                                             kExperimentalAutofusionAttEnableScoreFunc});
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
  GE_ASSERT_SUCCESS(SetEnvVal(merged_configs));
  GELOGI("Init config [%s=%s], [%s=%d], [%s=%d], [%s=%d], [%s=%d], [%s=%d], [%s=%d], [%s=%d], [%s=%d]", kExperimentalAutofusionAttTilingAlgorithm, tiling_algorithm.c_str(),
  kExperimentalAutofusionAttSolutionAccuracyLevel, solution_accuracy_level, kExperimentalAutofusionAttMaxIterNum,
  max_iter_num, kExperimentalAutofusionAttUbRatio, ub_ratio, kExperimentalAutofusionAttUbThreshold, ub_threshold, kExperimentalAutofusionAttCorenumThreshold, 
  corenum_threshold, kExperimentalAutofusionAttEnableSmallShapeStrategy, enable_small_shape_strategy, kExperimentalAutofusionAttEnableMulticoreUBTradeoff, 
   enable_multicore_ub_tradeoff, kExperimentalAutofusionAttEnableScoreFunc, enable_score_func);
  return SUCCESS;
}
}  // namespace ge
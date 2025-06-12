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
#include "common/checker.h"
#include "util/duration.h"
#include "gen_model_info/gen_model_info.h"
#include "tiling_code_generator.h"
#include "decision_tree/decision_tree_gen.h"
#include "autofuse_config/auto_fuse_config.h"
#include "util/option_register.h"
#include "reuse_group_utils/reuse_group_utils.h"
#include "common/scope_tracing_recorder.h"

namespace att {
namespace {
constexpr ge::char_t kDefaultConfigFilePath[] = "./att_config.ini";
constexpr uint32_t kPercentageDivisor = 100;
TilingImplType GetTilingAlgorithm(const std::string &algorithm_name) {
  static const std::map<std::string, TilingImplType> kAttTilingAlgorithmMap = {
      {"Golden", TilingImplType::GOLDEN},
      {"AxesReorder", TilingImplType::AXES_REORDER},
      {"HighPerf", TilingImplType::HIGH_PERF},
  };
  const auto iter = kAttTilingAlgorithmMap.find(algorithm_name);
  if (iter != kAttTilingAlgorithmMap.cend()) {
    return iter->second;
  }
  return TilingImplType::AXES_REORDER;
}

SocVersion GetSocVersion(const std::string &sov_version) {
  static const std::map<std::string, SocVersion> kSocVersionMap = {
      {"Ascend910D", SocVersion::ASCEND910D},
      {"Ascend910B4", SocVersion::ASCEND910B4},
  };
  const auto iter = kSocVersionMap.find(sov_version);
  if (iter != kSocVersionMap.cend()) {
    return iter->second;
  }
  return SocVersion::ASCEND910B2;
}

void InitializeConfigByEnvOrIni(TilingCodeGenConfig &generator_config) {
  // ATT的配置初始化，当前前端不支持传入配置文件的目录，所以这里直接使用默认的配置文件路径
  const auto res = ge::AutoFuseConfig::MutableAttStrategyConfig().Init(kDefaultConfigFilePath);
  if (res == ge::SUCCESS) {
    if (ge::AutoFuseConfig::GetAttStrategyConfig().set_env_tiling_algorithm) {
      generator_config.type = GetTilingAlgorithm(ge::AutoFuseConfig::GetAttStrategyConfig().tiling_algorithm);
    }
    if (ge::AutoFuseConfig::GetAttStrategyConfig().set_env_solution_accuracy_level) {
      generator_config.high_precision = (ge::AutoFuseConfig::GetAttStrategyConfig().solution_accuracy_level == 1L);
    }
    if (ge::AutoFuseConfig::GetAttStrategyConfig().set_env_ub_ratio) {
      generator_config.ub_ratio = (static_cast<double>(ge::AutoFuseConfig::GetAttStrategyConfig().ub_ratio) / kPercentageDivisor);
    }
    if (ge::AutoFuseConfig::GetAttStrategyConfig().set_env_ub_threshold) {
      generator_config.ub_threshold = (static_cast<double>(ge::AutoFuseConfig::GetAttStrategyConfig().ub_threshold) / kPercentageDivisor);
    }
    if (ge::AutoFuseConfig::GetAttStrategyConfig().set_env_corenum_threshold) {
      generator_config.corenum_threshold = (static_cast<double>(ge::AutoFuseConfig::GetAttStrategyConfig().corenum_threshold) / kPercentageDivisor);
    }
    if (ge::AutoFuseConfig::GetAttStrategyConfig().set_env_enable_small_shape_strategy) {
      generator_config.enable_small_shape_strategy = (ge::AutoFuseConfig::GetAttStrategyConfig().enable_small_shape_strategy == 1L);
    }
    if (ge::AutoFuseConfig::GetAttStrategyConfig().set_env_enable_multicore_ub_tradeoff) {
      generator_config.enable_multicore_ub_tradeoff = (ge::AutoFuseConfig::GetAttStrategyConfig().enable_multicore_ub_tradeoff == 1L);
    }
    if (ge::AutoFuseConfig::GetAttStrategyConfig().set_env_enable_score_func) {
      generator_config.enable_score_func = (ge::AutoFuseConfig::GetAttStrategyConfig().enable_score_func == 1L);
    }
  }
}

uint32_t GetDurationLevel(const std::map<std::string, std::string> &options) {
  uint32_t duration_level = 0U;
  const auto iter_duration_level = options.find(kDurationLevelName);
  if (iter_duration_level != options.end()) {
    try {
      duration_level =
        static_cast<uint32_t>(std::stoi(iter_duration_level->second));
    } catch (...) {
      GELOGW("Invalid %s[%s], set default value[0].", kDurationLevelName.c_str(),
        iter_duration_level->second.c_str());
    }
  }
  return duration_level;
}

void InitializeConfig(TilingCodeGenConfig &generator_config, std::map<std::string, std::string> &options) {
  generator_config.type = GetTilingAlgorithm(options[kGenConfigType]);
  generator_config.scenario_type = TilingScenarioType::ATT_TOOLS;
  generator_config.path = options[kOutputFilePath];
  generator_config.tiling_data_type_name = options[kTilingDataTypeName];
  generator_config.gen_tiling_data = (options[kGenTilingDataDef] == kIsTrue);
  generator_config.with_tiling_ctx = (options[kWithTilingContext] == kIsTrue);
  generator_config.debug_mode = (options[kDTDebug] == kIsTrue);
  generator_config.high_precision = (options[kHighPrecision] == kIsTrue);
  generator_config.gen_extra_infos =
      ((options.find(kGenExtraInfo) != options.cend()) && (options[kGenExtraInfo] == kIsTrue));
  generator_config.do_variable_replace =
      ((options.find(kVariableReplace) != options.cend()) && (options[kVariableReplace] == kIsTrue));
  if (options[kOpenDT] == kIsTrue) {
    generator_config.open_dt = true;
    generator_config.training_phase = true;
    generator_config.with_tiling_ctx = false;
    generator_config.gen_extra_infos = false;
    generator_config.soc_version = GetSocVersion(options[kSocVersion]);
  }
}
}

static bool GenDecisionTree(std::vector<ModelInfo> &model_info_list, TilingCodeGenerator &generator,
                            TilingCodeGenConfig &generator_config, const std::string &op_name,
                            std::map<std::string, std::string> &options) {
  std::string config_path = options[kDTConfigPath];
  DecisionTreeGenerator dt_gen(model_info_list, op_name, generator_config.path, generator_config.debug_mode,
                               generator_config.high_precision, config_path);
  if (dt_gen.GenDecisionTree() == ge::FAILED) {
    GELOGE(ge::FAILED, "Gen decision tree failed. Turn to original version.");
    generator_config.open_dt = false;
  } else {
    generator_config.open_dt = true;
    generator_config.training_phase = false;
  }
  generator_config.with_tiling_ctx = (options[kWithTilingContext] == kIsTrue);
  generator_config.gen_extra_infos =
      (options.find(kGenExtraInfo) != options.end() && options[kGenExtraInfo] == kIsTrue);
  return generator.GenTilingCode(op_name, model_info_list, generator_config) == ge::SUCCESS;
}

bool GenTilingImpl(const std::string &op_name, const std::vector<ge::AscGraph> &graphs,
                   std::map<std::string, std::string> &options) {
  try {
    GELOGI("Gen tiling for total [%zu] graphs.", graphs.size());
    if (graphs.empty()) {
      return false;
    }
    for (const auto &graph : graphs) {
      if (!graph.CheckValid()) {
        return false;
      }
    }
    std::map<std::string, std::string> inner_options;
    if(!RegisterOptionsAndInitInnerOptions(inner_options, options, graphs[0].GetName())){
        return false;
    }
    const auto duration_level = GetDurationLevel(inner_options);
    DurationInitGuard duration_init_guard(duration_level);
    std::vector<ModelInfo> model_info_list;
    GE_ASSERT_SUCCESS(GenerateModelInfo(graphs, model_info_list, inner_options), "Get model info failed.");
    GE_ASSERT_SUCCESS(ReuseGroupUtils::InitReuseScheduleGroup({0UL, 0UL, 0UL}, model_info_list),
                      "Init reuse schedule group failed");
    TilingCodeGenConfig generator_config;
    InitializeConfig(generator_config, inner_options);
    InitializeConfigByEnvOrIni(generator_config);
    TilingCodeGenerator generator;
    GE_ASSERT_SUCCESS(generator.GenTilingCode(op_name, model_info_list, generator_config), "Get tiling func failed.");
    if (generator_config.open_dt && generator_config.training_phase) {
      if (!GenDecisionTree(model_info_list, generator, generator_config, op_name, inner_options)) {
        return false;
      }
    }
    return true;
  } catch (const ge::AscIRException &e) {
    GELOGE(ge::FAILED, "Gen tiling failed, exception:%d", static_cast<int32_t>(e.GetInfo().error_code));
    return false;
  }
}

bool GenTilingImplAutoFuseV2(const std::string &op_name, const std::vector<ascir::ScheduleResult> &schedule_results,
                             std::map<std::string, std::string> &options, std::string &tiling_func) {
  std::vector<ascir::ScheduledResult> scheduled_results;
  ascir::FusedScheduledResult fused_schedule_result;
  for (const auto &scheduled_result : schedule_results) {
    ascir::ScheduledResult scheduled_result_tmp{scheduled_result.schedule_groups, scheduled_result.score_func};
    scheduled_results.emplace_back(scheduled_result_tmp);
    if (fused_schedule_result.fused_graph_name.GetLength() == 0UL) {
      fused_schedule_result.fused_graph_name = scheduled_result.fused_graph_name;
      fused_schedule_result.input_nodes = scheduled_result.input_nodes;
      fused_schedule_result.output_nodes = scheduled_result.output_nodes;
    }
  }
  fused_schedule_result.node_idx_to_scheduled_results.emplace_back(scheduled_results);
  return GenTilingImplAutoFuseV3(op_name, fused_schedule_result, options, tiling_func);
}

bool GenTilingImplAutoFuseV3(const std::string &op_name, const ascir::FusedScheduledResult &fused_schedule_result,
                             std::map<std::string, std::string> &options, std::string &tiling_func) {
  TRACING_PERF_SCOPE(ge::TracingModule::kModelCompile, "GenTilingImpl", op_name);
  GE_ASSERT_TRUE(!fused_schedule_result.node_idx_to_scheduled_results.empty(), "fused schedule results of %s empty.",
                 op_name.c_str());
  size_t id = 0UL;
  for (const auto &schedule_result : fused_schedule_result.node_idx_to_scheduled_results) {
    GE_ASSERT_TRUE(!schedule_result.empty(), "schedule results of %s in asc graph[%zu] empty.", op_name.c_str(), id);
    GELOGI("Gen tiling for total [%zu] schedules for op [%s].",
           fused_schedule_result.node_idx_to_scheduled_results.size(), op_name.c_str());
    id++;
  }
  const auto duration_level = GetDurationLevel(options);
  DurationInitGuard duration_init_guard(duration_level);
  // 四个层级的结构，分别是：
  // asc graphs->schedule results->schedule groups->impl graphs
  std::vector<std::vector<std::vector<std::vector<ge::AscGraph>>>> all_graphs_lists;
  if (options.find(kTilingDataTypeName) == options.cend()) {
    GE_ASSERT_SUCCESS(GetAllSubImplGraphs(fused_schedule_result, all_graphs_lists),
                      "Get all sub impl graphs failed of op %s", op_name.c_str());
    options[kTilingDataTypeName] = all_graphs_lists[0][0][0][0].GetName() + "TilingData";
    GELOGD("Set tiling data type name %s", options[kTilingDataTypeName].c_str());
  }
  TilingCodeGenConfig generator_config;
  generator_config.type = GetTilingAlgorithm(options[kGenConfigType]);
  generator_config.scenario_type = TilingScenarioType::CANN_AUTOFUSED;
  generator_config.tiling_data_type_name = options[kTilingDataTypeName];
  generator_config.gen_tiling_data = false;
  generator_config.gen_extra_infos = false;
  generator_config.is_autofuse = true;
  InitializeConfigByEnvOrIni(generator_config);
  std::map<std::string, std::string> tiling_res;
  TilingCodeGenerator generator;
  FusedParsedScheduleResult fused_parsed_schedule_result;
  GE_ASSERT_SUCCESS(GetModelInfoMap(fused_schedule_result, options, fused_parsed_schedule_result));
  GE_ASSERT_SUCCESS(generator.GenTilingCode(op_name, fused_parsed_schedule_result, generator_config, tiling_res));
  GE_ASSERT_TRUE(tiling_res.find(kTilingFuncIdentify) != tiling_res.cend(), "Get tiling func failed.");
  tiling_func = tiling_res[kTilingFuncIdentify];
  return true;
}
}  // namespace att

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
#include "common_utils/error_code.h"
#include "util/duration.h"
#include "gen_model_info/gen_model_info.h"
#include "tiling_code_generator.h"
#include "decision_tree/decision_tree_gen.h"
#include "autofuse_config/auto_fuse_config.h"
#include "util/option_register.h"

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
  return TilingImplType::UNKNOWN;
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
    generator_config.type = GetTilingAlgorithm(ge::AutoFuseConfig::GetAttStrategyConfig().tiling_algorithm);
    generator_config.high_precision = (ge::AutoFuseConfig::GetAttStrategyConfig().solution_accuracy_level == 1L);
    generator_config.ub_ratio = (static_cast<double>(ge::AutoFuseConfig::GetAttStrategyConfig().ub_ratio) / kPercentageDivisor);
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
  if (options[kOpenDT] == kIsTrue) {
    generator_config.open_dt = true;
    generator_config.training_phase = true;
    generator_config.with_tiling_ctx = false;
    generator_config.gen_extra_infos = false;
    generator_config.soc_version = GetSocVersion(options[kSocVersion]);
  }
}

Status GetAllSubImplGraphs(const std::vector<ascir::ScheduleResult> &schedule_results,
                           std::vector<std::vector<std::vector<ge::AscGraph>>> &all_graphs) {
  bool has_none_graph = true;
  for (const auto &schedule_result : schedule_results) {
    std::vector<std::vector<ge::AscGraph>> cur_graph;
    cur_graph.reserve(schedule_result.schedule_groups.size());
    for (const auto &schedule_group : schedule_result.schedule_groups) {
      cur_graph.emplace_back(schedule_group.impl_graphs);
      if (!schedule_group.impl_graphs.empty()) {
        has_none_graph = false;
      }
    }
    all_graphs.emplace_back(cur_graph);
  }
  GE_ASSERT_TRUE(!has_none_graph);
  return SUCCESS;
}

Status GetModelInfoMap(const std::vector<ascir::ScheduleResult> &schedule_results,
                       const std::map<std::string, std::string> &options,
                       std::map<size_t, ParsedScheduleResult> &all_model_infos) {
  std::vector<std::vector<std::vector<ge::AscGraph>>> all_graphs_lists;
  GE_ASSERT_SUCCESS(GetAllSubImplGraphs(schedule_results, all_graphs_lists));
  for (size_t impl_graph_id = 0UL; impl_graph_id < all_graphs_lists.size(); impl_graph_id++) {
    if (all_graphs_lists[impl_graph_id].empty() || all_graphs_lists[impl_graph_id][0].empty()) {
      continue;
    }
    auto &schedule_groups = all_model_infos[impl_graph_id];
    // 临时增加option判断，待后续验证充分后放开
    const auto iter = options.find("enable_score_func");
    if ((iter != options.cend()) && (iter->second == "1")) {
      schedule_groups.score_func = schedule_results[impl_graph_id].score_func.GetString();
    }
    schedule_groups.impl_graph_id = impl_graph_id;
    for (size_t schedule_group_id = 0UL; schedule_group_id < all_graphs_lists[impl_graph_id].size();
         schedule_group_id++) {
      auto &model_info_list = schedule_groups.groups_tiling_model_info[schedule_group_id];
      GE_ASSERT_SUCCESS(
          GenerateModelInfo(all_graphs_lists[impl_graph_id][schedule_group_id], model_info_list, options),
          "Get model info failed, impl graph id = %ld, group id = %ld.", impl_graph_id, schedule_group_id);
      for (auto &model_info : model_info_list) {
        model_info.schedule_group_ident.impl_graph_id = impl_graph_id;
        model_info.schedule_group_ident.group_id = schedule_group_id;
      }
    }
  }
  return SUCCESS;
}
}

static bool GenDecisionTree(std::vector<ModelInfo> &model_info_list, TilingCodeGenerator &generator,
                            TilingCodeGenConfig &generator_config, const std::string &op_name,
                            std::map<std::string, std::string> &options) {
  std::string config_path = options[kDTConfigPath];
  DecisionTreeGenerator dt_gen(model_info_list, op_name, generator_config.path, generator_config.debug_mode,
                               generator_config.high_precision, config_path);
  if (dt_gen.GenDecisionTree() == FAILED) {
    GELOGE(FAILED, "Gen decision tree failed. Turn to original version.");
    generator_config.open_dt = false;
  } else {
    generator_config.open_dt = true;
    generator_config.training_phase = false;
  }
  generator_config.with_tiling_ctx = (options[kWithTilingContext] == kIsTrue) ? true : false;
  generator_config.gen_extra_infos = (options.find(kGenExtraInfo) != options.end() && options[kGenExtraInfo] == kIsTrue) ? true : false;
  return generator.GenTilingCode(op_name, model_info_list, generator_config) == SUCCESS;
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
    if (GenerateModelInfo(graphs, model_info_list, inner_options) != SUCCESS) {
      GELOGE(FAILED, "Get model info failed.");
      return false;
    }
    TilingCodeGenConfig generator_config;
    InitializeConfig(generator_config, inner_options);
    InitializeConfigByEnvOrIni(generator_config);
    TilingCodeGenerator generator;
    if (generator.GenTilingCode(op_name, model_info_list, generator_config) != SUCCESS) {
      GELOGE(FAILED, "Get tiling func failed.");
      return false;
    }
    if (generator_config.open_dt && generator_config.training_phase) {
      if (!GenDecisionTree(model_info_list, generator, generator_config, op_name, inner_options)) {
        return false;
      }
    }
    return true;
  } catch (const ge::AscIRException &e) {
    GELOGE(FAILED, "Gen tiling failed, exception:%d", static_cast<int32_t>(e.GetInfo().error_code));
    return false;
  }
}

bool GenTilingImplAutoFuse(const std::string &op_name, const std::vector<ge::AscGraph> &graphs,
                           std::map<std::string, std::string> &options, std::string &tiling_func) {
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
    const auto duration_level = GetDurationLevel(options);
    DurationInitGuard duration_init_guard(duration_level);
    if (options.find(kTilingDataTypeName) == options.end()) {
      std::string graph_name = graphs[0].GetName();
      options[kTilingDataTypeName] = graph_name + "TilingData";
    }
    std::vector<ModelInfo> model_info_list;
    GE_ASSERT_SUCCESS(GenerateModelInfo(graphs, model_info_list, options), "Get model info failed.");
    TilingCodeGenConfig generator_config;
    generator_config.type = GetTilingAlgorithm(options[kGenConfigType]);
    generator_config.scenario_type = TilingScenarioType::CANN_AUTOFUSED;
    generator_config.tiling_data_type_name = options[kTilingDataTypeName];
    generator_config.gen_tiling_data = false;
    generator_config.gen_extra_infos = false;
    InitializeConfigByEnvOrIni(generator_config);
    std::map<std::string, std::string> tiling_res;
    TilingCodeGenerator generator;
    if ((generator.GenTilingCode(op_name, model_info_list, generator_config, tiling_res) != SUCCESS) ||
        (tiling_res.find(kTilingFuncIdentify) == tiling_res.end())) {
      GELOGE(FAILED, "Get tiling func failed.");
      return false;
    }
    tiling_func = tiling_res[kTilingFuncIdentify];
    return true;
  } catch (const ge::AscIRException &e) {
    GELOGE(FAILED, "Gen tiling failed, exception:%d", static_cast<int32_t>(e.GetInfo().error_code));
    return false;
  }
}

bool GenTilingImplAutoFuseV2(const std::string &op_name, const std::vector<ascir::ScheduleResult> &schedule_results,
                             std::map<std::string, std::string> &options, std::string &tiling_func) {
  GELOGI("Gen tiling for total [%zu] schedules for op [%s].", schedule_results.size(), op_name.c_str());
  GE_ASSERT_TRUE(!schedule_results.empty(), "schedule results of %s empty.", op_name.c_str());
  const auto duration_level = GetDurationLevel(options);
  DurationInitGuard duration_init_guard(duration_level);
  if (options.find(kTilingDataTypeName) == options.cend()) {
    std::vector<std::vector<std::vector<ge::AscGraph>>> all_graphs_lists;
    GE_ASSERT_SUCCESS(GetAllSubImplGraphs(schedule_results, all_graphs_lists),
                      "Get all sub impl graphs failed of op %s", op_name.c_str());
    options[kTilingDataTypeName] = all_graphs_lists[0][0][0].GetName() + "TilingData";
    GELOGD("Set tiling data type name %s", options[kTilingDataTypeName].c_str());
  }
  std::map<size_t, ParsedScheduleResult> all_model_infos;
  GE_ASSERT_SUCCESS(GetModelInfoMap(schedule_results, options, all_model_infos));
  TilingCodeGenConfig generator_config;
  generator_config.type = GetTilingAlgorithm(options[kGenConfigType]);
  generator_config.tiling_data_type_name = options[kTilingDataTypeName];
  generator_config.gen_tiling_data = false;
  generator_config.gen_extra_infos = false;
  InitializeConfigByEnvOrIni(generator_config);
  std::map<std::string, std::string> tiling_res;
  TilingCodeGenerator generator;
  GE_ASSERT_SUCCESS(generator.GenTilingCode(op_name, all_model_infos, generator_config, tiling_res));
  GE_ASSERT_TRUE(tiling_res.find(kTilingFuncIdentify) != tiling_res.cend(), "Get tiling func failed.");
  tiling_func = tiling_res[kTilingFuncIdentify];
  return true;
}
}  // namespace att

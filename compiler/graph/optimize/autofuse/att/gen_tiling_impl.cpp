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
      GELOGW("Invalid %s[%s], set default value[0].", kDurationLevelName.c_str(),
        iter_duration_level->second.c_str());
    }
  }
  return duration_level;
}
}

static Status GetModelInfoMap(const std::vector<std::vector<std::vector<ge::AscGraph>>> &all_graphs_lists,
                              const std::map<std::string, std::string> &options,
                              std::map<size_t, std::map<size_t, std::vector<ModelInfo>>> &all_model_infos) {
  for (size_t impl_graph_id = 0UL; impl_graph_id < all_graphs_lists.size(); impl_graph_id++) {
    if (all_graphs_lists[impl_graph_id].empty() || all_graphs_lists[impl_graph_id][0].empty()) {
      continue;
    }
    auto &schedule_groups = all_model_infos[impl_graph_id];
    for (size_t schedule_group_id = 0UL; schedule_group_id < all_graphs_lists[impl_graph_id].size();
         schedule_group_id++) {
      auto &model_info_list = schedule_groups[schedule_group_id];
      GE_ASSERT_SUCCESS(
          GenerateModelInfo(all_graphs_lists[impl_graph_id][schedule_group_id], model_info_list, options),
          "Get model info failed, impl graph id = %ld, group id = %ld.", impl_graph_id, schedule_group_id);
      for (auto &model_info : model_info_list) {
        model_info.schedule_group_ident.impl_graph_id_ = impl_graph_id;
        model_info.schedule_group_ident.group_id_ = schedule_group_id;
      }
    }
  }
  return SUCCESS;
}

static void InitialzeConfig(TilingCodeGenConfig &generator_config, std::map<std::string, std::string> &options) {
    if (options[kGenConfigType] == "AxesReorder") {
      generator_config.type = TilingImplType::AXES_REORDER;
    } else if (options[kGenConfigType] == "HighPerf") {
      generator_config.type = TilingImplType::HIGH_PERF;
    } else if (options[kGenConfigType] == "Golden") {
      generator_config.type = TilingImplType::GOLDEN;
    } else {
      generator_config.type = TilingImplType::UNKNOWN;
    }
    generator_config.scenario_type = TilingScenarioType::kAttTools;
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
        if (options.find(kSocVersion) != options.end()) {
          if (options[kSocVersion] == "Ascend910D") {
            generator_config.soc_version = SocVersion::Ascend910D;
          } else if (options[kSocVersion] == "Ascend910B4"){
            generator_config.soc_version = SocVersion::Ascend910B4;
          } else {
            generator_config.soc_version = SocVersion::Ascend910B2;
          }
        } else {
          generator_config.soc_version = SocVersion::Ascend910B2;
        }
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
    InitialzeConfig(generator_config, inner_options);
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
    if (GenerateModelInfo(graphs, model_info_list, options) != SUCCESS) {
      GELOGE(FAILED, "Get model info failed.");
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
    generator_config.scenario_type = TilingScenarioType::kCannAutoFused;
    generator_config.tiling_data_type_name = options[kTilingDataTypeName];
    generator_config.gen_tiling_data = false;
    generator_config.gen_extra_infos = false;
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
  GELOGI("Gen tiling for total [%zu] schedules.", schedule_results.size());
  if (schedule_results.empty()) {
    GELOGE(FAILED, "schedule_results empty.");
    return false;
  }
  std::vector<std::vector<std::vector<ge::AscGraph>>> all_graphs;
  for (const auto &schedule_result : schedule_results) {
    std::vector<std::vector<ge::AscGraph>> cur_graph;
    for (const auto &schedule_group : schedule_result.schedule_groups) {
      cur_graph.emplace_back(schedule_group.impl_graphs);
    }
    all_graphs.emplace_back(cur_graph);
  }
  const auto duration_level = GetDurationLevel(options);
  DurationInitGuard duration_init_guard(duration_level);
  if (all_graphs.size() == 0 || all_graphs[0].size() == 0 || all_graphs[0][0].size() == 0) {
    GELOGE(FAILED, "all_graphs size incorrect.");
    return false;
  }
  if (options.find(kTilingDataTypeName) == options.end()) {
    std::string graph_name = all_graphs[0][0][0].GetName();
    options[kTilingDataTypeName] = graph_name + "TilingData";
  }
  std::map<size_t, std::map<size_t, std::vector<ModelInfo>>> all_model_infos;
  GE_ASSERT_SUCCESS(GetModelInfoMap(all_graphs, options, all_model_infos));
  TilingCodeGenConfig generator_config;
  if (options[kGenConfigType] == "AxesReorder") {
    generator_config.type = TilingImplType::AXES_REORDER;
  } else if (options[kGenConfigType] == "HighPerf") {
    generator_config.type = TilingImplType::HIGH_PERF;
  } else if (options[kGenConfigType] == "Golden") {
    generator_config.type = TilingImplType::GOLDEN;
  } else {
    generator_config.type = TilingImplType::UNKNOWN;
  }
  generator_config.tiling_data_type_name = options[kTilingDataTypeName];
  generator_config.gen_tiling_data = false;
  generator_config.gen_extra_infos = false;
  std::map<std::string, std::string> tiling_res;
  TilingCodeGenerator generator;
  GE_ASSERT_SUCCESS(generator.GenTilingCode(op_name, all_model_infos, generator_config, tiling_res));
  if (tiling_res.find(kTilingFuncIdentify) == tiling_res.end()) {
    GELOGE(FAILED, "Get tiling func failed.");
    return false;
  }
  tiling_func = tiling_res[kTilingFuncIdentify];
  return true;
}
}  // namespace att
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
#include <unordered_set>
#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "base/att_const_values.h"
#include "tiling_data_gen/tiling_data_generator.h"

namespace att {
namespace {
std::string EnsureTrailingSlash(const std::string& path) {
  return path.back() == '/' ? path : path + "/";
}
bool IsUniqueGroups(const TilingModelInfo &all_model_infos) {
  std::unordered_set<size_t> groups_ids;
  std::unordered_set<size_t> impl_graphs_ids;
  for (const auto &model_info : all_model_infos) {
    groups_ids.insert(model_info.schedule_group_ident.group_id);
    impl_graphs_ids.insert(model_info.schedule_group_ident.impl_graph_id);
  }
  return (groups_ids.size() == 1UL) && (impl_graphs_ids.size() == 1UL);
}
}

ge::Status TilingCodeGenerator::GenTilingCode(const std::string &op_type, const TilingModelInfo &model_infos,
                                              const TilingCodeGenConfig &config) {
  std::map<std::string, std::string> tiling_res;
  GE_ASSERT_SUCCESS(GenTilingCode(op_type, model_infos, config, tiling_res), "Gen tiling impl code failed.");
  ge::CodePrinter tiling_dumper;
  if (config.gen_tiling_data) {
    GE_ASSERT_TRUE(tiling_res.find(config.tiling_data_type_name) != tiling_res.end(),
                  "Generate tiling data [%s] failed.", config.tiling_data_type_name.c_str());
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
  return ge::SUCCESS;
}

ge::Status TilingCodeGenerator::GenTilingCode(const std::string &op_type, const TilingModelInfo &model_infos,
                                          const TilingCodeGenConfig &config,
                                          std::map<std::string, std::string> &tiling_res) {
  GELOGI("Start to gen tiling code.");
  TilingCodeGenImplPtr impl = CreateTilingCodeGenImpl(op_type, config, model_infos, {}, true);
  GE_ASSERT_NOTNULL(impl, "Create tiling code gen impl failed, type[%d].", static_cast<int32_t>(config.type));
  GE_ASSERT_SUCCESS(impl->GenTilingHead(tiling_res), "Gen tiling head impl failed, type[%d].",
                    static_cast<int32_t>(config.type));
  GE_ASSERT_SUCCESS(impl->GenTiling(tiling_res), "Gen tiling code impl failed, type[%d].",
                    static_cast<int32_t>(config.type));
  GE_ASSERT_SUCCESS(impl->GenTilingTail(tiling_res), "Gen tiling tail impl failed, type[%d].",
                    static_cast<int32_t>(config.type));
  GE_ASSERT_TRUE(tiling_res.find(kTilingFuncIdentify) != tiling_res.cend(), "Generate tiling func failed.");
  return ge::SUCCESS;
}

TilingCodeGenImplPtr TilingCodeGenerator::CreateTilingCodeGenImpl(const std::string &op_name,
                                                                  const TilingCodeGenConfig &config,
                                                                  const TilingModelInfo &model_infos,
                                                                  const ScoreFuncs &score_funcs,
                                                                  const bool is_uniq_group) {
  TilingCodeGenImplPtr impl;
  if (config.type == TilingImplType::HIGH_PERF) {
    impl = std::shared_ptr<HighPerfTilingCodeGenImpl>(ge::MakeShared<HighPerfTilingCodeGenImpl>(
        op_name, config, model_infos, score_funcs, is_uniq_group));
  } else if (config.type == TilingImplType::AXES_REORDER) {
    impl = std::shared_ptr<AxesReorderTilingCodeGenImpl>(ge::MakeShared<AxesReorderTilingCodeGenImpl>(
        op_name, config, model_infos, score_funcs, is_uniq_group));
  } else if (config.type == TilingImplType::GOLDEN) {
    impl = std::shared_ptr<GoldenTilingCodeGenImpl>(ge::MakeShared<GoldenTilingCodeGenImpl>(
        op_name, config, model_infos, score_funcs, is_uniq_group));
  }
  return impl;
}

ge::Status TilingCodeGenerator::GenTilingCode(const std::string &op_type,
                                              const std::map<std::size_t, ParsedScheduleResult> &model_infos,
                                              const TilingCodeGenConfig &config,
                                              std::map<std::string, std::string> &tiling_res) {
  TilingCodeGenConfig cur_config = config;
  TilingModelInfo all_model_infos;
  ScoreFuncs schedule_result_score_func;
  size_t group_num = 0UL;
  for (const auto &impl_graph_groups : model_infos) {
    for (const auto &sub_graphs : impl_graph_groups.second.groups_tiling_model_info) {
      group_num++;
      all_model_infos.insert(all_model_infos.end(), sub_graphs.second.begin(), sub_graphs.second.end());
    }
    schedule_result_score_func[kModelInfoLevel::K_SCHEDULE_RESULT_LEVEL][impl_graph_groups.second.impl_graph_id] =
        impl_graph_groups.second.score_func;
  }
  GE_ASSERT_TRUE(group_num != 0UL, "group num is zero of op type = %s.", op_type.c_str());
  const bool is_uniq_group = (group_num == 1UL);
  if (is_uniq_group) {
    return GenTilingCode(op_type, all_model_infos, config, tiling_res);
  }
  GenTilingHead(op_type, all_model_infos, config, tiling_res);
  GELOGD("Got model infos size %zu of op type = %s.", all_model_infos.size(), op_type.c_str());
  for (auto &graph_groups : model_infos) {
    for (auto &group_graphs : graph_groups.second.groups_tiling_model_info) {
      cur_config.tiling_data_type_name = group_graphs.second[0].schedule_group_ident.GetGroupPrefix() + "TilingData";
      GE_ASSERT_SUCCESS(GenTilingBody(op_type, group_graphs.second, is_uniq_group, cur_config, tiling_res));
      tiling_res[config.tiling_data_type_name] += tiling_res[cur_config.tiling_data_type_name];
    }
  }
  GenTilingTail(op_type, all_model_infos, config, schedule_result_score_func, tiling_res);
  return ge::SUCCESS;
}

ge::Status TilingCodeGenerator::GenTilingHead(const std::string &op_type,
                                          const TilingModelInfo &all_model_infos,
                                          const TilingCodeGenConfig &config,
                                          std::map<std::string, std::string> &tiling_res) {
  GELOGI("Start to gen tiling head.");
  TilingCodeGenImplPtr impl =
      CreateTilingCodeGenImpl(op_type, config, all_model_infos, {}, IsUniqueGroups(all_model_infos));
  GE_ASSERT_NOTNULL(impl, "Create tiling code gen impl failed, type[%d].", static_cast<int32_t>(config.type));
  GE_ASSERT_SUCCESS(impl->GenTilingHead(tiling_res), "Gen tiling head impl failed, type[%d].",
                    static_cast<int32_t>(config.type));
  return ge::SUCCESS;
}

ge::Status TilingCodeGenerator::GenTilingBody(const std::string &op_type, const TilingModelInfo &all_model_infos,
                                          const bool is_uniq_group, const TilingCodeGenConfig &config,
                                          std::map<std::string, std::string> &tiling_res) {
  GELOGI("Start to gen tiling body.");
  TilingCodeGenImplPtr impl = CreateTilingCodeGenImpl(op_type, config, all_model_infos, {}, is_uniq_group);
  GE_ASSERT_NOTNULL(impl, "Create tiling code gen impl failed, type[%d].", static_cast<int32_t>(config.type));
  GE_ASSERT_SUCCESS(impl->GenTiling(tiling_res), "Gen tiling body impl failed, type[%d].",
                    static_cast<int32_t>(config.type));
  return ge::SUCCESS;
}

ge::Status TilingCodeGenerator::GenTilingTail(const std::string &op_type, const TilingModelInfo &all_model_infos,
                                          const TilingCodeGenConfig &config,
                                          const ScoreFuncs &score_funcs,
                                          std::map<std::string, std::string> &tiling_res) {
  GELOGI("Start to gen tiling tail for %s.", op_type.c_str());
  TilingCodeGenImplPtr impl =
      CreateTilingCodeGenImpl(op_type, config, all_model_infos, score_funcs, IsUniqueGroups(all_model_infos));
  GE_ASSERT_NOTNULL(impl, "Create tiling code gen impl failed, type[%d].", static_cast<int32_t>(config.type));
  GE_ASSERT_SUCCESS(impl->GenTilingTail(tiling_res), "Gen tiling tail impl failed, type[%d].",
                    static_cast<int32_t>(config.type));
  return ge::SUCCESS;
}
}  // namespace att
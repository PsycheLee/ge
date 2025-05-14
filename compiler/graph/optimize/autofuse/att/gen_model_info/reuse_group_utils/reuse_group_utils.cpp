/**
* Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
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
#include "reuse_group_utils.h"
#include <vector>
#include <memory>
#include <map>
#include "common/checker.h"
#include "graph/utils/tensor_utils.h"
#include "equivalent_graph_recognizer.h"
#include "generator/preprocess/args_manager.h"
namespace att {
namespace {
ge::Status GetGroupAscGraphsByIdent(const ScheduleGroupIdent &group_ident,
                                    const std::vector<std::vector<std::vector<ge::AscGraph>>> &all_graphs_lists,
                                    std::vector<ge::AscGraph> &group_asc_graphs) {
  const auto &reuse_group_id = group_ident.group_id;
  const auto &reuse_result_id = group_ident.impl_graph_id;
  GE_ASSERT_TRUE(all_graphs_lists.size() > reuse_result_id);
  GE_ASSERT_TRUE(all_graphs_lists[reuse_result_id].size() > reuse_group_id);
  group_asc_graphs = all_graphs_lists[reuse_result_id][reuse_group_id];
  return ge::SUCCESS;
}

TilingModelInfo *GetGroupModelInfosByIdent(std::map<size_t, ParsedScheduleResult> &all_model_infos,
                                           ScheduleGroupIdent &group_ident) {
  const auto &result_iter = all_model_infos.find(group_ident.impl_graph_id);
  GE_ASSERT_TRUE(result_iter != all_model_infos.cend(), "Get model info failed, result id[%zu] not found.",
                 group_ident.impl_graph_id);
  const auto &groups_iter = result_iter->second.groups_tiling_model_info.find(group_ident.group_id);
  GE_ASSERT_TRUE(groups_iter != result_iter->second.groups_tiling_model_info.cend(),
                 "Get model info failed, group id[%zu] not found.", group_ident.group_id);
  return &groups_iter->second;
}

ge::Status MergeScheduleReuseGroups(ReuseScheduleGroupPtr &merge_from, ReuseScheduleGroupPtr &merge_to) {
  GE_ASSERT_NOTNULL(merge_from, "merge_from is nullptr.");
  GE_ASSERT_NOTNULL(merge_to, "merge_to is nullptr.");
  merge_to->schedule_group_to_info[merge_from->reuse_group_ident].reuse_input_axes = merge_from->info.reuse_input_axes;
  merge_to->schedule_group_to_info[merge_from->reuse_group_ident].reuse_search_axes = merge_from->info.reuse_search_axes;
  merge_to->schedule_group_to_info[merge_from->reuse_group_ident].tiling_keys = merge_from->info.tiling_keys;
  merge_from = merge_to;
  return ge::SUCCESS;
}

ge::Status MergeScheduleReuseGroups(TilingModelInfo *merge_from, TilingModelInfo *merge_to) {
  GE_ASSERT_NOTNULL(merge_from, "merge_from is nullptr.");
  GE_ASSERT_NOTNULL(merge_to, "merge_to is nullptr.");
  GE_ASSERT_TRUE(merge_from->size() == merge_to->size(),
                 "MergeScheduleReuseGroups failed, merge_from size[%zu], merge_to size[%zu]", merge_from->size(),
                 merge_to->size());
  for (size_t i = 0UL; i < merge_from->size(); i++) {
    GELOGD("Merge schedule groups from: %s to: %s", merge_from->at(i).schedule_group_ident.GetGroupPrefix().c_str(),
           merge_to->at(i).schedule_group_ident.GetGroupPrefix().c_str());
    GE_ASSERT_SUCCESS(
        MergeScheduleReuseGroups(merge_from->at(i).reuse_schedule_group, merge_to->at(i).reuse_schedule_group));
  }
  return ge::SUCCESS;
}
}  // namespace
// TTODO 当前仅考虑graph排序一致的场景
bool ReuseGroupUtils::IsGroupGraphsEquivalent(const std::vector<ge::AscGraph> &graphs1,
                                              const std::vector<ge::AscGraph> &graphs2) {
  if (graphs1.size() != graphs2.size()) {
    GELOGD("AscGraphs are not equivalent, graph1 size[%zu], graph2 size[%zu]", graphs1.size(), graphs2.size());
    return false;
  }
  for (size_t i = 0UL; i < graphs1.size(); ++i) {
    if (!EquivalentGraphRecognizer(graphs1[i], graphs2[i]).IsEquivalent()) {
      GELOGD("AscGraphs are not equivalent, graph1[%s], graph2[%s], index[%zu]", graphs1[i].GetName().c_str(),
             graphs2[i].GetName().c_str(), i);
      return false;
    }
  }
  return true;
}

ge::Status ReuseGroupUtils::InitReuseScheduleGroup(const size_t result_id, const size_t group_id,
                                                   TilingModelInfo &group_tiling_model_info) {
  auto reuse_schedule_groups = std::make_shared<ReuseScheduleGroup>();
  GE_ASSERT_NOTNULL(reuse_schedule_groups);
  reuse_schedule_groups->reuse_group_ident = {result_id, group_id};
  std::set<std::string> input_var_names;
  std::vector<std::string> ordered_var_names;
  std::map<std::string, size_t> input_var_name_to_id;
  // 记录输入轴的顺序，保证输入轴的顺序一致
  size_t index = 0UL;
  for (const auto &model_info : group_tiling_model_info) {
    for (const auto &arg : model_info.arg_list) {
      const auto &exp = arg->size->symbol_expr.Serialize();
      GE_ASSERT_NOTNULL(exp.get());
      if (input_var_name_to_id.find(std::string(exp.get())) == input_var_name_to_id.end()) {
        input_var_name_to_id[exp.get()] = index++;
      }
    }
  }
  for (const auto &model_info : group_tiling_model_info) {
    att::ArgsManager args_manager(model_info);
    GE_ASSERT_TRUE(args_manager.Process(false), "Args manager process failed.");
    const auto &inputs = args_manager.GetInputVars();
    for (const auto &input : inputs) {
      ordered_var_names.emplace_back(input.Serialize().get());
      input_var_names.insert(input.Serialize().get());
    }
  }
  // 按照输入轴的顺序排序
  std::sort(ordered_var_names.begin(), ordered_var_names.end(),
            [&input_var_name_to_id](const std::string &a, const std::string &b) {
              return input_var_name_to_id[a] < input_var_name_to_id[b];
            });
  for (auto &ordered_var_name : ordered_var_names) {
    GELOGD("Add input reuse axis: %s for result[%zu] group[%zu] %d", ordered_var_name.c_str(), result_id, group_id);
    reuse_schedule_groups->info.reuse_input_axes.emplace_back(ordered_var_name);
  }
  for (auto &model_info : group_tiling_model_info) {
    for (const auto &arg : model_info.arg_list) {
      const auto iter = input_var_names.find(arg->size->symbol_expr.Serialize().get());
      if (arg->axis_pos == AxisPosition::INNER) {
        const auto &exp = arg->size->symbol_expr.Serialize();
        GE_ASSERT_NOTNULL(exp.get());
        reuse_schedule_groups->info.reuse_search_axes.emplace_back(exp.get());
        GELOGD("Add search reuse axis: %s for result[%zu] group[%zu] %d", exp.get(), result_id, group_id, arg->axis_pos);
      }
    }
    reuse_schedule_groups->info.tiling_keys.emplace_back(model_info.tiling_case_id);
    model_info.reuse_schedule_group = reuse_schedule_groups;
  }
  return ge::SUCCESS;
}

ge::Status ReuseGroupUtils::MergeAllReusableGroups(
    const std::vector<std::vector<std::vector<ge::AscGraph>>> &all_graphs_lists,
    std::map<size_t, ParsedScheduleResult> &all_model_infos) {
  std::vector<ReuseScheduleGroupPtr> reuse_schedule_groups;
  for (const auto &model_info : all_model_infos) {
    for (const auto &group_info : model_info.second.groups_tiling_model_info) {
      if (!group_info.second.empty()) {
        reuse_schedule_groups.emplace_back(group_info.second[0].reuse_schedule_group);
        GELOGD("Insert reuse group: %s", group_info.second[0].schedule_group_ident.GetGroupPrefix().c_str());
      }
    }
  }
  for (size_t i = 0UL; i < reuse_schedule_groups.size(); i++) {
    for (size_t j = i + 1UL; j < reuse_schedule_groups.size(); j++) {
      if ((reuse_schedule_groups[i]->info.reuse_input_axes.size() !=
           reuse_schedule_groups[j]->info.reuse_input_axes.size()) ||
          (reuse_schedule_groups[i]->info.reuse_search_axes.size() !=
           reuse_schedule_groups[j]->info.reuse_search_axes.size()) ||
          (reuse_schedule_groups[i]->info.tiling_keys.size() != reuse_schedule_groups[j]->info.tiling_keys.size())) {
        GELOGD(
            "Can not merge group: %s and %s as they have different reuse input axes size[%zu vs %zu]  or reuse search "
            "axes size[%zu vs %zu] or tiling keys size[%zu "
            "vs %zu]",
            reuse_schedule_groups[i]->reuse_group_ident.GetGroupPrefix().c_str(),
            reuse_schedule_groups[j]->reuse_group_ident.GetGroupPrefix().c_str(),
            reuse_schedule_groups[i]->info.reuse_input_axes.size(),
            reuse_schedule_groups[j]->info.reuse_input_axes.size(),
            reuse_schedule_groups[i]->info.reuse_search_axes.size(),
            reuse_schedule_groups[j]->info.reuse_search_axes.size(), reuse_schedule_groups[j]->info.tiling_keys.size(),
            reuse_schedule_groups[j]->info.tiling_keys.size());
        break;
      }
      std::vector<ge::AscGraph> got_asc_graphs_to;
      GE_ASSERT_SUCCESS(
          GetGroupAscGraphsByIdent(reuse_schedule_groups[i]->reuse_group_ident, all_graphs_lists, got_asc_graphs_to));
      std::vector<ge::AscGraph> got_asc_graphs_from;
      GE_ASSERT_SUCCESS(
          GetGroupAscGraphsByIdent(reuse_schedule_groups[j]->reuse_group_ident, all_graphs_lists, got_asc_graphs_from));
      // 检查Group内的AscGraph是否均等价，若均等价， 可以合并所有可以复用的group
      if (IsGroupGraphsEquivalent(got_asc_graphs_to, got_asc_graphs_from)) {
        GE_ASSERT_TRUE(!got_asc_graphs_to.empty());
        GELOGI("AscGraphs are equivalent, graph size[%zu], ident is [%s vs %s]", got_asc_graphs_from.size(),
               reuse_schedule_groups[i]->reuse_group_ident.GetGroupPrefix().c_str(),
               reuse_schedule_groups[j]->reuse_group_ident.GetGroupPrefix().c_str());
        auto group_from = GetGroupModelInfosByIdent(all_model_infos, reuse_schedule_groups[j]->reuse_group_ident);
        auto group_to = GetGroupModelInfosByIdent(all_model_infos, reuse_schedule_groups[i]->reuse_group_ident);
        GE_ASSERT_NOTNULL(group_from);
        GE_ASSERT_NOTNULL(group_to);
        GE_ASSERT_SUCCESS(MergeScheduleReuseGroups(group_from, group_to));
      }
    }
  }
  return ge::SUCCESS;
}
}
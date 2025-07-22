/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "offline_model_config_parser.h"
#include <sstream>
#include <fstream>
#include <set>
#include <regex>
#include "nlohmann/json.hpp"
#include "dflow/inc/data_flow/model/pne_model.h"
#include "ge/ge_api_error_codes.h"
#include "ge/ge_api_types.h"
#include "common/ge_inner_error_codes.h"
#include "common/debug/ge_log.h"
#include "common/plugin/ge_util.h"
#include "common/checker.h"
#include "graph/def_types.h"
#include "common/debug/log.h"
#include "graph/utils/file_utils.h"
#include "graph/ge_local_context.h"

namespace ge {
namespace {
const std::string kFlowType = "flow";
const std::string kRootModelName = "RootModel";
constexpr int32_t kRootModelInstanceId = -1;
constexpr size_t kOldLogicDeviceSize = 3UL;
constexpr size_t kLogicDeviceSize = 4UL;
constexpr size_t kRelationSize = 2UL;
constexpr size_t kMaxErrorStrLen = 128U;
} // namespace

void to_json(nlohmann::json &json_obj, const HcomCommGroup &comm_group) {
  json_obj = nlohmann::json{{"group_name", comm_group.group_name},
                            {"group_rank_list", comm_group.group_rank_list}};
}

static void from_json(const nlohmann::json &j, ge::DeployConfig &deploy_config) {
  (void)j.at("submodel_name").get_to(deploy_config.submodel_name);
  (void)j.at("deploy_device_id_list").get_to(deploy_config.deploy_device);
}

static void from_json(const nlohmann::json &j, ge::SubModelNameId &submode_name_to_id) {
  (void)j.at("submodel_name").get_to(submode_name_to_id.submodel_name);
  (void)j.at("model_instance_id").get_to(submode_name_to_id.submode_id);
}

static void from_json(const nlohmann::json &j, ge::CfgCommGroup &comm_group) {
  (void)j.at("group_name").get_to(comm_group.group_name);
  (void)j.at("group_rank_list").get_to(comm_group.rank_list);
}

static void from_json(const nlohmann::json &j, ge::CfgRankTable &cfg_rank_table) {
  (void)j.at("rank_id").get_to(cfg_rank_table.rank_id);
  (void)j.at("model_instance_id").get_to(cfg_rank_table.submodel_instance_id);
}

static void from_json(const nlohmann::json &j, ge::ConfigModelRelation &model_relation) {
  (void)j.at("edge_type").get_to(model_relation.edge_type);
  (void)j.at("edge_src").get_to(model_relation.edge_src);
  (void)j.at("edge_dst").get_to(model_relation.edge_dst);
}

OfflineModelRelation::OfflineModelRelation(std::map<std::string, std::string> submodel_name_to_file) :
    submodel_name_to_file_list_(std::move(submodel_name_to_file)) {}

Status OfflineModelRelation::InitSubmodelInfos(const std::map<std::string, std::string> &name_to_logic_dev_list,
                                               const std::map<std::string, uint32_t> &name_to_instance_ids) {
  for (const auto &name_and_dev : name_to_logic_dev_list) {
    SubmodelConfigInfo &submodel_info = submodel_name_to_info_[name_and_dev.first];
    submodel_info.submodel_name = name_and_dev.first;
    // find model path
    if (submodel_name_to_file_list_.count(name_and_dev.first) == 0UL) {
      GELOGE(FAILED, "Cant find submodel [%s] model file in directory.", name_and_dev.first.c_str());
      return FAILED;
    } else {
      submodel_info.submodel_path = submodel_name_to_file_list_[name_and_dev.first];
    }
    // find deploy device list
    std::vector<string> node_and_device = ge::StringUtils::Split(name_and_dev.second, ':');
    if ((node_and_device.size() != kLogicDeviceSize) && (node_and_device.size() != kOldLogicDeviceSize)) {
      GELOGE(PARAM_INVALID, "Invalid logic device id[%s] configuration.", name_and_dev.second.c_str());
      return PARAM_INVALID;
    }
    try {
      submodel_info.model_type = PNE_ID_NPU;
      for (const auto &id : node_and_device) {
        submodel_info.deploy_logic_device_ids.emplace_back(std::stoi(id));
        if (id == "-1") {
          submodel_info.model_type = PNE_ID_CPU;
        }
      }
    } catch (std::invalid_argument &) {
      GELOGE(FAILED, "[Invalid][Config] submodel [%s] deploy logic device list [%s] is illegal.",
             name_and_dev.first.c_str(), name_and_dev.second.c_str());
      return FAILED;
    }
  }
  submodel_name_to_file_list_.clear();
  // update submodel file
  for (const auto &submodel_info : submodel_name_to_info_) {
    submodel_name_to_file_list_[submodel_info.first] = submodel_info.second.submodel_path;
  }

  if (name_to_instance_ids.empty()) {
    GELOGD("There is no model instance id in config file.");
    return SUCCESS;
  }

  if (name_to_instance_ids.size() != submodel_name_to_info_.size()) {
    GELOGE(FAILED, "Invalid size between name_to_id [%zu] and name_to_dev [%zu]",
           name_to_instance_ids.size(), submodel_name_to_info_.size());
    return FAILED;
  }
  for (const auto &name_and_id : name_to_instance_ids) {
    if (submodel_name_to_info_.count(name_and_id.first) == 0UL) {
      GELOGE(FAILED, "Invalid config result of submodel name [%s] cant be fount deploy logic dev.",
             name_and_id.first.c_str());
      return FAILED;
    } else {
      submodel_name_to_info_[name_and_id.first].submodel_instance_id = name_and_id.second;
      submode_id_to_name_[name_and_id.second] = name_and_id.first;
    }
  }
  return SUCCESS;
}

Status OfflineModelRelation::FillSubModelFlowRelation(const std::vector<std::string> &model_id_with_src_id,
                                                      const std::vector<std::string> &model_id_with_dst_id) {
  if ((model_id_with_src_id.size() != kRelationSize) || (model_id_with_dst_id.size() != kRelationSize)) {
    GELOGE(PARAM_INVALID, "Model relation should only contain model id and in/out id");
    return PARAM_INVALID;
  }
  EdgeInfo src_edge;
  EdgeInfo dst_edge;
  try {
    src_edge.related_model_instance_id = std::stoi(model_id_with_src_id[0UL]);
    dst_edge.related_model_instance_id = std::stoi(model_id_with_dst_id[0UL]);
    src_edge.related_indices = static_cast<uint32_t>(std::stoi(model_id_with_src_id[1UL]));
    dst_edge.related_indices = static_cast<uint32_t>(std::stoi(model_id_with_dst_id[1UL]));
  } catch (std::invalid_argument &) {
    GELOGE(FAILED, "Invalid relation config. src or dst config is invalid");
    return FAILED;
  }
  uint32_t record_num = 0U;
  for (auto &name_and_submodel : submodel_name_to_info_) {
    auto &submodel_info = name_and_submodel.second;
    if (dst_edge.related_model_instance_id == static_cast<int32_t>(submodel_info.submodel_instance_id)) {
      submodel_info.flow_input_mapping[dst_edge.related_indices] = src_edge;
      if (src_edge.related_model_instance_id == kRootModelInstanceId) {
        input_files_to_related_indices_[submodel_info.submodel_path][dst_edge.related_indices] =
            src_edge.related_indices;
      }
      ++record_num;
    }
    if (src_edge.related_model_instance_id == static_cast<int32_t>(submodel_info.submodel_instance_id)) {
      submodel_info.flow_output_mapping[src_edge.related_indices].emplace_back(dst_edge);
      if (dst_edge.related_model_instance_id == kRootModelInstanceId) {
        output_files_to_related_indices_[submodel_info.submodel_path][src_edge.related_indices] =
            dst_edge.related_indices;
      }
      ++record_num;
    }
  }
  if ((record_num == 0U) ||
      ((record_num == 1U) && (src_edge.related_model_instance_id != kRootModelInstanceId) &&
      (dst_edge.related_model_instance_id != kRootModelInstanceId))) {
    GELOGE(FAILED, "Invalid src model instance id [%d] or dst model instance id [%d]",
           src_edge.related_model_instance_id, dst_edge.related_model_instance_id);
    return FAILED;
  }
  return SUCCESS;
}

void OfflineModelRelation::GetModelNameByFileName(const std::string &model_file, std::string &model_name) const {
  for (const auto &name_and_file : submodel_name_to_file_list_) {
    if (name_and_file.second == model_file) {
      model_name = name_and_file.first;
      return;
    }
  }
}

void OfflineModelRelation::GetModelInputIndices(const std::string &model_name,
                                                std::map<uint32_t, uint32_t> &related_indices) const {
  related_indices.clear();
  const auto file_iter = submodel_name_to_file_list_.find(model_name);
  if (file_iter == submodel_name_to_file_list_.cend()) {
    GELOGW("Can find model name [%s] in name to file list", model_name.c_str());
    return;
  }
  const auto iter = input_files_to_related_indices_.find(file_iter->second);
  if (iter != input_files_to_related_indices_.end()) {
    related_indices.insert(iter->second.begin(), iter->second.end());
  }
  return;
}

void OfflineModelRelation::GetAllModelFiles(std::vector<std::string> &model_files) const {
  model_files.clear();
  for (const auto &name_and_file : submodel_name_to_file_list_) {
    model_files.emplace_back(name_and_file.second);
  }
}

Status OfflineModelRelation::GetRelatedSubmodelnameAndIndices(const std::string &submodel_name,
    std::map<std::string, std::map<uint32_t, uint32_t>> &input_name_to_indices,
    std::map<std::string, std::map<uint32_t, uint32_t>> &output_name_to_indices) const {
  input_name_to_indices.clear();
  output_name_to_indices.clear();
  const auto iter = submodel_name_to_info_.find(submodel_name);
  if (iter == submodel_name_to_info_.cend()) {
    GELOGE(FAILED, "Can not find submodel name [%s] in name to info config", submodel_name.c_str());
    return FAILED;
  }
  for (const auto &flow_output : iter->second.flow_output_mapping) {
    for (const auto &output : flow_output.second) {
      if (output.related_model_instance_id == kRootModelInstanceId) {
        auto &indices_map = output_name_to_indices[kRootModelName];
        indices_map[flow_output.first] = output.related_indices;
      } else {
        const auto name_iter = submode_id_to_name_.find(static_cast<uint32_t>(output.related_model_instance_id));
        if (name_iter == submode_id_to_name_.cend()) {
          GELOGE(FAILED, "Parser config error result of model id [%d] not in id to name map.",
                 output.related_model_instance_id);
          return FAILED;
        }
        auto &indices_map = output_name_to_indices[name_iter->second];
        indices_map[flow_output.first] = output.related_indices;
      }
    }
  }
  for (const auto &flow_input : iter->second.flow_input_mapping) {
    if (flow_input.second.related_model_instance_id == kRootModelInstanceId) {
      auto &indices_map = input_name_to_indices[kRootModelName];
      indices_map[flow_input.first] = flow_input.second.related_indices;
    } else {
      const auto name_iter = submode_id_to_name_.find(static_cast<uint32_t>(
          flow_input.second.related_model_instance_id));
      if (name_iter == submode_id_to_name_.cend()) {
        GELOGE(FAILED, "Parser config error result of model id [%d] not in id to name map.",
               flow_input.second.related_model_instance_id);
        return FAILED;
      }
      auto &indices_map = input_name_to_indices[name_iter->second];
      indices_map[flow_input.first] = flow_input.second.related_indices;
    }
  }
  return SUCCESS;
}

Status OfflineModelRelation::SetGroupNameToRankIds(const std::vector<CfgCommGroup> &cfg_comm_groups) {
  for (const auto &group_name_and_rank_ids : cfg_comm_groups) {
    const std::string &group_name = group_name_and_rank_ids.group_name;
    const std::string &rank_ids_str = group_name_and_rank_ids.rank_list;
    const auto normalized = StringUtils::ReplaceAll(rank_ids_str, " ", "");
    if (normalized.empty()) {
      GELOGE(PARAM_INVALID, "Rank string[%s] is invalid.", rank_ids_str.c_str());
      return PARAM_INVALID;
    }
    const std::regex remove_brackets(R"(\[?([0-9,]+)\]?)");
    std::smatch match_result;
    if (!std::regex_match(normalized, match_result, remove_brackets)) {
      GELOGE(FAILED, "Invalid rank ids:%s for group name %s", rank_ids_str.c_str(), group_name.c_str());
      return FAILED;
    }
    const auto rank_id_list = StringUtils::Split(match_result.str(1), ',');
    for (const std::string &rank_id : rank_id_list) {
      try {
        (void)rank_id_to_group_names_[static_cast<uint32_t>(std::stoi(rank_id))].insert(group_name);
      } catch (const std::invalid_argument &) {
        GELOGE(FAILED, "Invalid rank id:%s for group name %s (invalid_argument)", rank_id.c_str(), group_name.c_str());
        return FAILED;
      } catch (const std::out_of_range &) {
        GELOGE(FAILED, "Invalid rank id:%s for group name %s (out_of_range)", rank_id.c_str(), group_name.c_str());
        return FAILED;
      }
    }
  }
  return SUCCESS;
}

Status OfflineModelRelation::SetRankIdToModelIds(const std::vector<CfgRankTable> &cfg_rank_table) {
  for (const auto &rank_and_model_id : cfg_rank_table) {
    std::map<uint32_t, uint32_t>::const_iterator iter = model_instance_id_to_rank_id_.find(
        rank_and_model_id.submodel_instance_id);
    if ((iter != model_instance_id_to_rank_id_.cend()) && (iter->first != rank_and_model_id.rank_id)) {
      GELOGE(FAILED, "Submodel instance id %u can not both applied rank id %u and rank id %u",
             rank_and_model_id.submodel_instance_id, iter->first, rank_and_model_id.rank_id);
      return FAILED;
    }
    model_instance_id_to_rank_id_[rank_and_model_id.submodel_instance_id] = rank_and_model_id.rank_id;
  }
  return SUCCESS;
}

Status OfflineModelRelation::CheckHcomInfoValid() {
  if (rank_id_to_group_names_.empty() && model_instance_id_to_rank_id_.empty()) {
    GELOGW("There is no hcom info in model relation config indicating submodel should not contain hcom ops.");
    return SUCCESS;
  }
  with_hcom_info_ = true;
  for (auto &submodel_name_and_info : submodel_name_to_info_) {
    const uint32_t submodel_instance_id = submodel_name_and_info.second.submodel_instance_id;
    std::map<uint32_t, uint32_t>::const_iterator iter = model_instance_id_to_rank_id_.find(submodel_instance_id);
    if (iter == model_instance_id_to_rank_id_.cend()) {
      GELOGE(FAILED, "can not find rank ids for model instance id %u", submodel_instance_id);
      return FAILED;
    }
    const auto iter_group = rank_id_to_group_names_.find(iter->second);
    if (iter_group == rank_id_to_group_names_.cend()) {
      GELOGE(FAILED, "Can not find group name for rank id %u", iter->second);
      return FAILED;
    }
    submodel_name_and_info.second.rank_id = iter->second;
  }
  return SUCCESS;
}

Status OfflineModelRelation::GetRankIdBySubmodelName(const std::string &submodel_name, uint32_t &rank_id) const {
  const auto iter = submodel_name_to_info_.find(submodel_name);
  if (iter == submodel_name_to_info_.cend()) {
    GELOGE(FAILED, "Cant not find submodel info by name %s.", submodel_name.c_str());
    return FAILED;
  }
  rank_id = iter->second.rank_id;
  return SUCCESS;
}

Status OfflineModelRelation::GetLogicDeviceIdToRankIds(
    std::map<std::string, std::vector<uint32_t>> &device_ids_to_rank_ids) const {
  for (const auto &name_and_info : submodel_name_to_info_) {
    std::string logic_dev_id;
    TransferToLogicDeviceId(name_and_info.second.deploy_logic_device_ids, logic_dev_id);
    const auto iter = model_instance_id_to_rank_id_.find(name_and_info.second.submodel_instance_id);
    if (iter == model_instance_id_to_rank_id_.cend()) {
      GELOGE(FAILED, "Can not find rank id for submodel instance id %u", name_and_info.second.submodel_instance_id);
      return FAILED;
    }
    device_ids_to_rank_ids[logic_dev_id].emplace_back(iter->second);
  }
  return SUCCESS;
}

void OfflineModelRelation::GetGroupNameToRankIds(
    std::map<std::string, std::vector<uint32_t>> &group_name_to_rank_ids) const {
  for (const auto &rank_id_and_group_names : rank_id_to_group_names_) {
    const uint32_t rank_id = rank_id_and_group_names.first;
    const auto &group_names = rank_id_and_group_names.second;
    for (const auto &group_name : group_names) {
      group_name_to_rank_ids[group_name].emplace_back(rank_id);
    }
  }
}

Status OfflineModelRelation::GetCfgGroupNameTable(std::string &hcom_group_to_ranks) const {
  std::map<std::string, std::vector<uint32_t>> group_name_to_rank_ids;
  std::vector<HcomCommGroup> hcom_info_list;
  GetGroupNameToRankIds(group_name_to_rank_ids);
  for (auto &name_and_rank : group_name_to_rank_ids) {
    HcomCommGroup hcom_info;
    hcom_info.group_name = name_and_rank.first;
    hcom_info.group_rank_list = std::move(name_and_rank.second);
    hcom_info_list.emplace_back(hcom_info);
  }
  // The internally constructed string can ensure that the encoding format is utf-8
  const nlohmann::json js = hcom_info_list;
  hcom_group_to_ranks = js.dump();
  GELOGI("Get hcom json %s by multi graph config.", hcom_group_to_ranks.c_str());
  return SUCCESS;
}

Status OfflineModelRelation::GetLogicDeviceId(const std::string &model_name,
                                              std::string &logic_device_id) {
  if (submodel_name_to_info_.count(model_name) == 0UL) {
    GELOGE(FAILED, "Submodel name [%s] can be found in config parser.", model_name.c_str());
    return FAILED;
  }
  TransferToLogicDeviceId(submodel_name_to_info_[model_name].deploy_logic_device_ids, logic_device_id);
  return SUCCESS;
}

void OfflineModelRelation::TransferToLogicDeviceId(const std::vector<int32_t> &logic_dev_ids,
                                                     std::string &logic_device_id) const {
  for (const int32_t device : logic_dev_ids) {
    logic_device_id += (std::to_string(device) + ":");
  }
  logic_device_id = logic_device_id.substr(0, logic_device_id.size() - 1UL);
  GELOGI("Get logic device id = %s.", logic_device_id.c_str());
}

bool OfflineModelRelation::IsCpuModel(const std::string &model_name) const {
  const auto iter = submodel_name_to_info_.find(model_name);
  if ((iter != submodel_name_to_info_.cend()) && (iter->second.model_type == PNE_ID_CPU)) {
    return true;
  }
  return false;
}

void OfflineModelRelation::PrintSubmodelConfig() const {
  for (const auto &name_and_info : submodel_name_to_info_) {
    std::stringstream ss;
    ss << "submodel name [" << name_and_info.first << "], ";
    ss << "submodel instance id [" << name_and_info.second.submodel_instance_id << "], ";
    ss << "submodel graph path [" << name_and_info.second.submodel_path << "], ";
    ss << "deploy config [";
    for (const auto &device_id : name_and_info.second.deploy_logic_device_ids) {
      ss << device_id << ":";
    }
    ss << "]";
    GELOGD("[Offline][Config] %s", ss.str().c_str());
    ss.clear();
    ss.str("");
    ss << "flow input [current_model_index:related_model_id:related_model_index ";
    // src indices: related model id : dst indices
    for (const auto &flow_input : name_and_info.second.flow_input_mapping) {
      ss << flow_input.first << ":" << flow_input.second.related_model_instance_id << ":";
      ss << flow_input.second.related_indices << " ";
    }
    ss << "]";
    GELOGD("[Offline][Config] %s", ss.str().c_str());
    ss.clear();
    ss.str("");
    ss << "flow output [current_model_index:related_model_id:related_model_index ";
    for (const auto &flow_output : name_and_info.second.flow_output_mapping) {
      ss << flow_output.first << ":" ;
      for (const auto &output : flow_output.second) {
        ss << output.related_model_instance_id << ":";
        ss << output.related_indices << " ";
      }
    }
    ss << "]";
    GELOGD("[Offline][Config] %s", ss.str().c_str());
  }
}

OfflineModelConfigParser &OfflineModelConfigParser::Instance() {
  static OfflineModelConfigParser offline_model_config_parser;
  return offline_model_config_parser;
}

Status OfflineModelConfigParser::ParserOfflineModelConfig(const std::string &offline_model_relation_path,
                                                          const std::vector<std::string> &src_graph_names) {
  if (src_graph_names.empty()) {
    GELOGE(PARAM_INVALID, "Source graph names can not be empty.");
    return PARAM_INVALID;
  }
  const std::string real_path = RealPath(offline_model_relation_path.c_str());
  if (real_path.empty()) {
    GELOGE(FAILED, "Model relation real path is empty: %s", offline_model_relation_path.c_str());
    return FAILED;
  }
  std::map<std::string, std::string> name_to_file;
  for (const auto &graph_name : src_graph_names) {
    name_to_file[graph_name] = graph_name;
  }

  const std::lock_guard<std::mutex> lock(mutex_);
  if (relation_path_to_relation_.count(real_path) != 0) {
    GELOGI("Model relation path %s has already been parser.", offline_model_relation_path.c_str());
    return SUCCESS;
  }
  const auto offline_model_relation_cfg = MakeShared<OfflineModelRelation>(name_to_file);
  GE_CHECK_NOTNULL(offline_model_relation_cfg);
  if (ParserOfflineModelConfig(real_path, *offline_model_relation_cfg.get()) != SUCCESS) {
    GELOGE(FAILED, "[Parser][OfflineModelRelation] failed. Path:%s, RealPath:%s",
           offline_model_relation_path.c_str(), real_path.c_str());
    return FAILED;
  }
  relation_path_to_relation_[real_path] = offline_model_relation_cfg;
  offline_model_relation_cfg->PrintSubmodelConfig();
  auto graph_options = GetThreadLocalContext().GetAllGraphOptions();
  graph_options[ge::MODEL_RELATION_CONFIG] = real_path;
  GetThreadLocalContext().SetGraphOption(graph_options);
  return SUCCESS;
}

Status OfflineModelConfigParser::ParserOfflineModelConfig(const std::string &offline_model_relation_path,
                                                          const std::string &offline_model_path) {
  if (offline_model_path.empty()) {
    GELOGE(PARAM_INVALID, "Offline model shared dir can not be empty.");
    return PARAM_INVALID;
  }
  const std::string real_path = RealPath(offline_model_relation_path.c_str());
  if (real_path.empty()) {
    GELOGE(FAILED, "Model relation real path is empty: %s", offline_model_relation_path.c_str());
    return FAILED;
  }
  const std::lock_guard<std::mutex> lock(mutex_);
  if (relation_path_to_relation_.count(real_path) != 0) {
    GELOGI("Model relation path %s has already been parser.", offline_model_relation_path.c_str());
    return SUCCESS;
  }
  std::map<std::string, std::string> name_to_file;
  if (ResolveSubmodelPath(offline_model_path, name_to_file) != SUCCESS) {
    GELOGE(FAILED, "resolve submodel path %s failed.", offline_model_path.c_str());
    return FAILED;
  }
  if (name_to_file.empty()) {
    GELOGE(PARAM_INVALID, "Model name with file relation can not be empty");
    return PARAM_INVALID;
  }
  const auto offline_model_relation_cfg = MakeShared<OfflineModelRelation>(name_to_file);
  GE_CHECK_NOTNULL(offline_model_relation_cfg);
  if (ParserOfflineModelConfig(real_path, *offline_model_relation_cfg.get()) != SUCCESS) {
    GELOGE(FAILED, "[Parser][OfflineModelRelation] failed. Path:%s, RealPath:%s",
           offline_model_relation_path.c_str(), real_path.c_str());
    return FAILED;
  }
  relation_path_to_relation_[real_path] = offline_model_relation_cfg;
  offline_model_relation_cfg->PrintSubmodelConfig();
  auto graph_options = GetThreadLocalContext().GetAllGraphOptions();
  graph_options[ge::MODEL_RELATION_CONFIG] = real_path;
  GetThreadLocalContext().SetGraphOption(graph_options);
  return SUCCESS;
}

Status OfflineModelConfigParser::ParserOfflineModelConfig(const std::string &offline_model_relation_path,
                                                          OfflineModelRelation& model_relation) const {
  // parser config file which include three parts:deploy config; name to id; model relation
  std::ifstream fin(offline_model_relation_path);
  if (!fin.is_open()) {
    GELOGE(FAILED, "[Read][File]Read offline model config file[%s] failed", offline_model_relation_path.c_str());
    return FAILED;
  }
  try {
    nlohmann::json js;
    fin >> js;
    std::map<std::string, std::string> name_to_logic_dev_list;
    const auto deploy_configs = js.at("deploy_config").get<std::vector<DeployConfig>>();
    GE_CHK_STATUS_RET(ParserSubmodelDeployConfig(deploy_configs, name_to_logic_dev_list),
                      "[Parser][Submodel] deployer config failed.");
    std::map<std::string, uint32_t> name_to_instance_id_list;
    if (js.contains("model_name_to_instance_id")) {
      const auto name_to_ids = js.at("model_name_to_instance_id").get<std::vector<SubModelNameId>>();
      GE_CHK_STATUS_RET(ParserSubmodelInstanceId(name_to_ids, name_to_instance_id_list),
                        "[Parser][Submodel] instance id failed.");
    }
    GE_CHK_STATUS_RET(model_relation.InitSubmodelInfos(name_to_logic_dev_list, name_to_instance_id_list),
                      "[Init][Submodel] info failed.");
    if (js.contains("comm_group")) {
      const auto comm_group_to_rank_list = js.at("comm_group").get<std::vector<CfgCommGroup>>();
      GE_CHK_STATUS_RET(model_relation.SetGroupNameToRankIds(comm_group_to_rank_list),
                        "[Set][GroupName] info failed.");
    }

    if (js.contains("rank_table")) {
      const auto rank_id_to_model_id = js.at("rank_table").get<std::vector<CfgRankTable>>();
      GE_CHK_STATUS_RET(model_relation.SetRankIdToModelIds(rank_id_to_model_id),
                        "[Set][GroupName] to rank ids failed.");
    }
    GE_CHK_STATUS_RET(model_relation.CheckHcomInfoValid(),
                      "[Check][HcomInfo] in model relation file is invalid.");
    // user can only config deploy logic id when submodel relation is in model file
    if ((!js.contains("model_relation"))) {
      model_relation.SetWithRelation(false);
      // tensor 切分场景
      GELOGI("There is no model relation config in file [%s].", offline_model_relation_path.c_str());
      return SUCCESS;
    }
    model_relation.SetWithRelation(true);
    const auto json_model_relations = js.at("model_relation").get<std::vector<ConfigModelRelation>>();
    GE_CHK_STATUS_RET(ParserSubmodelRelation(json_model_relations, model_relation),
                      "[Paser][Submodel] relation failed.");
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "[Check][File]Invalid json file, exception:%s", e.what());
    REPORT_INPUT_ERROR("WF0001", std::vector<std::string>({"filepath"}),
                       std::vector<std::string>({offline_model_relation_path}));
    return FAILED;
  }
  GELOGI("Parse offline model config from file [%s] successfully", offline_model_relation_path.c_str());
  return SUCCESS;
}

Status OfflineModelConfigParser::ParserSubmodelDeployConfig(const std::vector<DeployConfig> &deploy_configs,
    std::map<std::string, std::string> &name_to_logic_dev) const {
  for (const auto &model_deploy : deploy_configs) {
    const std::string &submodel_name = model_deploy.submodel_name;
    const std::string &logic_dev_list = model_deploy.deploy_device;
    if ((!submodel_name.empty()) && (!logic_dev_list.empty())) {
      name_to_logic_dev[submodel_name] = logic_dev_list;
    } else {
      GELOGE(FAILED, "[Parser][OfflineDeployConfig] failed result of empty submodel name or device id list");
      return FAILED;
    }
  }
  return SUCCESS;
}

Status OfflineModelConfigParser::ParserSubmodelInstanceId(const std::vector<SubModelNameId> &name_to_ids,
    std::map<std::string, uint32_t> &name_to_instance_id) const {
  for (const auto &submodel_name_and_id : name_to_ids) {
    const std::string submodel_name = submodel_name_and_id.submodel_name;
    const uint32_t submodel_instance_id = submodel_name_and_id.submode_id;
    if (!submodel_name.empty()) {
      name_to_instance_id[submodel_name] = submodel_instance_id;
    } else {
      GELOGE(FAILED, "[Parser][SubmodelInstanceId] failed result of empty submodel name");
      return FAILED;
    }
  }
  return SUCCESS;
}

Status OfflineModelConfigParser::ParserSubmodelRelation(const std::vector<ConfigModelRelation> &relations,
                                                        OfflineModelRelation &model_relation) const {
  for (const auto &edge_info : relations) {
    const std::string &edge_src = edge_info.edge_src;
    const std::string &edge_dst = edge_info.edge_dst;
    if (edge_info.edge_type != kFlowType) {
      GELOGE(PARAM_INVALID, "Edge type is only supported to be defined as flow in current version.");
      return PARAM_INVALID;
    }
     // 0:0 src is output indices 0 in submodel 0; 1:tag0 src is tag0 in submodel 1
    const auto model_id_with_src_id = ge::StringUtils::Split(edge_src, ':');
    //  0:0 dst is input indices 0 in submodel 0; 1:tag0 dst is tag0 in submodel 1
    const auto model_id_with_dst_id = ge::StringUtils::Split(edge_dst, ':');
    GELOGD("model_id_with_src_id:%s, model_id_with_dst_id:%s", edge_src.c_str(), edge_dst.c_str());
    GE_CHK_STATUS_RET(model_relation.FillSubModelFlowRelation(model_id_with_src_id, model_id_with_dst_id),
                      "[Fill][Submodel] flow relation failed.");
  }
  return SUCCESS;
}

Status OfflineModelConfigParser::ResolveSubmodelPath(const std::string &offline_model_path,
                                                     std::map<std::string, std::string> &name_to_file) const {
  const std::string real_path = RealPath(offline_model_path.c_str());
  if (real_path.empty()) {
    GELOGE(FAILED, "Offline model path is invalid");
    return FAILED;
  }
  char_t err_buf[kMaxErrorStrLen + 1U] = {};
  const int32_t is_dir = mmIsDir(real_path.c_str());
  // Lib plugin path does not exist
  if (is_dir != EN_OK) {
    const auto err_msg = mmGetErrorFormatMessage(mmGetErrorCode(), &err_buf[0], kMaxErrorStrLen);
    GELOGE(FAILED, "Invalid path for load: %s, errmsg:%s", real_path.c_str(), err_msg);
    return FAILED;
  }
  mmDirent **entries = nullptr;
  const auto ret = mmScandir(real_path.c_str(), &entries, nullptr, nullptr);
  if (ret < EN_OK) {
    const auto err_msg = mmGetErrorFormatMessage(mmGetErrorCode(), &err_buf[0], kMaxErrorStrLen);
    GELOGE(FAILED, "scan dir failed. path = %s, ret = %d, errmsg = %s", real_path.c_str(), ret, err_msg);
    return FAILED;
  }
  for (int32_t i = 0; i < ret; ++i) {
    mmDirent * const entry = entries[i];
    if (static_cast<uint32_t>(entry->d_type) == static_cast<uint32_t>(MM_DT_DIR)) {
      continue;
    }

    const std::string file_name = entry->d_name;
    const std::string full_name = real_path + "/" + file_name;
    name_to_file[file_name] = full_name;
    GELOGD("Get submodel name [%s] by file [%s]", file_name.c_str(), full_name.c_str());
  }
  mmScandirFree(entries, ret);
  return SUCCESS;
}

void OfflineModelConfigParser::GetModelNameByFileName(const std::string &model_file, std::string &model_name) const {
  const auto offline_relation = GetParsedRelation();
  if (offline_relation != nullptr) {
    return offline_relation->GetModelNameByFileName(model_file, model_name);
  }
  return;
}

void OfflineModelConfigParser::GetModelInputIndices(const std::string &model_name,
                                                    std::map<uint32_t, uint32_t> &related_indices) const {
  const auto offline_relation = GetParsedRelation();
  if (offline_relation != nullptr) {
    return offline_relation->GetModelInputIndices(model_name, related_indices);
  }
  return;
}

void OfflineModelConfigParser::GetAllModelFiles(std::vector<std::string> &model_files) const {
  const auto offline_relation = GetParsedRelation();
  if (offline_relation != nullptr) {
    return offline_relation->GetAllModelFiles(model_files);
  }
  return;
}

Status OfflineModelConfigParser::GetRelatedSubmodelnameAndIndices(const std::string &submodel_name,
    std::map<std::string, std::map<uint32_t, uint32_t>> &input_name_to_indices,
    std::map<std::string, std::map<uint32_t, uint32_t>> &output_name_to_indices) const {
  const auto offline_relation = GetParsedRelation();
  GE_CHECK_NOTNULL(offline_relation, "Offline model relation has not been parser.");
  return offline_relation->GetRelatedSubmodelnameAndIndices(submodel_name, input_name_to_indices,
                                                            output_name_to_indices);
}

Status OfflineModelConfigParser::GetLogicDeviceId(const std::string &model_name,
                                                  std::string &logic_device_id) const {
  const auto offline_relation = GetParsedRelation();
  if (offline_relation != nullptr) {
    return offline_relation->GetLogicDeviceId(model_name, logic_device_id);
  }
  GELOGE(FAILED, "Offline model relation has not been parser.");
  return FAILED;
}

bool OfflineModelConfigParser::IsCpuModel(const std::string &model_name) const {
  const auto offline_relation = GetParsedRelation();
  if (offline_relation != nullptr) {
    return offline_relation->IsCpuModel(model_name);
  }
  return false;
}

bool OfflineModelConfigParser::IsTensorParallel() const {
  const auto offline_relation = GetParsedRelation();
  if (offline_relation != nullptr) {
    return offline_relation->IsTensorParallel();
  }
  return false;
}

std::shared_ptr<OfflineModelRelation> OfflineModelConfigParser::GetParsedRelation() const {
  std::string model_relation_cfg;
  (void)GetThreadLocalContext().GetOption(MODEL_RELATION_CONFIG, model_relation_cfg);
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto iter = relation_path_to_relation_.find(model_relation_cfg);
  if (iter == relation_path_to_relation_.cend()) {
    GELOGW("Relation config path %s has not been parsed.", model_relation_cfg.c_str());
    return nullptr;
  }
  return iter->second;
}

bool OfflineModelConfigParser::IsActive() const {
  std::string model_relation_cfg;
  (void)GetThreadLocalContext().GetOption(MODEL_RELATION_CONFIG, model_relation_cfg);
  const std::lock_guard<std::mutex> lock(mutex_);
  return (relation_path_to_relation_.count(model_relation_cfg) > 0UL);
}

bool OfflineModelConfigParser::IsWithHcomInfo() const {
  const auto offline_relation = GetParsedRelation();
  if (offline_relation != nullptr) {
    return offline_relation->IsWithHcomInfo();
  }
  return false;
}

Status OfflineModelConfigParser::GetRankIdBySubmodelName(const std::string &submodel_name, uint32_t &rank_id) const {
  const auto offline_relation = GetParsedRelation();
  if (offline_relation != nullptr) {
    return offline_relation->GetRankIdBySubmodelName(submodel_name, rank_id);
  }
  GELOGE(FAILED, "Offline model relation has not been parser.");
  return FAILED;
}

Status OfflineModelConfigParser::GetLogicDeviceIdToRankIds(
    std::map<std::string, std::vector<uint32_t>> &device_ids_to_rank_ids) const {
  const auto offline_relation = GetParsedRelation();
  if (offline_relation != nullptr) {
    return offline_relation->GetLogicDeviceIdToRankIds(device_ids_to_rank_ids);
  }
  GELOGE(FAILED, "Offline model relation has not been parser.");
  return FAILED;
}

Status OfflineModelConfigParser::GetGroupNameToRankIds(
    std::map<std::string, std::vector<uint32_t>> &group_name_to_rank_ids) const {
  const auto offline_relation = GetParsedRelation();
  if (offline_relation != nullptr) {
    offline_relation->GetGroupNameToRankIds(group_name_to_rank_ids);
    return SUCCESS;
  }
  GELOGE(FAILED, "Offline model relation has not been parser.");
  return FAILED;
}

Status OfflineModelConfigParser::GetCfgGroupNameTable(std::string &hcom_group_to_ranks) const {
  const auto offline_relation = GetParsedRelation();
  if (offline_relation != nullptr) {
    return offline_relation->GetCfgGroupNameTable(hcom_group_to_ranks);
  }
  GELOGE(FAILED, "Offline model relation has not been parser.");
  return FAILED;
}


void OfflineModelConfigParser::Reset() {
  relation_path_to_relation_.clear();
}
} // namespace ge

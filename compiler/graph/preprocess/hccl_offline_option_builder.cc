/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "hccl_offline_option_builder.h"
#include <fstream>
#include <set>
#include "graph/utils/graph_utils.h"
#include "common/types.h"
#include "framework/common/ge_types.h"
#include "graph/ge_global_options.h"
#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "framework/common/debug/log.h"
#include "ge/ge_api_error_codes.h"
#include "mmpa/mmpa_api.h"
#include "graph/ge_local_context.h"

#define USED_BY_JSON __attribute__((unused)) static

namespace ge {
namespace {
const std::string kAscend310P3 = "Ascend310P3";
const std::string kDefaultGroupName = "hccl_world_group";
const std::string kRankTableStatus = "completed";
const std::string kRankTableVersion = "1.1";
const std::string kEnable = "1";
constexpr size_t kNodeIdx = 1UL;
constexpr size_t kItemIdx = 2UL;
constexpr size_t kDeviceIdx = 3UL;
constexpr size_t kValidElementNum = 4UL;
const char_t *const kHelperResFilePath = "HELPER_RES_FILE_PATH";
const char_t *const kResourceConfigPath = "RESOURCE_CONFIG_PATH";
constexpr size_t kMaxPathLen = 1024UL;
const std::string kNodeDefStr = "\"node_def\":\[\{";
const std::string kItemTypeNode = "\"item_type\":";

template <typename T>
Status TransJsonToDump(const T &orignal_data, std::string &json_to_str) {
  try {
    nlohmann::json js = orignal_data;
    json_to_str = js.dump();
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "object trans to json and dump exception. %s", e.what());
    return FAILED;
  }
  return SUCCESS;
}
} // namespace

USED_BY_JSON void to_json(nlohmann::json &json_obj, const ge::RankMap &rank_map) {
  json_obj = nlohmann::json{{"rank_id", std::to_string(rank_map.rank_id)},
                             {"item_id", std::to_string(rank_map.logic_device_id)}};
}

USED_BY_JSON void to_json(nlohmann::json &json_obj, const ge::NodeInfo &node_info) {
  json_obj = nlohmann::json{{"node_id", std::to_string(node_info.node_id)},
                             {"rank_list", node_info.logic_rank_id_to_device_id}};
}

USED_BY_JSON void to_json(nlohmann::json &json_obj, const ge::LogicRankTable &logic_rank_table) {
  json_obj = nlohmann::json{{"node_list", logic_rank_table.node_infos},
                            {"status", kRankTableStatus},
                            {"version", kRankTableVersion}};
}

USED_BY_JSON void from_json(const nlohmann::json &j, ge::ConfigItemInfo &item) {
  j.at("item_id").get_to(item.item_id);
}

USED_BY_JSON void from_json(const nlohmann::json &j, ge::ConfigNodeInfo &node) {
  j.at("node_id").get_to(node.node_id);
  j.at("item_list").get_to(node.item_list);
}

USED_BY_JSON void from_json(const nlohmann::json &j, ge::ConfigClusters &cluster) {
  j.at("cluster_nodes").get_to(cluster.node_list);
}

USED_BY_JSON void from_json(const nlohmann::json &j, ge::ConfigDeviceIds &conf_device_ids) {
  if (j.contains("device_id")) {
    j.at("device_id").get_to(conf_device_ids.device_id);
  }
}

USED_BY_JSON void from_json(const nlohmann::json &j, ge::ConfigItemDefList &conf_device_list) {
  if (j.contains("device_list")) {
    j.at("device_list").get_to(conf_device_list.device_infos);
  } else {
    ConfigDeviceIds device_id = {0};
    conf_device_list.device_infos.emplace_back(device_id);
  }
  j.at("item_type").get_to(conf_device_list.item_type);
}

HcclOfflineOptionBuilder &HcclOfflineOptionBuilder::Instance() {
  static HcclOfflineOptionBuilder hccl_offlie_option_builder;
  return hccl_offlie_option_builder;
}

Status HcclOfflineOptionBuilder::Initialize(const std::string &soc_version,
                                            const std::string &logic_topo_config) {
  if (inited_) {
    GELOGI("Hccl offline option builder has already been initialized. Skip initial again.");
    return SUCCESS;
  }

  logic_topo_config_path_ = RealPath(logic_topo_config.c_str());
  soc_version_ = soc_version;
  if ((logic_topo_config_path_.empty()) || (soc_version_.empty())) {
    GELOGW("Current offline model should neither contain hcom ops nor enable algorithm to split model "
           "result of empty logic_topo_path(%s) or soc_version(%s).",
           logic_topo_config_path_.c_str(), soc_version_.c_str());
    return SUCCESS;
  }
  const auto graph_options = GetThreadLocalContext().GetAllGraphOptions();
  if ((graph_options.find(DISTRIBUTED_CLUSTER_BUILD) != graph_options.end()) && (soc_version_ == kAscend310P3)) {
    is_heterogeneous_ = true;
    GELOGI("Current offline model will be deployed on helper environment.");
  }
  GE_ASSERT_SUCCESS(ParseLogicNumaConfig(), "Parse Logic NumaConfig failed");
  inited_ = true;
  return SUCCESS;
}

void HcclOfflineOptionBuilder::Finalize() {
  logic_nodes_id_to_item_id_.clear();
  logic_device_ids_.clear();
  group_to_rank_ids_.clear();
  node_infos_.node_infos.clear();
  device_ids_.clear();
  logic_rank_table_.clear();
  group_name_table_.clear();
  soc_version_.clear();
  logic_topo_config_path_.clear();
  inited_ = false;
  numa_config_str_.clear();
}

Status HcclOfflineOptionBuilder::ParseLogicNumaConfig() {
  GELOGI("Start parser numa config from file :%s", logic_topo_config_path_.c_str());
  std::ifstream fin(logic_topo_config_path_);
  if (!fin.is_open()) {
    GELOGE(FAILED, "Read numa config %s failed", logic_topo_config_path_.c_str());
    return FAILED;
  }
  try {
    nlohmann::json js;
    fin >> js;
    numa_config_str_ = js.dump();
    GELOGI("Get logic numa config %s success.", numa_config_str_.c_str());
    auto json_obj = js.find("cluster");
    GE_ASSERT_TRUE(json_obj != js.end(), "Cluster node is missing in JSON config file.");
    const auto clusters = json_obj->get<std::vector<ConfigClusters>>();
    for (const auto &cluster : clusters) {
      for (const auto &node : cluster.node_list) {
        std::vector<int32_t> &item_list = logic_nodes_id_to_item_id_[node.node_id];
        for (const auto &item : node.item_list) {
          item_list.emplace_back(item.item_id);
        }
      }
    }
    json_obj = js.find("item_def");
    GE_ASSERT_TRUE(json_obj != js.end(), "Item def node is missing in JSON config file.");
    const auto item_defs = json_obj->get<std::vector<ConfigItemDefList>>();
    for (const auto &item_def : item_defs) {
      GELOGD("Parser item type is :%s", item_def.item_type.c_str());
      for (const auto &device_ids : item_def.device_infos) {
        logic_device_ids_.emplace_back(device_ids.device_id);
      }
    }
    GE_ASSERT_SUCCESS(UpdateNumaStrForAutoMode(js), "[Update][Numa] config string for auto split mode failed.");
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "Parser json file %s failed. %s", logic_topo_config_path_.c_str(), e.what());
    return FAILED;
  }
  GE_ASSERT_SUCCESS(GenerateLogicRankTable(), "[Generate][Logic] rank table failed.");
  GE_ASSERT_SUCCESS(GenerateGroupNameToRankId(), "[Generate][Group] name to rank id failed.");
  return SUCCESS;
}

Status HcclOfflineOptionBuilder::UpdateNumaStrForAutoMode(const nlohmann::json &json_config) {
  std::string item_type;
  try {
    if (!json_config.contains("node_def")) {
      GELOGD("There is no node_def node in logic cluster config json.");
      return SUCCESS;
    }
    nlohmann::json json_nodes_def = json_config.at("node_def").get<nlohmann::json>();
    for (const auto &json_node_def : json_nodes_def) {
      if (!json_node_def.contains("item")) {
        continue;
      }
      nlohmann::json json_item = json_node_def.at("item").get<nlohmann::json>();
      GE_ASSERT_TRUE(json_item.size() == 1U, "Invalid item in node def");
      item_type = json_item[0].at("item_type").get<std::string>();
      GELOGD("Got item type %s from node_def success.", item_type.c_str());
      break;
    }
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "Invalid json, exception:%s", e.what());
    return FAILED;
  }
  if (!item_type.empty()) {
    std::string tmp_numa_config = numa_config_str_;
    const auto pos = numa_config_str_.find(kNodeDefStr);
    if (pos != string::npos) {
      numa_config_str_ = tmp_numa_config.substr(0, pos + kNodeDefStr.length()) +
                         kItemTypeNode + "\"" + item_type + "\"," +
                         tmp_numa_config.substr(pos + kNodeDefStr.length(), numa_config_str_.length());
      GELOGI("Logic numa config is %s after updated.", numa_config_str_.c_str());
    }
  }
  return SUCCESS;
}

Status HcclOfflineOptionBuilder::GenerateLogicRankTable() {
  uint32_t logic_rank_id = 0U;
  for (const auto &node_and_items : logic_nodes_id_to_item_id_) {
    const int32_t node_id = node_and_items.first;
    const std::string device_index_part1 = (is_heterogeneous_) ? (std::to_string(node_id) + ":") :
                                                                 ("0:" + std::to_string(node_id) + ":");
    NodeInfo node_info;
    node_info.node_id = node_id;
    auto &logic_rank_id_to_device_id = node_info.logic_rank_id_to_device_id;
    // set host logic rank id
    for (const auto &item_id : node_and_items.second) {
      const std::string device_index_part2 = std::to_string(item_id);
      for (const auto &device_id : logic_device_ids_) {
        RankMap rank_map = {.rank_id = logic_rank_id,
                            .logic_device_id = (item_id * static_cast<int32_t>(logic_device_ids_.size()) + device_id)};
        logic_rank_id_to_device_id.emplace_back(rank_map);
        ++logic_rank_id;
        const std::string device_index_part3 = (is_heterogeneous_) ? (":" + std::to_string(device_id)) : "";
        const string device_info_str = device_index_part1 + device_index_part2 + device_index_part3;
        device_ids_[device_info_str] = {static_cast<int32_t>(node_id), item_id, device_id};
        GELOGD("Parser device info :%s, node id:%u, item_id:%d, device_id:%d",
               device_info_str.c_str(), node_id, item_id, device_id);
      }
    }

    node_infos_.node_infos.emplace_back(node_info);
  }
  GELOGD("Generate logic node finish node info size :%zu. device id size :%zu",
         node_infos_.node_infos.size(), device_ids_.size());
  GE_ASSERT_SUCCESS(TransJsonToDump<LogicRankTable>(node_infos_, logic_rank_table_),
                    "Generate logic rank table failed.");
  GE_ASSERT_TRUE(!logic_rank_table_.empty());
  GELOGI("Generate default logic rank table success :%s", logic_rank_table_.c_str());
  return SUCCESS;
}

Status HcclOfflineOptionBuilder::GenerateGroupNameToRankId() {
  HcomCommGroup hcom_group;
  hcom_group.group_name = kDefaultGroupName;
  for (const auto &node_info : node_infos_.node_infos) {
    for (const auto &rank_map : node_info.logic_rank_id_to_device_id) {
      hcom_group.group_rank_list.emplace_back(rank_map.rank_id);
    }
  }
  group_to_rank_ids_.emplace_back(hcom_group);
  GELOGD("Group name to rank id size: %zu", group_to_rank_ids_.size());
  GE_ASSERT_SUCCESS(TransJsonToDump<std::vector<HcomCommGroup>>(group_to_rank_ids_, group_name_table_),
                    "Generate logic rank table failed.");
  GELOGI("Generate default group name list success. %s", group_name_table_.c_str());
  return SUCCESS;
}

Status HcclOfflineOptionBuilder::CheckAndUpdateNodeInfos(
    const std::map<std::string, std::vector<uint32_t>> &device_id_to_rank_ids) {
  if (!inited_) {
    GELOGD("Online mode need not uptdate and check Node infos");
    return SUCCESS;
  }
  std::map<uint32_t, std::map<uint32_t, int32_t>> node_id_to_rank_and_device;
  for (const auto &device_to_rank : device_id_to_rank_ids) {
    const std::string &device_info = device_to_rank.first;
    std::vector<std::string> devices = ge::StringUtils::Split(device_info, ':');
    GE_ASSERT(devices.size() == kValidElementNum);
    std::vector<uint32_t> device_ids;
    try {
      for (const auto &device_str : devices) {
        device_ids.emplace_back(std::stoi(device_str));
      }
    } catch (std::invalid_argument &) {
      GELOGE(FAILED, "transfer logic device info :%s failed.", device_info);
      return FAILED;
    }
    for (const auto &rank_id : device_to_rank.second) {
      node_id_to_rank_and_device[device_ids.at(kNodeIdx)][rank_id] = device_ids.at(kItemIdx) *
          ((is_heterogeneous_) ? 2UL : 1UL) + device_ids.at(kDeviceIdx);
    }
  }
  node_infos_.node_infos.clear();
  for (const auto &node_and_rank_device : node_id_to_rank_and_device) {
    NodeInfo node_info;
    node_info.node_id = node_and_rank_device.first;
    for (const auto &src_rank_and_device : node_and_rank_device.second) {
      RankMap rank_map = {.rank_id = src_rank_and_device.first, .logic_device_id =  src_rank_and_device.second};
      node_info.logic_rank_id_to_device_id.emplace_back(rank_map);
    }
    node_infos_.node_infos.emplace_back(node_info);
  }
  GE_ASSERT_SUCCESS(TransJsonToDump<LogicRankTable>(node_infos_, logic_rank_table_),
                    "Update logic rank talbe failed.");
  GEEVENT("Update logic rank table :%s success", logic_rank_table_.c_str());
  return SUCCESS;
}
} // namespace ge

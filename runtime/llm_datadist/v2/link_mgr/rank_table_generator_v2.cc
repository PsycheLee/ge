/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "rank_table_generator_v2.h"
#include <map>
#include <set>
#include "nlohmann/json.hpp"

namespace llm {
namespace rank_table_v2 {
static void from_json(const nlohmann::json &j, DeviceInfo &d) {
  j.at("device_id").get_to(d.device_id);
  j.at("super_device_id").get_to(d.super_device_id);
  if (j.contains("device_ip")) {
    j.at("device_ip").get_to(d.device_ip);
  }
}

static void to_json(nlohmann::json &j, const DeviceInfo &d) {
  j = nlohmann::json{};
  j["device_id"] = d.device_id;
  j["super_device_id"] = d.super_device_id;
  if (!d.device_ip.empty()) {
    j["device_ip"] = d.device_ip;
  }
  j["rank_id"] = std::to_string(d.rank_id);
}

static void from_json(const nlohmann::json &j, ServerInfo &s) {
  j.at("server_id").get_to(s.server_id);
  j.at("device").get_to(s.device_list);
}

static void to_json(nlohmann::json &j, const ServerInfo &s) {
  j = nlohmann::json{};
  j["server_id"] = s.server_id;
  j["device"] = s.device_list;
}

static void from_json(const nlohmann::json &j, ServerIdInfo &s) {
  j.at("server_id").get_to(s.server_id);
}

static void to_json(nlohmann::json &j, const ServerIdInfo &s) {
  j = nlohmann::json{};
  j["server_id"] = s.server_id;
}

static void from_json(const nlohmann::json &j, SuperPodInfo &s) {
  j.at("super_pod_id").get_to(s.super_pod_id);
  j.at("server_list").get_to(s.server_list);
}

static void to_json(nlohmann::json &j, const SuperPodInfo &s) {
  j = nlohmann::json{};
  j["super_pod_id"] = s.super_pod_id;
  j["server_list"] = s.server_list;
}

static void from_json(const nlohmann::json &j, RankTableInfo &r) {
  j.at("version").get_to(r.version);
  j.at("server_list").get_to(r.server_list);
  if (j.contains("super_pod_list")) {
    j.at("super_pod_list").get_to(r.super_pod_list);
  }
}

static void to_json(nlohmann::json &j, const RankTableInfo &r) {
  j = nlohmann::json{};
  j["version"] = r.version;
  j["server_count"] = std::to_string(r.server_list.size());
  j["server_list"] = r.server_list;
  if (!r.super_pod_list.empty()) {
    j["super_pod_list"] = r.super_pod_list;
  }
  j["status"] = r.status;
}
}

rank_table_v2::RankTableInfo RankTableGeneratorV2::LoadFromJsonStr(const std::string &rank_table) {
  auto j = nlohmann::json::parse(rank_table);
  return j.get<rank_table_v2::RankTableInfo>();
}

ge::Status RankTableGeneratorV2::MergeRankTable(const rank_table_v2::RankTableInfo &local_rank_table,
                                                const rank_table_v2::RankTableInfo &peer_rank_table,
                                                rank_table_v2::RankTableInfo &merged_rank_table) {
  std::map<std::string, std::set<rank_table_v2::DeviceInfo>> merged_server_info;
  for (const auto &server : local_rank_table.server_list) {
    for (const auto &device : server.device_list) {
      merged_server_info[server.server_id].emplace(device);
    }
  }
  for (const auto &server : peer_rank_table.server_list) {
    for (const auto &device : server.device_list) {
      auto peer_device = device;
      peer_device.is_local = false;
      merged_server_info[server.server_id].emplace(peer_device);
    }
  }

  merged_rank_table.version = local_rank_table.version;
  merged_rank_table.status = local_rank_table.status;
  int32_t rank_id = 0;
  for (const auto &it : merged_server_info) {
    const auto &server_id = it.first;
    const auto &device_set = it.second;
    rank_table_v2::ServerInfo server_info{};
    server_info.server_id = server_id;
    for (const auto& device : device_set) {
      auto device_info = device;
      device_info.rank_id = rank_id;
      rank_id++;
      server_info.device_list.emplace_back(device_info);
    }
    merged_rank_table.server_list.emplace_back(server_info);
  }

  std::map<std::string, std::set<rank_table_v2::ServerIdInfo>> merged_pod_info;
  for (const auto &pod : local_rank_table.super_pod_list) {
    for (const auto &server_id : pod.server_list) {
      merged_pod_info[pod.super_pod_id].emplace(server_id);
    }
  }
  for (const auto &pod : peer_rank_table.super_pod_list) {
    for (const auto &server_id : pod.server_list) {
      merged_pod_info[pod.super_pod_id].emplace(server_id);
    }
  }
  for (const auto &it : merged_pod_info) {
    const auto &pod_id = it.first;
    const auto &server_set = it.second;
    rank_table_v2::SuperPodInfo pod_info{};
    pod_info.super_pod_id = pod_id;
    for (const auto &server_id : server_set) {
      pod_info.server_list.emplace_back(server_id);
    }
    merged_rank_table.super_pod_list.emplace_back(pod_info);
  }
  return ge::SUCCESS;
}

ge::Status RankTableGeneratorV2::Generate(std::string &rank_table) {
  rank_table_v2::RankTableInfo local_rank_table{};
  rank_table_v2::RankTableInfo peer_rank_table{};
  GELOGI("Rank table generate begin, local comm res:%s, peer comm res:%s",
         local_comm_res_.c_str(), peer_comm_res_.c_str());
  try {
    local_rank_table = RankTableGeneratorV2::LoadFromJsonStr(local_comm_res_);
    peer_rank_table = RankTableGeneratorV2::LoadFromJsonStr(peer_comm_res_);
  } catch (const nlohmann::json::exception &e) {
    GELOGE(ge::LLM_PARAM_INVALID, "Failed to load rank table, exception:%s", e.what());
    return ge::LLM_PARAM_INVALID;
  }
  GE_CHK_STATUS_RET(MergeRankTable(local_rank_table, peer_rank_table, merged_rank_table_),
                    "Failed to merge rank table");
  try {
    nlohmann::json j = merged_rank_table_;
    rank_table = j.dump();
  } catch (const nlohmann::json::exception &e) {
    GELOGE(ge::LLM_PARAM_INVALID, "Failed to dump rank table, exception:%s", e.what());
    return ge::LLM_PARAM_INVALID;
  }
  GELOGI("Rank table generated successfully, rank table:%s", rank_table.c_str());
  return ge::SUCCESS;
}

int32_t RankTableGeneratorV2::GetLocalRankId() {
  for (const auto &server : merged_rank_table_.server_list) {
    for (const auto &device : server.device_list) {
      if (device.is_local) {
        return device.rank_id;
      }
    }
  }
  return -1;
}

int32_t RankTableGeneratorV2::GetPeerRankId() {
  for (const auto &server : merged_rank_table_.server_list) {
    for (const auto &device : server.device_list) {
      if (!device.is_local) {
        return device.rank_id;
      }
    }
  }
  return -1;
}
}  // namespace llm

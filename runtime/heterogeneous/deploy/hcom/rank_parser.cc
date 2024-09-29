/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/hcom/rank_parser.h"
#include <utility>
#include "nlohmann/json.hpp"

namespace ge {
constexpr int32_t kMaxRankIdStrLen = 128;
constexpr int32_t kDecimalBase = 10;
constexpr uint32_t kSpecialRank = 0xaa;
constexpr uint32_t kCommonRank = 0;

struct ModelRank {
  uint32_t model;
  uint32_t rank;
};

struct ModeDevice {
  uint32_t model;
  uint32_t device;
};

struct GroupRanks {
  std::string group;
  std::vector<uint32_t> ranks;
};

static void from_json(const nlohmann::json &j, struct ModelRank &d) {
  j.at("model_instance_id").get_to(d.model);
  j.at("rank_id").get_to(d.rank);
}

static void from_json(const nlohmann::json &j, struct ModeDevice &d) {
  j.at("model_instance_id").get_to(d.model);
  j.at("device_id").get_to(d.device);
}

static void from_json(const nlohmann::json &j, struct GroupRanks &d) {
  j.at("group_id").get_to(d.group);
  j.at("group_rank_list").get_to(d.ranks);
}

Status RankParser::ParseClusterInfo(const std::string &hccl_cluster_info, const std::string &model_deploy_info) {
  nlohmann::json j_hccl;
  nlohmann::json j_deploy;

  try {
    j_hccl = nlohmann::json::parse(hccl_cluster_info);
    j_deploy = nlohmann::json::parse(model_deploy_info);

    auto j_rank_table = j_hccl.at("rankTable");
    auto model_rank = j_rank_table.get<std::vector<struct ModelRank>>();
    for (const auto &t : model_rank) {
      model_to_rank_.emplace(std::make_pair(t.model, t.rank));
    }

    auto j_sub_groups = j_hccl.at("subGroups");
    auto group_rank = j_sub_groups.get<std::vector<struct GroupRanks>>();
    for (const auto &t : group_rank) {
      sub_groups_.emplace(std::make_pair(t.group, t.ranks));
    }

    auto model_device = j_deploy.get<std::vector<struct ModeDevice>>();
    for (const auto &t : model_device) {
      const auto &find = device_to_ranks_.find(t.device);
      if (find != device_to_ranks_.end()) {
        std::vector<uint32_t> &rs = find->second;
        const auto &f = model_to_rank_.find(t.model);
        if (f == model_to_rank_.end()) {
          GELOGE(FAILED, "[Check][Rank]Cannot find model:%u.", t.model);
          REPORT_CALL_ERROR("E19999", "Cannot find model:%u.", t.model);
          return FAILED;
        }
        rs.emplace_back(f->second);
        rank_to_device_.emplace(std::make_pair(f->second, t.device));
      } else {
        std::vector<uint32_t> rs;
        const auto &f = model_to_rank_.find(t.model);
        if (f == model_to_rank_.end()) {
          GELOGE(FAILED, "[Check][Rank]Cannot find model:%u.", t.model);
          REPORT_CALL_ERROR("E19999", "Cannot find model:%u.", t.model);
          return FAILED;
        }
        rs.emplace_back(f->second);
        device_to_ranks_.emplace(std::make_pair(t.device, rs));
        rank_to_device_.emplace(std::make_pair(f->second, t.device));
      }
    }
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "[Check][Json]Invalid json file, cluster info:%s, deploy info:%s, exception:%s.",
           hccl_cluster_info.c_str(), model_deploy_info.c_str(), e.what());
    REPORT_CALL_ERROR("E19999", "Invalid json file, cluster info:%s, deploy info:%s, exception:%s.",
                      hccl_cluster_info.c_str(), model_deploy_info.c_str(), e.what());
    return FAILED;
  }
  return SUCCESS;
}

uint32_t AutoArrangeRankParser::GetAutoArrangeRankId() {
  return rank_index_++;
}

void AutoArrangeRankParser::Reset() {
  rank_index_ = 0;
}
}  // namespace ge

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef RUNTIME_COMMUNICATION_RANK_PARSER_H_
#define RUNTIME_COMMUNICATION_RANK_PARSER_H_
#include <vector>
#include <map>
#include <cstdlib>
#include <string>

#include "mmpa/mmpa_api.h"
#include "framework/common/debug/ge_log.h"

namespace ge {
class AutoArrangeRankParser {
 public:
  AutoArrangeRankParser() = default;
  ~AutoArrangeRankParser() = default;

  static AutoArrangeRankParser &GetInstance() {
    static thread_local AutoArrangeRankParser instance;
    return instance;
  }

  void Reset();

  uint32_t GetAutoArrangeRankId();

 private:
  uint32_t rank_index_ = 0;
};

class RankParser {
 public:
  Status Init(const std::string &hccl_cluster_info, const std::string &model_deploy_info) {
    GELOGI("[RankParser][Rank] Cluster info is %s, deploy info is %s", hccl_cluster_info.c_str(),
           model_deploy_info.c_str());
    model_to_rank_.clear();
    device_to_ranks_.clear();
    rank_to_device_.clear();
    sub_groups_.clear();
    return ParseClusterInfo(hccl_cluster_info, model_deploy_info);
  }

  const std::vector<uint32_t> &GetRanks(uint32_t device_id) {
    return device_to_ranks_.find(device_id)->second;
  }

  std::map<std::string, std::vector<uint32_t>> &GetSubGroups() {
    return sub_groups_;
  }

  Status GetDeviceFromeRank(uint32_t rank_id, uint32_t *device) {
    const auto &find = rank_to_device_.find(rank_id);
    if (find == rank_to_device_.end()) {
      return FAILED;
    }
    *device = find->second;
    return SUCCESS;
  }

  Status GetRankFromSubModel(uint32_t model_instance_id, uint32_t *rank_id) {
    const auto &find = model_to_rank_.find(model_instance_id);
    if (find == model_to_rank_.end()) {
      return FAILED;
    }
    *rank_id = find->second;
    return SUCCESS;
  }

  static RankParser &GetInstance() {
    static RankParser instance;
    return instance;
  }

 private:
  Status ParseClusterInfo(const std::string &hccl_cluster_info, const std::string &model_deploy_info);

  std::map<uint32_t, uint32_t> model_to_rank_;
  std::map<uint32_t, std::vector<uint32_t>> device_to_ranks_;
  std::map<uint32_t, uint32_t> rank_to_device_;
  std::map<std::string, std::vector<uint32_t>> sub_groups_;  // group_to_ranK_
};
}  // namespace ge

#endif  // RUNTIME_COMMUNICATION_RANK_PARSER_H_

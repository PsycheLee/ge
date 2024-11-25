/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef RUNTIME_COMMUNICATION_COMM_DOMAIN_MANAGER_H_
#define RUNTIME_COMMUNICATION_COMM_DOMAIN_MANAGER_H_

#include <mutex>
#include <string>
#include <vector>

#include "ge/ge_api_error_codes.h"
#include "deploy/resource/device_info.h"
#include "deploy/hcom/cluster/cluster_data.h"

namespace ge {
struct CommDomainRank {
  std::string rank_id;
  std::string device_id;
  std::string port;
  std::string rank_ip;
  std::string super_device_id;
  bool is_event_related;
  bool is_support_super_device_id;
};

struct CommDomainNode {
  std::string node_addr;
  std::vector<CommDomainRank> ranks;
  std::string server_id;
};

struct CommDomainRankTable {
  std::string collective_id;
  std::vector<CommDomainNode> nodes;
  std::string status;
  std::string version;
};

struct CommDomainRole {
  std::string ipaddr;
  int32_t port;
  int32_t id;
};

struct CommDomainRoleTable {
  std::vector<CommDomainRole> servers;
  std::vector<CommDomainRole> clients;
};

class CommDomainManager {
 public:
  static CommDomainManager &GetInstance() {
    static CommDomainManager instance;
    return instance;
  }

  Status Init(const std::string &local_addr, std::vector<DeviceInfo> &devices);
  static Status GenerateRankTable(const std::vector<DeviceInfo> &device_list, std::string &rank_table);
  static Status SetHcomRankTable(const std::string &rank_table);
  void DestroyRankTable();

  Status GenerateRankTableFromClusterSpec(std::string &rank_table_str, std::string &role_table_str);

  std::map<std::string, std::vector<uint32_t>> &GetRankMap() {
    return rank_map_;
  };

  const std::string &GetRankTable() {
    return rank_table_;
  }

  const std::string &GetRoleTable() {
    return role_table_;
  }

  const std::vector<uint32_t> &GetGroupRanks() {
    return group_ranks_;
  }

  const std::vector<uint32_t> &GetEvictAllGatherGroupRanks() {
    return all_gather_group_ranks_;
  }

 private:
  static void TransClusterNodes(const std::vector<ClusterNodeInfo> &nodes,
                                std::vector<DeviceInfo> &cluster_devices);
  static Status TransToCommNodes(const std::vector<DeviceInfo> &device_list,
                                 std::vector<CommDomainNode> &node_list);
  static void InitRankTable(const std::vector<CommDomainNode> &nodes,
                            CommDomainRankTable &rank_table);

  Status CreateNodesFromClusterSpec(CommDomainRankTable &rank_table, CommDomainRoleTable &role_table);
  Status CreateNodesForPs(std::vector<CommDomainNode> &nodes, std::vector<CommDomainRole> &servers);
  Status CreateNodesForWorker(std::vector<CommDomainNode> &nodes, std::vector<CommDomainRole> &clients);
  static Status GetOrCreateDomainNode(const std::string &node_ip,
                                      std::vector<CommDomainNode> &nodes,
                                      CommDomainNode *&node);
  bool IsSupportMultiDevices() const;
  static Status FindNodeServerId(const std::string &ipaddr, std::string &server_id);
 private:
  std::string rank_table_;
  std::string role_table_;
  // group rank list: root rank(0) + all ps ranks
  std::vector<uint32_t> group_ranks_;
  std::vector<uint32_t> all_gather_group_ranks_;
  // key: device key, value: {key : process_id, value: rank_id}
  std::map<std::string, std::vector<uint32_t>> rank_map_;
  std::vector<DeviceInfo> device_list_;
  mutable std::mutex mu_;
  uint32_t rank_id_generator_ = 0U;
};
}  // namespace ge
#endif  // RUNTIME_COMMUNICATION_COMM_DOMAIN_MANAGER_H_

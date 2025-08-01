/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/hcom/comm_domain_manager.h"
#include "common/plugin/plugin_manager.h"
#include "common/config/json_parser.h"
#include "hccl/hccl_types.h"
#include "nlohmann/json.hpp"
#include "framework/common/debug/ge_log.h"
#include "framework/common/util.h"
#include "graph/ge_context.h"
#include "graph/utils/file_utils.h"
#include "deploy/hcom/cluster/cluster_manager.h"
#include "deploy/resource/resource_manager.h"
#include "common/config/configurations.h"
#include "deploy/resource/deployer_port_distributor.h"

namespace ge {
namespace {
const std::string kConfigVersion = "version";
constexpr int32_t kDefaultProcessId = 0;
constexpr uint32_t kDefaultRootRank = 0U;
const std::string kDefaultAvailPorts = "61000~65535"; // ip_local_port_range is 32768~60999
}  // namespace

static void to_json(nlohmann::json &j, const CommDomainRank &p) {
  if (p.is_event_related && p.device_id == "-1") {
    j = nlohmann::json{{"rank_id", p.rank_id}, {"device_id", p.device_id}};
  } else if (p.is_support_super_device_id) {
    j = nlohmann::json{{"rank_id", p.rank_id}, {"device_id", p.device_id}, {"sdid", p.super_device_id},
                       {"port", p.port}, {"rank_ip", p.rank_ip}, {"bind_device_id", "0"}};
  } else {
    j = nlohmann::json{{"rank_id", p.rank_id}, {"device_id", p.device_id}, {"port", p.port}, {"rank_ip", p.rank_ip}};
  }
}

static void to_json(nlohmann::json &j, const CommDomainNode &p) {
  if (!p.server_id.empty()) {
    j = nlohmann::json{{"server_id", p.server_id}, {"node_addr", p.node_addr}, {"ranks", p.ranks}};
  } else {
    j = nlohmann::json{{"node_addr", p.node_addr}, {"ranks", p.ranks}};
  }
}

static void to_json(nlohmann::json &j, const CommDomainRankTable &p) {
  if (p.version == "1.2") {
    j = nlohmann::json{{"collective_id", p.collective_id},
                       {"node_list", p.nodes},
                       {"status", p.status},
                       {"version", "1.1"},
                       {"heterog_sub_version", p.version}};
  } else {
    j = nlohmann::json{{"collective_id", p.collective_id},
                       {"node_list", p.nodes},
                       {"status", p.status},
                       {"version", p.version}};
  }
}

Status CommDomainManager::Init(const std::string &local_addr, std::vector<DeviceInfo> &devices) {
  if (!device_list_.empty()) {
    devices = std::move(std::vector<DeviceInfo>(device_list_.begin(), device_list_.end()));
    return SUCCESS;
  }
  ClusterManagerFactory factory;
  GELOGI("[Comm][Manager] Commnuication domain init start.");
  auto worker = factory.Create(local_addr, devices);
  if (worker == nullptr) {
    return FAILED;
  }
  if (worker->Init() != SUCCESS) {
    return FAILED;
  }

  TransClusterNodes(worker->GetNodeList(), device_list_);
  devices = std::move(std::vector<DeviceInfo>(device_list_.begin(), device_list_.end()));
  return SUCCESS;
}

void CommDomainManager::TransClusterNodes(const std::vector<ClusterNodeInfo> &nodes,
                                          std::vector<DeviceInfo> &cluster_devices) {
  for (const auto &node : nodes) {
    if (node.node_type != ClusterNodeType::kDevice) {
      continue;
    }
    DeviceInfo device_info;
    device_info.SetHostIp(node.ipaddr);
    device_info.SetDeviceId(node.device_id);
    device_info.SetPhyDeviceId(node.device_id);
    device_info.SetDeviceType(NPU);
    device_info.SetAvailablePorts(kDefaultAvailPorts);
    for (auto rank_id : node.ranks) {
      device_info.AddRankId(rank_id);
    }
    cluster_devices.emplace_back(device_info);
  }
}

Status CommDomainManager::GenerateRankTable(const std::vector<DeviceInfo> &device_list, std::string &rank_table) {
  std::vector<CommDomainNode> node_list;
  GE_CHK_STATUS_RET(TransToCommNodes(device_list, node_list), "Failed to trans nodes");
  CommDomainRankTable comm_rank_table;
  InitRankTable(node_list, comm_rank_table);
  try {
    nlohmann::json j = comm_rank_table;
    rank_table = j.dump();
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "[Comm][Json]Generate rank table failed, exception:%s.", e.what());
    return FAILED;
  }
  GELOGI("[Comm][Manager] Generate rank table success, rank table = %s.", rank_table.c_str());
  return SUCCESS;
}

Status CommDomainManager::TransToCommNodes(const std::vector<DeviceInfo> &device_list,
                                           std::vector<CommDomainNode> &node_list) {
  std::map<std::string, std::vector<CommDomainRank>> node_to_ranks;
  for (const auto &device_info : device_list) {
    const auto &node_ipaddr = device_info.GetHostIp();
    for (auto rank_id : device_info.GetRankList()) {
      CommDomainRank comm_rank;
      if (device_info.GetDeviceType() == CPU) {
        comm_rank.device_id = "-1";
        comm_rank.rank_id = std::to_string(rank_id);
        comm_rank.is_event_related = true;
        comm_rank.is_support_super_device_id = false;
      } else {
        comm_rank.rank_id = std::to_string(rank_id);
        comm_rank.device_id = std::to_string(device_info.GetPhyDeviceId());
        int32_t port = -1;
        GE_CHK_STATUS_RET(DeployerPortDistributor::GetInstance().AllocatePort(node_ipaddr,
                                                                              device_info.GetAvailablePorts(),
                                                                              port),
                          "Failed to allocate port");
        comm_rank.port = std::to_string(port);
        comm_rank.rank_ip = device_info.GetDeviceIp();
      }
      node_to_ranks[node_ipaddr].emplace_back(comm_rank);
    }
  }

  for (auto &it : node_to_ranks) {
    CommDomainNode comm_node;
    comm_node.node_addr = it.first;
    comm_node.ranks = std::move(it.second);
    node_list.emplace_back(comm_node);
  }
  return SUCCESS;
}

void CommDomainManager::InitRankTable(const std::vector<CommDomainNode> &nodes,
                                      CommDomainRankTable &rank_table) {
  rank_table.collective_id = "hcomm-worldgroup";
  rank_table.status = "completed";
  rank_table.version = "1.1";
  for (const auto &node : nodes) {
    rank_table.nodes.emplace_back(node);
  }
}

Status CommDomainManager::SetHcomRankTable(const std::string &rank_table) {
  const std::string file_name = "libhcom_graph_adaptor.so";
  std::string path = GetModelPath();
  (void) path.append(file_name);
  const std::string real_path = RealPath(path.c_str());
  if (real_path.empty()) {
    GELOGE(FAILED, "[RankSize][RealPath] Failed to get real path of %s", path.c_str());
    return FAILED;
  }
  GELOGI("[RankSize] Get path [%s] success.", path.c_str());
  const auto handle = mmDlopen(real_path.c_str(), static_cast<int32_t>(static_cast<uint32_t>(MMPA_RTLD_NOW) |
  static_cast<uint32_t>(MMPA_RTLD_GLOBAL)));
  if (handle == nullptr) {
    const char_t *error = mmDlerror();
    error = (error == nullptr) ? "" : error;
    REPORT_CALL_ERROR("E19999", "mmDlopen failed. path = %s, error = %s", real_path.c_str(), error);
    GELOGE(INTERNAL_ERROR, "[RankSize][DlOpen] failed. path = %s, error = %s", real_path.c_str(), error);
    return INTERNAL_ERROR;
  }
  GE_MAKE_GUARD(not_used_var, [&handle] {
    if (mmDlclose(handle) != 0) {
      GELOGW("[RankSize] Failed to close handle %s", mmDlerror());
    }
  });

  const auto hcom_set_rank_table =
      reinterpret_cast<HcclResult(*)(const char_t *)>(mmDlsym(handle, "HcomSetRankTable"));
  if (hcom_set_rank_table == nullptr) {
    // wait for hccl submit this api and modify this check
    GELOGI("[RankSize] Symbol HcomSetRankTable is null.");
    return SUCCESS;
  }

  const auto ret = hcom_set_rank_table(rank_table.c_str());
  if (ret != HCCL_SUCCESS) {
    GELOGE(FAILED, "[RankSize] Hcom set rank table failed, ret:%u", ret);
    return FAILED;
  }
  GELOGD("[RankSize] Set rank table for rank size success.");
  return SUCCESS;
}

Status CommDomainManager::FindNodeServerId(const std::string &ipaddr, std::string &server_id) {
  const auto &node_configs = Configurations::GetInstance().GetAllNodeConfigs();
  for (size_t i = 0U; i < node_configs.size(); i++) {
    const auto &node_config = node_configs[i];
    if (ipaddr == node_config.ipaddr) {
      server_id = node_config.server_id;
      return SUCCESS;
    }
  }
  GELOGE(FAILED, "Can not find server id by node ipaddr.");
  return FAILED;
}

Status CommDomainManager::GetOrCreateDomainNode(const std::string &node_ip,
                                                std::vector<CommDomainNode> &nodes,
                                                CommDomainNode *&node) {
  std::map<std::string, CommDomainNode *> ip_to_node;
  for (auto &domain_node : nodes) {
    ip_to_node[domain_node.node_addr] = &domain_node;
  }

  auto node_it = ip_to_node.find(node_ip);
  if (node_it == ip_to_node.end()) {
    GELOGI("Node does not exist in list, node_ip = %s", node_ip.c_str());
    CommDomainNode domain_node;
    domain_node.node_addr = node_ip;
    nodes.emplace_back(domain_node);
    node = &nodes.back();
    return SUCCESS;
  }

  GELOGI("Node is already exist in list, node_ip = %s", node_ip.c_str());
  node = node_it->second;
  return SUCCESS;
}

void CommDomainManager::DestroyRankTable() {
  rank_table_.clear();
  role_table_.clear();
  rank_map_.clear();
}

bool CommDomainManager::IsSupportMultiDevices() const {
  std::string deploy_mode;
  if ((GetContext().GetOption(OPTION_EXEC_LOGICAL_DEVICE_CLUSTER_DEPLOY_MODE, deploy_mode) == GRAPH_SUCCESS)
      && (!deploy_mode.empty()) && (deploy_mode == "SINGLE")) {
    GELOGD("Get cluster deploy mode[%s] success.", deploy_mode.c_str());
    return false;
  }
  return true;
}
}  // namespace ge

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
#include "common/config/cluster_spec.h"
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

static void to_json(nlohmann::json &j, const CommDomainRole &p) {
  j = nlohmann::json{{"IP", p.ipaddr}, {"port", p.port}, {"id", p.id}};
}

static void to_json(nlohmann::json &j, const CommDomainRoleTable &p) {
  j = nlohmann::json{{"Servers", p.servers}, {"Clients", p.clients}};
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

Status CommDomainManager::CreateNodesFromClusterSpec(CommDomainRankTable &rank_table,
                                                     CommDomainRoleTable &role_table) {
  GE_CHK_STATUS_RET_NOLOG(CreateNodesForWorker(rank_table.nodes, role_table.clients));
  GE_CHK_STATUS_RET_NOLOG(CreateNodesForPs(rank_table.nodes, role_table.servers));
  return SUCCESS;
}

Status CommDomainManager::CreateNodesForPs(std::vector<CommDomainNode> &nodes,
                                           std::vector<CommDomainRole> &servers) {
  // one ps server can deploy multi ps server processes which is described in cluster spec
  bool is_support_super_device_id = false;
  const auto &ps_info_list = ResourceManager::GetInstance().GetPsList();
  if (ps_info_list.size() > 0) {
    is_support_super_device_id = (ps_info_list[0].GetSuperDeviceId() == 0) ? true : false;
  }
  auto &ps_nodes = ClusterSpec::GetInstance().GetGroupedNodes(EsNodeType::PS, PanelType::PANEL_DATA);
  for (auto iter = ps_nodes.begin(); iter != ps_nodes.end(); ++iter) {
    std::string ipaddr = iter->first;
    CommDomainNode *node = nullptr;
    GE_CHK_STATUS_RET_NOLOG(GetOrCreateDomainNode(ipaddr, nodes, node));
    node->node_addr = ipaddr;
    if (is_support_super_device_id) {
      std::string server_id;
      GE_CHK_STATUS_RET(FindNodeServerId(ipaddr, server_id), "FindNodeServerId failed, node addr %s", ipaddr.c_str());
      node->server_id = server_id;
    }
    const size_t rank_size = iter->second.size();
    std::vector<int32_t> avail_ports;
    GE_CHK_STATUS_RET_NOLOG(ClusterSpec::GetAvailPortsForDataPanel(iter->second.at(0).data_panel.available_ports,
                                                                   rank_size, avail_ports));
    for (size_t index = 0UL; index < rank_size; index++) {
      // create and save comm domain role
      CommDomainRole role = {
          .ipaddr = ipaddr,
          .port = avail_ports.at(index),
          .id = iter->second.at(index).id,
      };
      servers.push_back(role);
      // create and save comm domain rank
      uint32_t rank_id = rank_id_generator_++;
      group_ranks_.emplace_back(rank_id);

      CommDomainRank rank = {
          .rank_id = std::to_string(rank_id),
          .device_id = std::to_string(-1),
          .port = std::to_string(avail_ports.at(index)),
          .rank_ip = "",
          .super_device_id = std::to_string(-1),
          .is_event_related = false,
          .is_support_super_device_id = is_support_super_device_id ? true : false
      };
      node->ranks.push_back(rank);
      // record mapping relation between device key and rank_id/ps_id
      std::string key = iter->second.at(0).ctrl_panel.ipaddr + "_" + std::to_string(DeviceType::CPU) + "_" +
                        std::to_string(0);
      rank_map_[key].emplace_back(rank_id);
      GELOGD("Create ps node successfully, key = %s, data panel ip = %s, rank_id = %u, ps_id = %d.", key.c_str(),
             ipaddr.c_str(), rank_id, role.id);
    }
  }
  return SUCCESS;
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

Status CommDomainManager::CreateNodesForWorker(std::vector<CommDomainNode> &nodes,
                                               std::vector<CommDomainRole> &clients) {
  const auto &worker_info_list = ResourceManager::GetInstance().GetWorkerList();
  std::map<std::string, std::vector<const DeviceInfo *>> device_ip_to_device;
  for (const auto &worker : worker_info_list) {
    device_ip_to_device[worker.GetDeviceIp()].emplace_back(&worker);
  }

  bool is_support_multi_devices = IsSupportMultiDevices();
  auto &worker_nodes = ClusterSpec::GetInstance().GetGroupedNodes(EsNodeType::WORKER,
                                                                  PanelType::PANEL_DATA);
  for (auto iter = worker_nodes.begin(); iter != worker_nodes.end(); ++iter) {
    const auto &device_ip = iter->first;
    const auto &work_node_list = iter->second;
    // check ipaddr
    const auto &device_it = device_ip_to_device.find(device_ip);
    GE_CHK_BOOL_RET_STATUS(device_it != device_ip_to_device.cend(),
                           PARAM_INVALID,
                           "Device ipaddr:%s does not exist in worker resource list.",
                           device_ip.c_str());
    const auto &device_list = device_it->second;
    const auto &node_ip = device_list[0]->GetHostIp();
    // get available ports
    const auto &ports_range = work_node_list.at(0).data_panel.available_ports;

    size_t rank_size = work_node_list.size();
    if ((rank_size == 1U) && is_support_multi_devices) {
      rank_size = device_list.size();
    }
    std::vector<int32_t> avail_ports;
    GE_CHK_STATUS_RET_NOLOG(ClusterSpec::GetAvailPortsForDataPanel(ports_range, rank_size, avail_ports));
    for (size_t index = 0UL; index < rank_size; index++) {
      // create and save comm domain role. auto generate id, worker_id in cluster spec is useless.
      static int32_t role_id = 0;
      CommDomainRole role = {
          .ipaddr = device_ip,
          .port = avail_ports.at(index),
          .id = role_id++,
      };
      clients.push_back(role);
      CommDomainNode *node = nullptr;
      GE_CHK_STATUS_RET_NOLOG(GetOrCreateDomainNode(node_ip, nodes, node));
      // one device has multi ranks
      auto device_index = index % device_list.size();
      auto device_info = device_list[device_index];
      uint32_t rank_id = 0U;
      if (!device_info->GetRankList().empty()) {
        rank_id = *(device_info->GetRankList().begin());
        rank_id_generator_ = (rank_id >= rank_id_generator_) ? (rank_id + 1) : rank_id_generator_;
      } else {
        rank_id = rank_id_generator_++;
      }
      CommDomainRank rank = {
          .rank_id = std::to_string(rank_id),
          .device_id = std::to_string(device_info->GetPhyDeviceId()),
          .port = std::to_string(avail_ports.at(index)),
          .rank_ip = device_info->GetDeviceIp(),
          .super_device_id = std::to_string(device_info->GetSuperDeviceId()),
          .is_event_related = false,
          .is_support_super_device_id = (device_info->GetSuperDeviceId() >= 0) ? true : false
      };
      node->ranks.push_back(rank);
      // record mapping relation between device key and rank_id
      std::string key = node_ip + "_" + std::to_string(DeviceType::NPU) + "_" + rank.device_id;
      rank_map_[key].emplace_back(rank_id);
      all_gather_group_ranks_.emplace_back(rank_id);
      GELOGD("Create worker node success, key = %s, rank_id = %u.", key.c_str(), rank_id);
    }
  }
  group_ranks_.emplace_back(kDefaultRootRank);
  return SUCCESS;
}

Status CommDomainManager::GenerateRankTableFromClusterSpec(std::string &rank_table_str,
                                                           std::string &role_table_str) {
  if (!rank_table_.empty() && !role_table_.empty()) {
    rank_table_str = rank_table_;
    role_table_str = role_table_;
    GELOGI("[Comm][Manager] Rank table has been created, rank table is %s, role table is : %s",
           rank_table_.c_str(), role_table_.c_str());
    return SUCCESS;
  }

  std::string rank_table_file_path;
  std::string version = "";
  nlohmann::json rank_table_file;
  (void)GetContext().GetOption(OPTION_EXEC_RANK_TABLE_FILE, rank_table_file_path);
  if (rank_table_file_path != "") {
    GE_CHK_STATUS_RET(JsonParser::ReadConfigFile(rank_table_file_path, rank_table_file),
                      "Read config file:%s failed",
                      rank_table_file_path.c_str());
    try {
      rank_table_file.at(kConfigVersion).get_to(version);
    } catch (const nlohmann::json::exception &e) {
      GELOGW("[Comm][Json]Get Rank Table Version Failed, exception:%s", e.what());
    }
  }

  std::lock_guard<std::mutex> lk(mu_);
  // create role table
  CommDomainRoleTable role_table;
  // create rank table
  CommDomainRankTable rank_table;
  rank_table.collective_id = "hcom-worldgroup";
  rank_table.status = "completed";
  rank_table.version = (version == "1.2") ? "1.2" : "1.1";

  rank_id_generator_ = 0U;
  GE_CHK_STATUS_RET_NOLOG(CreateNodesFromClusterSpec(rank_table, role_table));

  try {
    nlohmann::json rank_table_json = rank_table;
    rank_table_ = rank_table_json.dump();

    nlohmann::json role_table_json = role_table;
    role_table_ = role_table_json.dump();
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "[Comm][Json]Generate Rank Table Failed, exception:%s", e.what());
    return FAILED;
  }
  // if rank table version from env is 1.1, use it directly
  if (version == "1.1") {
    rank_table_ = rank_table_file.dump();
  }
  rank_table_str = rank_table_;
  role_table_str = role_table_;
  GELOGI("[Comm][Manager] Rank table is %s, role table is %s", rank_table_.c_str(), role_table_.c_str());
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

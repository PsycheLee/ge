/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "rank_table_file_parser.h"
#include <exception>
#include <nlohmann/json.hpp>
#include "runtime/dev.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/util.h"
#include "common/debug/log.h"
#include "common/utils/process_utils.h"
#include "json_parser.h"
#include "graph/ge_context.h"

namespace ge {
namespace {
const std::string kConfigServerCount = "server_count";
const std::string kConfigServerList = "server_list";
const std::string kConfigDevice = "device";
const std::string kConfigDeviceId = "device_id";
const std::string kConfigDeviceIp = "device_ip";
const std::string kConfigRankId = "rank_id";
const std::string kConfigServerId = "server_id";
const std::string kConfigNodeList = "node_list";
const std::string kConfigRankIp = "rank_ip";
const std::string kConfigNodeAddr = "node_addr";
const std::string kConfigRanks = "ranks";
const std::string kConfigVersion = "version";
const std::string kConfigPort = "port";
const std::string kConfigSuperDeviceId = "super_device_id";
const std::string kConfigHostIp = "host_ip";
const std::string kNodeTypeAtlas800 = "ATLAS800";
const std::string kNetworkModeCtrlDefaultPorts = "10023";
const std::string kNetworkModeDataDefaultPorts = "18000~19000";
const std::string kDefaultAvailPorts = "16666~32767";
}  // namespace

struct DevConfig {
  DeviceType device_type = NPU;
  int32_t device_id = -1;
  int32_t device_index = -1;
  std::string ipaddr;
  int32_t rank_id = -1;
  int32_t os_id = 0;
  int64_t super_device_id = -1;
};

struct ServerInfo {
  std::string ipaddr;
  bool is_local = false;
  std::string server_id;
  std::vector<DevConfig> device_list;
};

struct ServerClusterConfig {
  std::string server_count;
  std::vector<ServerInfo> node_list;
};

struct ClusterNodesTopology {
  std::string protocol = "RDMA";
};

struct ClusterConfig {
  std::vector<NodeConfig> node_list;
  ClusterNodesTopology nodes_topology;
};

static void from_json(const nlohmann::json &j, DevConfig &device_config) {
  std::string device_id = j.at(kConfigDeviceId).get<std::string>();
  if (device_id == "-1") {
    return;
  }
  (void)ConvertToInt32(device_id, device_config.device_id);
  if (j.contains(kConfigPort)) {
    j.at(kConfigRankIp).get_to(device_config.ipaddr);
  } else {
    j.at(kConfigDeviceIp).get_to(device_config.ipaddr);
  }

  if (j.contains(kConfigSuperDeviceId)) {
    std::string super_device_id = j.at(kConfigSuperDeviceId).get<std::string>();
    (void)ConvertToInt64(super_device_id, device_config.super_device_id);
  }
  
  std::string rank_id = j.at(kConfigRankId).get<std::string>();
  (void)ConvertToInt32(rank_id, device_config.rank_id);
  GELOGI("Get server device config success, ipaddr = %s, device_id = %d, rank_id = %d, super_device_id = %ld",
         device_config.ipaddr.c_str(), device_config.device_id, device_config.rank_id, device_config.super_device_id);
}

static void from_json(const nlohmann::json &j, ServerInfo &node_config) {
  std::string rank_id;
  if (GetContext().GetOption(OPTION_EXEC_RANK_ID, rank_id) != GRAPH_SUCCESS) {
    GELOGW("Option: %s does not exist.", OPTION_EXEC_RANK_ID);
  }

  if (j.contains(kConfigNodeAddr)) {
    j.at(kConfigNodeAddr).get_to(node_config.ipaddr);
    j.at(kConfigRanks).get_to(node_config.device_list);
  } else if (j.contains(kConfigHostIp)) {
    j.at(kConfigHostIp).get_to(node_config.ipaddr);
    j.at(kConfigDevice).get_to(node_config.device_list);
    j.at(kConfigServerId).get_to(node_config.server_id);
  } else {
    j.at(kConfigServerId).get_to(node_config.ipaddr);
    j.at(kConfigDevice).get_to(node_config.device_list);
  }
  int32_t os_id = 0;
  bool is_super_device_id = false;
  std::vector<DevConfig> device_list;
  for (size_t i = 0; i < node_config.device_list.size(); ++i) {
    auto &device = node_config.device_list[i];
    is_super_device_id = (device.super_device_id >= 0) ? true : false;
    device.device_index = static_cast<int32_t>(i);
    device.os_id = os_id++;
    if (std::to_string(device.rank_id) == rank_id) {
      node_config.is_local = true;
    }
    if (device.device_id != -1) {
      device_list.emplace_back(node_config.device_list[i]);
    }
  }
  node_config.device_list.clear();
  node_config.device_list = device_list;
  GELOGI("Get node config success, ipaddr = %s, is local = %d",
         node_config.ipaddr.c_str(),
         static_cast<int32_t>(node_config.is_local));
  DevConfig host_cpu = {};
  host_cpu.device_type = CPU;
  host_cpu.ipaddr = node_config.ipaddr;
  host_cpu.device_id = 0;
  host_cpu.super_device_id = is_super_device_id ? 0 : -1;
  host_cpu.device_index = -1;
  host_cpu.os_id = os_id++;
  node_config.device_list.emplace_back(host_cpu);
}

static void from_json(const nlohmann::json &j, ServerClusterConfig &server_config) {
  std::string version;
  j.at(kConfigVersion).get_to(version);
  GELOGD("Get rank table version is %s", version.c_str());
  if (version == "1.1") {
    j.at(kConfigNodeList).get_to(server_config.node_list);
    server_config.server_count = std::to_string(server_config.node_list.size());
  } else {
    j.at(kConfigServerCount).get_to(server_config.server_count);
    j.at(kConfigServerList).get_to(server_config.node_list);
  }
}

void RankTableFileParser::InitNetWorkInfo(DeployerConfig &deployer_config) {
  deployer_config.host_info.ctrl_panel.ipaddr = deployer_config.node_config.ipaddr;
  deployer_config.host_info.ctrl_panel.available_ports = kNetworkModeCtrlDefaultPorts;
  deployer_config.host_info.data_panel.ipaddr = deployer_config.node_config.ipaddr;
  deployer_config.host_info.data_panel.available_ports = kNetworkModeDataDefaultPorts;
}

Status RankTableFileParser::InitDeployerConfig(const ClusterConfig &cluster, DeployerConfig &deployer_config) {
  int32_t cluster_index = 0;
  std::vector<NodeConfig> node_configs;
  int32_t node_index = -1;
  for (const auto &node : cluster.node_list) {
    node_index++;
    auto new_node = node;
    new_node.node_id = node_index;
    new_node.node_type = kNodeTypeAtlas800;
    new_node.node_mesh_index.emplace_back(cluster_index);
    new_node.node_mesh_index.emplace_back(node_index);
    node_configs.emplace_back(new_node);
  }

  for (const auto &node : node_configs) {
    if (node.is_local) {
      deployer_config.node_config = node;
    } else {
      deployer_config.remote_node_config_list.emplace_back(node);
    }
    GELOGI("Get node success, node index = %s, is_local = %d",
           ToString(node.node_mesh_index).c_str(),
           static_cast<int32_t>(node.is_local));
  }
  InitNetWorkInfo(deployer_config);
  return SUCCESS;
}

Status RankTableFileParser::ParseWorkerInfo(const std::string &file_path, DeployerConfig &deployer_config) {
  GE_CHK_BOOL_RET_STATUS(!file_path.empty(), FAILED, "File path is null.");
  GELOGI("Get rank table file path[%s]successfully", file_path.c_str());
  nlohmann::json rank_table_file;
  GE_CHK_STATUS_RET(JsonParser::ReadConfigFile(file_path, rank_table_file),
                    "Read config file:%s failed",
                    file_path.c_str());
  ServerClusterConfig server_cluster;
  try {
    server_cluster = rank_table_file.get<ServerClusterConfig>();
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "Invalid json, file path:%s, exception:%s", file_path.c_str(), e.what());
    return FAILED;
  }

  GE_CHK_BOOL_RET_STATUS(server_cluster.server_count == std::to_string(server_cluster.node_list.size()), FAILED,
                         "Invalid json, server count is:%s, but server list size is %zu",
                         server_cluster.server_count.c_str(), server_cluster.node_list.size());
  ClusterConfig cluster;
  for (const auto &server_info : server_cluster.node_list) {
    NodeConfig node_config;
    node_config.ipaddr = server_info.ipaddr;
    node_config.is_local = server_info.is_local;
    node_config.is_device_soc = false;
    node_config.available_ports = kDefaultAvailPorts;
    node_config.server_id = server_info.server_id;
    for (const auto &device : server_info.device_list) {
      DeviceConfig device_config;
      device_config.device_type = device.device_type;
      device_config.ipaddr = device.ipaddr;
      device_config.phy_device_id = device.device_id;
      uint32_t logical_device_id = 0U;
      if (device_config.device_type == NPU) {
        GE_CHK_RT_RET(rtGetDeviceIndexByPhyId(device_config.phy_device_id, &logical_device_id));
      }
      device_config.device_id = static_cast<int32_t>(logical_device_id);
      device_config.hcom_device_id = device_config.device_id;
      device_config.rank_id = device.rank_id;
      device_config.device_index = device.device_index;
      device_config.os_id = device.os_id;
      device_config.super_device_id = device.super_device_id;
      node_config.device_list.emplace_back(device_config);
    }
    cluster.node_list.emplace_back(node_config);
  }

  GE_CHK_STATUS_RET_NOLOG(InitDeployerConfig(cluster, deployer_config));
  return SUCCESS;
}

Status RankTableFileParser::ParseRankInfo(const std::string &file_path, std::map<std::string, int32_t> &ip_to_rank) {
  GE_CHK_BOOL_RET_STATUS(!file_path.empty(), FAILED, "File path is null.");
  GELOGI("Get rank table file path[%s]successfully", file_path.c_str());
  nlohmann::json rank_table;
  GE_CHK_STATUS_RET(JsonParser::ReadConfigFile(file_path, rank_table),
                    "Read config file:%s failed",
                    file_path.c_str());
  ServerClusterConfig server_cluster;
  try {
    server_cluster = rank_table.get<ServerClusterConfig>();
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "Invalid json, file path:%s, exception:%s", file_path.c_str(), e.what());
    return FAILED;
  }

  for (const auto &server_info : server_cluster.node_list) {
    for (const auto &device : server_info.device_list) {
      ip_to_rank[device.ipaddr] = device.rank_id;
    }
  }
  return SUCCESS;
}
}  // namespace ge

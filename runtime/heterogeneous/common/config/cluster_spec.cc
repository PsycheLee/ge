/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/config/cluster_spec.h"
#include "common/config/json_parser.h"
#include "common/debug/log.h"
#include "graph/ge_context.h"

namespace ge {
namespace {
constexpr int32_t kMaxPort = 65535;
constexpr const char_t *kEsClusterConfigPath = "ESCLUSTER_CONFIG_PATH";
constexpr size_t kMaxPathLen = 1024UL;
}

ClusterSpec &ClusterSpec::GetInstance() {
  static ClusterSpec instance;
  return instance;
}

ClusterSpec::~ClusterSpec() {
  Finalize();
};

void ClusterSpec::Finalize() {
  init_flag_ = false;
  cluster_spec_.clear();
  cluster_cfg_ = {};
  worker_nodes_by_data_ip_.clear();
  worker_nodes_by_ctrl_ip_.clear();
  ps_nodes_by_ctrl_ip_.clear();
  ps_nodes_by_data_ip_.clear();
  init_flag_ = false;
  GELOGI("ClusterSpec finalize.");
}

Status ClusterSpec::InitClusterSpec() {
  if (init_flag_) {
    return SUCCESS;
  }
  std::lock_guard<std::mutex> lk(mu_);
  if (init_flag_) {
    return SUCCESS;
  }

  // get cluster spec path from env
  char_t file_path[kMaxPathLen]{};
  const int32_t ret = mmGetEnv(kEsClusterConfigPath, file_path, kMaxPathLen);
  if (ret != EN_OK) {
    GELOGD("Env: %s is not exist.", kEsClusterConfigPath);
    return SUCCESS;
  }

  // parse json
  GE_CHK_STATUS_RET(ge::JsonParser::ParseClusterSpec(file_path, cluster_cfg_, cluster_spec_));
  for (auto &node : cluster_cfg_.ps_nodes) {
    ps_nodes_by_ctrl_ip_[node.ctrl_panel.ipaddr].push_back(node);
  }
  for (auto &node : cluster_cfg_.ps_nodes) {
    ps_nodes_by_data_ip_[node.data_panel.ipaddr].push_back(node);
  }
  for (auto &node : cluster_cfg_.worker_nodes) {
    worker_nodes_by_ctrl_ip_[node.ctrl_panel.ipaddr].push_back(node);
  }
  for (auto &node : cluster_cfg_.worker_nodes) {
    worker_nodes_by_data_ip_[node.data_panel.ipaddr].push_back(node);
  }
  init_flag_ = true;
  return SUCCESS;
}

const std::vector<EsNodeCfg> &ClusterSpec::GetPsNodesByCtrlIp(std::string &ctrl_ip) const {
  std::lock_guard<std::mutex> lk(mu_);
  static std::vector<EsNodeCfg> empty_node_cfg;
  auto iter = ps_nodes_by_ctrl_ip_.find(ctrl_ip);
  if (iter == ps_nodes_by_ctrl_ip_.end()) {
    return empty_node_cfg;
  }
  return iter->second;
}

const std::vector<EsNodeCfg> &ClusterSpec::GetAllNodesByType(const EsNodeType type) const {
  std::lock_guard<std::mutex> lk(mu_);
  if (type == EsNodeType::PS) {
    return cluster_cfg_.ps_nodes;
  }
  return cluster_cfg_.worker_nodes;
}

const std::string &ClusterSpec::GetClusterSpec() const {
  return cluster_spec_;
}

const std::unordered_map<std::string, std::vector<EsNodeCfg>> &ClusterSpec::GetGroupedNodes(const EsNodeType node_type,
    const PanelType panel_type) const {
  std::lock_guard<std::mutex> lk(mu_);
  if (node_type == EsNodeType::PS) {
    return (panel_type == PanelType::PANEL_DATA) ? ps_nodes_by_data_ip_ : ps_nodes_by_ctrl_ip_;
  }
  return (panel_type == PanelType::PANEL_DATA) ? worker_nodes_by_data_ip_ : worker_nodes_by_ctrl_ip_;
}

Status ClusterSpec::GetAvailPortForCtrlPanel(const std::string &ports_range, int32_t &avail_port) {
  int32_t start_port = 0;
  int32_t end_port = 0;
  GE_CHK_STATUS_RET_NOLOG(ParsePortsRange(ports_range, start_port, end_port));
  avail_port = start_port;
  return SUCCESS;
}

Status ClusterSpec::GetAvailPortsForDataPanel(const std::string &ports_range, const size_t count,
                                              std::vector<int32_t> &avail_ports) {
  int32_t start_port = 0;
  int32_t end_port = 0;
  GE_CHK_STATUS_RET_NOLOG(ParsePortsRange(ports_range, start_port, end_port));
  if (count > static_cast<size_t>(end_port - start_port + 1)) {
    GELOGE(ACL_ERROR_GE_PARAM_INVALID, "Ports is not enough, ports_range = %s, count = %zu.",
           ports_range.c_str(), count);
    return ACL_ERROR_GE_PARAM_INVALID;
  }
  for (size_t i = 0; i < count; i ++) {
    avail_ports.push_back(start_port + i);
  }
  return SUCCESS;
}

Status ClusterSpec::ParsePortsRange(const std::string &ports_range, int32_t &start_port, int32_t &end_port) {
  std::string start;
  std::string end;
  auto ports = ge::StringUtils::Split(ports_range, '~');
  GE_CHK_BOOL_RET_STATUS(((ports.size() == 1UL) || (ports.size() == 2UL)), ACL_ERROR_GE_PARAM_INVALID,
                         "[Invalid][Port] ports_range[%s] is illegal.", ports_range.c_str());
  if (ports.size() == 1UL) {
    start = ports_range;
    end = ports_range;
  } else {
    start = ports[0];
    end = ports[1];
  }

  try {
    start_port = std::stoi(start);
    end_port = std::stoi(end);
  } catch (...) {
    REPORT_INNER_ERROR("E19999", "[Invalid][Port] start_port[%s] or end_port[%s] is illegal.",
                       start.c_str(), end.c_str());
    GELOGE(ACL_ERROR_GE_PARAM_INVALID, "[Invalid][Port] start_port[%s] or end_port[%s] is illegal.",
           start.c_str(), end.c_str());
    return ACL_ERROR_GE_PARAM_INVALID;
  }
  if ((end_port < start_port) || (start_port > kMaxPort)
    || (end_port > kMaxPort) || (start_port < 0) || (end_port < 0)) {
    REPORT_INNER_ERROR("E19999", "[Invalid][Port] start_port[%s] or end_port[%s] is illegal.",
                       start.c_str(), end.c_str());
    GELOGE(ACL_ERROR_GE_PARAM_INVALID, "[Invalid][Port] start_port[%s] or end_port[%s] is illegal.",
           start.c_str(), end.c_str());
    return ACL_ERROR_GE_PARAM_INVALID;
  }
  return SUCCESS;
}
} // namespace es

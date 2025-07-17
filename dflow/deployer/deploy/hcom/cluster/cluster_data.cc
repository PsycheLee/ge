/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/hcom/cluster/cluster_data.h"
#include "deploy/hcom/rank_parser.h"
#include "framework/common/debug/ge_log.h"

namespace ge {
static void ClusterDataAddLocalNodes(const std::string &local_addr, const std::vector<DeviceInfo> &devices,
                                     std::vector<ClusterNodeInfo> &nodes) {
  ClusterNodeInfo host_node{};

  host_node.node_type = ClusterNodeType::kHost;
  host_node.ipaddr = local_addr;
  host_node.device_id = 0;
  nodes.emplace_back(host_node);

  for (const auto &device : devices) {
    ClusterNodeInfo device_node;
    device_node.node_type = ClusterNodeType::kDevice;
    device_node.device_id = device.GetDeviceId();
    device_node.ipaddr = device.GetHostIp();
    device_node.port = device.GetDgwPort();  // flow gw流程复用
    for (auto rank_id : device.GetRankList()) {
      device_node.ranks.emplace_back(rank_id);
    }
    nodes.emplace_back(device_node);
  }
}

void ClusterChiefData::Init(const ClusterMemberInfo &member_info, const std::vector<DeviceInfo> &devices) {
  member_info_ = member_info;
  std::atomic_init(&current_member_num_, 1U);
  std::atomic_init(&finished_member_num_, 1U);
  node_.clear();
  ClusterDataAddLocalNodes(member_info_.local_addr, devices, node_);
}

bool ClusterChiefData::CheckAndSetValidHost(const ClusterNodeInfo &node) {
  if (member_info_.members.find(node.ipaddr) == member_info_.members.end()) {
    REPORT_INNER_ERROR("E19999", "Unknown register addr:[%s].", node.ipaddr.c_str());
    GELOGE(FAILED, "[Cluster][Api] Unknown register addr:[%s].", node.ipaddr.c_str());
    return false;
  }
  const std::string node_info = node.ipaddr + "_" + std::to_string(node.pid);
  GELOGI("[Cluster][Api] register addr and pid:[%s].", node_info.c_str());
  const auto iter = work_register_record_.find(node_info);
  if (iter == work_register_record_.end()) {
    work_register_record_[node_info] = ClusterMemberStatus::kRegisted;
    return true;
  } else if (iter->second != ClusterMemberStatus::kInit) {
    REPORT_INNER_ERROR("E19999", "Repeated register addr and pid:[%s].", node_info.c_str());
    GELOGE(FAILED, "[Cluster][Api] Repeated register addr and pid:[%s].", node_info.c_str());
    return false;
  } else {
    return true;
  }
}

Status ClusterChiefData::AddNode(const ClusterNodeInfo &node) {
  std::lock_guard<std::mutex> lock{mutex_};
  if (node.node_type == ClusterNodeType::kHost) {
    if (!CheckAndSetValidHost(node)) {
      return FAILED;
    }
  }
  node_.emplace_back(node);
  return SUCCESS;
}

void ClusterMemberData::Init(const ClusterMemberInfo &member_info, const std::vector<DeviceInfo> &devices) {
  member_info_ = member_info;
  current_member_num_ = 1;
  node_.clear();
  ClusterDataAddLocalNodes(member_info_.local_addr, devices, node_);
}
}  // namespace ge

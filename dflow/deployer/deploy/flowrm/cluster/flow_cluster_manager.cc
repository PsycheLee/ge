/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/flowrm/cluster/flow_cluster_manager.h"
#include "common/checker.h"
#include "common/config/configurations.h"
#include "deploy/flowrm/network_manager.h"
#include "common/model/endpoint.h"
#include "common/model/model_relation.h"

namespace ge {
std::string FlowClusterManager::LocalCusterName() {
  std::string master_ip;
  (void) NetworkManager::GetInstance().GetDataPanelIp(master_ip);
  return master_ip + "-" + std::to_string(getpid());
}

Status FlowClusterManager::MergeFlowClusters(const std::vector<HcomNode> &local_nodes,
                                             std::vector<HcomNode> &all_nodes) {
  GELOGI("[FlowCluster][Manager] Comm domain init start.");
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<DeviceInfo> devices;
  std::map<std::string, HcomNode> addr_to_hcom_node;
  for (const auto &hcom_node : local_nodes) {
    for (const auto &hcom_rank : hcom_node.node_ranks) {
      DeviceInfo device_info;
      int32_t device_id = -1;
      GE_CHK_STATUS_RET(ConvertToInt32(hcom_rank.device_id, device_id));
      device_info.SetDeviceId(device_id);
      int32_t port = -1;
      GE_CHK_STATUS_RET(ConvertToInt32(hcom_rank.port, port));
      device_info.SetDgwPort(port);
      GELOGD("hcom_rank.port = %s, port = %d", hcom_rank.port.c_str(), port);
      device_info.SetHostIp(hcom_node.node_addr);
      devices.emplace_back(std::move(device_info));
    }
    addr_to_hcom_node[hcom_node.node_addr] = hcom_node;
  }

  std::vector<ClusterNodeInfo> node_list;
  GE_CHK_STATUS_RET(GetNodeList(devices, node_list), "Failed to get node list");
  for (const auto &node : node_list) {
    const auto &it = addr_to_hcom_node.find(node.ipaddr);
    if (node.node_type == ClusterNodeType::kDevice && it == addr_to_hcom_node.cend()) {
      auto &hcom_node = addr_to_hcom_node[node.ipaddr];
      hcom_node.node_addr = node.ipaddr;
      HcomRank hcom_rank;
      hcom_rank.device_id = std::to_string(node.device_id);
      hcom_rank.port = std::to_string(node.port);
      hcom_node.node_ranks.emplace_back(std::move(hcom_rank));
    }
  }
  for (const auto &addr_and_hcom_node : addr_to_hcom_node) {
    all_nodes.emplace_back(addr_and_hcom_node.second);
  }
  return SUCCESS;
}

Status FlowClusterManager::GetNodeList(const std::vector<DeviceInfo> &local_devices,
                                       vector<ClusterNodeInfo> &all_node_info) const {
  const auto &node_config = Configurations::GetInstance().GetLocalNode();
  auto worker = CreateClusterManager(node_config.ipaddr, local_devices);
  GE_CHECK_NOTNULL(worker);
  GE_CHK_STATUS_RET(worker->Init(), "Failed to init worker");  // TryUntil finish
  all_node_info = worker->GetNodeList();
  return SUCCESS;
}

Status FlowClusterManager::ResolveFlowTags(FlowClusterTags &flow_cluster_tags) {
  std::lock_guard<std::mutex> lk(mu_);
  flow_cluster_tags.max_tag_id = max_tag_id_;
  const auto worker = CreateWorker();
  GE_CHECK_NOTNULL(worker);
  GELOGD("Worker created, is_chief = %d", static_cast<int32_t>(IsChief()));
  GE_CHK_STATUS_RET(worker->ResolveFlowTags(flow_cluster_tags));
  max_tag_id_ = std::max(max_tag_id_.load(std::memory_order::memory_order_relaxed), flow_cluster_tags.max_tag_id);
  GELOGI("update max tag id to [%u]", max_tag_id_.load(std::memory_order_relaxed));
  return SUCCESS;
}

std::unique_ptr<ClusterManager> FlowClusterManager::CreateClusterManager(const std::string &local_addr,
                                                                         const std::vector<DeviceInfo> &devices) const {
  return ClusterManagerFactory().Create(local_addr, devices);
}

std::unique_ptr<FlowClusterWorker> FlowClusterManager::CreateWorker() {
  const auto &node_config = Configurations::GetInstance().GetLocalNode();
  const auto &local_addr = node_config.ipaddr;
  GELOGI("[FlowCluster][Manager] Local addr is %s", local_addr.c_str());
  ClusterMemberInfo member_info;
  member_info.local_addr = local_addr;
  GE_ASSERT_SUCCESS(ClusterParser().MemberParser(member_info));  // Try start service as chief
  is_chief_ = member_info.member_type == ClusterMemberType::kChief;
  return FlowClusterWorkerFactory::Create(member_info);
}

bool FlowClusterManager::IsChief() const {
  return is_chief_;
}

bool FlowClusterManager::HasExternalEndpoints(const FlowModel &flow_model) {
  auto &model_relation = flow_model.GetModelRelation();
  if (model_relation == nullptr) {
    return false;
  }
  for (const auto &endpoint : model_relation->endpoints) {
    const auto endpoint_type = endpoint.GetEndpointType();
    if ((endpoint_type == EndpointType::kFlowSend) || (endpoint_type == EndpointType::kFlowRecv)) {
      return true;
    }
  }
  return false;
}

bool FlowClusterManager::HasExternalEndpoints(const FlowModelPtr &flow_model) {
  GE_ASSERT_NOTNULL(flow_model, ", flow model is null");
  return HasExternalEndpoints(*flow_model);
}
}  // namespace ge

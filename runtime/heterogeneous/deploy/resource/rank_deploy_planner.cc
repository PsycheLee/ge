/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/resource/rank_deploy_planner.h"

#include <list>
#include "deploy/resource/resource_manager.h"
#include "common/config/configurations.h"
#include "exec_runtime/execution_runtime.h"
#include "deploy/resource/heterogeneous_deploy_planner.h"
#include "deploy/flowrm/cluster/flow_cluster_manager.h"

namespace ge {
namespace {
constexpr const char_t *kDefaultClusterName = "Default";
constexpr uint32_t kMaxClusterStrLen = 1024U;
}

Status RankDeployPlanner::BuildPlan(DeployState &deploy_state, DeployPlan &deploy_plan) {
  const auto &flow_model = deploy_state.GetFlowModel();
  GE_CHECK_NOTNULL(flow_model);
  if (!CheckWithRank(*flow_model)) {
    return SUCCESS;
  }

  if (!ClusterSpec::GetInstance().GetClusterSpec().empty()) {
    std::string role_table;
    std::string rank_table;
    GE_CHK_STATUS_RET_NOLOG(CommDomainManager::GetInstance().GenerateRankTableFromClusterSpec(rank_table, role_table));
    GE_CHK_STATUS_RET_NOLOG(UpdateRankInfoForClusterSpec(deploy_plan));
    GE_CHK_STATUS_RET_NOLOG(SetHcomRoleTable(deploy_state, role_table));
    GE_CHK_STATUS_RET_NOLOG(UpdateGroupRanksForClusterSpec(*flow_model, deploy_plan));
    GE_CHK_STATUS_RET_NOLOG(SetHcomRankTable(deploy_plan, rank_table));
  } else if (!flow_model->GetHcomClusterDescs().empty()) {
    GE_CHK_STATUS_RET_NOLOG(SetHcomClusterInfo(*flow_model, deploy_plan));
    GE_CHK_STATUS_RET_NOLOG(GenerateRankTables(*flow_model, deploy_plan));
  } else {
    std::vector<DeviceInfo> device_list;
    GE_CHK_STATUS_RET_NOLOG(GetDeviceUsed(deploy_plan, device_list));
    GE_CHK_STATUS_RET_NOLOG(SyncClusterDevices(device_list, deploy_plan));
    std::string rank_table;
    GE_CHK_STATUS_RET_NOLOG(CommDomainManager::GenerateRankTable(device_list, rank_table));
    GE_CHK_STATUS_RET_NOLOG(SetHcomRankTable(deploy_plan, rank_table));
  }
  return SUCCESS;
}

bool RankDeployPlanner::CheckWithRank(const FlowModel &flow_model) {
  if (!ClusterSpec::GetInstance().GetClusterSpec().empty()) {
    GELOGI("Deploy flow model with embedding service cluster spec.");
    return true;
  }
  if (!flow_model.GetModelNameToClusterAndRankId().empty()) {
    GELOGI("Deploy flow model with group.");
    return true;
  }

  if (!FlowClusterManager::HasExternalEndpoints(flow_model)) {
    const char_t *env = nullptr;
    MM_SYS_GET_ENV(MM_ENV_HELP_CLUSTER, env);
    if (env != nullptr) {
      GELOGI("Deploy flow model with cluster");
      return true;
    }
  }
  GELOGI("Deploy flow model without rank table");
  return false;
}

Status RankDeployPlanner::AddRankToDevices(const FlowModel &flow_model,
                                           std::vector<DeviceInfo> &device_list) {
  const auto &device_to_rank_ids = flow_model.GetDeviceToRankIds();
  std::map<std::string, std::vector<uint32_t>> valid_device_to_rank_ids;
  for (const auto &device_to_rank_id : device_to_rank_ids) {
    string valid_device_id = device_to_rank_id.first;
    HeterogeneousDeployPlanner::GetValidLogicDeviceId(valid_device_id);
    valid_device_to_rank_ids[valid_device_id] = device_to_rank_id.second;
  }
  std::map<std::string, DeviceInfo *> device_index_mapping;
  std::set<uint32_t> model_ranks;
  std::vector<DeviceInfo *> unused_devices;
  for (auto &device_info : device_list) {
    device_index_mapping[device_info.ToIndex()] =  &device_info;
  }

  for (const auto &mapping_it : device_index_mapping) {
    const auto &device_index = mapping_it.first;
    const auto &it = valid_device_to_rank_ids.find(device_index);
    if (it != valid_device_to_rank_ids.cend()) {
      for (auto rank_id : it->second) {
        mapping_it.second->AddRankId(rank_id);
        model_ranks.emplace(rank_id);
        GELOGI("Device[%s] add rank success, rank_id = %u", mapping_it.second->GetKey().c_str(), rank_id);
      }
    } else {
      unused_devices.emplace_back(mapping_it.second);
    }
  }

  // assign a rank to unused devices
  uint32_t new_rank_id = model_ranks.size();
  for (auto &device_info : unused_devices) {
    if ((device_info->GetDeviceType() == CPU) && ExecutionRuntime::IsHeterogeneousHost()) {
      GELOGI("Device [%s] is not supported in rank table currently.", device_info->GetKey().c_str());
      continue;
    }
    device_info->AddRankId(new_rank_id);
    GELOGI("Device[%s] add rank success, rank_id = %u, device_type = %d(0:NPU 1:CPU)",
           device_info->GetKey().c_str(), new_rank_id, device_info->GetDeviceType());
    new_rank_id++;
  }
  return SUCCESS;
}

Status RankDeployPlanner::GenerateRankTables(const FlowModel &flow_model, DeployPlan &deploy_plan) {
  auto device_list = ResourceManager::GetInstance().GetDeviceInfoList();
  for (const auto &name_and_cluster_desc : flow_model.GetHcomClusterDescs()) {
    const auto &name = name_and_cluster_desc.first;
    const auto &hcom_cluster_desc = name_and_cluster_desc.second;
    std::string rank_table = hcom_cluster_desc.rank_table;
    if (rank_table.empty()) {
      GE_CHK_STATUS_RET_NOLOG(GenerateRankTable(hcom_cluster_desc, device_list, rank_table));
    } else {
      GELOGI("rank table is already assigned, name = %s", hcom_cluster_desc.name.c_str());
    }
    deploy_plan.AddHcomRankTable(name, rank_table);
  }
  return SUCCESS;
}

Status RankDeployPlanner::GenerateRankTable(const HcomClusterDesc &hcom_cluster_desc,
                                            std::vector<DeviceInfo> &device_list,
                                            std::string &rank_table) {
  const auto &device_to_rank_ids = hcom_cluster_desc.device_to_rank_ids;
  std::map<std::string, std::vector<uint32_t>> valid_device_to_rank_ids;
  for (const auto &logical_device_id_and_rank_id : device_to_rank_ids) {
    string logical_device_id = logical_device_id_and_rank_id.first;
    HeterogeneousDeployPlanner::GetValidLogicDeviceId(logical_device_id);
    valid_device_to_rank_ids[logical_device_id] = logical_device_id_and_rank_id.second;
  }
  std::map<std::string, DeviceInfo *> device_index_mapping;
  for (auto &device_info : device_list) {
    device_index_mapping[device_info.ToIndex()] = &device_info;
  }

  std::vector<DeviceInfo> used_devices;
  for (const auto &device_index_and_device_info : device_index_mapping) {
    const auto &device_index = device_index_and_device_info.first;
    auto *device_info = device_index_and_device_info.second;
    const auto &it = valid_device_to_rank_ids.find(device_index);
    if (it != valid_device_to_rank_ids.cend()) {
      GE_ASSERT_TRUE(device_info->GetRankList().empty(),
                     "device %s was already has rank id",
                     device_info->GetKey().c_str());
      for (auto rank_id : it->second) {
        device_info->AddRankId(rank_id);
        GELOGI("Device[%s] add rank success, hcom cluster name = %s, rank_id = %u",
               device_info->GetKey().c_str(),
               hcom_cluster_desc.name.c_str(),
               rank_id);
      }
      used_devices.emplace_back(*device_info);
    }
  }
  GE_CHK_STATUS_RET_NOLOG(CommDomainManager::GenerateRankTable(used_devices, rank_table));
  GELOGI("hcom cluster name = %s, rank table = %s", hcom_cluster_desc.name.c_str(), rank_table.c_str());
  return SUCCESS;
}

Status RankDeployPlanner::SetHcomClusterInfo(const FlowModel &flow_model, DeployPlan &deploy_plan) {
  const auto &name_to_cluster_and_rank_id = flow_model.GetModelNameToClusterAndRankId();
  for (auto &name_and_model : deploy_plan.MutableSubmodels()) {
    auto &submodel_info = name_and_model.second;
    if (submodel_info.model == nullptr) {
      continue;
    }
    const auto &model_name = submodel_info.model->GetModelName();
    const auto it = name_to_cluster_and_rank_id.find(model_name);
    if (it == name_to_cluster_and_rank_id.cend()) {
      GELOGI("model name = %s, need no hcom cluster", model_name.c_str());
      continue;
    }
    auto &rank_info = submodel_info.rank_info;
    rank_info.deploy_with_rank = true;
    rank_info.hcom_cluster_name = it->second.first;
    rank_info.rank_id = it->second.second;
    GELOGI("model name = %s, hcom cluster name = %s, rank id = %u",
           model_name.c_str(),
           rank_info.hcom_cluster_name.c_str(),
           rank_info.rank_id);
  }

  for (const auto &name_and_cluster_desc : flow_model.GetHcomClusterDescs()) {
    const auto &cluster_name = name_and_cluster_desc.first;
    const auto &hcom_cluster_desc = name_and_cluster_desc.second;
    for (const auto &group_name_and_rank_id : hcom_cluster_desc.group_name_to_rank_ids) {
      HcomCommGroup group;
      group.group_name = group_name_and_rank_id.first;
      for (auto rank_id : group_name_and_rank_id.second) {
        group.group_rank_list.emplace_back(rank_id);
      }
      deploy_plan.AddCommGroup(cluster_name, group);
    }
  }
  return SUCCESS;
}

Status RankDeployPlanner::GetDeviceUsed(const DeployPlan &deploy_plan, std::vector<DeviceInfo> &device_list) {
  std::set<std::string> unique_device;
  for (const auto &it : deploy_plan.GetSubmodels()) {
    const auto &target_device = it.second.device_info;
    const auto &key = target_device.GetKey();
    if (unique_device.find(key) == unique_device.cend()) {
      auto device_info = ResourceManager::GetInstance().GetDeviceInfo(target_device.GetNodeId(),
                                                                      target_device.GetDeviceId(),
                                                                      target_device.GetType());
      GE_CHECK_NOTNULL(device_info);
      device_list.emplace_back(*device_info);
      unique_device.emplace(key);
    }
  }
  return SUCCESS;
}

Status RankDeployPlanner::SyncClusterDevices(std::vector<DeviceInfo> &device_list, DeployPlan &deploy_plan) {
  const auto &node_config = Configurations::GetInstance().GetLocalNode();
  GE_CHK_STATUS_RET(CommDomainManager::GetInstance().Init(node_config.ipaddr, device_list),
                    "Failed to get cluster device list.");
  GE_CHK_STATUS_RET(UpdateRankInfo(device_list, deploy_plan), "Failed to update rank info.");
  return SUCCESS;
}

Status RankDeployPlanner::UpdateRankInfo(std::vector<DeviceInfo> &device_list, DeployPlan &deploy_plan) {
  std::map<std::string, uint32_t> device_to_rank;
  std::map<std::string, DeviceInfo &> key_to_device;
  uint32_t rank_id = 0U;
  for (auto &device_info : device_list) {
    std::string key = device_info.GetHostIp() + "_" +
                      std::to_string(device_info.GetDeviceType()) + "_" +
                      std::to_string(device_info.GetDeviceId());
    device_to_rank[key] = rank_id;
    device_info.AddRankId(rank_id);
    GELOGI("Device[%s] add rank[%u] success.", key.c_str(), rank_id);
    rank_id++;
  }

  for (auto &it : deploy_plan.MutableSubmodels()) {
    const auto &model_name = it.first;
    const auto &device_info = it.second.device_info;
    auto device = ResourceManager::GetInstance().GetDeviceInfo(device_info.GetNodeId(),
                                                               device_info.GetDeviceId(),
                                                               device_info.GetType());
    GE_CHECK_NOTNULL(device);
    std::string key = device->GetHostIp() + "_" +
                      std::to_string(device->GetDeviceType()) + "_" +
                      std::to_string(device->GetDeviceId());
    const auto &rank_it = device_to_rank.find(key);
    GE_CHK_BOOL_RET_STATUS(rank_it != device_to_rank.cend(), FAILED,
                           "Update rank info failed, model_name = %s, device = %s.",
                           model_name.c_str(), key.c_str());
    auto &rank_info = it.second.rank_info;
    rank_info.deploy_with_rank = true;
    rank_info.rank_id = rank_it->second;
    rank_info.hcom_cluster_name = kDefaultClusterName;
    GELOGI("Update rank info success, model_name = %s, device= %s, rank_id = %u, hcom_cluster_name = %s",
           model_name.c_str(), device_info.GetKey().c_str(), rank_info.rank_id, rank_info.hcom_cluster_name.c_str());
  }
  return SUCCESS;
}

Status RankDeployPlanner::SetHcomRankTable(DeployPlan &deploy_plan, const std::string &rank_table) {
  const char_t *env = nullptr;
  MM_SYS_GET_ENV(MM_ENV_HELP_CLUSTER, env);
  if (env != nullptr) {
    GELOGI("The env[HELP_CLUSTER] is configured, set rank table to hccl.");
    GE_CHK_STATUS_RET(CommDomainManager::SetHcomRankTable(rank_table), "Failed to set hcom rank table.");
  }
  deploy_plan.AddHcomRankTable(kDefaultClusterName, rank_table);
  return SUCCESS;
}

Status RankDeployPlanner::SetHcomRoleTable(DeployState &deploy_state, const std::string &role_table) {
  deploy_state.SetHcomRoleTable(role_table);
  return SUCCESS;
}

Status RankDeployPlanner::UpdateRankInfoForClusterSpec(DeployPlan &deploy_plan) {
  // get rank map, key: dev key, value: vector of pair<rank id, process id>
  auto &rank_map = CommDomainManager::GetInstance().GetRankMap();
  // group by model name
  std::map<std::string, std::list<DeployPlan::SubmodelInfo *>> name_to_models;
  for (auto &iter : deploy_plan.MutableSubmodels()) {
    name_to_models[iter.second.model->GetModelName()].push_back(&iter.second);
  }

  for (auto &iter : name_to_models) {
    const auto &model_name = iter.first;
    const auto &model_info_list = iter.second;

    for (DeployPlan::SubmodelInfo *model_info : model_info_list) {
      GE_CHECK_NOTNULL(model_info);
      const auto &device_info = model_info->device_info;
      auto device = ResourceManager::GetInstance().GetDeviceInfo(device_info.GetNodeId(),
                                                                 device_info.GetDeviceId(),
                                                                 device_info.GetType());
      GE_CHECK_NOTNULL(device);
      std::string key = device->GetHostIp() + "_" +
                        std::to_string(device->GetDeviceType()) + "_" +
                        std::to_string(device->GetPhyDeviceId());
      const auto &rank_iter = rank_map.find(key);
      GE_CHK_BOOL_RET_STATUS(rank_iter != rank_map.cend(), FAILED,
                             "Update rank info failed, model_name = %s, device = %s.",
                             model_name.c_str(), key.c_str());
      GE_CHK_BOOL_RET_STATUS((rank_iter->second.size() > static_cast<size_t>(model_info->process_id)),
                             FAILED,
                             "Update rank info failed, model_name = %s, process_id = %d, "
                             "device = %s, rank size = %zu.",
                             model_name.c_str(), model_info->process_id, key.c_str(), rank_iter->second.size());

      auto &rank_info = model_info->rank_info;
      rank_info.deploy_with_rank = true;
      rank_info.rank_id = rank_iter->second[model_info->process_id];
      rank_info.hcom_cluster_name = kDefaultClusterName;
      GELOGI("Update rank info success, model_name = %s, device = %s, rank_id = %u, process_id = %d",
             model_name.c_str(), device_info.GetKey().c_str(), rank_info.rank_id, model_info->process_id);
    }
  }
  return SUCCESS;
}

Status RankDeployPlanner::UpdateGroupRanksForClusterSpec(const FlowModel &flow_model, DeployPlan &deploy_plan) {
  const auto &group_name_to_ranks = flow_model.GetGroupNameToRankIds();
  auto &group_ranks = CommDomainManager::GetInstance().GetGroupRanks();
  auto &evict_group_ranks = CommDomainManager::GetInstance().GetEvictAllGatherGroupRanks();
  for (auto &iter : group_name_to_ranks) {
    HcomCommGroup group;
    group.group_name = iter.first;
    const std::vector<uint32_t> &ranks =
        (group.group_name == "_set_evict_group_0")
            ? evict_group_ranks :(iter.second.empty() ? group_ranks : iter.second);
    group.group_rank_list.assign(ranks.begin(), ranks.end());
    deploy_plan.AddCommGroup(kDefaultClusterName, group);
    GELOGD("Add comm group to deploy plan, group name = %s, group ranks = %s.",
           group.group_name.c_str(), ToString(group.group_rank_list).c_str());
  }
  return SUCCESS;
}
}  // namespace ge

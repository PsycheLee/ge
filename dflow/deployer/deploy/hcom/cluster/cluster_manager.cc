/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/hcom/cluster/cluster_manager.h"
#include <string>
#include <memory>
#include "framework/common/debug/log.h"
#include "framework/common/debug/ge_log.h"
#include "deploy/hcom/cluster/cluster_server.h"
#include "deploy/hcom/cluster/cluster_client.h"


namespace ge {
constexpr int32_t kChiefTimeout = 600;
constexpr int32_t kChiefWaitInterval = 1;
constexpr int32_t kMemberTimeout = 300;
constexpr int32_t kMemberWaitInterval = 1;
constexpr int32_t kChiefIpPos = 0;
constexpr int32_t kChiefPortPos = 1;
constexpr int32_t kChiefInfoNumber = 2;

// cluster chief
ClusterChiefManager::ClusterChiefManager(const ClusterMemberInfo &member_info,
                                         const std::vector<DeviceInfo> &devices) {
  timeout_ = kChiefTimeout;
  wait_interval_ = kChiefWaitInterval;
  ClusterChiefData::GetInstance().Init(member_info, devices);
}

Status ClusterChiefManager::GetChiefInfo(std::string &chief_ip, std::string &chief_port) {
  const std::string &chief_info = ClusterChiefData::GetInstance().GetChiefAddr();
  std::vector<std::string> result = ge::StringUtils::Split(chief_info, ':');
  if (result.size() != kChiefInfoNumber) {
    REPORT_INNER_ERROR("E19999", "The format of chief in env is wrong.");
    GELOGE(ge::FAILED, "[Cluster][Chief]The format of chief in env is wrong.");
    return FAILED;
  }
  chief_ip = result.at(kChiefIpPos);
  chief_port = result.at(kChiefPortPos);
  return SUCCESS;
}

//  非集群场景todo
Status ClusterChiefManager::Init() {
  Status ret;

  ClusterChiefData::GetInstance().RegisterChiefSelf();
  ret = TryUntil(wait_interval_, timeout_, [&]() { return ClusterChiefData::GetInstance().IsFinished(); });
  if (ret != SUCCESS) {
    REPORT_INNER_ERROR("E19999", "Wait worker Timeout.");
    GELOGE(ge::FAILED, "[Cluster][Chief]Wait worker Timeout.");
    ClusterServer::GetInstance().StopClusterServer();
    return FAILED;
  }
  GELOGI("[Cluster][Chief] Register Success.");

  if (ClusterServer::GetInstance().StopClusterServer() != SUCCESS) {
    return FAILED;
  }
  return SUCCESS;
}

// cluster member
ClusterMemberManager::ClusterMemberManager(const ClusterMemberInfo &member_info,
                                           const std::vector<DeviceInfo> &devices) {
  timeout_ = kMemberTimeout;
  wait_interval_ = kMemberWaitInterval;
  ClusterMemberData::GetInstance().Init(member_info, devices);
}

Status ClusterMemberManager::GetChiefInfo(std::string &chief_ip, std::string &chief_port) {
  const std::string &chief_info = ClusterMemberData::GetInstance().GetChiefAddr();
  std::vector<std::string> chief = ge::StringUtils::Split(chief_info, ':');
  if (chief.size() != kChiefInfoNumber) {
    REPORT_INNER_ERROR("E19999", "The format of chief in env is wrong.");
    GELOGE(ge::FAILED, "[Cluster][Chief]The format of chief in env is wrong.");
    return FAILED;
  }
  chief_ip = chief.at(kChiefIpPos);
  chief_port = chief.at(kChiefPortPos);
  return SUCCESS;
}

Status ClusterMemberManager::Init() {
  ClusterClient client;
  const std::string &chief_addr = ClusterMemberData::GetInstance().GetChiefAddr();
  Status ret;
  client.CreateClient(chief_addr);

  ret = TryUntil(wait_interval_, timeout_, [&]() { return client.RegisterMemberToChief() == SUCCESS; });
  if (ret != SUCCESS) {
    REPORT_INNER_ERROR("E19999", "Register To Chief(%s) Timeout.", chief_addr.c_str());
    GELOGE(ge::FAILED, "[Cluster][Member]Register To Chief(%s) Timeout.", chief_addr.c_str());
    return FAILED;
  }
  ret = TryUntil(wait_interval_, timeout_, [&]() { return client.QueryAllNodes() == SUCCESS; });
  if (ret != SUCCESS) {
    REPORT_INNER_ERROR("E19999", "Querry Nodes Timeout.");
    GELOGE(ge::FAILED, "[Cluster][Member]Querry Nodes Timeout.");
    return FAILED;
  }

  GELOGI("[Cluster][Member] Querry Success.");
  if (client.RegisterFinished() != SUCCESS) {
    return FAILED;
  }
  GELOGI("[Cluster][Member] Register Success.");

  return SUCCESS;
}

Status ClusterManager::TryUntil(uint32_t wait_interval, uint32_t timeout, std::function<bool()> try_function) const {
  uint32_t time = 0;
  while (!try_function() && time < timeout) {
    std::this_thread::sleep_for(std::chrono::seconds(wait_interval));
    time += wait_interval;
  }
  if (time >= timeout) {
    return FAILED;
  } else {
    return SUCCESS;
  }
}

std::unique_ptr<ClusterManager> ClusterManagerFactory::Create(const std::string &local_addr,
                                                              const std::vector<DeviceInfo> &devices) const {
  ClusterMemberInfo member_info;
  ClusterParser parser;
  GELOGI("[Comm][Manager] Local addr is %s, devices num is %zu", local_addr.c_str(), devices.size());

  member_info.local_addr = local_addr;

  if (parser.MemberParser(member_info) != SUCCESS) {
    return nullptr;
  }

  std::unique_ptr<ClusterManager> member;
  if (member_info.member_type == ClusterMemberType::kChief) {
    member = std::unique_ptr<ClusterManager>(new (std::nothrow) ClusterChiefManager(member_info, devices));
  } else if (member_info.member_type == ClusterMemberType::kMember) {
    member = std::unique_ptr<ClusterManager>(new (std::nothrow) ClusterMemberManager(member_info, devices));
  }

  if (member == nullptr) {
    REPORT_INNER_ERROR("E19999", "Alloc cluster manager failed");
    GELOGE(ge::FAILED, "[Check][new]Alloc cluster manager failed");
  }

  return member;
}
}  // namespace ge

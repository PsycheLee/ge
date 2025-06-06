/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/debug/log.h"
#include "common/util.h"
#include "common/plugin/ge_util.h"
#include "deploy/resource/resource_manager.h"
#include "deploy/deployer/deployer_proxy.h"

namespace ge {
namespace {
const std::string kDefaultAvailPorts = "16666~32767";
}

DeployerProxy::~DeployerProxy() {
  Finalize();
}

DeployerProxy &DeployerProxy::GetInstance() {
  static DeployerProxy instance;
  return instance;
}

Status DeployerProxy::Initialize(const std::vector<NodeConfig> &node_config_list) {
  std::lock_guard<std::mutex> lk(mu_);
  deployers_.clear();
  for (size_t i = 0U; i < node_config_list.size(); ++i) {
    const auto &node_config = node_config_list[i];
    auto deployer = CreateDeployer(node_config);
    GE_CHECK_NOTNULL(deployer);
    GE_CHK_STATUS_RET(deployer->Initialize(), "Failed to initialize deployer, id = %zu", i);
    deployers_.emplace_back(std::move(deployer));
    auto node_key = node_config.ipaddr + ":" + std::to_string(node_config.port);
    node_ip_2_node_ids_.emplace(std::make_pair(node_key, static_cast<int32_t>(i)));
    GELOGI("Deployer initialized successfully, node_id = %zu, node key = %s", i, node_key.c_str());
  }
  return SUCCESS;
}

Status DeployerProxy::Initialize(const NodeConfig &node_config) {
  std::lock_guard<std::mutex> lk(mu_);
  deployers_.clear();
  auto deployer = CreateDeployer(node_config, false);
  GE_CHECK_NOTNULL(deployer);
  GE_CHK_STATUS_RET(deployer->Initialize(), "Failed to initialize deployer.");
  deployers_.emplace_back(std::move(deployer));
  GELOGI("Deployer initialized successfully.");
  return SUCCESS;
}

void DeployerProxy::Finalize() {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<std::future<Status>> fut_rets;
  for (auto &deployer : deployers_) {
    auto fut = std::async(std::launch::async, &Deployer::Finalize, std::move(deployer));
    fut_rets.emplace_back(std::move(fut));
  }
  for (const auto &fut : fut_rets) {
    fut.wait();
  }
  deployers_.clear();
  node_ip_2_node_ids_.clear();
  ps_node_ids_.clear();
  worker_node_ids_.clear();
  GELOGI("Deployer proxy finalized");
}

std::unique_ptr<Deployer> DeployerProxy::CreateDeployer(const NodeConfig &node_config,
                                                        const bool with_heartbeat) {
  if (node_config.is_local) {
    return MakeUnique<LocalDeployer>(with_heartbeat);
  } else {
    return MakeUnique<RemoteDeployer>(node_config);
  }
}

Status DeployerProxy::SendRequest(int32_t node_id,
                                  deployer::DeployerRequest &request,
                                  deployer::DeployerResponse &response) {
  Deployer *deployer = nullptr;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (static_cast<size_t>(node_id) >= deployers_.size()) {
      GELOGE(PARAM_INVALID,
             "device id out of range, node id = %d, num_deployers = %zu",
             node_id,
             deployers_.size());
      return PARAM_INVALID;
    }
    deployer = deployers_[node_id].get();
  }

  GE_CHK_STATUS_RET(deployer->Process(request, response),
                    "Failed to send request, node_id = %d, request = %s, %s.",
                    node_id, request.DebugString().c_str(), deployer->GetNodeInfo().DebugString().c_str());
  GE_CHK_STATUS(response.error_code(),
                "Failed to process request, node_id = %d, request type = %d, error code = %u, %s.",
                node_id, request.type(), response.error_code(), deployer->GetNodeInfo().DebugString().c_str());
  return SUCCESS;
}

int32_t DeployerProxy::NumNodes() const {
  std::lock_guard<std::mutex> lk(mu_);
  return static_cast<int32_t>(deployers_.size());
}

const NodeInfo *DeployerProxy::GetNodeInfo(int32_t node_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  if (static_cast<size_t>(node_id) >= deployers_.size()) {
    GELOGE(PARAM_INVALID,
           "device id out of range, node id = %d, num_deployers = %zu",
           node_id,
           deployers_.size());
    return nullptr;
  }
  return &deployers_[node_id]->GetNodeInfo();
}

bool DeployerProxy::IsContailFakeDevice() const {
  for (const auto &deployer : deployers_) {
    if (deployer->IsContailFakeDevInfo()) {
      return true;
    }
  }
  return false;
}

Status DeployerProxy::GetNodeStat() const {
  for (size_t deployer_index = 0U; deployer_index < deployers_.size(); deployer_index++) {
    Status stat = deployers_[deployer_index]->GetDevStat();
    if (stat != SUCCESS) {
      return stat;
    }
  }
  return SUCCESS;
}

Status DeployerProxy::GetDeviceAbnormalCode() const {
  for (size_t deployer_index = 0U; deployer_index < deployers_.size(); deployer_index++) {
    Status error_code = deployers_[deployer_index]->GetDeviceAbnormalCode();
    if (error_code != SUCCESS) {
      return error_code;
    }
  }
  return SUCCESS;
}

Status DeployerProxy::AddPsDeployers(const std::vector<EsNodeCfg> &es_node_config_list) {
  std::lock_guard<std::mutex> lk(mu_);
  ps_node_ids_.clear();
  for (size_t i = 0UL; i < es_node_config_list.size(); ++i) {
    const auto &es_node_config = es_node_config_list[i];
    int32_t node_id = -1;
    NodeConfig node_config;
    GE_CHK_STATUS_RET_NOLOG(CreateNodeConfig(es_node_config, EsNodeType::PS, node_config));
    auto node_key = es_node_config.ctrl_panel.ipaddr + ":" + std::to_string(node_config.port);
    auto iter = node_ip_2_node_ids_.find(node_key);
    if (iter != node_ip_2_node_ids_.end()) {
      node_id = iter->second;
      GELOGI("Deployer already initialized, node_id = %zu, node key = %s", node_id, node_key.c_str());
    } else {
      // create new deployer with node_config
      auto deployer = CreateDeployer(node_config);

      GE_CHECK_NOTNULL(deployer);
      GE_CHK_STATUS_RET(deployer->Initialize(), "Failed to initialize deployer, id = %zu", i);
      GELOGI("Deployer initialized successfully");
      deployers_.emplace_back(std::move(deployer));

      // generate and save node_id
      node_id = static_cast<int32_t>(deployers_.size()) - 1;
      (void) node_ip_2_node_ids_.emplace(std::make_pair(node_key, node_id));
      GELOGI("PS deployer initialized successfully, node_id = %zu, node key = %s", node_id, node_key.c_str());
    }
    // insert node_id to ps_node_ids
    if (std::find(ps_node_ids_.begin(), ps_node_ids_.end(), node_id) == ps_node_ids_.end()) {
      ps_node_ids_.push_back(node_id);
    }
  }
  return SUCCESS;
}

Status DeployerProxy::AddWorkerDeployers(const std::vector<EsNodeCfg> &node_config_list) {
  const auto &device_ip_2_devices = ResourceManager::GetInstance().GetDeviceIp2DevicesMap();
  std::lock_guard<std::mutex> lk(mu_);
  worker_node_ids_.clear();
  for (size_t i = 0UL; i < node_config_list.size(); ++i) {
    const auto &node_config = node_config_list[i];
    const std::string &device_ip = node_config.ctrl_panel.ipaddr;
    const auto &device_iter = device_ip_2_devices.find(device_ip);
    GE_CHK_BOOL_RET_STATUS(device_iter != device_ip_2_devices.cend(),
                           PARAM_INVALID,
                           "Work ip[%s] does not exist in resource configuration.",
                           device_ip.c_str());
    auto node_key = device_iter->second[0].GetHostIp()+ ":" + std::to_string(device_iter->second[0].GetNodePort());
    const auto &node_iter = node_ip_2_node_ids_.find(node_key);
    GE_CHK_BOOL_RET_STATUS(node_iter != node_ip_2_node_ids_.cend(),
                           PARAM_INVALID,
                           "Node[%s] does not exist in resource configuration.",
                           node_key.c_str());
    auto node_id = node_iter->second;
    GELOGI("Get worker deployer successfully, node_id = %zu, node key = %s", node_id, node_key.c_str());
    // insert node_id to worker_node_ids_
    if (std::find(worker_node_ids_.begin(), worker_node_ids_.end(), node_id) == worker_node_ids_.end()) {
      worker_node_ids_.push_back(node_id);
    }
  }
  return SUCCESS;
}

const std::vector<int32_t> &DeployerProxy::GetPsNodeIds() const {
  return ps_node_ids_;
}

const std::vector<int32_t> &DeployerProxy::GetWorkerNodeIds() const {
  return worker_node_ids_;
}

Status DeployerProxy::CreateNodeConfig(const EsNodeCfg &node, const EsNodeType node_type,
                                       NodeConfig &node_config) const {
  std::string ipaddr = node.ctrl_panel.ipaddr;
  if (ipaddr == Configurations::GetInstance().GetLocalNode().ipaddr) {
    node_config.is_local = true;
    node_config.port = Configurations::GetInstance().GetLocalNode().port;
  } else {
    DeviceConfig device_config = {};
    // default device type of ps server is CPU
    device_config.device_type = (node_type == EsNodeType::PS) ? CPU : NPU;
    device_config.device_id = 0;
    node_config.device_list.emplace_back(device_config);
    node_config.ipaddr = ipaddr;
    GE_CHK_STATUS_RET_NOLOG(
        ClusterSpec::GetAvailPortForCtrlPanel(node.ctrl_panel.available_ports, node_config.port));
    node_config.is_local = false;
  }
  node_config.available_ports = kDefaultAvailPorts;
  return SUCCESS;
}
}  // namespace ge

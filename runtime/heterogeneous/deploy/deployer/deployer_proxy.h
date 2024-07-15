/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_HETEROGENEOUS_DEPLOY_DEPLOYER_DEPLOYER_PROXY_H_
#define AIR_RUNTIME_HETEROGENEOUS_DEPLOY_DEPLOYER_DEPLOYER_PROXY_H_

#include <map>
#include <memory>
#include "proto/deployer.pb.h"
#include "common/config/configurations.h"
#include "common/config/cluster_spec.h"
#include "deploy/resource/node_info.h"
#include "deploy/deployer/deployer.h"

namespace ge {
class DeployerProxy {
 public:
  static DeployerProxy &GetInstance();

  Status Initialize(const std::vector<NodeConfig> &node_config_list);

  Status Initialize(const NodeConfig &node_config);

  void Finalize();
  int32_t NumNodes() const;

  const NodeInfo *GetNodeInfo(int32_t node_id) const;

  Status GetNodeStat() const;

  Status GetDeviceAbnormalCode() const;

  Status SendRequest(int32_t node_id, deployer::DeployerRequest &request, deployer::DeployerResponse &response);

  Status AddPsDeployers(const std::vector<EsNodeCfg> &es_node_config_list);

  Status AddWorkerDeployers(const std::vector<EsNodeCfg> &node_config_list);

  const std::vector<int32_t> &GetPsNodeIds() const;

  const std::vector<int32_t> &GetWorkerNodeIds() const;

  bool IsContailFakeDevice() const;
 private:
  DeployerProxy() = default;
  ~DeployerProxy();
  static std::unique_ptr<Deployer> CreateDeployer(const NodeConfig &node_config, const bool with_heartbeat = true);
  Status CreateNodeConfig(const EsNodeCfg &node, const EsNodeType node_type, NodeConfig &node_config) const;

  mutable std::mutex mu_;
  // all deployers: resource.json + clusterCfg
  std::vector<std::unique_ptr<Deployer>> deployers_;
  // key: ipaddr of ctrl panel, value: node id
  std::map<std::string, int32_t> node_ip_2_node_ids_;
  // all ps node ids
  std::vector<int32_t> ps_node_ids_;
  // all worker node ids
  std::vector<int32_t> worker_node_ids_;
};
}  // namespace ge

#endif  // AIR_RUNTIME_HETEROGENEOUS_DEPLOY_DEPLOYER_DEPLOYER_PROXY_H_

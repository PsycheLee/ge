/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_MANAGER_H_
#define AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_MANAGER_H_

#include <map>
#include <string>
#include "external/ge/ge_api_error_codes.h"
#include "dflow/inc/data_flow/model/flow_model.h"
#include "common/data_flow/route/rank_table_builder.h"
#include "deploy/hcom/cluster/cluster_manager.h"
#include "deploy/flowrm/cluster/flow_cluster_info.h"
#include "deploy/flowrm/cluster/flow_cluster_worker.h"
#include "proto/cluster.pb.h"

namespace ge {
class FlowClusterManager {
 public:
  FlowClusterManager() = default;
  virtual ~FlowClusterManager() = default;
  static FlowClusterManager &GetInstance() {
    static FlowClusterManager instance;
    return instance;
  }

  static std::string LocalCusterName();
  static bool HasExternalEndpoints(const FlowModelPtr &flow_model);
  static bool HasExternalEndpoints(const FlowModel &flow_model);

  Status MergeFlowClusters(const std::vector<HcomNode> &local_nodes, std::vector<HcomNode> &all_nodes);
  Status ResolveFlowTags(FlowClusterTags &flow_cluster_tags);
  bool IsChief() const;

 protected:
  virtual std::unique_ptr<ClusterManager> CreateClusterManager(const std::string &local_addr,
                                                               const std::vector<DeviceInfo> &devices) const;
  std::unique_ptr<FlowClusterWorker> CreateWorker();

 private:
  Status GetNodeList(const std::vector<DeviceInfo> &local_devices,
                     std::vector<ClusterNodeInfo> &all_node_info) const;

  std::mutex mu_;
  std::atomic<uint32_t> max_tag_id_{2000000000};  // 防止多次解析时，chief竞争到不同的进程
  bool is_chief_ = false;
};
}  // namespace ge

#endif  // AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_MANAGER_H_

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_WORKER_H_
#define AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_WORKER_H_

#include "deploy/flowrm/cluster/flow_cluster_info.h"
#include "deploy/flowrm/cluster/flow_cluster_service.h"

namespace ge {
class FlowClusterWorker {
 public:
  explicit FlowClusterWorker(std::unique_ptr<FlowClusterService> flow_cluster_service);
  virtual ~FlowClusterWorker() = default;

  virtual Status ResolveFlowTags(FlowClusterTags &flow_cluster_tags) = 0;

 protected:
  Status SyncFlowTagsStart(const FlowClusterTags &flow_cluster_tags);
  Status QueryFlowTags(FlowClusterTags &flow_cluster_tags);
  Status SyncFlowTagsEnd(const std::string &cluster_name);
  Status InvokeWithRetry(const std::function<Status()> &func,
                         const int32_t retry_interval = 1,
                         const int32_t retry_times = 300);
  void DisableRetry();
 private:
  std::unique_ptr<FlowClusterService> flow_cluster_service_;
  bool can_retry_ = true;
};

class FlowClusterWorkerFactory {
 public:
  static std::unique_ptr<FlowClusterWorker> Create(const ClusterMemberInfo &member_info);
};
}  // namespace ge

#endif  // AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_WORKER_H_

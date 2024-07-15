/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_CHIEF_WORKER_H_
#define AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_CHIEF_WORKER_H_

#include "deploy/flowrm/cluster/flow_cluster_worker.h"

namespace ge {
class FlowClusterChiefWorker : public FlowClusterWorker {
 public:
  static std::unique_ptr<FlowClusterChiefWorker> Create(const ClusterMemberInfo &member_info);
  explicit FlowClusterChiefWorker(std::unique_ptr<FlowClusterService> flow_cluster_service);
  ~FlowClusterChiefWorker() override = default;
  Status ResolveFlowTags(FlowClusterTags &flow_cluster_tags) override;

 private:
  Status CheckAllMemberAreFinished();
};

class LocalFlowClusterService : public FlowClusterService {
 public:
  Status SyncFlowTagsStart(const cluster::SyncFlowTagsRequest &request,
                           cluster::ClusterResponse &response) override;
  Status QueryFlowTags(const cluster::QueryFlowTagsRequest &request,
                       cluster::QueryFlowTagsResponse &response) override;
  Status SyncFlowTagsEnd(const cluster::SyncFlowTagsRequest &request,
                         cluster::ClusterResponse &response) override;
};
}  // namespace ge

#endif  // AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_CHIEF_WORKER_H_

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_CLIENT_H_
#define AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_CLIENT_H_

#include "deploy/hcom/cluster/cluster_grpc_client.h"

namespace ge {
class FlowClusterService {
 public:
  FlowClusterService() = default;
  virtual ~FlowClusterService() = default;
  virtual Status SyncFlowTagsStart(const cluster::SyncFlowTagsRequest &request, cluster::ClusterResponse &response) = 0;
  virtual Status QueryFlowTags(const cluster::QueryFlowTagsRequest &request,
                               cluster::QueryFlowTagsResponse &response) = 0;
  virtual Status SyncFlowTagsEnd(const cluster::SyncFlowTagsRequest &request, cluster::ClusterResponse &response) = 0;
};
}  // namespace ge

#endif  // AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_CLIENT_H_

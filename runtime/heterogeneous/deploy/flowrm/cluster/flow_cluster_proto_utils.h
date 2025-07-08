/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_PROTO_UTILS_H_
#define AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_PROTO_UTILS_H_

#include "deploy/flowrm/cluster/flow_cluster_info.h"
#include "proto/cluster.pb.h"

namespace ge {
class FlowClusterProtoUtils {
 public:
  static cluster::SyncFlowTagsRequest CreateSyncFlowTagsRequest(const FlowClusterTags &flow_cluster_tags);
  static FlowClusterTags FlowClusterTagsFromProto(const cluster::FlowClusterTags &flow_cluster_tags_proto);
  static cluster::FlowClusterTags FlowClusterTagsToProto(const FlowClusterTags &flow_cluster_tags);

 private:
  static void FlowTagToProto(const FlowTagInfo &flow_tag_info, cluster::FlowTagInfo *proto);
  static FlowTagInfo FlowTagFromProto(const cluster::FlowTagInfo &proto);
};
}  // namespace ge

#endif  // AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_PROTO_UTILS_H_

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/flowrm/cluster/flow_cluster_proto_utils.h"

namespace ge {
cluster::SyncFlowTagsRequest FlowClusterProtoUtils::CreateSyncFlowTagsRequest(
    const FlowClusterTags &flow_cluster_tags) {
  cluster::SyncFlowTagsRequest request;
  // Moving a temporary object prevents copy elision
  *request.mutable_flow_cluster_tags() = FlowClusterTagsToProto(flow_cluster_tags);
  return request;
}

FlowClusterTags FlowClusterProtoUtils::FlowClusterTagsFromProto(
    const cluster::FlowClusterTags &flow_cluster_tags_proto) {
  FlowClusterTags flow_cluster_tags{};
  flow_cluster_tags.cluster_name = flow_cluster_tags_proto.cluster_name();
  flow_cluster_tags.max_tag_id = flow_cluster_tags_proto.max_tag_id();
  for (const auto &flow_send : flow_cluster_tags_proto.flow_sends()) {
    flow_cluster_tags.flow_sends.emplace_back(FlowTagFromProto(flow_send));
  }
  for (const auto &flow_recv : flow_cluster_tags_proto.flow_recvs()) {
    flow_cluster_tags.flow_recvs.emplace_back(FlowTagFromProto(flow_recv));
  }
  return flow_cluster_tags;
}

cluster::FlowClusterTags FlowClusterProtoUtils::FlowClusterTagsToProto(const FlowClusterTags &flow_cluster_tags) {
  cluster::FlowClusterTags flow_cluster_tags_proto;
  flow_cluster_tags_proto.set_cluster_name(flow_cluster_tags.cluster_name);
  flow_cluster_tags_proto.set_max_tag_id(flow_cluster_tags.max_tag_id);
  for (const auto &flow_send : flow_cluster_tags.flow_sends) {
    FlowClusterProtoUtils::FlowTagToProto(flow_send, flow_cluster_tags_proto.add_flow_sends());
  }
  for (const auto &flow_recv : flow_cluster_tags.flow_recvs) {
    FlowClusterProtoUtils::FlowTagToProto(flow_recv, flow_cluster_tags_proto.add_flow_recvs());
  }
  return flow_cluster_tags_proto;
}

void FlowClusterProtoUtils::FlowTagToProto(const FlowTagInfo &flow_tag_info, cluster::FlowTagInfo *proto) {
  proto->set_tag_name(flow_tag_info.tag_name);
  proto->set_tag_id(flow_tag_info.tag_id);
  proto->set_rank_id(flow_tag_info.rank_id);
  proto->set_peer_rank_id(flow_tag_info.peer_rank_id);
}

FlowTagInfo FlowClusterProtoUtils::FlowTagFromProto(const cluster::FlowTagInfo &proto) {
  FlowTagInfo external_flow_tag{};
  external_flow_tag.tag_name = proto.tag_name();
  external_flow_tag.tag_id = proto.tag_id();
  external_flow_tag.rank_id = proto.rank_id();
  external_flow_tag.peer_rank_id = proto.peer_rank_id();
  return external_flow_tag;
}
}  // namespace ge

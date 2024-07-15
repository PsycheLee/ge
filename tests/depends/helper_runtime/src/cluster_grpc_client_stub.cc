/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/hcom/cluster/cluster_grpc_client.h"
#include "framework/common/debug/ge_log.h"
#include "debug/ge_util.h"
#include "common/plugin/ge_util.h"
#include "deploy/hcom/cluster/cluster_service_impl.h"
#include "deploy/flowrm/cluster/flow_cluster_service_impl.h"
#include "proto/cluster.pb.h"

namespace ge {
class ClusterGrpcClient::Impl {
};

ClusterGrpcClient::ClusterGrpcClient() = default;
ClusterGrpcClient::~ClusterGrpcClient() = default;

Status ClusterGrpcClient::Initialize(const std::string &server_addr) {
  return SUCCESS;
}

Status ClusterGrpcClient::RegisterMemberToChief(const cluster::MemberRequest &request,
                                                cluster::ClusterResponse &response) {
  ClusterServiceImpl::RegisterMemberToChief(&request, &response);
  return SUCCESS;
}
Status ClusterGrpcClient::QueryAllNodes(const cluster::MemberRequest &request, cluster::ClusterResponse &response) {
  ClusterServiceImpl::QueryAllNodes(&request, &response);
  return SUCCESS;
}
Status ClusterGrpcClient::RegisterFinished(const cluster::MemberRequest &request, cluster::ClusterResponse &response) {
  ClusterServiceImpl::RegisterFinished(&request, &response);
  return SUCCESS;
}

Status ClusterGrpcClient::SyncFlowTagsStart(const cluster::SyncFlowTagsRequest &request, cluster::ClusterResponse &response) {
  FlowClusterServiceImpl::SyncFlowTagsStart("ip:port", &request, &response);
  return SUCCESS;
}

Status ClusterGrpcClient::QueryFlowTags(const cluster::QueryFlowTagsRequest &request, cluster::QueryFlowTagsResponse &response) {
  FlowClusterServiceImpl::QueryFlowTags("ip:port", &request, &response);
  return SUCCESS;
}

Status ClusterGrpcClient::SyncFlowTagsEnd(const ::cluster::SyncFlowTagsRequest &request, cluster::ClusterResponse &response) {
  FlowClusterServiceImpl::SyncFlowTagsEnd("ip:port", &request, &response);
  return SUCCESS;
}
}  // namespace geClusterServer

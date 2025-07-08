/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/flowrm/cluster/flow_cluster_member_worker.h"
#include "common/ge_common/util.h"
#include "deploy/deployer/deploy_context.h"
#include "proto/cluster.pb.h"
#include "deploy/hcom/cluster/cluster_grpc_client.h"
#include "deploy/hcom/cluster/cluster_server.h"
#include "deploy/flowrm/cluster/flow_cluster_proto_utils.h"

namespace ge {
namespace {
// used by member
class FlowClusterGrpcClient : public FlowClusterService {
 public:
  static std::unique_ptr<FlowClusterGrpcClient> Create(const std::string &server_addr) {
    auto instance = MakeUnique<FlowClusterGrpcClient>();
    GE_ASSERT_NOTNULL(instance);
    GE_ASSERT_SUCCESS(instance->Initialize(server_addr), "Failed to initialize grpc client");
    return instance;
  }

  Status SyncFlowTagsStart(const cluster::SyncFlowTagsRequest &request,
                           cluster::ClusterResponse &response) override {
    return grpc_client_.SyncFlowTagsStart(request, response);
  }

  Status QueryFlowTags(const cluster::QueryFlowTagsRequest &request,
                       cluster::QueryFlowTagsResponse &response) override {
    return grpc_client_.QueryFlowTags(request, response);
  }

  Status SyncFlowTagsEnd(const cluster::SyncFlowTagsRequest &request,
                         cluster::ClusterResponse &response) override {
    return grpc_client_.SyncFlowTagsEnd(request, response);
  }

 private:
  Status Initialize(const std::string &server_addr) {
    GE_ASSERT_SUCCESS(grpc_client_.Initialize(server_addr),
                      "Failed to initialize grpc client, server addr = %s",
                      server_addr.c_str());
    GELOGI("grpc client initialized, server addr = %s", server_addr.c_str());
    return SUCCESS;
  }

  ClusterGrpcClient grpc_client_;
};
}  // namespace

std::unique_ptr<FlowClusterMemberWorker> FlowClusterMemberWorker::Create(const std::string &server_addr) {
  auto flow_cluster_client = FlowClusterGrpcClient::Create(server_addr);
  GE_ASSERT_NOTNULL(flow_cluster_client, ", Failed to create flow cluster client");
  return MakeUnique<FlowClusterMemberWorker>(std::move(flow_cluster_client));
}

FlowClusterMemberWorker::FlowClusterMemberWorker(std::unique_ptr<FlowClusterService> flow_cluster_service)
    : FlowClusterWorker(std::move(flow_cluster_service)) {
}

Status FlowClusterMemberWorker::ResolveFlowTags(FlowClusterTags &flow_cluster_tags) {
  GELOGI("[Send][SyncStart] start");
  auto ret = InvokeWithRetry([this, &flow_cluster_tags]() -> Status {
    return SyncFlowTagsStart(flow_cluster_tags);
  });
  GE_CHK_STATUS_RET(ret, "[Send][SyncStart] failed");
  GELOGI("[Send][SyncStart] success");

  GELOGI("[Query][FlowTags] Query start");
  ret = InvokeWithRetry([this, &flow_cluster_tags]() -> Status {
    return QueryFlowTags(flow_cluster_tags);
  });
  GE_CHK_STATUS_RET(ret, "[Query][FlowTags] failed");
  GELOGI("[Query][FlowTags] Query success");

  GELOGI("[Send][SyncEnd] start");
  ret = InvokeWithRetry([this, &flow_cluster_tags]() -> Status {
    return SyncFlowTagsEnd(flow_cluster_tags.cluster_name);
  });
  GE_CHK_STATUS_RET(ret, "[Send][SyncEnd] failed");
  GELOGI("[Send][SyncEnd] success");
  return SUCCESS;
}
}  // namespace ge

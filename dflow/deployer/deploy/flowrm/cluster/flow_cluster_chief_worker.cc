/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/flowrm/cluster/flow_cluster_chief_worker.h"
#include "common/checker.h"
#include "common/ge_common/util.h"
#include "common/plugin/ge_util.h"
#include "deploy/hcom/cluster/cluster_server.h"
#include "deploy/flowrm/cluster/flow_cluster_service_impl.h"

namespace ge {
std::unique_ptr<FlowClusterChiefWorker> FlowClusterChiefWorker::Create(const ClusterMemberInfo &member_info) {
  FlowClusterChiefState::GetInstance().Init(member_info);  // Reset before starting service
  auto local_service = MakeUnique<LocalFlowClusterService>();
  GE_ASSERT_NOTNULL(local_service);
  return MakeUnique<FlowClusterChiefWorker>(std::move(local_service));
}

FlowClusterChiefWorker::FlowClusterChiefWorker(std::unique_ptr<FlowClusterService> flow_cluster_service)
    : FlowClusterWorker(std::move(flow_cluster_service)) {
}

Status FlowClusterChiefWorker::ResolveFlowTags(FlowClusterTags &flow_cluster_tags) {
  GE_MAKE_GUARD(stop_server, []() -> void {
    ClusterServer::GetInstance().StopClusterServer();
    FlowClusterChiefState::GetInstance().Reset();
  });

  // 1. register local cluster info
  GELOGI("[Resolve][FlowTags] start");
  GE_CHK_STATUS_RET(SyncFlowTagsStart(flow_cluster_tags), "[Register][Self] failed");

  // 2. wait for all members sync end
  GELOGI("[Wait][MemberSyncEnd] start");
  const auto ret = InvokeWithRetry([this]() -> Status {
    return CheckAllMemberAreFinished();
  });
  GE_CHK_STATUS_RET(ret, "[Wait][MemberSyncEnd] failed");
  GELOGI("[Wait][MemberSyncEnd] success");

  // 3. query local cluster info
  GE_CHK_STATUS_RET(QueryFlowTags(flow_cluster_tags), "Failed to query flow tags");
  GELOGI("[Resolve][FlowTags] success");
  return SUCCESS;
}

Status FlowClusterChiefWorker::CheckAllMemberAreFinished() {
  const auto &chief_state = FlowClusterChiefState::GetInstance();
  if (chief_state.GetResolveStatus() != SUCCESS) {
    DisableRetry();
    GELOGE(FAILED, "Error occurred while waiting, quit");
    return FAILED;
  }
  return FlowClusterChiefState::GetInstance().IsAllMemberFinished() ? SUCCESS : FAILED;
}

Status LocalFlowClusterService::SyncFlowTagsStart(const cluster::SyncFlowTagsRequest &request,
                                                  cluster::ClusterResponse &response) {
  FlowClusterServiceImpl::SyncFlowTagsStart("Chief", &request, &response);
  return SUCCESS;
}

Status LocalFlowClusterService::QueryFlowTags(const cluster::QueryFlowTagsRequest &request,
                                              cluster::QueryFlowTagsResponse &response) {
  FlowClusterServiceImpl::QueryFlowTags("Chief", &request, &response);
  return SUCCESS;
}

Status LocalFlowClusterService::SyncFlowTagsEnd(const cluster::SyncFlowTagsRequest &request,
                                                cluster::ClusterResponse &response) {
  FlowClusterServiceImpl::SyncFlowTagsEnd("Chief", &request, &response);
  return SUCCESS;
}
}  // namespace ge


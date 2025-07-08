/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/flowrm/cluster/flow_cluster_worker.h"
#include <thread>
#include "common/checker.h"
#include "common/config/configurations.h"
#include "deploy/flowrm/cluster/flow_cluster_chief_worker.h"
#include "deploy/flowrm/cluster/flow_cluster_service.h"
#include "deploy/flowrm/cluster/flow_cluster_member_worker.h"
#include "deploy/flowrm/cluster/flow_cluster_proto_utils.h"

namespace ge {
FlowClusterWorker::FlowClusterWorker(std::unique_ptr<FlowClusterService> flow_cluster_service)
    : flow_cluster_service_(std::move(flow_cluster_service)) {
}

Status FlowClusterWorker::InvokeWithRetry(const std::function<Status()> &func,
                                          const int32_t retry_interval,
                                          const int32_t retry_times) {
  can_retry_ = true;
  int32_t retry_count = 0U;
  while ((retry_count < retry_times) && (func() != SUCCESS)) {
    if (!can_retry_) {
      GELOGE(FAILED, "Failed to invoke function, and can not retry");
      return FAILED;
    }
    GELOGD("not ok, will retry after %d second(s)", retry_interval);
    std::this_thread::sleep_for(std::chrono::seconds(retry_interval));
    ++retry_count;
  }

  GE_CHK_BOOL_RET_STATUS(retry_count < retry_times, FAILED, "failed after %d retries", retry_count);
  GELOGD("success, retry count = [%d]", retry_count);
  return SUCCESS;
}

Status FlowClusterWorker::SyncFlowTagsStart(const FlowClusterTags &flow_cluster_tags) {
  cluster::SyncFlowTagsRequest request = FlowClusterProtoUtils::CreateSyncFlowTagsRequest(flow_cluster_tags);
  cluster::ClusterResponse response;
  GE_CHK_STATUS_RET_NOLOG(flow_cluster_service_->SyncFlowTagsStart(request, response));
  GE_CHK_BOOL_RET_STATUS(response.error_code() == cluster::kClusterSuccess,
                         FAILED,
                         "[Cluster][Rpc] gRPC error code =%d, error message=%s.",
                         response.error_code(),
                         response.error_message().c_str());
  return SUCCESS;
}

Status FlowClusterWorker::QueryFlowTags(FlowClusterTags &flow_cluster_tags) {
  cluster::QueryFlowTagsRequest request;
  cluster::QueryFlowTagsResponse response;
  request.set_cluster_name(flow_cluster_tags.cluster_name);
  GE_CHK_STATUS_RET_NOLOG(flow_cluster_service_->QueryFlowTags(request, response));
  GE_CHK_BOOL_RET_SPECIAL_STATUS(response.error_code() == cluster::kClusterWaiting,
                                 FAILED,
                                 "The chief is waiting for the registration of all members, message = %s",
                                 response.error_message().c_str());
  can_retry_ = response.error_code() == cluster::kClusterSuccess;
  GE_CHK_BOOL_RET_STATUS(response.error_code() == cluster::kClusterSuccess,
                         FAILED,
                         "[Cluster][Rpc] gRPC error code =%d, error message=%s.",
                         response.error_code(),
                         response.error_message().c_str());
  flow_cluster_tags = FlowClusterProtoUtils::FlowClusterTagsFromProto(response.flow_cluster_tags());
  return SUCCESS;
}

Status FlowClusterWorker::SyncFlowTagsEnd(const std::string &cluster_name) {
  FlowClusterTags flow_cluster_tags;
  flow_cluster_tags.cluster_name = cluster_name;
  cluster::SyncFlowTagsRequest request = FlowClusterProtoUtils::CreateSyncFlowTagsRequest(flow_cluster_tags);
  cluster::ClusterResponse response;

  GE_CHK_STATUS_RET_NOLOG(flow_cluster_service_->SyncFlowTagsEnd(request, response));
  GE_CHK_BOOL_RET_STATUS(response.error_code() == cluster::kClusterSuccess,
                         FAILED,
                         "[Cluster][Rpc] gRPC error code =%d, error message=%s.",
                         response.error_code(),
                         response.error_message().c_str());
  return SUCCESS;
}

void FlowClusterWorker::DisableRetry() {
  can_retry_ = false;
}

std::unique_ptr<FlowClusterWorker> FlowClusterWorkerFactory::Create(const ClusterMemberInfo &member_info) {
  if (member_info.member_type == ClusterMemberType::kChief) {
    GELOGI("Create FlowClusterChiefWorker, server addr = %s", member_info.chief_addr.c_str());
    return FlowClusterChiefWorker::Create(member_info);
  } else {
    GELOGI("Create FlowClusterMemberWorker, server addr = %s", member_info.chief_addr.c_str());
    return FlowClusterMemberWorker::Create(member_info.chief_addr);
  }
}
}  // namespace ge

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_SERVICE_IMPL_H_
#define AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_SERVICE_IMPL_H_

#include <atomic>
#include <condition_variable>
#include <mutex>
#include "deploy/hcom/cluster/cluster_data.h"
#include "deploy/flowrm/cluster/flow_cluster_info.h"
#include "external/ge/ge_error_codes.h"
#include "proto/cluster.pb.h"

namespace ge {
class FlowClusterServiceImpl {
 public:
  static void SyncFlowTagsStart(const std::string &peer_uri,
                                const cluster::SyncFlowTagsRequest *request,
                                cluster::ClusterResponse *response);
  static void QueryFlowTags(const std::string &peer_uri,
                            const cluster::QueryFlowTagsRequest *request,
                            cluster::QueryFlowTagsResponse *response);
  static void SyncFlowTagsEnd(const std::string &peer_uri,
                              const cluster::SyncFlowTagsRequest *request,
                              cluster::ClusterResponse *response);
};

class FlowClusterChiefState {
 public:
  static FlowClusterChiefState &GetInstance() {
    static FlowClusterChiefState instance;
    return instance;
  }

  void Init(const ClusterMemberInfo &member_info);
  void Reset();

  Status GetClusterTags(const std::string &cluster_name, const FlowClusterTags *&flow_cluster_tags);

  uint64_t NumMembers() const;

  Status Register(FlowClusterTags flow_cluster_tags);
  uint64_t NumRegistered() const;
  bool IsAllMemberRegistered() const;

  Status MemberFinished(const std::string &cluster_name);
  bool IsAllMemberFinished() const;

  Status GetResolveStatus() const;

 private:
  Status EnsureAllocated();
  Status ResolveFlowTags();
  Status IndexFlowEndpoints(std::map<std::string, FlowTagInfo *> &tag_name_to_flow_send,
                            std::map<std::string, FlowTagInfo *> &tag_name_to_flow_recv);
  uint32_t GetOrGenTagId(const std::string &tag_name, std::map<std::string, uint32_t> &tag_name_to_tag_id);

  std::mutex mutex_;
  std::condition_variable init_cv_;
  ClusterMemberInfo member_info_;
  std::atomic<uint64_t> num_registered{0U};
  std::atomic<uint64_t> num_finished{0U};
  bool allocated_ = false;
  bool initialized_ = false;
  std::atomic<Status> resolve_status_{SUCCESS};
  uint32_t tag_id_gen_ = 0;
  std::map<std::string, FlowClusterTags> cluster_name_to_flow_cluster_tags_;
};
}

#endif  // AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_SERVICE_IMPL_H_

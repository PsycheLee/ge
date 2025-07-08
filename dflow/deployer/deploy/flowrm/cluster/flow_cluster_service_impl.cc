/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/flowrm/cluster/flow_cluster_service_impl.h"
#include <sstream>
#include <vector>
#include "framework/common/debug/ge_log.h"
#include "deploy/hcom/cluster/cluster_data.h"
#include "deploy/flowrm/cluster/flow_cluster_proto_utils.h"

namespace ge {
void FlowClusterServiceImpl::SyncFlowTagsStart(const std::string &peer_uri,
                                               const cluster::SyncFlowTagsRequest *request,
                                               cluster::ClusterResponse *response) {
  auto &cluster_data = FlowClusterChiefState::GetInstance();
  auto flow_cluster_tags = FlowClusterProtoUtils::FlowClusterTagsFromProto(request->flow_cluster_tags());
  const auto &cluster_name = request->flow_cluster_tags().cluster_name();
  const auto ret = cluster_data.Register(std::move(flow_cluster_tags));
  if (ret != SUCCESS) {
    GELOGE(ret, "[Source: %s] [Cluster: %s] Register cluster failed, request = %s",
           peer_uri.c_str(),
           cluster_name.c_str(),
           request->flow_cluster_tags().DebugString().c_str());
    response->set_error_code(cluster::kClusterFailed);
    response->set_error_message("Failed to register flow tag, ret = " + std::to_string(ret));
    return;
  }

  response->set_error_code(cluster::kClusterSuccess);
  GEEVENT("[Source: %s] [Cluster: %s] flow tags registered, num_registered = %lu, flow_tags = %s",
          peer_uri.c_str(),
          cluster_name.c_str(),
          cluster_data.NumRegistered(),
          request->flow_cluster_tags().DebugString().c_str());
}

void FlowClusterServiceImpl::QueryFlowTags(const std::string &peer_uri,
                                           const cluster::QueryFlowTagsRequest *request,
                                           cluster::QueryFlowTagsResponse *response) {
  const auto &cluster_name = request->cluster_name();
  auto &cluster_data = FlowClusterChiefState::GetInstance();
  if (!cluster_data.IsAllMemberRegistered()) {
    response->set_error_code(cluster::kClusterWaiting);
    std::stringstream reply;
    reply << "Chief is waiting, current/total: ";
    reply << cluster_data.NumRegistered() << "/" << cluster_data.NumMembers();
    response->set_error_message(reply.str());
    GEEVENT("[Source: %s] [Cluster: %s] response = %s",
            peer_uri.c_str(),
            cluster_name.c_str(),
            response->DebugString().c_str());
    return;
  }

  // now that all is registered
  const FlowClusterTags *cluster_tags = nullptr;
  const auto ret = cluster_data.GetClusterTags(request->cluster_name(), cluster_tags);
  if (ret != SUCCESS) {
    response->set_error_code(cluster::kClusterFailed);
    response->set_error_message("Query failed, ret = " + std::to_string(ret));
    GELOGE(FAILED,
           "[Source: %s] [Cluster: %s] Query failed",
           peer_uri.c_str(),
           request->cluster_name().c_str());
    return;
  }

  *response->mutable_flow_cluster_tags() = FlowClusterProtoUtils::FlowClusterTagsToProto(*cluster_tags);
  response->set_error_code(cluster::kClusterSuccess);
  GEEVENT("[Source: %s] [Cluster: %s] Query succeeded, response = %s",
          peer_uri.c_str(),
          cluster_name.c_str(),
          response->DebugString().c_str());
}

void FlowClusterServiceImpl::SyncFlowTagsEnd(const std::string &peer_uri,
                                             const cluster::SyncFlowTagsRequest *request,
                                             cluster::ClusterResponse *response) {
  const auto &cluster_name = request->flow_cluster_tags().cluster_name();
  if (FlowClusterChiefState::GetInstance().MemberFinished(cluster_name) != SUCCESS) {
    response->set_error_code(cluster::kClusterFailed);
    GELOGE(FAILED,
           "[Source: %s] [Cluster: %s] Failed to unregister",
           peer_uri.c_str(),
           cluster_name.c_str());
    return;
  }

  GEEVENT("[Source: %s] [Cluster: %s] sync finished", peer_uri.c_str(), cluster_name.c_str());
  response->set_error_code(cluster::kClusterSuccess);
}

void FlowClusterChiefState::Init(const ClusterMemberInfo &member_info) {
  std::lock_guard<std::mutex> lk(mutex_);
  member_info_ = member_info;
  num_registered = 0UL;
  num_finished = 1UL;
  tag_id_gen_ = 0U;
  cluster_name_to_flow_cluster_tags_.clear();
  initialized_ = true;
  allocated_ = false;
  resolve_status_ = SUCCESS;
  init_cv_.notify_all();
  GELOGI("reset FlowClusterChiefState");
}

void FlowClusterChiefState::Reset() {
  std::lock_guard<std::mutex> lk(mutex_);
  cluster_name_to_flow_cluster_tags_.clear();
  initialized_ = false;
  GELOGI("reset FlowClusterChiefState");
}

uint64_t FlowClusterChiefState::NumMembers() const {
  return member_info_.cluster_member_num;
}

Status FlowClusterChiefState::Register(FlowClusterTags flow_cluster_tags) {
  std::unique_lock<std::mutex> lk(mutex_);
  constexpr int32_t kTimeoutInSec = 10;
  const auto is_initialized =
      init_cv_.wait_for(lk, std::chrono::seconds(kTimeoutInSec), [this]() -> bool { return initialized_; });
  GE_CHK_BOOL_RET_STATUS(is_initialized, INTERNAL_ERROR, "Chief not initialized yet");
  tag_id_gen_ = std::max(tag_id_gen_, flow_cluster_tags.max_tag_id);
  const auto &cluster_name = flow_cluster_tags.cluster_name;
  GE_CHK_BOOL_RET_STATUS(cluster_name_to_flow_cluster_tags_.emplace(cluster_name, std::move(flow_cluster_tags)).second,
                         PARAM_INVALID, "duplicate cluster name: %s", cluster_name.c_str());
  ++num_registered;
  return SUCCESS;
}

uint64_t FlowClusterChiefState::NumRegistered() const {
  return num_registered.load(std::memory_order_relaxed);
}

bool FlowClusterChiefState::IsAllMemberRegistered() const {
  return (num_registered.load(std::memory_order_relaxed) == member_info_.cluster_member_num);
}

Status FlowClusterChiefState::MemberFinished(const std::string &cluster_name) {
  std::lock_guard<std::mutex> lk(mutex_);
  GE_CHK_BOOL_RET_STATUS(cluster_name_to_flow_cluster_tags_.erase(cluster_name) == 1U,
                         PARAM_INVALID,
                         "cluster [%s] not registered", cluster_name.c_str());
  ++num_finished;
  return SUCCESS;
}

bool FlowClusterChiefState::IsAllMemberFinished() const {
  return (num_finished.load(std::memory_order_relaxed) == member_info_.cluster_member_num) ||
      (resolve_status_ != SUCCESS);
}

Status FlowClusterChiefState::GetClusterTags(const std::string &cluster_name,
                                             const FlowClusterTags *&flow_cluster_tags) {
  std::lock_guard<std::mutex> lk(mutex_);
  GE_CHK_STATUS_RET_NOLOG(EnsureAllocated());
  const auto it = cluster_name_to_flow_cluster_tags_.find(cluster_name);
  GE_CHK_BOOL_RET_STATUS(it != cluster_name_to_flow_cluster_tags_.cend(),
                         PARAM_INVALID,
                         "cluster name not found. %s", cluster_name.c_str());
  flow_cluster_tags = &it->second;
  return SUCCESS;
}

Status FlowClusterChiefState::EnsureAllocated() {
  // already locked by GetClusterTags
  GE_CHK_STATUS_RET(resolve_status_, "Failed to resolve flow tags");
  if (!allocated_) {
    resolve_status_ = ResolveFlowTags();
    GE_CHK_STATUS_RET_NOLOG(resolve_status_);
    allocated_ = true;
  }
  return SUCCESS;
}

Status FlowClusterChiefState::ResolveFlowTags() {
  GELOGI("Start to allocate tag ids, init tag id = %u", tag_id_gen_);
  std::map<std::string, FlowTagInfo *> tag_name_to_flow_send;
  std::map<std::string, FlowTagInfo *> tag_name_to_flow_recv;
  GE_CHK_STATUS_RET_NOLOG(IndexFlowEndpoints(tag_name_to_flow_send, tag_name_to_flow_recv));
  // pair FlowSend and FlowRecv by tag name, and allocate tag id
  std::map<std::string, uint32_t> tag_name_to_tag_id;
  for (auto &name_and_flow_recv : tag_name_to_flow_recv) {
    auto &flow_recv = *name_and_flow_recv.second;
    const auto &tag_name = flow_recv.tag_name;
    const auto tag_id = GetOrGenTagId(tag_name, tag_name_to_tag_id);
    flow_recv.tag_id = tag_id;
    auto &paired_flow_send = tag_name_to_flow_send[tag_name];
    GE_CHK_BOOL_RET_STATUS(paired_flow_send != nullptr,
                           FAILED,
                           "FlowRecv is not matched by FlowSend, name = %s",
                           tag_name.c_str());
    auto &flow_send = *paired_flow_send;
    flow_send.tag_id = tag_id;
    flow_send.peer_rank_id = flow_recv.rank_id;
    flow_recv.peer_rank_id = flow_send.rank_id;
    GELOGI("tag_name = %s, tag_id = %u, [%u->%u]",
           flow_send.tag_name.c_str(), flow_send.tag_id,
           flow_send.rank_id, flow_send.peer_rank_id);
  }
  for (auto &name_and_flow_cluster_tags: cluster_name_to_flow_cluster_tags_) {
    name_and_flow_cluster_tags.second.max_tag_id = tag_id_gen_;
  }
  GELOGI("succeeded in allocating tag ids, final tag id = %u", tag_id_gen_);
  return SUCCESS;
}

Status FlowClusterChiefState::IndexFlowEndpoints(std::map<std::string, FlowTagInfo *> &tag_name_to_flow_send,
                                                 std::map<std::string, FlowTagInfo *> &tag_name_to_flow_recv) {
  std::set<std::string> flow_send_tag_names;  // for checking
  for (auto &name_and_flow_cluster_tags : cluster_name_to_flow_cluster_tags_) {
    auto &flow_cluster_tags = name_and_flow_cluster_tags.second;
    for (auto &flow_send : flow_cluster_tags.flow_sends) {
      const auto &tag_name = flow_send.tag_name;
      tag_name_to_flow_send[tag_name] = &flow_send;
      flow_send_tag_names.emplace(tag_name);
    }
  }
  for (auto &name_and_flow_cluster_tags : cluster_name_to_flow_cluster_tags_) {
    auto &flow_cluster_tags = name_and_flow_cluster_tags.second;
    for (auto &flow_recv : flow_cluster_tags.flow_recvs) {
      GE_CHK_BOOL_RET_STATUS(tag_name_to_flow_recv.emplace(flow_recv.tag_name, &flow_recv).second,
                             PARAM_INVALID, "Duplicated flow recv tag name: %s", flow_recv.tag_name.c_str());
      flow_send_tag_names.erase(flow_recv.tag_name);
    }
  }
  GE_CHK_BOOL_RET_STATUS(flow_send_tag_names.empty(),
                         FAILED,
                         "NOT all FlowSend were matched, unmatched = %s",
                         ToString(std::vector<std::string>(flow_send_tag_names.cbegin(),
                                                           flow_send_tag_names.cend())).c_str());
  return SUCCESS;
}

uint32_t FlowClusterChiefState::GetOrGenTagId(const std::string &tag_name,
                                              std::map<std::string, uint32_t> &tag_name_to_tag_id) {
  auto &tag_id = tag_name_to_tag_id[tag_name];
  if (tag_id == 0U) {
    tag_id = tag_id_gen_++;
    GELOGD("Tag name = %s, tag_id = %u", tag_name.c_str(), tag_id);
  }
  return tag_id;
}

Status FlowClusterChiefState::GetResolveStatus() const {
  return resolve_status_.load(std::memory_order_relaxed);
}

}  // namespace ge

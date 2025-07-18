/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "link_entity_manager.h"
#include "graph/def_types.h"
#include "llm_datadist/llm_error_codes.h"
#include "common/util/mem_utils.h"
#include "common/plugin/ge_util.h"

namespace llm {
ge::Status LinkEntityManager::CreateEntity(const LinkEntityInfo &entity_info, LinkEntityPtr &entity_ptr) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto &it = entity_map_.find(entity_info.peer_cluster_id);
    GE_CHK_BOOL_RET_STATUS(it == entity_map_.cend(), ge::LLM_ALREADY_LINK,
                           "Link already exists, peer cluster id:%lu", entity_info.peer_cluster_id);
  }
  LinkEntityPtr entity = ge::MakeShared<LinkEntity>(entity_info);
  GE_CHECK_NOTNULL(entity);
  GE_CHK_STATUS_RET(entity->Initialize());
  std::lock_guard<std::mutex> lock(mutex_);
  (void)entity_map_.emplace(entity_info.peer_cluster_id, entity);
  entity_ptr = entity;
  GELOGI("Create entity success, peer cluster id = %lu", entity_info.peer_cluster_id);
  return ge::SUCCESS;
}

ge::Status LinkEntityManager::DestroyEntity(uint64_t peer_cluster_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto ret = ge::SUCCESS;
  const auto &it = entity_map_.find(peer_cluster_id);
  if (it != entity_map_.cend()) {
    auto entity_ret = it->second->Finalize();
    ret = entity_ret != ge::SUCCESS ? entity_ret : ret;
    entity_map_.erase(it);
    GELOGI("Destroy entity end, peer cluster id = %lu", peer_cluster_id);
  }
  return ret;
}

ge::Status LinkEntityManager::RemapRegisteredMemory(const std::vector<LLMMemInfo> &mem_infos) {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<HcclComm> comms;
  for (const auto &it : entity_map_) {
    comms.emplace_back(it.second->GetEntityInfo().comm);
  }
  GE_CHK_BOOL_RET_STATUS(!comms.empty(), ge::LLM_NOT_YET_LINK, "No comm link yet");
  std::vector<HcclMem> hccl_mems;
  for (const auto &mem_info : mem_infos) {
    HcclMem hccl_mem = {};
    hccl_mem.type = static_cast<HcclMemType>(mem_info.mem_type);
    hccl_mem.addr = ge::ValueToPtr(mem_info.addr);
    hccl_mem.size = mem_info.size;
    hccl_mems.emplace_back(hccl_mem);
  }
  const auto start = std::chrono::steady_clock::now();
  auto ret = HcclAdapter::GetInstance().HcclRemapRegisteredMemory(&comms[0], &hccl_mems[0],
      comms.size(), hccl_mems.size());
  GE_CHK_BOOL_RET_STATUS(ret == HCCL_SUCCESS, ge::FAILED,
                         "Failed to invoke HcclRemapRegisteredMemory, ret = %d",
                         static_cast<int32_t>(ret));
  const auto end = std::chrono::steady_clock::now();
  const auto cost = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
  GELOGI("RemapRegisteredMemory success, mem info size = %zu, cost = %ld us.", mem_infos.size(), cost);
  return ge::SUCCESS;
}

EntityPtr LinkEntityManager::GetEntityByRemoteClusterId(const uint64_t remote_cluster_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto &it = entity_map_.find(remote_cluster_id);
  if (it != entity_map_.cend()) {
    return it->second;
  }
  return nullptr;
}

ge::Status LinkEntityManager::Initialize() const {
  return ge::SUCCESS;
}

void LinkEntityManager::Finalize() {
  GEEVENT("LinkEntityManager finalize start");
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto &it : entity_map_) {
    (void) it.second->Finalize();
  }
  entity_map_.clear();
}

size_t LinkEntityManager::GetEntitySize() {
  std::lock_guard<std::mutex> lock(mutex_);
  return entity_map_.size();
}

void LinkEntityManager::Dump() {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto &entity_pair : entity_map_) {
    entity_pair.second->Dump();
  }
}
}  // namespace llm

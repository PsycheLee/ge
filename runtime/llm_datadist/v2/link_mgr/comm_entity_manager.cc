/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "comm_entity_manager.h"
#include "graph/def_types.h"
#include "llm_datadist/llm_error_codes.h"
#include "common/util/mem_utils.h"
#include "common/checker.h"
#include "common/plugin/ge_util.h"
#include "data_transfer/data_transfer_job.h"
#include "fsm/state_manager.h"
#include "base/common/compile_profiling/ge_call_wrapper.h"

namespace llm {
namespace {
constexpr size_t kHostBufferSize = 1UL * 1024 * 1024 * 1024;
constexpr size_t kAlignment = 4096U;
}  // namespace

ge::Status CommEntityManager::CreateEntity(uint64_t comm_id, uint64_t cluster_id, uint32_t rank_id,
                                           uint64_t local_cluster_id, uint32_t local_rank_id, HcclComm comm,
                                           EntityPtr &entity_ptr) {
  EntityPtr entity = ge::MakeShared<CommEntity>(comm_id, cluster_id, rank_id, local_cluster_id, local_rank_id, comm);
  GE_CHECK_NOTNULL(entity);
  entity->SetHostMemPool(host_mem_pool_.get());
  auto entity_id = entity_id_gen_.fetch_add(1UL, std::memory_order::memory_order_relaxed);
  mgr_high_priority_flag_.store(true);
  std::lock_guard<std::mutex> lock(mutex_);
  (void)entity_map_.emplace(entity_id, entity);
  mgr_high_priority_flag_.store(false);
  entity_ptr = entity;
  return ge::SUCCESS;
}

EntityPtr CommEntityManager::GetEntityByRemoteClusterId(const uint64_t remote_cluster_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto &entity_pair : entity_map_) {
    if ((entity_pair.second->GetCurState() != FsmState::FSM_DESTROYED_STATE) &&
        (entity_pair.second->GetClusterId() == remote_cluster_id)) {
      return entity_pair.second;
    }
  }
  return nullptr;
}

std::vector<EntityPtr> CommEntityManager::QueryEntityByCommId(uint64_t comm_id) {
  std::vector<EntityPtr> entities;
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto &entity_pair : entity_map_) {
    if (entity_pair.second->GetCommId() == comm_id) {
      entities.emplace_back(entity_pair.second);
    }
  }
  return entities;
}

void CommEntityManager::DeleteEntities() {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto it = entity_map_.begin(); it != entity_map_.end();) {
    if (it->second->GetCurState() == FsmState::FSM_DESTROYED_STATE) {
      it = entity_map_.erase(it);
      continue;
    }
    it++;
  }
}

void CommEntityManager::HandleAllEntities() {
  if (mgr_high_priority_flag_.load()) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto it = entity_map_.begin(); it != entity_map_.end();) {
    if ((it->second->GetCurState() == FsmState::FSM_INIT_STATE) ||
        (it->second->GetCurState() == FsmState::FSM_ERROR_STATE)) {
      it++;
      continue;
    }
    if (it->second->GetProcessMutex().try_lock()) {
      std::lock_guard<std::mutex> process_lock(it->second->GetProcessMutex(), std::adopt_lock);
      if (it->second->GetCurState() == FsmState::FSM_DESTROYED_STATE) {
        it = entity_map_.erase(it);
        continue;
      }
      GE_CHK_BOOL_EXEC(it->second->ProcessState() == ge::SUCCESS, it->second->MarkEntityError(),
                       "Failed to process state");
    }
    it++;
  }
}

void CommEntityManager::HandleCacheRequest() {
  SET_THREAD_NAME(pthread_self(), "ge_llm_fsm");
  GE_CHK_RT(rtCtxSetCurrent(rt_context_));
  while (running_) {
    HandleAllEntities();
  }
}

void CommEntityManager::SetCommMemManager(CommMemManager *comm_mem_manager) {
  comm_mem_manager_ = comm_mem_manager;
}

ge::Status CommEntityManager::Initialize(bool start_service) {
  if (!start_service) {
    GELOGI("No need to start FSM thread");
    return ge::SUCCESS;
  }
  GE_CHK_RT_RET(rtCtxGetCurrent(&rt_context_));
  cache_engine_thread_ = std::thread(&CommEntityManager::HandleCacheRequest, this);
  gert::ScalableConfig config{};
  config.page_mem_size_total_threshold = kHostBufferSize;
  host_mem_pool_ = ge::MakeUnique<LlmMemPool>(config);
  GE_CHECK_NOTNULL(host_mem_pool_);
  host_buffer_ = ge::MakeShared<ge::AlignedPtr>(kHostBufferSize, kAlignment);
  GE_CHECK_NOTNULL(host_buffer_);
  GE_CHK_STATUS_RET(host_mem_pool_->Initialize(host_buffer_->MutableGet(), kHostBufferSize),
                    "Failed to initialize host memory pool");
  GE_CHECK_NOTNULL(comm_mem_manager_);
  GE_CHK_STATUS_RET(comm_mem_manager_->RegisterCommMemAddr(host_buffer_->MutableGet(),
                                                           kHostBufferSize, HCCL_MEM_TYPE_HOST));
  return ge::SUCCESS;
}

void CommEntityManager::Finalize() {
  GEEVENT("CommEntityManager finalize start");
  running_ = false;
  if (cache_engine_thread_.joinable()) {
    cache_engine_thread_.join();
  }
  entity_map_.clear();
}

void CommEntityManager::Dump() const {
  for (auto &entity_pair : entity_map_) {
    entity_pair.second->Dump();
  }
}

}  // namespace llm

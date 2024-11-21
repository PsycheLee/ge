/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_LINK_MANAGER_H_
#define CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_LINK_MANAGER_H_

#include <vector>
#include <thread>
#include "llm_datadist/llm_error_codes.h"
#include "common/llm_inner_types.h"
#include "common/blocking_queue.h"
#include "comm_entity_manager.h"
#include "cache_manager.h"

namespace llm {
struct PrepareMemArg {
  uint64_t comm_id;
  HcclComm comm;
  std::map<uint64_t, uint32_t> cluster2rank;
};
struct CommStatus {
  HcclComm comm;
  std::atomic_bool unlink_flag;
  std::atomic_bool prepare_mem_flag;
  RegisterMemoryStatus status;
};
class CommLinkManager {
 public:
  explicit CommLinkManager(uint64_t cluster_id) : cluster_id_(cluster_id){};

  ge::Status Initialize(const int32_t device_id);

  ge::Status Link(std::string &cluster_name, const std::map<uint64_t, uint32_t> &cluster2rank, std::string &rank_table,
                  uint64_t &comm_id);

  ge::Status Unlink(uint64_t comm_id);

  ge::Status QueryRegisterMemStatus(uint64_t comm_id, RegisterMemoryStatus &status);

  void PrepareMemThread();

  void Finalize();

  void SetCommEntityManager(CommEntityManager *comm_entity_manager);

  void SetCacheManager(CacheManager *cache_manager);

 private:
  bool CheckUnlink(PrepareMemArg &req);
  ge::Status PrepareMem(PrepareMemArg &req);
  static ge::Status ExchangeMem(const EntityPtr &entity, PrepareMemArg &req, uint32_t remote_rank, uint64_t total_mem_num);
  ge::Status PrepareMemForRank(const EntityPtr &entity, PrepareMemArg &req, uint32_t remote_rank);
  ge::Status DestroyRes(HcclComm comm, std::vector<EntityPtr> &comm_entities) const;

  ge::BlockingQueue<PrepareMemArg> prepare_mem_queue_{};
  std::atomic_bool running_{true};
  std::thread prepare_mem_thread_;
  std::atomic_uint64_t comm_id_gen_{1UL};
  uint64_t cluster_id_;
  CommEntityManager *comm_entity_manager_{};
  CacheManager *cache_manager_{};
  std::map<uint64_t, CommStatus> comm_to_status_{};
  int32_t device_id_{-1};
  rtContext_t rt_context_{nullptr};
  std::mutex mutex_;
};
}  // namespace llm
#endif  // CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_LINK_MANAGER_H_

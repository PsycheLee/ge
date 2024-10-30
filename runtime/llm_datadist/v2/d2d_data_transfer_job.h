/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_RUNTIME_LLM_ENGINE_D2D_DATA_TRANSFER_JOB_H_
#define CANN_GRAPH_ENGINE_RUNTIME_LLM_ENGINE_D2D_DATA_TRANSFER_JOB_H_

#include <list>
#include <queue>
#include <list>
#include "common.h"
#include "v2/hccl_adapter.h"
#include "v2/comm_entity.h"
#include "v2/data_transfer_job.h"

namespace llm {
class D2DDataTransferJob : public DataTransferJob {
 public:
  ge::Status Initialize(const CacheEntry &cache_entry, CommEntity &comm_entity, uint64_t offset) override;
  ge::Status Process(bool &is_done) override;

 private:
  ge::Status GenerateCacheTask(const CacheEntry &cache_entry, const TransferCacheReq &transfer_cache_req,
                               const uint64_t offset);
  ge::Status SendBatchCache(const std::vector<HcclOneSideOpDesc> &desces) const;
  ge::Status GenerateSendTask(const CacheEntry &cache_entry, const uint64_t offset);
  ge::Status SendCache();
  ge::Status QueryEventStatus(rtEventStatus_t &status) const;
  CommEntity *comm_entity_;
  std::list<HcclOneSideOpDesc> send_tasks_;
  rtEvent_t event_;
  std::chrono::steady_clock::time_point timeout_point_;
};
}  // namespace llm
#endif  // CANN_GRAPH_ENGINE_RUNTIME_LLM_ENGINE_D2D_DATA_TRANSFER_JOB_H_

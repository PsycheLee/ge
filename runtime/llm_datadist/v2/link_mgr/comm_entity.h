/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_ENTITY_H_
#define CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_ENTITY_H_

#include <vector>
#include <list>

#include "acl/acl.h"

#include "llm_datadist/llm_error_codes.h"
#include "ge/ge_api_types.h"
#include "common/llm_inner_types.h"
#include "common/common.h"
#include "cache_mgr/cache_manager.h"
#include "hccl/hccl_adapter.h"
#include "cache_mgr/llm_mem_pool.h"
#include "statistic_manager.h"
#include "utils/cache_access_table.h"

namespace llm {
struct EntityInfo {
  void *local_req_flag_ptr;
  void *local_req_ptr;
  void *local_resp_flag_ptr;
  void *local_resp_ptr;

  uint8_t *send_buffer_req_flag_ptr;
  uint8_t *send_buffer_req_ptr;
  uint8_t *send_buffer_resp_flag_ptr;
  uint8_t *send_buffer_resp_ptr;

  uint8_t *send_dev_buffer_req_flag_ptr;
  uint8_t *send_dev_buffer_req_ptr;
  uint8_t *send_dev_buffer_resp_flag_ptr;
  uint8_t *send_dev_buffer_resp_ptr;

  void *remote_flag_ptr;
  void *remote_req_ptr;
  void *remote_resp_flag_ptr;
  void *remote_resp_ptr;
};

using FillRequestFunc = std::function<void(TransferCacheReq&, uint64_t &size)>;
using FillResponseFunc = std::function<void(ResponseInfo &, uint64_t &size)>;

class DataTransferJob;

class CommEntity {
 public:
  CommEntity(uint64_t comm_id, uint64_t cluster_id, uint32_t rank_id, uint64_t local_cluster_id, uint32_t local_rank_id,
             HcclComm comm);
  ge::Status Initialize(bool remote_cache_accessible, bool mem_register);
  virtual ~CommEntity();
  void ClearReqFlag() const;
  ge::Status SetInfo();
  bool CheckEntityInfo() const;
  ge::Status ProcessState();
  ge::Status ChangeState(FsmState next_state);
  int8_t *GetCacheInfoFlag() const;

  void *GetReq();
  void *GetResp();
  aclrtStream GetStream() const;
  void SetStream(aclrtStream stream);
  aclrtContext GetCurrentContext() const;
  void SetContext(aclrtContext context);
  uint64_t GetClusterId() const;
  uint64_t GetCommId() const;
  std::vector<HcclMemDesc> &GetMemDescs();
  std::vector<HcclMemDesc> &GetEnabledAccessMemDescs();
  std::vector<HcclMem> &GetRemoteMems();
  const EntityInfo &GetEntityInfo() const;
  void SetCacheManager(CacheManager *cache_manager);
  CacheManager *GetCacheManager() const;
  const std::string &GetDesc() const;
  FsmState GetCurState() const;
  void MarkEntityDestroyed();
  void MarkEntityError();
  void MarkEntityIdle();
  void SetHostMemPool(LlmMemPool *host_mem_pool);
  LlmMemPool *GetHostMemPool() const;
  ge::Status BatchPutAsync(std::vector<HcclOneSideOpDesc> &op_descs, aclrtStream stream = nullptr);
  ge::Status BatchGetAsync(std::vector<HcclOneSideOpDesc> &op_descs, aclrtStream stream = nullptr);
  SendStatisticInfo &GetSendStatisticInfo(aclrtStream stream = nullptr);
  RecvStatisticInfo &GetRecvStatisticInfo();
  void Dump() const;
  ge::Status SendRequest(const FillRequestFunc &fill_request_func, aclrtStream stream);
  ge::Status SendResponse(const FillResponseFunc &fill_response_func);
  ge::Status SendResponse(ge::Status status);
  ge::Status GetResponse(const ResponseInfo *&response_info,
                         const std::chrono::steady_clock::time_point *end_time_point = nullptr) const;
  const TransferCacheReq &GetRequest() const;
  const std::unique_ptr<DataTransferJob> &GetDataTransferJob() const;
  void SetDataTransferJob(std::unique_ptr<DataTransferJob> &&data_transfer_job);
  void SetTimeoutPoint(const std::chrono::steady_clock::time_point &timeout_point);
  const std::chrono::steady_clock::time_point &GetTimeoutPoint() const;
  void ClearResponseFlags();
  const pair<uint64_t, uint64_t> &GetCacheKeyToRemove() const;
  void SetCacheKeyToRemove(const pair<uint64_t, uint64_t> &cache_key_to_remove);
  std::mutex &GetPullMutex();
  std::mutex &GetProcessMutex();
  void *GetTransferBuffer() const;
  ge::Status SetRemoteAddresses();

  CacheAccessTable &GetCacheAccessTable();

 protected:
  CacheAccessTable cache_access_table_;
  HcclComm comm_;

 private:
  std::mutex process_mutex_;
  FsmState cur_state_ = FsmState::FSM_INIT_STATE;
  uint64_t comm_id_;
  uint64_t cluster_id_;  // remote cluster id
  uint32_t rank_id_;     // remote rank id
  uint64_t local_cluster_id_;
  uint32_t local_rank_id_;
  std::string desc_;
  aclrtStream stream_;
  aclrtContext rt_context_{nullptr};
  EntityInfo info_{};
  void *req_ = nullptr;
  void *transfer_buffer_ = nullptr;
  void *host_transfer_buffer_ = nullptr;
  void *resp_ = nullptr;
  std::vector<HcclMemDesc> mem_descs_{};
  std::vector<HcclMemDesc> enabled_access_mem_descs_{};
  std::vector<HcclMem> remote_mems_{};
  CacheManager *cache_manager_{};
  LlmMemPool *host_mem_pool_{};
  std::mutex info_mutex_;
  std::map<aclrtStream, SendStatisticInfo> send_statistic_infos_;
  RecvStatisticInfo recv_statistic_info_;
  std::unique_ptr<DataTransferJob> data_transfer_job_;
  std::chrono::steady_clock::time_point timeout_point_;
  std::pair<uint64_t, uint64_t> cache_key_to_remove_;
  bool is_exchanged_mem_{false};
  std::mutex pull_mutex_;
};

class BufferedSender {
 public:
  void Initialize(CommEntity &comm_entity, aclrtStream stream = nullptr, bool put_or_get = true);

  ge::Status Put(void *local_addr, void *remote_addr, size_t size, bool flush = false);

  ge::Status Flush();

 private:
  std::vector<HcclOneSideOpDesc> op_descs_;
  CommEntity *comm_entity_ = nullptr;
  aclrtStream stream_ = nullptr;
  bool put_or_get_ = true;
};
}  // namespace llm
#endif  // CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_ENTITY_H_

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "v2/comm_entity.h"
#include "graph/def_types.h"
#include "common/ge_common/debug/log.h"
#include "v2/fsm/state_manager.h"
#include "v2/data_transfer/data_transfer_job.h"
#include "cache_manager.h"
#include "v2/utils/sync_flag.h"
#include "common/plugin/ge_util.h"

namespace llm {
namespace {
constexpr uint64_t kDefaultMetaMemSize = 1024U * 1024U;
constexpr uint64_t kTransferBufferSize = 2U * kDefaultMetaMemSize;
constexpr uint64_t kMetaNum = 2U;
constexpr uint32_t kFlagSize = 8U;
constexpr size_t kAlignment = 4096U;
constexpr size_t kMaxOpDescNum = 64U;
constexpr size_t kMinRemoteMemSize = 3U;

ge::Status ConvertHcclErrorCode(HcclResult hccl_result) {
  return hccl_result == HCCL_E_PARA ? ge::LLM_PARAM_INVALID  : ge::FAILED;
}
}  // namespace

CommEntity::CommEntity(uint64_t comm_id, uint64_t cluster_id, uint32_t rank_id, uint64_t local_cluster_id,
                       uint32_t local_rank_id, HcclComm comm)
    : comm_(comm),
      comm_id_(comm_id),
      cluster_id_(cluster_id),
      rank_id_(rank_id),
      local_cluster_id_(local_cluster_id),
      local_rank_id_(local_rank_id),
      stream_(nullptr) {
  std::stringstream ss;
  ss << "local:" << local_cluster_id_ << "_" << local_rank_id_ << " ";
  ss << "remote:" << cluster_id_ << "_" << rank_id_;
  desc_ = ss.str();
}

ge::Status CommEntity::Initialize(bool remote_cache_accessible, bool mem_register) {
  GE_CHK_RT_RET(rtMallocHost(&req_, kMetaNum * kDefaultMetaMemSize, GE_MODULE_NAME_U16));
  GE_CHK_RT_RET(rtMallocHost(&resp_, kMetaNum * kDefaultMetaMemSize, GE_MODULE_NAME_U16));
  GE_CHK_STATUS_RET(cache_access_table_.Initialize(remote_cache_accessible, mem_register));
  if (!remote_cache_accessible) {
    GE_CHK_RT_RET(rtMalloc(&transfer_buffer_, kTransferBufferSize, RT_MEMORY_HBM, GE_MODULE_NAME_U16));
    GE_CHK_RT_RET(rtMallocHost(&host_transfer_buffer_, kTransferBufferSize, GE_MODULE_NAME_U16));
  }
  return ge::SUCCESS;
}

CommEntity::~CommEntity() {
  if (req_ != nullptr) {
    rtCtxSetCurrent(rt_context_);
    GE_CHK_RT(rtFreeHost(req_));
  }
  if (resp_ != nullptr) {
    GE_CHK_RT(rtFreeHost(resp_));
  }
  if (host_transfer_buffer_ != nullptr) {
    GE_CHK_RT(rtFreeHost(host_transfer_buffer_));
  }
  if (transfer_buffer_ != nullptr) {
    GE_CHK_RT(rtFree(transfer_buffer_));
  }
  Dump();
}

const std::string &CommEntity::GetDesc() const {
  return desc_;
}

void CommEntity::MarkEntityDestroyed() {
  cur_state_ = FsmState::FSM_DESTROYED_STATE;
}

void CommEntity::MarkEntityError() {
  cur_state_ = FsmState::FSM_ERROR_STATE;
}

void CommEntity::MarkEntityIdle() {
  cur_state_ = FsmState::FSM_IDLE_STATE;
  ClearReqFlag();
}

ge::Status CommEntity::ProcessState() {
  const auto state = StateManager::GetInstance().GetState(cur_state_);
  GE_CHK_BOOL_RET_STATUS(state != nullptr, ge::FAILED, "Failed to get state:%s, entity:%s",
                         StateManager::GetInstance().GetStateDesc(cur_state_).c_str(), desc_.c_str());
  return state->Process(*this);
}

ge::Status CommEntity::ChangeState(FsmState next_state) {
  cur_state_ = next_state;
  const auto state = StateManager::GetInstance().GetState(next_state);
  GE_CHK_BOOL_RET_STATUS(state != nullptr, ge::FAILED, "Failed to get state:%s, entity:%s",
                         StateManager::GetInstance().GetStateDesc(next_state).c_str(), desc_.c_str());
  return state->Preprocess(*this);
}

int8_t *CommEntity::GetCacheInfoFlag() const {
  return ge::PtrToPtr<void, int8_t>(info_.local_req_flag_ptr);
}

void CommEntity::ClearReqFlag() const {
  int8_t *ptr = ge::PtrToPtr<void, int8_t>(info_.local_req_flag_ptr);
  *ptr = 0;
}

ge::Status CommEntity::SetInfo() {
  auto transfer_func = [this](void *remote, void *local, size_t size, int32_t timeout) -> ge::Status {
    std::vector<HcclOneSideOpDesc> op_descs;
    op_descs.emplace_back(HcclOneSideOpDesc{local, remote, size, HCCL_DATA_TYPE_UINT8});
    GE_CHK_STATUS_RET(BatchGetAsync(op_descs, stream_));
    GE_CHK_RT_RET(rtStreamSynchronizeWithTimeout(stream_, timeout));
    return ge::SUCCESS;
  };

  auto remote_cache_accessible = (transfer_buffer_ == nullptr);
  GE_CHK_BOOL_RET_STATUS((!remote_mems_.empty()), ge::LLM_LINK_FAILED, "remote mem num is 0.");
  cache_access_table_.SetTransferFunc(transfer_func, remote_mems_[0U].addr);
  GE_CHK_STATUS_RET(GetCacheAccessTable().CheckRemoteFlag(remote_cache_accessible),
                    "Check remote flag failed, entity:%s", GetDesc().c_str());

  /**
   * receive area      send area
   * ----------------|-----------
   * flag content    |flag content
   */
  // receive area
  info_.local_req_flag_ptr = req_;
  info_.local_req_ptr = static_cast<uint8_t *>(req_) + kFlagSize;
  info_.local_resp_flag_ptr = resp_;
  info_.local_resp_ptr = static_cast<uint8_t *>(resp_) + kFlagSize;

  // send host area
  info_.send_buffer_req_flag_ptr = static_cast<uint8_t *>(host_transfer_buffer_);
  info_.send_buffer_req_ptr = info_.send_buffer_req_flag_ptr + kFlagSize;
  info_.send_buffer_resp_flag_ptr = static_cast<uint8_t *>(host_transfer_buffer_) + kDefaultMetaMemSize;
  info_.send_buffer_resp_ptr = info_.send_buffer_resp_flag_ptr + kFlagSize;

  // send device area
  info_.send_dev_buffer_req_flag_ptr = static_cast<uint8_t *>(transfer_buffer_);
  info_.send_dev_buffer_req_ptr = info_.send_dev_buffer_req_flag_ptr + kFlagSize;
  info_.send_dev_buffer_resp_flag_ptr = static_cast<uint8_t *>(transfer_buffer_) + kDefaultMetaMemSize;
  info_.send_dev_buffer_resp_ptr = info_.send_dev_buffer_resp_flag_ptr + kFlagSize;

  if (!remote_cache_accessible) {  // not remote_cache_accessible mode
    GE_CHK_STATUS_RET(SetRemoteAddresses());
  }
  is_exchanged_mem_ = true;
  return ge::SUCCESS;
}

ge::Status CommEntity::SetRemoteAddresses() {
  constexpr size_t kIndexRemoteReq = 1U;
  constexpr size_t kIndexRemoteResp = 2U;
  GE_CHK_BOOL_RET_STATUS(remote_mems_.size() >= kMinRemoteMemSize, ge::LLM_LINK_FAILED,
                         "remote mem num:%zu, expected min:%zu.", remote_mems_.size(), kMinRemoteMemSize);
  const auto expected_size = 2 * kDefaultMetaMemSize;
  GE_CHK_BOOL_RET_STATUS(
      (remote_mems_[kIndexRemoteReq].type == HcclMemType::HCCL_MEM_TYPE_HOST) &&
          (remote_mems_[kIndexRemoteReq].size == expected_size),
      ge::LLM_LINK_FAILED, "Remote mem type:%d, size:%llu is not valid.",
      remote_mems_[kIndexRemoteReq].type, remote_mems_[kIndexRemoteReq].size);
  GE_CHK_BOOL_RET_STATUS(
      (remote_mems_[kIndexRemoteResp].type == HcclMemType::HCCL_MEM_TYPE_HOST) &&
          (remote_mems_[kIndexRemoteResp].size == expected_size),
      ge::LLM_LINK_FAILED, "Remote mem type:%d, size:%llu is not valid.",
      remote_mems_[kIndexRemoteResp].type, remote_mems_[kIndexRemoteResp].size);

  // only need remote receive area
  // no need check index here.
  info_.remote_flag_ptr = remote_mems_[kIndexRemoteReq].addr;
  info_.remote_req_ptr = ge::ValueToPtr(ge::PtrToValue(info_.remote_flag_ptr) + kFlagSize);
  info_.remote_resp_flag_ptr = remote_mems_[kIndexRemoteResp].addr;
  info_.remote_resp_ptr = ge::ValueToPtr(ge::PtrToValue(info_.remote_resp_flag_ptr) + kFlagSize);
  return ge::SUCCESS;
}

bool CommEntity::CheckEntityInfo() const {
  return is_exchanged_mem_;
}

void *CommEntity::GetReq() {
  return req_;
}

void *CommEntity::GetResp() {
  return resp_;
}

rtStream_t CommEntity::GetStream() const {
  return stream_;
}

void CommEntity::SetStream(rtStream_t stream) {
  stream_ = stream;
}

std::vector<HcclMemDesc> &CommEntity::GetMemDescs() {
  return mem_descs_;
}

std::vector<HcclMemDesc> &CommEntity::GetEnabledAccessMemDescs() {
  return enabled_access_mem_descs_;
}

std::vector<HcclMem> &CommEntity::GetRemoteMems() {
  return remote_mems_;
}

uint64_t CommEntity::GetClusterId() const {
  return cluster_id_;
}

uint64_t CommEntity::GetCommId() const {
  return comm_id_;
}

const EntityInfo &CommEntity::GetEntityInfo() const {
  return info_;
}

void CommEntity::SetCacheManager(CacheManager *cache_manager) {
  cache_manager_ = cache_manager;
}

CacheManager *CommEntity::GetCacheManager() const {
  return cache_manager_;
}

FsmState CommEntity::GetCurState() const {
  return cur_state_;
}

rtContext_t CommEntity::GetCurrentContext() const {
  return rt_context_;
}

void CommEntity::SetContext(rtContext_t context) {
  rt_context_ = context;
}

void CommEntity::SetHostMemPool(LlmMemPool *host_mem_pool) {
  host_mem_pool_ = host_mem_pool;
}

LlmMemPool *CommEntity::GetHostMemPool() const {
  return host_mem_pool_;
}

ge::Status CommEntity::BatchPutAsync(std::vector<HcclOneSideOpDesc> &op_descs, rtStream_t stream) {
  auto stream_to_use = stream != nullptr ? stream : stream_;
  const auto start = std::chrono::steady_clock::now();
  auto ret = HcclAdapter::GetInstance().HcclBatchPut(comm_, rank_id_, op_descs.data(), op_descs.size(), stream_to_use);
  GE_CHK_BOOL_RET_STATUS(ret == HCCL_SUCCESS, ge::FAILED, "Failed to invoke HcclBatchPut, ret = %d",
                         static_cast<int32_t>(ret));
  const auto end = std::chrono::steady_clock::now();
  const auto cost = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
  GELOGI("HcclBatchPut success, num = %zu, cost = %ld us.", op_descs.size(), cost);
  auto &send_statistic_info = GetSendStatisticInfo(stream_to_use);
  StatisticManager::GetInstance().UpdateCost(
      cost, send_statistic_info.batch_put_times, send_statistic_info.batch_put_min_cost,
      send_statistic_info.batch_put_max_cost, send_statistic_info.batch_put_total_cost);
  send_statistic_info.send_total_num += op_descs.size();
  return ge::SUCCESS;
}

SendStatisticInfo &CommEntity::GetSendStatisticInfo(rtStream_t stream) {
  auto stream_to_use = stream != nullptr ? stream : stream_;
  std::lock_guard<std::mutex> lk(info_mutex_);
  const auto &iter = send_statistic_infos_.find(stream_to_use);
  if (iter != send_statistic_infos_.cend()) {
    return iter->second;
  }
  SendStatisticInfo send_statistic_info{};
  send_statistic_infos_.emplace(stream_to_use, send_statistic_info);
  return send_statistic_infos_[stream_to_use];
}

ge::Status CommEntity::BatchGetAsync(std::vector<HcclOneSideOpDesc> &op_descs, rtStream_t stream) {
  auto stream_to_use = stream != nullptr ? stream : stream_;
  const auto start = std::chrono::steady_clock::now();
  auto ret = HcclAdapter::GetInstance().HcclBatchGet(comm_, rank_id_, op_descs.data(), op_descs.size(), stream_to_use);
  GE_CHK_BOOL_RET_STATUS(ret == HCCL_SUCCESS,
                         ConvertHcclErrorCode(ret),
                         "Failed to invoke HcclBatchGet, hccl_result = %d",
                         static_cast<int32_t>(ret));
  const auto end = std::chrono::steady_clock::now();
  const auto cost = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
  GELOGI("HcclBatchGet success, num = %zu, cost = %ld us.", op_descs.size(), cost);;
  StatisticManager::UpdateCost(
      cost, recv_statistic_info_.batch_get_times, recv_statistic_info_.batch_get_min_cost,
      recv_statistic_info_.batch_get_max_cost, recv_statistic_info_.batch_get_total_cost);
  recv_statistic_info_.get_total_num += op_descs.size();
  return ge::SUCCESS;
}

RecvStatisticInfo &CommEntity::GetRecvStatisticInfo() {
  return recv_statistic_info_;
}

void CommEntity::Dump() const {
  for (const auto &send_statistic_info : send_statistic_infos_) {
    const uint64_t batch_put_avg_time =
        send_statistic_info.second.batch_put_times == 0U
            ? 0U
            : send_statistic_info.second.batch_put_total_cost / send_statistic_info.second.batch_put_times;
    const uint64_t event_record_avg_time =
        send_statistic_info.second.event_record_times == 0U
            ? 0U
            : send_statistic_info.second.event_record_total_cost / send_statistic_info.second.event_record_times;
    const uint64_t send_avg_time =
        send_statistic_info.second.send_times == 0U
            ? 0U
            : send_statistic_info.second.send_total_cost / send_statistic_info.second.send_times;
    GEEVENT(
        "Comm entity info:desc[%s], Send statistic info: batch put info[times:%lu, max:%lu us, min:%lu us, "
        "avg_cost:%lu us], "
        "send info [total num:%lu, send times:%lu, max:%lu us, min:%lu us, avg_cost:%lu us], "
        "event record info[times:%lu, avg_cost:%lu us], sync flag put times:%lu, req info put times:%lu. ",
        desc_.c_str(), send_statistic_info.second.batch_put_times, send_statistic_info.second.batch_put_max_cost,
        send_statistic_info.second.batch_put_min_cost, batch_put_avg_time, send_statistic_info.second.send_total_num,
        send_statistic_info.second.send_times, send_statistic_info.second.send_max_cost,
        send_statistic_info.second.send_min_cost, send_avg_time, send_statistic_info.second.event_record_times,
        event_record_avg_time, send_statistic_info.second.sync_flag_put_times,
        send_statistic_info.second.req_info_put_times);
  }

  const uint64_t batch_get_avg_time =
      recv_statistic_info_.batch_get_times == 0U
      ? 0U
      : recv_statistic_info_.batch_get_total_cost / recv_statistic_info_.batch_get_times;
  const uint64_t pull_avg_time =
      recv_statistic_info_.pull_times == 0U
      ? 0U
      : recv_statistic_info_.pull_total_cost / recv_statistic_info_.pull_times;
  GEEVENT("Comm entity info:desc[%s] Recv statistic info:req_info get time:%lu, sync_flag get time:%lu, "
          "HcclBatchGet [times:%lu, max:%lu us, min:%lu us, avg_cost:%lu us], "
          "get info [total num:%lu, get times:%lu, max:%lu us, min:%lu us, avg_cost:%lu us]", desc_.c_str(),
          recv_statistic_info_.req_info_get_times, recv_statistic_info_.sync_flag_get_times,
          recv_statistic_info_.batch_get_times, recv_statistic_info_.batch_get_max_cost,
          recv_statistic_info_.batch_get_min_cost, batch_get_avg_time,
          recv_statistic_info_.pull_times, recv_statistic_info_.get_total_num, recv_statistic_info_.pull_max_cost,
          recv_statistic_info_.pull_min_cost, pull_avg_time);
}

ge::Status CommEntity::SendRequest(const FillRequestFunc &fill_request_func, rtStream_t stream) {
  uint64_t req_size = 0U;
  auto &req_info = *ge::PtrToPtr<void, TransferCacheReq>(info_.send_buffer_req_ptr);
  fill_request_func(req_info, req_size);
  auto *local_sync_flag_ptr = ge::PtrToPtr<void, int8_t>(info_.send_buffer_req_flag_ptr);
  *local_sync_flag_ptr = 1;
  GE_CHK_RT_RET(rtMemcpyAsync(info_.send_dev_buffer_req_flag_ptr,
                              kDefaultMetaMemSize,
                              info_.send_buffer_req_flag_ptr,
                              kFlagSize + req_size,
                              RT_MEMCPY_HOST_TO_DEVICE,
                              stream));
  std::vector<HcclOneSideOpDesc> request_desc{
      HcclOneSideOpDesc{info_.send_dev_buffer_req_ptr, info_.remote_req_ptr, req_size, HCCL_DATA_TYPE_UINT8}};
  GE_CHK_STATUS_RET(BatchPutAsync(request_desc, stream), "put request to remote_cluster[%lu] failed", cluster_id_);
  std::vector<HcclOneSideOpDesc> flag_desc{
      HcclOneSideOpDesc{info_.send_dev_buffer_req_flag_ptr, info_.remote_flag_ptr, 1, HCCL_DATA_TYPE_UINT8}};
  GE_CHK_STATUS_RET(BatchPutAsync(flag_desc, stream), "put flag to remote_cluster[%lu] failed", cluster_id_);
  auto &send_statistic_info = GetSendStatisticInfo(stream);
  ++send_statistic_info.req_info_put_times;
  return ge::SUCCESS;
}

ge::Status CommEntity::SendResponse(ge::Status status) {
  return SendResponse([status](ResponseInfo &response_info, uint64_t &size) -> void {
    response_info.ret_code = static_cast<int32_t>(status);
    size = sizeof(ResponseInfo);
  });
}

ge::Status CommEntity::SendResponse(const FillResponseFunc &fill_response_func) {
  uint64_t resp_size = 0U;
  auto &resp_info = *ge::PtrToPtr<void, ResponseInfo>(info_.send_buffer_resp_ptr);
  fill_response_func(resp_info, resp_size);
  auto *local_sync_flag_ptr = ge::PtrToPtr<void, int8_t>(info_.send_buffer_resp_flag_ptr);
  *local_sync_flag_ptr = 1;
  GE_CHK_RT_RET(rtMemcpyAsync(info_.send_dev_buffer_resp_flag_ptr,
                              kDefaultMetaMemSize,
                              info_.send_buffer_resp_flag_ptr,
                              kFlagSize + resp_size,
                              RT_MEMCPY_HOST_TO_DEVICE,
                              stream_));
  std::vector<HcclOneSideOpDesc> response_desc{
      HcclOneSideOpDesc{info_.send_dev_buffer_resp_ptr, info_.remote_resp_ptr, resp_size, HCCL_DATA_TYPE_UINT8}};
  GE_CHK_STATUS_RET(BatchPutAsync(response_desc), "put response to remote_cluster[%lu] failed", cluster_id_);

  std::vector<HcclOneSideOpDesc> flag_desc{
      HcclOneSideOpDesc{info_.send_dev_buffer_resp_flag_ptr, info_.remote_resp_flag_ptr, 1, HCCL_DATA_TYPE_UINT8}};
  GE_CHK_STATUS_RET(BatchPutAsync(flag_desc), "put flag to remote_cluster[%lu] failed", cluster_id_);
  auto &send_statistic_info = GetSendStatisticInfo(stream_);
  send_statistic_info.sync_flag_put_times++;
  return ge::SUCCESS;
}

ge::Status CommEntity::GetResponse(const ResponseInfo *&response_info,
                                   const std::chrono::steady_clock::time_point *end_time_point) const {
  GE_CHK_BOOL_RET_STATUS(SyncFlag(info_.local_resp_flag_ptr).Wait(end_time_point) != 0, ge::LLM_TIMEOUT,
                         "wait resp flag timeout");
  GELOGI("response received");
  response_info = ge::PtrToPtr<void, ResponseInfo>(info_.local_resp_ptr);
  return ge::SUCCESS;
}

const TransferCacheReq &CommEntity::GetRequest() const {
  return *ge::PtrToPtr<void, TransferCacheReq>(info_.local_req_ptr);
}

const std::unique_ptr<DataTransferJob> &CommEntity::GetDataTransferJob() const {
  return data_transfer_job_;
}

void CommEntity::SetDataTransferJob(std::unique_ptr<DataTransferJob> &&data_transfer_job) {
  data_transfer_job_ = std::move(data_transfer_job);
}

void CommEntity::SetTimeoutPoint(const std::chrono::steady_clock::time_point &timeout_point) {
  timeout_point_ = timeout_point;
}

const std::chrono::steady_clock::time_point &CommEntity::GetTimeoutPoint() const {
  return timeout_point_;
}

void CommEntity::ClearResponseFlags() {
  *ge::PtrToPtr<void, int32_t>(info_.local_resp_flag_ptr) = 0;
}

const pair<uint64_t, uint64_t> &CommEntity::GetCacheKeyToRemove() const {
  return cache_key_to_remove_;
}

void CommEntity::SetCacheKeyToRemove(const pair<uint64_t, uint64_t> &cache_key_to_remove) {
  cache_key_to_remove_ = cache_key_to_remove;
}

std::mutex &CommEntity::GetPullMutex() {
  return pull_mutex_;
}

std::mutex &CommEntity::GetProcessMutex() {
  return process_mutex_;
}

void *CommEntity::GetTransferBuffer() const {
  return transfer_buffer_;
}

void BufferedSender::Initialize(CommEntity &comm_entity, rtStream_t stream, bool put_or_get) {
  comm_entity_ = &comm_entity;
  stream_ = stream;
  put_or_get_ = put_or_get;
  op_descs_.reserve(kMaxOpDescNum);
}

ge::Status BufferedSender::Put(void *local_addr, void *remote_addr, size_t size, bool flush) {
  HcclOneSideOpDesc desc{};
  desc.dataType = HCCL_DATA_TYPE_UINT8;
  desc.localAddr = local_addr;
  desc.remoteAddr = remote_addr;
  desc.count = size;
  op_descs_.emplace_back(desc);
  if (flush || (op_descs_.size() == op_descs_.capacity())) {
    return Flush();
  }
  return ge::SUCCESS;
}

ge::Status BufferedSender::Flush() {
  if (!op_descs_.empty()) {
    if (put_or_get_) {
      auto ret = comm_entity_->BatchPutAsync(op_descs_, stream_);
      GE_CHK_STATUS_RET(ret, "Failed to invoke HcclBatchPut");
      GELOGI("BatchPut success, buffer_num = %zu", op_descs_.size());
    } else {
      auto ret = comm_entity_->BatchGetAsync(op_descs_, stream_);
      GE_CHK_STATUS_RET(ret, "Failed to invoke HcclBatchGet");
      GELOGI("BatchGet success, buffer_num = %zu", op_descs_.size());
    }
    op_descs_.clear();
  }
  return ge::SUCCESS;
}

CacheAccessTable &CommEntity::GetCacheAccessTable() {
  return cache_access_table_;
}
}  // namespace llm

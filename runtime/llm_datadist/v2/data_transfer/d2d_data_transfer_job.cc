/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "utils/extern_math_util.h"
#include "llm_datadist/llm_error_codes.h"
#include "graph/def_types.h"
#include "common/checker.h"
#include "v2/cache_manager.h"
#include "v2/statistic_manager.h"
#include "v2/data_transfer/data_transfer_utils.h"
#include "v2/data_transfer/d2d_data_transfer_job.h"
#include "runtime/rt_error_codes.h"

namespace llm {
namespace {
constexpr uint32_t kMaxTaskNum = 1024U;
constexpr uint64_t kMaxBatchPutNum = 64U;

ge::Status GetSendTask(const CacheEntry &cache_entry, const TransferCacheReq &request, const uint64_t block_size,
                       const uint64_t offset, std::list<HcclOneSideOpDesc> &send_tasks) {
  const uint64_t remainder = cache_entry.tensor_size % block_size;
  const uint64_t num = cache_entry.tensor_size / block_size;
  const uint64_t batch_or_block_num = remainder == 0U ? num : num + 1;
  uint32_t dst_addr_count = request.dst_addr_count;
  const uint32_t buffer_info_count = request.buffer_info_count;
  const uint64_t src_layer_range_cache_num = static_cast<uint64_t>(request.src_tensor_indices_size);
  const size_t src_addr_num =
      (request.src_tensor_indices_size == 0U) ? cache_entry.cache_addrs.size() : src_layer_range_cache_num;
  GE_CHK_BOOL_RET_STATUS(src_addr_num == static_cast<size_t>(dst_addr_count), ge::LLM_PARAM_INVALID,
                         "src addr count:%zu, not match received dst_addr_count:%u", src_addr_num, dst_addr_count);
  for (size_t i = 0UL; i < src_addr_num; ++i) {
    for (uint32_t j = 0U; j < buffer_info_count; ++j) {
      HcclOneSideOpDesc hccl_one_side_op_desc;
      const auto src_buffer_info = request.transfer_infos[dst_addr_count + j].buffer_info;
      const uint64_t src_block_index = src_buffer_info.block_start_index;
      const auto dst_buffer_info = request.transfer_infos[dst_addr_count + buffer_info_count + j].buffer_info;
      const uint64_t dst_block_index = dst_buffer_info.block_start_index;
      GE_CHK_BOOL_RET_STATUS(src_block_index < batch_or_block_num, ge::LLM_PARAM_INVALID,
                             "req_id[%lu], model_id[%lu], block index[%lu] is out of range[0, %lu)", request.req_id,
                             request.model_id, src_block_index, batch_or_block_num);
      GE_CHK_BOOL_RET_STATUS(src_buffer_info.buffer_len == dst_buffer_info.buffer_len, ge::LLM_PARAM_INVALID,
                             "req_id[%lu], model_id[%lu], src buffer_len[%lu] not equal dst buffer_len[%lu]",
                             request.req_id, request.model_id, src_buffer_info.buffer_len, dst_buffer_info.buffer_len);
      // offet is used batch index cachekey, if send congiguous to contiguous, block_index is 0
      const size_t src_addr_index = i + static_cast<uint64_t>(request.src_tensor_start_index);
      hccl_one_side_op_desc.localAddr = ge::ValueToPtr(ge::PtrToValue(cache_entry.cache_addrs[src_addr_index].get()) +
                                                       offset + src_block_index * block_size);
      // if dst_addr is contiguous, offset is done in pull
      hccl_one_side_op_desc.remoteAddr =
          ge::ValueToPtr(ge::PtrToValue(request.transfer_infos[i].dst_addr) + dst_block_index * block_size);
      const uint64_t target_size = request.is_pull_block == 1U ? cache_entry.tensor_size : cache_entry.stride;
      GE_CHK_BOOL_RET_STATUS(src_buffer_info.buffer_len <= target_size, ge::LLM_PARAM_INVALID,
                             "req_id[%lu], model_id[%lu], tensor size (%lu) < required size (%lu)", request.req_id,
                             request.model_id, target_size, src_buffer_info.buffer_len);
      hccl_one_side_op_desc.count =
          (j == buffer_info_count - 1) && (remainder > 0) ? remainder : src_buffer_info.buffer_len;
      hccl_one_side_op_desc.dataType = HCCL_DATA_TYPE_INT8;
      send_tasks.push_back(std::move(hccl_one_side_op_desc));
    }
  }
  size_t total_num = 0UL;
  GE_ASSERT_TRUE(!ge::MulOverflow(src_addr_num, static_cast<size_t>(buffer_info_count), total_num));
  GE_CHK_BOOL_RET_STATUS(send_tasks.size() == total_num, ge::LLM_PARAM_INVALID,
                         "send task size:%zu, not match total num:%zu", send_tasks.size(), total_num);
  return ge::SUCCESS;
}

ge::Status ConvertRtError(rtError_t ret) {
  return ret == ACL_ERROR_RT_STREAM_SYNC_TIMEOUT ? ge::LLM_TIMEOUT : RT_ERROR_TO_GE_STATUS(ret);
}
}  // namespace

ge::Status D2DDataTransferJob::Initialize(const CacheEntry &cache_entry, CommEntity &comm_entity, uint64_t offset) {
  comm_entity_ = &comm_entity;
  GE_CHK_STATUS_RET(GenerateSendTask(cache_entry, offset), "comm_entity:%s generate send task failed",
                    comm_entity.GetDesc().c_str());
  timeout_point_ = std::chrono::steady_clock::now();
  return ge::SUCCESS;
}

ge::Status D2DDataTransferJob::Process(bool &is_done) {
  rtEventStatus_t status = RT_EVENT_INIT;
  while (status != RT_EVENT_RECORDED) {
    if (std::chrono::steady_clock::now() > comm_entity_->GetTimeoutPoint()) {
      GE_CHK_STATUS_RET(comm_entity_->SendResponse(ge::LLM_TIMEOUT));
      GELOGE(ge::LLM_TIMEOUT, "handle request timeout");
      return ge::LLM_TIMEOUT;
    }
    GE_CHK_STATUS_RET(DataTransferUtils::QueryEventStatus(event_, status), "comm_entity:%s query event status failed",
                      comm_entity_->GetDesc().c_str());
    GELOGI("QueryEventStatus ret=%d", status);
  }
  if (event_ != nullptr) {
    GE_ASSERT_RT_OK(rtEventDestroy(event_));
    event_ = nullptr;
  }
  if (send_tasks_.empty()) {
    GE_CHK_STATUS_RET(comm_entity_->SendResponse(ge::SUCCESS));
    is_done = true;
    const auto finished_time_point = std::chrono::steady_clock::now();
    const auto cost = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(finished_time_point - timeout_point_).count());
    auto &send_statistic_info = comm_entity_->GetSendStatisticInfo();
    StatisticManager::GetInstance().UpdateCost(cost, send_statistic_info.send_times, send_statistic_info.send_min_cost,
                                               send_statistic_info.send_max_cost, send_statistic_info.send_total_cost);
    GELOGI("comm_entity:%s send all task of request finished", comm_entity_->GetDesc().c_str());
    return ge::SUCCESS;
  }
  GE_CHK_STATUS_RET(DataTransferUtils::SendCache(comm_entity_->GetStream(), *comm_entity_, send_tasks_, event_),
                    "comm_entity:%s send cache failed", comm_entity_->GetDesc().c_str());
  return ge::SUCCESS;
}

ge::Status D2DDataTransferJob::GenerateCacheTask(const CacheEntry &cache_entry, const TransferCacheReq &request,
                                                 const uint64_t offset) {
  if (request.is_pull_block == 1U) {
    GE_CHK_BOOL_RET_STATUS(request.block_size != 0U, ge::LLM_PARAM_INVALID,
                           "req:%lu, model_id:%lu, block size(%lu) is invalid", request.req_id, request.model_id,
                           request.block_size);
  }
  uint64_t stride_or_block_size = (request.block_size != 0U) ? request.block_size : cache_entry.stride;
  const auto ret = GetSendTask(cache_entry, request, stride_or_block_size, offset, send_tasks_);
  GE_CHK_STATUS_RET(ret, "comm_entity:%s get send task failed", comm_entity_->GetDesc().c_str());
  return ge::SUCCESS;
}

ge::Status D2DDataTransferJob::GenerateSendTask(const CacheEntry &cache_entry, const uint64_t offset) {
  // 解析本地地址上发送过来的cache info
  const TransferCacheReq &request = comm_entity_->GetRequest();
  return GenerateCacheTask(cache_entry, request, offset);
}

ge::Status D2DDataTransferJob::PullCache() {
  const auto start = std::chrono::steady_clock::now();
  const auto stream = comm_entity_->GetStream();
  GE_DISMISSABLE_GUARD(stream, [stream]() -> void {
    GE_CHK_RT(rtStreamAbort(stream));
  });
  BufferedSender buffered_sender;
  buffered_sender.Initialize(*comm_entity_, stream, false);
  GELOGI("task num = %zu", send_tasks_.size());
  while (!send_tasks_.empty()) {
    auto op_desc = send_tasks_.front();
    send_tasks_.pop_front();
    // local, remote is reversed in get mode
    GE_CHK_STATUS_RET(buffered_sender.Put(op_desc.remoteAddr, op_desc.localAddr, op_desc.count));
  }
  GE_CHK_STATUS_RET(buffered_sender.Flush());
  const auto ret = rtStreamSynchronizeWithTimeout(stream, comm_entity_->GetRequest().timeout_in_ms);
  GE_CHK_BOOL_RET_STATUS(ret == RT_ERROR_NONE,
                         ConvertRtError(ret),
                         "Failed to sync stream, rt_ret = %d", ret);
  const auto end = std::chrono::steady_clock::now();
  const auto cost = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
  GELOGI("sync stream success, cost = %ld", cost);
  auto &recv_statistic_info = comm_entity_->GetRecvStatisticInfo();
  StatisticManager::UpdateCost(cost, recv_statistic_info.pull_times, recv_statistic_info.pull_min_cost,
                               recv_statistic_info.pull_max_cost, recv_statistic_info.pull_total_cost);
  GE_DISMISS_GUARD(stream);
  return ge::SUCCESS;
}
}  // namespace llm

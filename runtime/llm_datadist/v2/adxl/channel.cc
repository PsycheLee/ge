/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "channel.h"
#include <mutex>
#include <fcntl.h> 

namespace adxl {
namespace {
// hccl HcclCommInitClusterInfoMemConfig not support parallel call, so use mutex to protect it
std::mutex g_mutex_;
constexpr size_t kMaxOpDescNum = 64U;
constexpr int64_t kHeartbeatTimeoutInMillis = 120000;
constexpr char kHeartbeatMsg[] = "H";
}

int64_t Channel::timeout_in_millis_ = kHeartbeatTimeoutInMillis;

Status Channel::Initialize() {
  GELOGI("HcclCommInitClusterInfoMemConfig begin, comm_name=%s, local rank_id=%u, rank_table=%s",
         channel_info_.comm_config.hcclCommName, channel_info_.local_rank_id, channel_info_.rank_table.c_str());
  {
    std::lock_guard<std::mutex> lock(g_mutex_);
    ADXL_CHK_HCCL_RET(llm::HcclAdapter::GetInstance().HcclCommInitClusterInfoMemConfig(
        channel_info_.rank_table.c_str(),
        channel_info_.local_rank_id,
        &channel_info_.comm_config,
        &channel_info_.comm));
  }
  std::vector<void *> bind_handles;
  GE_DISMISSABLE_GUARD(fail_guard, ([this, &bind_handles]() {
    for (auto bind_handle : bind_handles) {
      (void) llm::HcclAdapter::GetInstance().HcclCommUnbindMem(channel_info_.comm, bind_handle);
    }
    (void) llm::HcclAdapter::GetInstance().HcclCommDestroy(channel_info_.comm);
  }));

  for (const auto &reg_handle_it : channel_info_.registered_mems) {
    auto reg_handle = reg_handle_it.first;
    ADXL_CHK_HCCL_RET(llm::HcclAdapter::GetInstance().HcclCommBindMem(channel_info_.comm, reg_handle));
    bind_handles.emplace_back(reg_handle);
  }

  const auto start = std::chrono::steady_clock::now();
  HcclPrepareConfig prepareConfig{};
  ADXL_CHK_HCCL_RET(llm::HcclAdapter::GetInstance().HcclCommPrepare(channel_info_.comm, &prepareConfig,
                                                                    channel_info_.timeout_sec));
  auto cost = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
  GELOGI("HcclCommPrepare success, cost=%ld ms.", cost);
  ADXL_CHK_ACL_RET(aclrtCreateStreamWithConfig(&stream_, 0, ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC));
  GE_DISMISS_GUARD(fail_guard);
  return SUCCESS;
}

std::string Channel::GetChannelId() const {
  return channel_info_.channel_id;
}

Status Channel::Finalize() {
  auto ret = SUCCESS;
  if (stream_ != nullptr) {
    auto rt_ret = aclrtStreamAbort(stream_);
    GELOGI("Call aclrtStreamAbort ret:%d.", ret);
    ret = rt_ret != ACL_ERROR_NONE ? FAILED : ret;
  }

  for (const auto &reg_handle_it : channel_info_.registered_mems) {
    auto reg_handle = reg_handle_it.first;
    auto hccl_ret = llm::HcclAdapter::GetInstance().HcclCommUnbindMem(channel_info_.comm, reg_handle);
    ret = hccl_ret != HcclResult::HCCL_SUCCESS ? FAILED : ret;
  }

  auto hccl_ret = llm::HcclAdapter::GetInstance().HcclCommDestroy(channel_info_.comm);
  ret = hccl_ret != HcclResult::HCCL_SUCCESS ? FAILED : ret;
  if (stream_ != nullptr) {
    auto rt_ret = aclrtDestroyStream(stream_);
    GELOGI("Call aclrtDestroyStream ret:%d.", ret);
    ret = rt_ret != ACL_ERROR_NONE ? FAILED : ret;
  }

  std::lock_guard<std::mutex> lock(mutex_);
  if (heartbeat_fd_ > 0) {
    close(heartbeat_fd_);
    heartbeat_fd_ = -1;
  }
  with_heartbeat_ = false;
  return ret;
}

Status Channel::TransferSync(TransferOp operation,
                             const std::vector<TransferOpDesc> &op_descs,
                             int32_t timeout_in_millis) {
  const auto start = std::chrono::steady_clock::now();
  auto trans_func = [this, operation](HcclOneSideOpDesc *descs, uint32_t desc_num) -> Status {
    HcclResult ret = HCCL_SUCCESS;
    if (operation == READ) {
      ret = llm::HcclAdapter::GetInstance().HcclBatchGet(channel_info_.comm, channel_info_.peer_rank_id,
                                                         descs, desc_num, stream_);
    } else {
      ret = llm::HcclAdapter::GetInstance().HcclBatchPut(channel_info_.comm, channel_info_.peer_rank_id,
                                                         descs, desc_num, stream_);
    }
    ADXL_CHK_BOOL_RET_STATUS(ret == HCCL_SUCCESS,
                             HcclError2AdxlStatus(ret),
                             "Failed to invoke %s, hccl_result = %d",
                             operation == READ ? "HcclBatchGet" : "HcclBatchPut", static_cast<int32_t>(ret));
    return SUCCESS;
  };
  BufferedTransfer transfer(trans_func);
  ADXL_CHK_STATUS_RET(transfer.Put(op_descs), "Failed to batch transfer");

  ADXL_CHK_ACL_RET(aclrtSynchronizeStreamWithTimeout(stream_, timeout_in_millis));
  const auto end = std::chrono::steady_clock::now();
  const auto cost = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
  GELOGI("%s success, num = %zu, cost = %ld us.",
         operation == READ ? "HcclBatchGet" : "HcclBatchPut", op_descs.size(), cost);
  return SUCCESS;
}

Status Channel::StartHeartbeat(int32_t fd) {
  std::lock_guard<std::mutex> lock(mutex_);

  int flags = fcntl(fd, F_GETFL, 0);
  ADXL_CHK_BOOL_RET_STATUS(flags != -1, FAILED, "Failed to get fd flags: %s", strerror(errno));
  ADXL_CHK_BOOL_RET_STATUS(fcntl(fd, F_SETFL, flags | O_NONBLOCK) != -1,
                           FAILED, "Failed to set fd to non-blocking: %s", strerror(errno));

  with_heartbeat_ = true;
  heartbeat_fd_ = fd;
  last_heartbeat_time_ = std::chrono::steady_clock::now();
  return SUCCESS;
}

void Channel::StopHeartbeat() {
  std::lock_guard<std::mutex> lock(mutex_);
  with_heartbeat_ = false;
}

void Channel::SendHeartbeat() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (with_heartbeat_ && heartbeat_fd_ >= 0) {
    ssize_t bytes_written = write(heartbeat_fd_, kHeartbeatMsg, strlen(kHeartbeatMsg));
    GELOGI("send heartbeat on fd:%d, ret:%zd, %s",
           heartbeat_fd_, bytes_written, bytes_written <= 0 ? strerror(errno) : "send success.");
  }
}

void Channel::SetHeartbeatTimeout(int64_t timeout_in_millis) {
  timeout_in_millis_ = timeout_in_millis;
}

bool Channel::CheckAlive() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (with_heartbeat_ && heartbeat_fd_ >= 0) {
    char buf[strlen(kHeartbeatMsg)] = {};
    while (true) {
      ssize_t bytes_read = read(heartbeat_fd_, buf, strlen(kHeartbeatMsg));
      GELOGI("recv heartbeat on fd:%d, ret:%zd, %s",
             heartbeat_fd_, bytes_read, bytes_read <= 0 ? strerror(errno) : "recv success.");
      if (bytes_read > 0) {
        last_heartbeat_time_ = std::chrono::steady_clock::now();
      } else {
        break;
      }
    }
    auto now = std::chrono::steady_clock::now();
    const auto cost = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_heartbeat_time_).count();
    if (cost >= timeout_in_millis_) {
      GELOGW("recv heartbeat timeout, cost:%ld s, channel_id:%s", cost, channel_info_.channel_id.c_str());
      return false;
    }
  }
  return true;
}

BufferedTransfer::BufferedTransfer(
    std::function<Status(HcclOneSideOpDesc *descs, uint32_t desc_num)> trans_func) : trans_func_(trans_func) {
  op_descs_.reserve(kMaxOpDescNum);
}

Status BufferedTransfer::Put(const std::vector<TransferOpDesc> &op_descs) {
  size_t index = 0U;
  for (const auto &desc : op_descs) {
    HcclOneSideOpDesc hccl_op_desc{};
    hccl_op_desc.localAddr = reinterpret_cast<void *>(desc.local_addr);
    hccl_op_desc.remoteAddr = reinterpret_cast<void *>(desc.remote_addr);
    hccl_op_desc.count = desc.len;
    hccl_op_desc.dataType = HCCL_DATA_TYPE_UINT8;
    op_descs_.emplace_back(hccl_op_desc);
    GELOGI("Batch transfer sync, index:%zu, local addr:%p, remote addr:%p, len:%zu.",
           index, desc.local_addr, desc.remote_addr, desc.len);
    if (op_descs_.size() == op_descs_.capacity()) {
      ADXL_CHK_STATUS_RET(Flush(), "Failed to batch transfer.");
    }
  }
  if (!op_descs_.empty()) {
    ADXL_CHK_STATUS_RET(Flush(), "Failed to batch transfer.");
  }
  return SUCCESS;
}

Status BufferedTransfer::Flush() {
  if (!op_descs_.empty()) {
    ADXL_CHK_STATUS_RET(trans_func_(op_descs_.data(), static_cast<uint32_t>(op_descs_.size())),
                      "Failed to batch transfer.");
    op_descs_.clear();
  }
  return SUCCESS;
}
}  // namespace adxl

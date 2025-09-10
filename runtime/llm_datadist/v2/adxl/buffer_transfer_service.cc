/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "buffer_transfer_service.h"
#include <chrono>
#include <thread>
#include <map>
#include <mutex>
#include <atomic>
#include "common/ge_common/scope_guard.h"
#include "common/def_types.h"

namespace adxl {
namespace {
constexpr int64_t kDefaultSleepTime = 1;
constexpr int32_t kMillisToMicros = 1000;
constexpr int32_t kTimeoutLoss = 50;
}  // namespace

Status BufferTransferService::Initialize() {
  reverse_transfer_type_.emplace(TransferType::kReadRH2H, TransferType::kWriteH2RH);
  reverse_transfer_type_.emplace(TransferType::kWriteD2RH, TransferType::kReadRD2H);
  reverse_transfer_type_.emplace(TransferType::kReadRH2D, TransferType::kWriteH2RD);
  ADXL_CHK_ACL_RET(aclrtGetCurrentContext(&rt_context_));
  ADXL_CHK_ACL_RET(aclrtGetDevice(&device_id_));
  ADXL_CHK_ACL_RET(aclrtCreateStreamWithConfig(&stream_, 0, ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC));
  ADXL_CHK_ACL_RET(aclrtCreateStreamWithConfig(&copy_stream_, 0, ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC));
  reverse_transfer_req_processor_ = std::thread([this]() { ProcessReverseTransferReq(); });
  buffer_req_processor_ = std::thread([this]() { ProcessBufferRequest(); });
  buffer_resp_processor_ = std::thread([this]() { ProcessBufferResp(); });
  buffer_copy_processor_ = std::thread([this]() { ProcessBufferCopy(); });
  ctrl_msg_processor_ = std::thread([this]() { ProcessCtrlMsg(); });
  while (true) {
    auto dev_buffer = npu_mem_pool_->Alloc(buffer_size_);
    if (dev_buffer == nullptr) {
      GELOGI("Allocated buff num:%zu.", buff_addr_idle_.size());
      break;
    }
    buff_addr_idle_.emplace(dev_buffer, true);
  }
  return SUCCESS;
}

void BufferTransferService::Finalize() {
  stop_signal_.store(true);
  reverse_transfer_req_cv_.notify_all();
  if (reverse_transfer_req_processor_.joinable()) {
    reverse_transfer_req_processor_.join();
  }
  buffer_req_cv_.notify_all();
  if (buffer_req_processor_.joinable()) {
    buffer_req_processor_.join();
  }
  buffer_resp_cv_.notify_all();
  if (buffer_resp_processor_.joinable()) {
    buffer_resp_processor_.join();
  }
  buffer_copy_cv_.notify_all();
  if (buffer_copy_processor_.joinable()) {
    buffer_copy_processor_.join();
  }
  ctrl_msg_cv_.notify_all();
  if (ctrl_msg_processor_.joinable()) {
    ctrl_msg_processor_.join();
  }
  for (auto &dev_buffer : buff_addr_idle_) {
    npu_mem_pool_->Free(dev_buffer.first);
  }
  if (stream_ != nullptr) {
    auto ret = aclrtDestroyStream(stream_);
    GELOGI("Call aclrtDestroyStream ret:%d.", ret);
  }
  if (copy_stream_ != nullptr) {
    auto ret = aclrtDestroyStream(copy_stream_);
    GELOGI("Call aclrtDestroyStream ret:%d.", ret);
  }
}

Status BufferTransferService::Transfer(const ChannelPtr &channel, TransferType type,
                                       const std::vector<TransferOpDesc> &op_descs, int32_t timeout_in_millis) {
  uint64_t timeout = timeout_in_millis * kMillisToMicros;
  const auto start = std::chrono::steady_clock::now();
  if (type == TransferType::kReadRH2H || type == TransferType::kWriteD2RH || type == TransferType::kReadRH2D) {
    auto req_id = next_req_id_.fetch_add(1);
    {
      std::lock_guard<std::mutex> lock(req_id_mutex_);
      req_id_finish_cnt_.emplace(req_id, 0);
    }
    GE_MAKE_GUARD(req_id_guard, ([this, &req_id]() {
                    std::lock_guard<std::mutex> lock(req_id_mutex_);
                    req_id_finish_cnt_.erase(req_id);
                    if (req_id_status_.find(req_id) != req_id_status_.end()) {
                      req_id_status_.erase(req_id);
                    }
                  }));
    uint64_t transfer_num = 1;
    ReverseTransferReq reverse_transfer_req{};
    reverse_transfer_req.req_id = req_id;
    reverse_transfer_req.transfer_type = reverse_transfer_type_[type];
    reverse_transfer_req.src_addrs.reserve(op_descs.size());
    reverse_transfer_req.dst_addrs.reserve(op_descs.size());
    reverse_transfer_req.lens.reserve(op_descs.size());
    for (const auto &op_desc : op_descs) {
      reverse_transfer_req.src_addrs.emplace_back(op_desc.remote_addr);
      reverse_transfer_req.dst_addrs.emplace_back(op_desc.local_addr);
      reverse_transfer_req.lens.emplace_back(op_desc.len);
    }
    uint64_t time_cost =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    ADXL_CHK_BOOL_RET_STATUS(time_cost < timeout, TIMEOUT, "Transfer timeout.");
    reverse_transfer_req.timeout = timeout - time_cost;
    auto func = [&reverse_transfer_req](int32_t fd) {
      return ControlMsgHandler::SendMsg(fd, ControlMsgType::kReverseTransferReq, reverse_transfer_req,
                                        reverse_transfer_req.timeout);
    };
    ADXL_CHK_STATUS_RET(channel->SendControlMsg(func), "Send req msg failed.");
    time_cost = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    ADXL_CHK_BOOL_RET_STATUS(time_cost < timeout, TIMEOUT, "Transfer timeout.");
    ADXL_CHK_STATUS_RET(CheckReqFinishStatus(timeout - time_cost, req_id, transfer_num), "Transfer failed.");
  } else {
    ADXL_CHK_STATUS_RET(TransferData(channel, op_descs, timeout, type), "Failed to transfer data.");
  }
  return SUCCESS;
}

Status BufferTransferService::TryGetetBuffer(void *&buffer_addr, uint64_t timeout) {
  auto start = std::chrono::steady_clock::now();
  while (true) {
    {
      std::lock_guard<std::mutex> lock(buff_idle_mutex_);
      for (auto &dev_buffer : buff_addr_idle_) {
        if (dev_buffer.second) {
          dev_buffer.second = false;
          buffer_addr = dev_buffer.first;
          return SUCCESS;
        }
      }
    }
    uint64_t time_cost =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    ADXL_CHK_BOOL_RET_STATUS(time_cost < timeout, TIMEOUT, "Get buffer addr timeout.");
  }
}

void BufferTransferService::ReleaseBuffer(void *buffer_addr) {
  std::lock_guard<std::mutex> buff_idle_lock(buff_idle_mutex_);
  if (buff_addr_idle_.find(buffer_addr) != buff_addr_idle_.end()) {
    buff_addr_idle_[buffer_addr] = true;
  }
}

Status BufferTransferService::TransferData(const ChannelPtr &channel, const std::vector<TransferOpDesc> &op_descs,
                                           uint64_t timeout, TransferType type) {
  const auto start = std::chrono::steady_clock::now();
  auto req_id = next_req_id_.fetch_add(1);
  {
    std::lock_guard<std::mutex> lock(req_id_mutex_);
    req_id_finish_cnt_.emplace(req_id, 0);
  }
  GE_MAKE_GUARD(req_id_guard, ([this, &req_id]() {
                  std::lock_guard<std::mutex> lock(req_id_mutex_);
                  req_id_finish_cnt_.erase(req_id);
                  if (req_id_status_.find(req_id) != req_id_status_.end()) {
                    req_id_status_.erase(req_id);
                  }
                }));
  uint64_t time_cost =
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
  ADXL_CHK_BOOL_RET_STATUS(time_cost < timeout, TIMEOUT, "Transfer timeout.");
  auto left_timeout = timeout - time_cost;
  uint64_t transfer_num = 0;
  auto ret = DoTransferTask(channel, op_descs, left_timeout, type, req_id, transfer_num);
  // H2H wait until timeout to clear task in server
  ADXL_CHK_BOOL_RET_STATUS((type != TransferType::kWriteH2RH && ret == SUCCESS) || (type == TransferType::kWriteH2RH),
                           ret, "Transfer failed.");
  time_cost = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
  ADXL_CHK_BOOL_RET_STATUS(time_cost < timeout, TIMEOUT, "Transfer timeout.");
  left_timeout = timeout - time_cost;
  ADXL_CHK_STATUS_RET(CheckReqFinishStatus(left_timeout, req_id, transfer_num), "Transfer failed.");
  GELOGI("Success to transfer with buffer type:%d, channel id:%s.", type, channel->GetChannelId().c_str());
  return SUCCESS;
}

Status BufferTransferService::DoTransferTask(const ChannelPtr &channel, const std::vector<TransferOpDesc> &op_descs,
                                             uint64_t timeout, TransferType type, uint64_t req_id,
                                             uint64_t &transfer_num) {
  const auto start = std::chrono::steady_clock::now();
  std::vector<TransferOpDesc> current_batch;
  size_t current_batch_size = 0;
  for (const auto &op_desc : op_descs) {
    uint64_t time_cost =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    ADXL_CHK_BOOL_RET_STATUS(time_cost < timeout, TIMEOUT, "Transfer timeout.");
    auto left_timeout = timeout - time_cost;
    if (op_desc.len >= buffer_size_) {
      ADXL_CHK_STATUS_RET(TransferLargeData(channel, op_desc, left_timeout, req_id, type, transfer_num),
                          "Transfer large data failed");
      continue;
    }
    // small data, add to batch until buffer is full
    if (current_batch_size + op_desc.len > buffer_size_) {
      ADXL_CHK_STATUS_RET(FlushBatch(channel, current_batch, left_timeout, req_id, type), "Flush batch failed.");
      current_batch.clear();
      current_batch_size = 0;
      transfer_num++;
    }
    current_batch.push_back(op_desc);
    current_batch_size += op_desc.len;
  }
  if (!current_batch.empty()) {
    uint64_t time_cost =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    ADXL_CHK_BOOL_RET_STATUS(time_cost < timeout, TIMEOUT, "Transfer timeout.");
    auto left_timeout = timeout - time_cost;
    ADXL_CHK_STATUS_RET(FlushBatch(channel, current_batch, left_timeout, req_id, type), "Flush batch failed.");
    transfer_num++;
  }
  return SUCCESS;
}

Status BufferTransferService::CheckReqFinishStatus(uint64_t timeout, uint64_t req_id, uint64_t transfer_num) {
  const auto start = std::chrono::steady_clock::now();
  GELOGI("Expect transfer num:%lu.", transfer_num);
  while (true) {
    {
      std::lock_guard<std::mutex> lock(req_id_mutex_);
      if (req_id_finish_cnt_[req_id] == transfer_num) {
        break;
      }
      if (req_id_status_.find(req_id) != req_id_status_.end()) {
        return req_id_status_[req_id];
      }
    }
    uint64_t time_cost =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    ADXL_CHK_BOOL_RET_STATUS(time_cost < timeout, TIMEOUT, "Transfer timeout.");
  }
  return SUCCESS;
}

Status BufferTransferService::FlushBatch(const ChannelPtr &channel, const std::vector<TransferOpDesc> &op_descs,
                                         uint64_t timeout, uint64_t req_id, TransferType type) {
  auto start = std::chrono::steady_clock::now();
  void *dev_buffer;
  ADXL_CHK_STATUS_RET(TryGetetBuffer(dev_buffer, timeout), "Failed to get buffer.");
  auto buffer_addr = llm::PtrToValue(dev_buffer);

  BufferReq buffer_req{};
  buffer_req.req_id = req_id;
  buffer_req.dst_addrs.reserve(op_descs.size());
  buffer_req.buffer_addrs.reserve(op_descs.size());
  buffer_req.buffer_lens.reserve(op_descs.size());
  buffer_req.transfer_type = type;
  if (type == TransferType::kReadRD2H) {
    std::vector<TransferOpDesc> transfer_op_descs;
    for (const auto &op_desc : op_descs) {
      transfer_op_descs.emplace_back(TransferOpDesc{buffer_addr, op_desc.remote_addr, op_desc.len});
      buffer_req.dst_addrs.emplace_back(op_desc.local_addr);
      buffer_req.buffer_addrs.emplace_back(buffer_addr);
      buffer_req.buffer_lens.emplace_back(op_desc.len);
      buffer_addr += op_desc.len;
    }
    uint64_t time_cost =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    ADXL_CHK_BOOL_RET_STATUS(time_cost < timeout, TIMEOUT, "Transfer timeout.");
    auto left_timeout = timeout - time_cost;
    ADXL_CHK_STATUS_RET(D2DTransfer(channel, TransferOp::READ, transfer_op_descs, left_timeout, start),
                        "D2D transfer failed.");
    buffer_req.timeout = left_timeout;
    ADXL_CHK_STATUS_RET(SendOrPushBufferReq(channel, buffer_req, timeout, start, type), "Send req failed.");
  } else {
    std::vector<uintptr_t> copy_src_addrs;
    copy_src_addrs.reserve(op_descs.size());
    for (const auto &op_desc : op_descs) {
      buffer_req.dst_addrs.emplace_back(op_desc.remote_addr);
      buffer_req.buffer_addrs.emplace_back(buffer_addr);
      buffer_req.buffer_lens.emplace_back(op_desc.len);
      copy_src_addrs.emplace_back(op_desc.local_addr);
      buffer_addr += op_desc.len;
    }
    ADXL_CHK_STATUS_RET(ProcessCopy(copy_src_addrs, buffer_req.buffer_addrs, buffer_req.buffer_lens,
                                    ACL_MEMCPY_HOST_TO_DEVICE, timeout));
    ADXL_CHK_STATUS_RET(SendOrPushBufferReq(channel, buffer_req, timeout, start, type), "Send req failed.");
  }
  return SUCCESS;
}

Status BufferTransferService::SendOrPushBufferReq(const ChannelPtr &channel, BufferReq &buffer_req, uint64_t timeout,
                                                  std::chrono::steady_clock::time_point start, TransferType type) {
  uint64_t time_cost =
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
  GELOGI("Time cost:%lu us.", time_cost);
  ADXL_CHK_BOOL_RET_STATUS(time_cost < timeout, TIMEOUT, "Transfer timeout.");
  buffer_req.timeout = timeout - time_cost;
  if (type == TransferType::kWriteH2RH) {
    auto func = [&buffer_req](int32_t fd) {
      return ControlMsgHandler::SendMsg(fd, ControlMsgType::kBufferReq, buffer_req, buffer_req.timeout);
    };
    ADXL_CHK_STATUS_RET(channel->SendControlMsg(func), "Send req msg failed.");
  } else if (type == TransferType::kWriteH2RD) {
    PushBufferReq(channel, buffer_req);
  } else if (type == TransferType::kReadRD2H) {
    PushCopyReq(channel, buffer_req);
  } else {
  }
  return SUCCESS;
}

Status BufferTransferService::TransferLargeData(const ChannelPtr &channel, const TransferOpDesc &op_desc,
                                                uint64_t timeout, uint64_t req_id, TransferType type,
                                                uint64_t &transfer_num) {
  auto start = std::chrono::steady_clock::now();
  auto left_size = op_desc.len;
  auto addr = op_desc.local_addr;
  auto remote_addr = op_desc.remote_addr;
  while (left_size > 0) {
    uint64_t time_cost =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    ADXL_CHK_BOOL_RET_STATUS(time_cost < timeout, TIMEOUT, "Transfer timeout.");
    auto left_timeout = timeout - time_cost;
    void *dev_buffer;
    ADXL_CHK_STATUS_RET(TryGetetBuffer(dev_buffer, left_timeout), "Failed to get buffer.");
    auto count = std::min(buffer_size_, left_size);
    BufferReq buffer_req{};
    buffer_req.req_id = req_id;
    auto dev_buffer_addr = llm::PtrToValue(dev_buffer);
    buffer_req.buffer_addrs = {dev_buffer_addr};
    buffer_req.buffer_lens = {count};
    buffer_req.dst_addrs = {remote_addr};
    buffer_req.transfer_type = type;

    if (type == TransferType::kReadRD2H) {
      std::vector<TransferOpDesc> op_descs({TransferOpDesc{dev_buffer_addr, remote_addr, count}});
      ADXL_CHK_STATUS_RET(D2DTransfer(channel, TransferOp::READ, op_descs, timeout, start), "D2D transfer failed.");
      buffer_req.dst_addrs = {addr};
      ADXL_CHK_STATUS_RET(SendOrPushBufferReq(channel, buffer_req, timeout, start, type), "Send req failed.");
    } else {
      ADXL_CHK_ACL_RET(aclrtMemcpy(dev_buffer, buffer_size_, llm::ValueToPtr(addr), count, ACL_MEMCPY_HOST_TO_DEVICE));
      ADXL_CHK_STATUS_RET(SendOrPushBufferReq(channel, buffer_req, timeout, start, type), "Send req failed.");
      GELOGI("End send buffer req control msg, req id:%u.", req_id);
    }
    transfer_num++;
    left_size -= buffer_size_;
    addr += buffer_size_;
    remote_addr += buffer_size_;
  }
  return SUCCESS;
}

void BufferTransferService::ProcessReverseTransferReq() {
  aclrtSetCurrentContext(rt_context_);
  std::unique_lock<std::mutex> lock(reverse_transfer_req_mutex_);
  while (!stop_signal_.load()) {
    reverse_transfer_req_cv_.wait(lock, [this] { return !reverse_transfer_req_queue_.empty() || stop_signal_.load(); });
    if (stop_signal_.load()) {
      break;
    }
    while (!reverse_transfer_req_queue_.empty()) {
      auto req = reverse_transfer_req_queue_.front();
      reverse_transfer_req_queue_.pop();
      auto reverse_transfer_req = req.second;
      HandleReverseTransferReq(req.first, reverse_transfer_req);
    }
  }
}

Status BufferTransferService::HandleReverseTransferReq(const ChannelPtr &channel,
                                                       const ReverseTransferReq &reverse_transfer_req) {
  auto start = std::chrono::steady_clock::now();
  std::vector<TransferOpDesc> op_descs;
  op_descs.reserve(reverse_transfer_req.src_addrs.size());
  for (size_t i = 0; i < reverse_transfer_req.src_addrs.size(); ++i) {
    op_descs.emplace_back(TransferOpDesc{reverse_transfer_req.src_addrs[i], reverse_transfer_req.dst_addrs[i],
                                         reverse_transfer_req.lens[i]});
  }
  auto ret = TransferData(channel, op_descs, reverse_transfer_req.timeout, reverse_transfer_req.transfer_type);
  BufferResp buffer_resp{};
  buffer_resp.req_id = reverse_transfer_req.req_id;
  buffer_resp.buffer_addr = 0;
  buffer_resp.status = ret;
  auto func = [&buffer_resp, &reverse_transfer_req, &start](int32_t fd) {
    uint64_t time_cost =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    ADXL_CHK_BOOL_RET_STATUS(time_cost < reverse_transfer_req.timeout, TIMEOUT, "Transfer timeout.");
    return ControlMsgHandler::SendMsg(fd, ControlMsgType::kBufferResp, buffer_resp,
                                      reverse_transfer_req.timeout - time_cost);
  };
  ADXL_CHK_STATUS_RET(channel->SendControlMsg(func), "Send resp msg failed.");
  GELOGI("Processed reverse transfer req for channel:%s, type:%d.", channel->GetChannelId().c_str(),
         reverse_transfer_req.transfer_type);
  return SUCCESS;
}

void BufferTransferService::ProcessBufferRequest() {
  aclrtSetCurrentContext(rt_context_);
  std::unique_lock<std::mutex> lock(buffer_req_mutex_);
  while (!stop_signal_.load()) {
    buffer_req_cv_.wait(lock, [this] { return !buffer_req_queue_.empty() || stop_signal_.load(); });
    if (stop_signal_.load()) {
      break;
    }
    while (!buffer_req_queue_.empty()) {
      auto req = buffer_req_queue_.front();
      buffer_req_queue_.pop();
      if (!CheckTimeout(req.second)) {
        HandleBufferReq(req.first, req.second);
      }
    }
  }
}

bool BufferTransferService::CheckTimeout(const BufferReq &req) {
  uint64_t time_cost =
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - req.recv_start_time)
          .count();
  return time_cost >= req.timeout;
}

Status BufferTransferService::HandleBufferReq(const ChannelPtr &channel, BufferReq &buffer_req) {
  GELOGI("Processing BufferReq for channel:%s, type:%d", channel->GetChannelId().c_str(), buffer_req.transfer_type);
  ADXL_CHK_BOOL_RET_SPECIAL_STATUS(buffer_req.buffer_addrs.size() == 0, SUCCESS, "Buffer req is empty.");
  const auto start = std::chrono::steady_clock::now();
  const auto timeout = buffer_req.timeout;
  std::vector<TransferOpDesc> op_descs;
  op_descs.reserve(buffer_req.buffer_addrs.size());
  TransferOp op = TransferOp::READ;
  if (buffer_req.transfer_type == TransferType::kWriteH2RH) {
    void *dev_buffer = nullptr;
    ADXL_CHK_STATUS_RET(TryGetetBuffer(dev_buffer, timeout));
    size_t total_buffer_len = 0;
    std::vector<uintptr_t> copy_buff_addrs;
    auto dev_buffer_addr = llm::PtrToValue(dev_buffer);
    copy_buff_addrs.reserve(buffer_req.buffer_addrs.size());
    for (size_t i = 0; i < buffer_req.buffer_addrs.size(); ++i) {
      copy_buff_addrs.emplace_back(dev_buffer_addr);
      dev_buffer_addr += buffer_req.buffer_lens[i];
      total_buffer_len += buffer_req.buffer_lens[i];
    }
    op_descs.emplace_back(TransferOpDesc{llm::PtrToValue(dev_buffer), buffer_req.buffer_addrs[0], total_buffer_len});
    // set client buffer addr to free
    buffer_req.resp_buffer_addr = buffer_req.buffer_addrs[0];
    // refresh buffer addrs for copy
    buffer_req.buffer_addrs = std::move(copy_buff_addrs);
  } else if (buffer_req.transfer_type == TransferType::kWriteH2RD) {
    op = TransferOp::WRITE;
    for (size_t i = 0; i < buffer_req.buffer_addrs.size(); ++i) {
      op_descs.emplace_back(
          TransferOpDesc{buffer_req.buffer_addrs[i], buffer_req.dst_addrs[i], buffer_req.buffer_lens[i]});
    }
  }
  uint64_t time_cost =
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
  ADXL_CHK_BOOL_RET_STATUS(time_cost < timeout, TIMEOUT, "Transfer timeout.");
  auto left_time = timeout - time_cost;
  ADXL_CHK_STATUS_RET(D2DTransfer(channel, op, op_descs, left_time, start), "D2D transfer failed.");

  if (buffer_req.transfer_type == TransferType::kWriteH2RH) {
    buffer_req.timeout = left_time;
    PushCopyReq(channel, buffer_req);
  } else if (buffer_req.transfer_type == TransferType::kWriteH2RD) {
    BufferResp buffer_resp;
    buffer_resp.req_id = buffer_req.req_id;
    buffer_resp.buffer_addr = buffer_req.buffer_addrs[0];
    buffer_resp.status = SUCCESS;
    HandleBufferResp(buffer_resp);
  } else {
  }
  return SUCCESS;
}

void BufferTransferService::ProcessBufferCopy() {
  aclrtSetCurrentContext(rt_context_);
  std::unique_lock<std::mutex> lock(buffer_copy_mutex_);
  while (!stop_signal_.load()) {
    buffer_copy_cv_.wait(lock, [this] { return !buffer_copy_queue_.empty() || stop_signal_.load(); });
    if (stop_signal_.load()) {
      break;
    }
    while (!buffer_copy_queue_.empty()) {
      auto req = buffer_copy_queue_.front();
      buffer_copy_queue_.pop();
      if (!CheckTimeout(req.second)) {
        HandleBufferCopy(req.first, req.second);
      }
    }
  }
}

Status BufferTransferService::HandleBufferCopy(const ChannelPtr &channel, BufferReq &buffer_req) {
  ADXL_CHK_BOOL_RET_SPECIAL_STATUS(buffer_req.buffer_addrs.size() == 0, SUCCESS, "Buffer req is empty.");
  auto start = std::chrono::steady_clock::now();
  GE_DISMISSABLE_GUARD(failed_guard,
                       ([this, &buffer_req]() { ReleaseBuffer(llm::ValueToPtr(buffer_req.buffer_addrs[0])); }));
  ADXL_CHK_STATUS_RET(ProcessCopy(buffer_req.buffer_addrs, buffer_req.dst_addrs, buffer_req.buffer_lens,
                                  ACL_MEMCPY_DEVICE_TO_HOST, buffer_req.timeout),
                      "Mem copy failed.");
  GELOGI("Copy time cost:%lu us",
         std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count());

  if (buffer_req.transfer_type == TransferType::kWriteH2RH) {
    {
      std::lock_guard<std::mutex> lock(buffer_ctrl_msg_mutex_);
      buffer_ctrl_msg_queue_.emplace(channel, buffer_req);
    }
    GE_DISMISS_GUARD(failed_guard);
    ctrl_msg_cv_.notify_one();
  } else if (buffer_req.transfer_type == TransferType::kReadRD2H) {
    BufferResp buffer_resp;
    buffer_resp.req_id = buffer_req.req_id;
    buffer_resp.buffer_addr = buffer_req.buffer_addrs[0];
    buffer_resp.status = SUCCESS;
    HandleBufferResp(buffer_resp);
  } else {
  }
  return SUCCESS;
}

Status BufferTransferService::ProcessCopy(const std::vector<uintptr_t> &src_addrs,
                                          const std::vector<uintptr_t> &dst_addrs, std::vector<size_t> &sizes,
                                          aclrtMemcpyKind kind, uint64_t timeout) {
  auto start = std::chrono::steady_clock::now();
  if (src_addrs.size() == 1U) {
    ADXL_CHK_ACL_RET(
        aclrtMemcpy(llm::ValueToPtr(dst_addrs[0]), sizes[0], llm::ValueToPtr(src_addrs[0]), sizes[0], kind));
  } else {
    std::vector<void *> void_dst_addrs(dst_addrs.size());
    std::vector<void *> void_src_addrs(dst_addrs.size());
    std::vector<rtMemcpyBatchAttr> attrs(dst_addrs.size());
    std::vector<size_t> attrsIds(dst_addrs.size());
    size_t idx = 0;
    for (size_t i = 0; i < dst_addrs.size(); i++) {
      auto loc = rtMemLocation{static_cast<uint32_t>(device_id_), rtMemLocationType::RT_MEMORY_LOC_DEVICE};
      auto another_loc = rtMemLocation{static_cast<uint32_t>(device_id_), rtMemLocationType::RT_MEMORY_LOC_HOST};
      if (kind == ACL_MEMCPY_DEVICE_TO_HOST) {
        attrs[i] = rtMemcpyBatchAttr{another_loc, loc, {}};
      } else {
        attrs[i] = rtMemcpyBatchAttr{loc, another_loc, {}};
      }
      attrsIds[i] = idx++;
      void_src_addrs[i] = llm::ValueToPtr(src_addrs[i]);
      void_dst_addrs[i] = llm::ValueToPtr(dst_addrs[i]);
    }
    size_t fail_idx;
    auto ret = rtsMemcpyBatch(void_dst_addrs.data(), void_src_addrs.data(), sizes.data(), dst_addrs.size(),
                              attrs.data(), attrsIds.data(), attrs.size(), &fail_idx);
    if (ret == ACL_ERROR_RT_FEATURE_NOT_SUPPORT) {
      // fallback
      for (size_t i = 0; i < src_addrs.size(); ++i) {
        ADXL_CHK_ACL_RET(aclrtMemcpyAsync(llm::ValueToPtr(dst_addrs[i]), sizes[i], llm::ValueToPtr(src_addrs[i]),
                                          sizes[i], kind, copy_stream_));
      }
      uint64_t time_cost =
          std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
      ADXL_CHK_BOOL_RET_STATUS(time_cost < timeout, TIMEOUT, "Transfer timeout.");
      auto left_timeout = timeout - time_cost;
      auto timeout_in_millis = left_timeout / kMillisToMicros;
      ADXL_CHK_BOOL_RET_STATUS(timeout_in_millis > 0, TIMEOUT, "Transfer timeout.");
      ADXL_CHK_ACL_RET(aclrtSynchronizeStreamWithTimeout(copy_stream_, timeout_in_millis));
      return SUCCESS;
    }
    return ret == RT_ERROR_NONE ? SUCCESS : FAILED;
  }
  return SUCCESS;
}

void BufferTransferService::ProcessCtrlMsg() {
  while (!stop_signal_.load()) {
    std::unique_lock<std::mutex> lock(buffer_ctrl_msg_mutex_);
    ctrl_msg_cv_.wait_for(lock, std::chrono::milliseconds(1),
                          [this] { return !buffer_ctrl_msg_queue_.empty() || stop_signal_.load(); });
    if (stop_signal_.load()) {
      break;
    }
    while (!buffer_ctrl_msg_queue_.empty()) {
      auto buffer_req = buffer_ctrl_msg_queue_.front();
      buffer_ctrl_msg_queue_.pop();
      HandleCtrlMsg(buffer_req.first, buffer_req.second);
    }
  }
}

Status BufferTransferService::HandleCtrlMsg(const ChannelPtr &channel, const BufferReq &buffer_req) {
  ADXL_CHK_BOOL_RET_SPECIAL_STATUS(buffer_req.buffer_addrs.size() == 0, SUCCESS, "Buffer req is empty.");
  auto start = std::chrono::steady_clock::now();
  // free local buffer
  ReleaseBuffer(llm::ValueToPtr(buffer_req.buffer_addrs[0]));
  BufferResp buffer_resp{};
  buffer_resp.req_id = buffer_req.req_id;
  buffer_resp.buffer_addr = buffer_req.resp_buffer_addr;
  buffer_resp.status = SUCCESS;
  auto func = [&buffer_resp, &buffer_req, &start](int32_t fd) {
    uint64_t time_cost =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    ADXL_CHK_BOOL_RET_STATUS(time_cost < buffer_req.timeout, TIMEOUT, "Transfer timeout.");
    return ControlMsgHandler::SendMsg(fd, ControlMsgType::kBufferResp, buffer_resp, buffer_req.timeout - time_cost);
  };
  ADXL_CHK_STATUS_RET(channel->SendControlMsg(func), "Send resp msg failed.");
  return SUCCESS;
}

void BufferTransferService::ProcessBufferResp() {
  aclrtSetCurrentContext(rt_context_);
  std::unique_lock<std::mutex> lock(buffer_resp_mutex_);
  while (!stop_signal_.load()) {
    buffer_resp_cv_.wait_for(lock, std::chrono::milliseconds(1),
                             [this] { return !buffer_resp_queue_.empty() || stop_signal_.load(); });
    if (stop_signal_.load()) {
      break;
    }
    while (!buffer_resp_queue_.empty()) {
      auto resp = buffer_resp_queue_.front();
      buffer_resp_queue_.pop();
      HandleBufferResp(resp);
    }
  }
}

Status BufferTransferService::HandleBufferResp(const BufferResp &buffer_resp) {
  std::lock_guard<std::mutex> req_id_lock(req_id_mutex_);
  if (req_id_finish_cnt_.find(buffer_resp.req_id) != req_id_finish_cnt_.end()) {
    if (buffer_resp.buffer_addr != 0) {
      ReleaseBuffer(llm::ValueToPtr(buffer_resp.buffer_addr));
    }
    if (buffer_resp.status == SUCCESS) {
      req_id_finish_cnt_[buffer_resp.req_id]++;
    } else {
      req_id_status_[buffer_resp.req_id] = buffer_resp.status;
    }
  }
  GELOGI("Recv resp, req id:%lu, status:%u.", buffer_resp.req_id, buffer_resp.status);
  return SUCCESS;
}

void BufferTransferService::PushReverseTransferReq(const ChannelPtr &channel, const ReverseTransferReq &transfer_req) {
  {
    std::lock_guard<std::mutex> lock(reverse_transfer_req_mutex_);
    reverse_transfer_req_queue_.emplace(channel, transfer_req);
  }
  reverse_transfer_req_cv_.notify_one();
}

void BufferTransferService::PushBufferReq(const ChannelPtr &channel, BufferReq &buffer_req) {
  {
    std::lock_guard<std::mutex> lock(buffer_req_mutex_);
    buffer_req.recv_start_time = std::chrono::steady_clock::now();
    buffer_req.timeout = buffer_req.timeout - kTimeoutLoss;
    buffer_req_queue_.emplace(channel, buffer_req);
  }
  buffer_req_cv_.notify_one();
}

void BufferTransferService::PushCopyReq(const ChannelPtr &channel, BufferReq &buffer_req) {
  {
    std::lock_guard<std::mutex> lock(buffer_copy_mutex_);
    buffer_req.recv_start_time = std::chrono::steady_clock::now();
    buffer_req.timeout = buffer_req.timeout - kTimeoutLoss;
    buffer_copy_queue_.emplace(channel, buffer_req);
  }
  buffer_copy_cv_.notify_one();
}

void BufferTransferService::PushBufferResp(const BufferResp &buffer_resp) {
  {
    std::lock_guard<std::mutex> lock(buffer_resp_mutex_);
    buffer_resp_queue_.emplace(buffer_resp);
  }
  buffer_resp_cv_.notify_one();
}

Status BufferTransferService::D2DTransfer(const ChannelPtr &channel, TransferOp transfer_op,
                                          std::vector<TransferOpDesc> &op_descs, uint64_t timeout,
                                          const std::chrono::steady_clock::time_point &start) {
  ADXL_CHK_STATUS_RET(channel->TransferAsync(transfer_op, op_descs, stream_), "transfer failed.");
  uint64_t time_cost =
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
  ADXL_CHK_BOOL_RET_STATUS(time_cost < timeout, TIMEOUT, "Transfer timeout.");
  auto left_timeout = timeout - time_cost;
  auto timeout_in_millis = left_timeout / kMillisToMicros;
  ADXL_CHK_BOOL_RET_STATUS(timeout_in_millis > 0, TIMEOUT, "Transfer timeout.");
  ADXL_CHK_ACL_RET(aclrtSynchronizeStreamWithTimeout(stream_, timeout_in_millis));
  GELOGI("D2D time cost:%lu us, data num:%zu.",
         std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count(),
         op_descs.size());
  return SUCCESS;
}
}  // namespace adxl
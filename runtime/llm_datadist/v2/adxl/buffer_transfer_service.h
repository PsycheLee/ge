/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_BUFFER_TRANSFER_SERVICE_H
#define CANN_GRAPH_ENGINE_BUFFER_TRANSFER_SERVICE_H

#include <future>
#include "adxl/adxl_types.h"
#include "common/llm_mem_pool.h"
#include "common/llm_thread_pool.h"
#include "channel.h"
#include "control_msg_handler.h"

namespace adxl {
class BufferTransferService {
 public:
  BufferTransferService(llm::LlmMemPool *llm_mem_pool, uint64_t buffer_size)
      : npu_mem_pool_(llm_mem_pool), buffer_size_(buffer_size) {}

  Status Transfer(const ChannelPtr &channel, TransferType type, const std::vector<TransferOpDesc> &op_descs,
                  int32_t timeout_in_millis);

  Status Initialize();

  void Finalize();

  void PushReverseTransferReq(const ChannelPtr &channel, const ReverseTransferReq &transfer_req);

  void PushBufferReq(const ChannelPtr &channel, BufferReq &buffer_req);

  void PushBufferResp(const BufferResp &buffer_resp);

 private:
  Status HandleReverseTransferReq(const ChannelPtr &channel, const ReverseTransferReq &reverse_transfer_req);

  Status TryGetetBuffer(void *&buffer_addr, uint64_t timeout);
  void ReleaseBuffer(void *buffer_addr);

  void ProcessBufferRequest();
  Status HandleBufferReq(const ChannelPtr &channel, BufferReq &buffer_req);

  void ProcessBufferResp();
  Status HandleBufferResp(const BufferResp &buffer_resp);

  void ProcessBufferCopy();
  Status HandleBufferCopy(const ChannelPtr &channel, BufferReq &buffer_req);

  void ProcessCtrlMsg();
  Status HandleCtrlMsg(const ChannelPtr &channel, const BufferReq &buffer_req);

  void ProcessReverseTransferReq();

  Status TransferData(const ChannelPtr &channel, const std::vector<TransferOpDesc> &op_descs, uint64_t timeout,
                      TransferType type);
  Status DoTransferTask(const ChannelPtr &channel, const std::vector<TransferOpDesc> &op_descs, uint64_t timeout,
                        TransferType type, uint64_t req_id, uint64_t &transfer_num);
  Status FlushBatch(const ChannelPtr &channel, const std::vector<TransferOpDesc> &op_descs, uint64_t timeout,
                    uint64_t req_id, TransferType type);
  Status SendOrPushBufferReq(const ChannelPtr &channel, BufferReq &buffer_req, uint64_t timeout,
                             std::chrono::steady_clock::time_point start, TransferType type);
  Status TransferLargeData(const ChannelPtr &channel, const TransferOpDesc &op_desc, uint64_t timeout, uint64_t req_id,
                           TransferType type, uint64_t &transfer_num);
  Status CheckReqFinishStatus(uint64_t timeout, uint64_t req_id, uint64_t transfer_num);

  void PushCopyReq(const ChannelPtr &channel, BufferReq &buffer_req);

  Status ProcessCopy(const std::vector<uintptr_t> &src_addrs, const std::vector<uintptr_t> &dst_addrs,
                        std::vector<size_t> &sizes, aclrtMemcpyKind kind, uint64_t timeout);

  Status D2DTransfer(const ChannelPtr &channel, TransferOp transfer_op, std::vector<TransferOpDesc> &op_descs,
                     uint64_t timeout, const std::chrono::steady_clock::time_point &start);

  bool CheckTimeout(const BufferReq &req);

  llm::LlmMemPool *npu_mem_pool_;
  uint64_t buffer_size_;

  aclrtStream stream_{nullptr};
  aclrtStream copy_stream_{nullptr};
  aclrtContext rt_context_{nullptr};
  int32_t device_id_{-1};

  std::thread reverse_transfer_req_processor_;
  std::thread buffer_req_processor_;
  std::thread buffer_resp_processor_;
  std::thread buffer_copy_processor_;
  std::thread ctrl_msg_processor_;
  std::atomic<bool> stop_signal_{false};

  std::mutex reverse_transfer_req_mutex_;
  std::queue<std::pair<ChannelPtr, ReverseTransferReq>> reverse_transfer_req_queue_;
  std::condition_variable reverse_transfer_req_cv_;

  std::mutex buffer_req_mutex_;
  std::queue<std::pair<ChannelPtr, BufferReq>> buffer_req_queue_;
  std::condition_variable buffer_req_cv_;

  std::mutex buffer_resp_mutex_;
  std::queue<BufferResp> buffer_resp_queue_;
  std::condition_variable buffer_resp_cv_;

  std::mutex buffer_copy_mutex_;
  std::queue<std::pair<ChannelPtr, BufferReq>> buffer_copy_queue_;
  std::condition_variable buffer_copy_cv_;

  std::mutex buffer_ctrl_msg_mutex_;
  std::queue<std::pair<ChannelPtr, BufferReq>> buffer_ctrl_msg_queue_;
  std::condition_variable ctrl_msg_cv_;

  std::mutex req_id_mutex_;
  std::map<uint64_t, uint64_t> req_id_finish_cnt_;
  std::map<uint64_t, uint32_t> req_id_status_;
  std::atomic<uint64_t> next_req_id_{0};

  std::mutex buff_idle_mutex_;
  std::map<void *, bool> buff_addr_idle_;

  std::map<TransferType, TransferType> reverse_transfer_type_;
};
}  // namespace adxl

#endif  // CANN_GRAPH_ENGINE_BUFFER_TRANSFER_SERVICE_H

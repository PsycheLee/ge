/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_CHANNEL_H_
#define CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_CHANNEL_H_

#include <mutex>
#include "runtime/rt.h"
#include "adxl/adxl_types.h"
#include "adxl_checker.h"
#include "hccl/hccl_adapter.h"

namespace adxl {
enum class ChannelType {
  kClient = 0,
  kServer = 1,
};

struct ChannelInfo {
  ChannelType channel_type;
  std::string channel_id;
  uint32_t peer_rank_id;
  uint32_t local_rank_id;
  HcclCommConfig comm_config;
  std::string rank_table;
  std::map<MemHandle, void *> registered_mems;
  HcclComm comm;
  int32_t timeout_sec;
};

class BufferedTransfer {
 public:
  explicit BufferedTransfer(std::function<Status(HcclOneSideOpDesc *descs, uint32_t desc_num)> trans_func);
  Status Put(const std::vector<TransferOpDesc> &op_descs);

 private:
  Status Flush();

  std::vector<HcclOneSideOpDesc> op_descs_;
  std::function<Status(HcclOneSideOpDesc *descs, uint32_t desc_num)> trans_func_;
};

class Channel {
 public:
  explicit Channel(const ChannelInfo &info)
      : channel_info_(info),
        stream_(nullptr),
        with_heartbeat_(false),
        heartbeat_fd_(-1) {};
  Status Initialize();
  Status Finalize();
  std::string GetChannelId() const;
  Status TransferSync(TransferOp operation,
                      const std::vector<TransferOpDesc> &op_descs,
                      int32_t timeout_in_millis);

  Status StartHeartbeat(int32_t fd);
  void StopHeartbeat();
  void SendHeartbeat();
  bool CheckAlive();
  static void SetHeartbeatTimeout(int64_t timeout_in_millis);

 private:
  ChannelInfo channel_info_;
  aclrtStream stream_;
  std::mutex mutex_;
  bool with_heartbeat_;
  int32_t heartbeat_fd_;
  std::chrono::steady_clock::time_point last_heartbeat_time_;
  static int64_t timeout_in_millis_;
};
using ChannelPtr = std::shared_ptr<Channel>;
}  // namespace adxl

#endif  // CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_CHANNEL_H_

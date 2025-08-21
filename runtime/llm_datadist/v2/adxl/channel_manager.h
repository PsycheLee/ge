/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_CHANNEL_MANAGER_H_
#define CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_CHANNEL_MANAGER_H_

#include <map>
#include <mutex>
#include <thread>
#include <condition_variable>
#include "channel.h"

namespace adxl {
class ChannelManager {
 public:
  ChannelManager() = default;
  ~ChannelManager() = default;
  Status Initialize();
  Status Finalize();
  Status CreateChannel(const ChannelInfo &channel_info, ChannelPtr &channel_ptr);
  ChannelPtr GetChannel(ChannelType channel_type, const std::string &channel_id);
  Status DestroyChannel(ChannelType channel_type, const std::string &channel_id);
  static void SetHeartbeatWaitTime(int32_t time_in_millis);

 private:
  std::vector<ChannelPtr> GetAllClientChannel();
  std::vector<ChannelPtr> GetAllServerChannel();
  void SendHeartbeats();
  void CheckAlive();

  std::thread heartbeat_sender_;
  std::thread heartbeat_receiver_;
  std::atomic<bool> stop_signal_{false};
  std::mutex cv_mutex_;
  std::condition_variable cv_;

  std::mutex mutex_;
  std::map<std::pair<ChannelType, std::string>, ChannelPtr> channels_;
  static int64_t wait_time_in_millis_;
};
}  // namespace adxl

#endif  // CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_CHANNEL_MANAGER_H_

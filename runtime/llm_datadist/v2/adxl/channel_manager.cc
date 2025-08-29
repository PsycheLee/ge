/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "channel_manager.h"
#include "common/mem_utils.h"

namespace adxl {
namespace {
constexpr int64_t kWaitTimeInMillis = 10000;
}

int64_t ChannelManager::wait_time_in_millis_ = kWaitTimeInMillis;

Status ChannelManager::Initialize() {
  heartbeat_sender_ = std::thread([this]() {
    std::unique_lock<std::mutex> lock(cv_mutex_);
    while (!stop_signal_.load()) {
      SendHeartbeats();
      cv_.wait_for(lock, std::chrono::milliseconds(wait_time_in_millis_), [this] { return stop_signal_.load(); });
    }
  });

  heartbeat_receiver_ = std::thread([this]() {
    std::unique_lock<std::mutex> lock(cv_mutex_);
    while (!stop_signal_.load()) {
      CheckAlive();
      cv_.wait_for(lock, std::chrono::milliseconds(wait_time_in_millis_), [this] { return stop_signal_.load(); });
    }
  });
  return SUCCESS;
}

Status ChannelManager::Finalize() {
  std::lock_guard<std::mutex> lock(mutex_);
  stop_signal_.store(true);
  cv_.notify_all();
  if (heartbeat_sender_.joinable()) {
    heartbeat_sender_.join();
  }
  if (heartbeat_receiver_.joinable()) {
    heartbeat_receiver_.join();
  }

  for (const auto &it : channels_) {
    (void) it.second->Finalize();
  }
  channels_.clear();
  return SUCCESS;
}

void ChannelManager::SetHeartbeatWaitTime(int32_t time_in_millis) {
  wait_time_in_millis_ = time_in_millis;
}

std::vector<ChannelPtr> ChannelManager::GetAllClientChannel() {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<ChannelPtr> channels;
  for (const auto &it : channels_) {
    if (it.first.first == ChannelType::kClient) {
      channels.push_back(it.second);
    }
  }
  return channels;
}

std::vector<ChannelPtr> ChannelManager::GetAllServerChannel() {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<ChannelPtr> channels;
  for (const auto &it : channels_) {
    if (it.first.first == ChannelType::kServer) {
      channels.push_back(it.second);
    }
  }
  return channels;
}

void ChannelManager::SendHeartbeats() {
  auto channels = GetAllClientChannel();
  for (auto channel : channels) {
    (void) channel->SendHeartbeat();
  }
}

void ChannelManager::CheckAlive() {
  auto channels = GetAllServerChannel();
  for (auto channel : channels) {
    if (!channel->CheckAlive()) {
      (void) DestroyChannel(ChannelType::kServer, channel->GetChannelId());
    }
  }
}

Status ChannelManager::CreateChannel(const ChannelInfo &channel_info, ChannelPtr &channel_ptr) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto &it = channels_.find(std::make_pair(channel_info.channel_type, channel_info.channel_id));
    ADXL_CHK_BOOL_RET_STATUS(it == channels_.cend(), ALREADY_CONNECTED,
                             "Channel already exists, channel_type = %d, channel id:%s",
                             static_cast<int32_t>(channel_info.channel_type), channel_info.channel_id.c_str());
  }
  ChannelPtr channel = llm::MakeShared<Channel>(channel_info);
  ADXL_CHECK_NOTNULL(channel);
  ADXL_CHK_STATUS_RET(channel->Initialize(), "Failed to init channel");
  GE_DISMISSABLE_GUARD(failed_guard, ([channel]() { (void) channel->Finalize(); }));
  std::lock_guard<std::mutex> lock(mutex_);
  auto key = std::make_pair(channel_info.channel_type, channel_info.channel_id);
  const auto &it = channels_.find(key);
  ADXL_CHK_BOOL_RET_STATUS(it == channels_.cend(), ALREADY_CONNECTED,
                           "Channel already exists, channel_type = %d, channel id:%s",
                           static_cast<int32_t>(channel_info.channel_type), channel_info.channel_id.c_str());
  (void)channels_.emplace(std::make_pair(channel_info.channel_type, channel_info.channel_id), channel);
  channel_ptr = channel;
  GELOGI("Create channel success, channel_type = %d, channel id = %s",
         static_cast<int32_t>(channel_info.channel_type), channel_info.channel_id.c_str());
  GE_DISMISS_GUARD(failed_guard);
  return SUCCESS;
}

ChannelPtr ChannelManager::GetChannel(ChannelType channel_type, const std::string &channel_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto &it = channels_.find(std::make_pair(channel_type, channel_id));
  if (it != channels_.cend()) {
    return it->second;
  }
  return nullptr;
}

Status ChannelManager::DestroyChannel(ChannelType channel_type, const std::string &channel_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto ret = SUCCESS;
  const auto &it = channels_.find(std::make_pair(channel_type, channel_id));
  if (it != channels_.cend()) {
    auto channel_ret = it->second->Finalize();
    ret = channel_ret != SUCCESS ? channel_ret : ret;
    channels_.erase(it);
    GELOGI("Destroy channel end, channel_type = %d, channel_id = %s",
           static_cast<int32_t>(channel_type), channel_id.c_str());
  }
  return ret;
}
}  // namespace adxl

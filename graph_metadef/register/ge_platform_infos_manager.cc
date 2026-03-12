/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/ge_platform_infos_manager.h"

#include <array>
#include <map>
#include <mutex>

#include "framework/common/debug/ge_log.h"
#include "platform/platform_info.h"
#include "runtime/dev.h"

namespace {
constexpr char const *kSocInfo = "SoCInfo";
constexpr char const *kAiCoreCnt = "ai_core_cnt";
constexpr char const *kCubeCoreCnt = "cube_core_cnt";
constexpr char const *kVectorCoreCnt = "vector_core_cnt";
constexpr uint32_t kSocVersionLen = 50U;
}  // namespace

namespace ge {
GePlatformInfosManager &GePlatformInfosManager::GetInstance() {
  static GePlatformInfosManager instance;
  return instance;
}

CoreNumPair GePlatformInfosManager::MakeCoreNumPair(const int32_t aicore_num, const int32_t vector_core_num) {
  return CoreNumPair {aicore_num, vector_core_num};
}

void GePlatformInfosManager::Initialize(const int32_t device_id, const std::string &soc_version) {
  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);
  device_id_ = device_id;
  soc_version_ = soc_version;
  cache_.clear();
  soc_core_num_ = MakeCoreNumPair(0, 0);
  available_core_num_ = MakeCoreNumPair(-1, -1);
  device_core_num_ = MakeCoreNumPair(-1, -1);
  global_core_num_ = MakeCoreNumPair(-1, -1);
}

void GePlatformInfosManager::Finalize() {
  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);
  device_id_ = -1;
  soc_version_.clear();
  cache_.clear();
  soc_core_num_ = MakeCoreNumPair(0, 0);
  available_core_num_ = MakeCoreNumPair(-1, -1);
  device_core_num_ = MakeCoreNumPair(-1, -1);
  global_core_num_ = MakeCoreNumPair(-1, -1);
  session_map_.clear();
}

fe::PlatFormInfos *GePlatformInfosManager::GetPlatformInfos(const int32_t aicore_num, const int32_t vector_core_num) {
  const PlatformKey key {aicore_num, vector_core_num};
  {
    std::shared_lock<std::shared_timed_mutex> read_lock(mutex_);
    const auto iter = cache_.find(key);
    if (iter != cache_.cend()) {
      return iter->second.get();
    }
  }

  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);
  const auto iter = cache_.find(key);
  if (iter != cache_.cend()) {
    return iter->second.get();
  }

  auto platform_infos = CreatePlatformInfosInternal(aicore_num, vector_core_num);
  if (platform_infos == nullptr) {
    return nullptr;
  }

  auto emplace_ret = cache_.emplace(key, std::move(platform_infos));
  return emplace_ret.first->second.get();
}

void GePlatformInfosManager::SetSocCoreNum(const int32_t aicore_num, const int32_t vector_core_num) {
  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);
  soc_core_num_ = MakeCoreNumPair(aicore_num, vector_core_num);
}

void GePlatformInfosManager::GetSocCoreNum(int32_t &aicore_num, int32_t &vector_core_num) const {
  std::shared_lock<std::shared_timed_mutex> read_lock(mutex_);
  aicore_num = soc_core_num_.aicore_num;
  vector_core_num = soc_core_num_.vector_core_num;
}

void GePlatformInfosManager::SetAvailableCoreNum(const int32_t aicore_num, const int32_t vector_core_num) {
  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);
  available_core_num_ = MakeCoreNumPair(aicore_num, vector_core_num);
}

void GePlatformInfosManager::GetAvailableCoreNum(int32_t &aicore_num, int32_t &vector_core_num) const {
  std::shared_lock<std::shared_timed_mutex> read_lock(mutex_);
  aicore_num = available_core_num_.aicore_num;
  vector_core_num = available_core_num_.vector_core_num;
}

void GePlatformInfosManager::SetDeviceCoreNum(const int32_t aicore_num, const int32_t vector_core_num) {
  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);
  device_core_num_ = MakeCoreNumPair(aicore_num, vector_core_num);
}

void GePlatformInfosManager::GetDeviceCoreNum(int32_t &aicore_num, int32_t &vector_core_num) const {
  std::shared_lock<std::shared_timed_mutex> read_lock(mutex_);
  aicore_num = device_core_num_.aicore_num;
  vector_core_num = device_core_num_.vector_core_num;
}

void GePlatformInfosManager::SetGlobalCoreNum(const int32_t aicore_num, const int32_t vector_core_num) {
  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);
  global_core_num_ = MakeCoreNumPair(aicore_num, vector_core_num);
}

void GePlatformInfosManager::GetGlobalCoreNum(int32_t &aicore_num, int32_t &vector_core_num) const {
  std::shared_lock<std::shared_timed_mutex> read_lock(mutex_);
  aicore_num = global_core_num_.aicore_num;
  vector_core_num = global_core_num_.vector_core_num;
}

void GePlatformInfosManager::SetSessionCoreNum(const uint64_t session_id, const int32_t aicore_num,
                                               const int32_t vector_core_num) {
  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);
  session_map_[session_id] = MakeCoreNumPair(aicore_num, vector_core_num);
}

bool GePlatformInfosManager::GetSessionCoreNum(const uint64_t session_id, int32_t &aicore_num,
                                               int32_t &vector_core_num) const {
  std::shared_lock<std::shared_timed_mutex> read_lock(mutex_);
  const auto iter = session_map_.find(session_id);
  if (iter == session_map_.cend()) {
    return false;
  }

  aicore_num = iter->second.aicore_num;
  vector_core_num = iter->second.vector_core_num;
  return true;
}

void GePlatformInfosManager::RemoveSession(const uint64_t session_id) {
  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);
  (void)session_map_.erase(session_id);
}

int32_t GePlatformInfosManager::GetDeviceIdUnlocked() const {
  if (device_id_ >= 0) {
    return device_id_;
  }

  int32_t current_device_id = -1;
  if (rtGetDevice(&current_device_id) != RT_ERROR_NONE) {
    GELOGE(FAILED, "Get current device id failed when creating platform infos cache.");
    return -1;
  }
  return current_device_id;
}

std::shared_ptr<fe::PlatFormInfos> GePlatformInfosManager::CreatePlatformInfosInternal(const int32_t aicore_num,
                                                                                        const int32_t vector_core_num) const {
  const int32_t device_id = GetDeviceIdUnlocked();
  if (device_id < 0) {
    return nullptr;
  }

  auto platform_infos = std::make_shared<fe::PlatFormInfos>();
  if (platform_infos == nullptr) {
    return nullptr;
  }

  if (fe::PlatformInfoManager::Instance().InitializePlatformInfo() != 0U) {
    GELOGE(FAILED, "Initialize platform info failed.");
    return nullptr;
  }

  std::string soc_version = soc_version_;
  if (soc_version.empty()) {
    std::array<char_t, kSocVersionLen> soc_version_holder {};
    if (rtGetSocVersion(soc_version_holder.data(), kSocVersionLen) != RT_ERROR_NONE) {
      GELOGE(FAILED, "Get soc version failed when creating platform infos cache.");
      return nullptr;
    }
    soc_version = soc_version_holder.data();
  }

  if (!soc_version.empty() &&
      (fe::PlatformInfoManager::GeInstance().InitRuntimePlatformInfos(soc_version) != 0U)) {
    GELOGE(FAILED, "Init runtime platform infos failed, soc_version=%s.", soc_version.c_str());
    return nullptr;
  }

  if (fe::PlatformInfoManager::GeInstance().GetRuntimePlatformInfosByDevice(static_cast<uint32_t>(device_id),
                                                                            *platform_infos, true) != 0U) {
    GELOGE(FAILED, "Get runtime platform infos by device failed, device_id=%d.", device_id);
    return nullptr;
  }

  std::map<std::string, std::string> soc_info;
  (void)platform_infos->GetPlatformResWithLock(kSocInfo, soc_info);
  soc_info[kAiCoreCnt] = std::to_string(aicore_num);
  soc_info[kCubeCoreCnt] = std::to_string(aicore_num);
  soc_info[kVectorCoreCnt] = std::to_string(vector_core_num);
  platform_infos->SetPlatformResWithLock(kSocInfo, soc_info);
  return platform_infos;
}
}  // namespace ge

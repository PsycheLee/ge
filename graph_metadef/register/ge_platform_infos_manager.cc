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
#include <map>
#include "platform/platform_info.h"
#include "core_num_utils.h"
#include "dev.h"
#include "ge_common/ge_api_types.h"
#include "framework/common/debug/ge_log.h" // 假设有日志宏

namespace ge {

GePlatformInfosManager &GePlatformInfosManager::GetInstance() {
  static GePlatformInfosManager instance;
  return instance;
}

fe::PlatFormInfos* GePlatformInfosManager::GetPlatformInfos(const std::string &aicore_num_str,
                                                            const std::string &vector_core_num_str) {
  const PlatformKey key{aicore_num_str, vector_core_num_str};

  {
    std::shared_lock<std::shared_timed_mutex> read_lock(mutex_);
    auto it = cache_.find(key);
    if (it != cache_.end()) {
      return it->second.get();
    }
  }

  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);

  auto it = cache_.find(key);
  if (it != cache_.end()) {
    return it->second.get();
  }

  auto new_infos = CreatePlatformInfosInternal(aicore_num_str, vector_core_num_str);
  if (new_infos == nullptr) {
    // 降级处理
    return default_platform_infos_.get();
  }

  cache_[key] = new_infos;
  return new_infos.get(); // 返回裸指针
}

std::shared_ptr<fe::PlatFormInfos> GePlatformInfosManager::CreatePlatformInfosInternal(
    const std::string &aicore_num_str, const std::string &vector_core_num_str) {

  auto new_platform_infos = std::make_shared<fe::PlatFormInfos>();
  int32_t device_id = -1;
  GE_CHK_RT_RET(rtGetDevice(&device_id));

  GE_ASSERT(fe::PlatformInfoManager::Instance().InitializePlatformInfo() == 0U, "InitializePlatformInfo failed.");

  if (fe::PlatformInfoManager::GeInstance().GetRuntimePlatformInfosByDevice(device_id, *new_platform_infos, true) != 0) {
    GELOGE(FAILED, "GetRuntimePlatformInfosByDevice failed.");
    return nullptr;
  }

  int32_t aicore_num = 0;
  int32_t vector_core_num = 0;
  CoreNumUtils::ParseAndValidateCoreNum(public_attr::OP_AI_CORE_NUM, aicore_num_str, 0, soc_aicore_num_, aicore_num);
  CoreNumUtils::ParseAndValidateCoreNum(public_attr::OP_VECTOR_CORE_NUM, vector_core_num_str, 0, soc_vector_core_num_, vector_core_num);

  std::map<std::string, std::string> res;
  (void)new_platform_infos->GetPlatformResWithLock("SoCInfo", res);
  res["ai_core_cnt"] = aicore_num_str;
  res["cube_core_cnt"] = aicore_num_str;
  res["vector_core_cnt"] = vector_core_num_str;
  new_platform_infos->SetPlatformResWithLock("SoCInfo", res);

  return new_platform_infos;
}

void GePlatformInfosManager::SetSocCoreNum(int32_t aicore_num, int32_t vector_core_num) {
  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);
  soc_aicore_num_ = aicore_num;
  soc_vector_core_num_ = vector_core_num;
}

void GePlatformInfosManager::GetSocCoreNum(int32_t &aicore_num, int32_t &vector_core_num) const {
  std::shared_lock<std::shared_timed_mutex> read_lock(mutex_);
  aicore_num = soc_aicore_num_;
  vector_core_num = soc_vector_core_num_;
}

void GePlatformInfosManager::SetSessionCoreNum(uint64_t session_id, const std::string &aicore_num,
                                               const std::string &vector_core_num) {
  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);
  session_map_[session_id] = std::make_pair(aicore_num, vector_core_num);
}

bool GePlatformInfosManager::GetSessionCoreNum(uint64_t session_id, std::string &aicore_num,
                                               std::string &vector_core_num) const {
  std::shared_lock<std::shared_timed_mutex> read_lock(mutex_);
  auto it = session_map_.find(session_id);
  if (it == session_map_.end()) {
    return false;
  }
  aicore_num = it->second.first;
  vector_core_num = it->second.second;
  return true;
}

void GePlatformInfosManager::RemoveSession(uint64_t session_id) {
  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);
  session_map_.erase(session_id);
}

fe::PlatFormInfos* GePlatformInfosManager::GetPlatformInfosBySessionSafe(uint64_t session_id) {
  std::string aicore_num;
  std::string vector_core_num;

  if (GetSessionCoreNum(session_id, aicore_num, vector_core_num)) {
    return GetPlatformInfos(aicore_num, vector_core_num);
  }

  // 降级返回默认值的裸指针
  return GetDefaultPlatFormInfos();
}

void GePlatformInfosManager::SetDefaultPlatFormInfos(const fe::PlatFormInfos& platform_infos) {
  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);
  // 关键点：调用 make_shared 调用拷贝构造函数，把传入的对象深拷贝一份存起来
  // 这样外部的对象释放了也没关系，Manager 内部有一份独立的
  default_platform_infos_ = std::make_shared<fe::PlatFormInfos>(platform_infos);
}

fe::PlatFormInfos* GePlatformInfosManager::GetDefaultPlatFormInfos() const {
  std::shared_lock<std::shared_timed_mutex> read_lock(mutex_);
  return default_platform_infos_ ? default_platform_infos_.get() : nullptr;
}

void GePlatformInfosManager::SetDefaultPlatformInfo(const fe::PlatformInfo& platform_info) {
  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);
  // 同理，深拷贝
  default_platform_info_ = std::make_shared<fe::PlatformInfo>(platform_info);
}

fe::PlatformInfo* GePlatformInfosManager::GetDefaultPlatformInfo() const {
  std::shared_lock<std::shared_timed_mutex> read_lock(mutex_);
  return default_platform_info_ ? default_platform_info_.get() : nullptr;
}
}  // namespace ge

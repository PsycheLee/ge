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

#include <climits>
#include <map>

#include "framework/common/debug/ge_log.h"
#include "ge_common/ge_api_types.h"
#include "graph/ge_context.h"
#include "graph/ge_local_context.h"
#include "graph/utils/attr_utils.h"
#include "platform/platform_info.h"
#include "register/core_num_utils.h"

namespace ge {
namespace {
const std::string kDefaultCoreType = "Aicore";
}  // namespace

GePlatformInfosManager &GePlatformInfosManager::GetInstance() {
  static GePlatformInfosManager instance;
  return instance;
}

std::shared_ptr<fe::PlatFormInfos> GePlatformInfosManager::CreatePlatformInfosInternal(
    const uint32_t device_id,
    const std::string &core_type,
    const std::string &aicore_num,
    const std::string &vector_core_num) const {
  if (fe::PlatformInfoManager::GeInstance().InitializePlatformInfo() != 0U) {
    GELOGE(FAILED, "InitializePlatformInfo failed.");
    return nullptr;
  }

  fe::PlatFormInfos runtime_platform_infos;
  if (fe::PlatformInfoManager::GeInstance().GetRuntimePlatformInfosByDevice(device_id, runtime_platform_infos, true) != 0U) {
    GELOGE(FAILED, "GetRuntimePlatformInfosByDevice failed, device id: %u.", device_id);
    return nullptr;
  }

  std::map<std::string, std::string> soc_info;
  if (!runtime_platform_infos.GetPlatformResWithLock(kSocInfo, soc_info)) {
    GELOGE(FAILED, "Get platform resource SoCInfo failed.");
    return nullptr;
  }

  int32_t soc_aicore_num = 0;
  int32_t soc_vector_core_num = 0;
  {
    std::shared_lock<std::shared_timed_mutex> read_lock(mutex_);
    soc_aicore_num = soc_aicore_num_;
    soc_vector_core_num = soc_vector_core_num_;
  }
  if ((soc_aicore_num <= 0) || (soc_vector_core_num < 0)) {
    const auto ai_it = soc_info.find(kAiCoreCntIni);
    const auto vec_it = soc_info.find(kVectorCoreCntIni);
    if ((ai_it != soc_info.end()) && (vec_it != soc_info.end())) {
      if (CoreNumUtils::ParseAndValidateCoreNum(public_attr::OP_AI_CORE_NUM,
                                                ai_it->second,
                                                0,
                                                INT32_MAX,
                                                soc_aicore_num) != SUCCESS) {
        GELOGE(FAILED, "Parse soc aicore num from SoCInfo failed.");
        return nullptr;
      }
      if (CoreNumUtils::ParseAndValidateCoreNum(public_attr::OP_VECTOR_CORE_NUM,
                                                vec_it->second,
                                                0,
                                                INT32_MAX,
                                                soc_vector_core_num) != SUCCESS) {
        GELOGE(FAILED, "Parse soc vectorcore num from SoCInfo failed.");
        return nullptr;
      }
    }
  }

  int32_t validated_aicore_num = 0;
  if (CoreNumUtils::ParseAndValidateCoreNum(public_attr::OP_AI_CORE_NUM,
                                            aicore_num,
                                            0,
                                            soc_aicore_num,
                                            validated_aicore_num) != SUCCESS) {
    GELOGE(PARAM_INVALID, "Validate aicore num failed. value: %s", aicore_num.c_str());
    return nullptr;
  }

  int32_t validated_vector_core_num = 0;
  if (CoreNumUtils::ParseAndValidateCoreNum(public_attr::OP_VECTOR_CORE_NUM,
                                            vector_core_num,
                                            0,
                                            soc_vector_core_num,
                                            validated_vector_core_num) != SUCCESS) {
    GELOGE(PARAM_INVALID, "Validate vector core num failed. value: %s", vector_core_num.c_str());
    return nullptr;
  }

  soc_info[kAiCoreCntIni] = std::to_string(validated_aicore_num);
  soc_info[kCubeCoreCntIni] = std::to_string(validated_aicore_num);
  soc_info[kVectorCoreCntIni] = std::to_string(validated_vector_core_num);
  runtime_platform_infos.SetPlatformResWithLock(kSocInfo, soc_info);

  runtime_platform_infos.SetCoreNumByCoreType(core_type.empty() ? kDefaultCoreType : core_type);
  return std::make_shared<fe::PlatFormInfos>(runtime_platform_infos);
}

std::shared_ptr<const fe::PlatFormInfos> GePlatformInfosManager::GetPlatformInfos(
    const uint32_t device_id,
    const std::string &soc_version,
    const std::string &core_type,
    const std::string &aicore_num,
    const std::string &vector_core_num) {
  const PlatformKey key{device_id, soc_version, core_type, aicore_num, vector_core_num};

  {
    std::shared_lock<std::shared_timed_mutex> read_lock(mutex_);
    const auto it = cache_.find(key);
    if (it != cache_.end()) {
      return it->second;
    }
  }

  auto new_infos = CreatePlatformInfosInternal(device_id, core_type, aicore_num, vector_core_num);
  if (new_infos == nullptr) {
    return nullptr;
  }

  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);
  const auto it = cache_.find(key);
  if (it != cache_.end()) {
    return it->second;
  }

  cache_[key] = new_infos;
  return new_infos;
}

graphStatus GePlatformInfosManager::ApplyCoreNumOption(const std::string &param_name,
                                                       const std::string &core_num_str,
                                                       const int32_t max_core_num,
                                                       const std::string &default_core_num,
                                                       std::string &resolved_core_num,
                                                       bool &is_overridden) const {
  if (core_num_str.empty()) {
    return SUCCESS;
  }

  int32_t parsed_num = 0;
  const auto ret = CoreNumUtils::ParseAndValidateCoreNum(param_name,
                                                         core_num_str,
                                                         0,
                                                         max_core_num,
                                                         parsed_num);
  if (ret != SUCCESS) {
    return ret;
  }

  if (parsed_num > 0) {
    resolved_core_num = std::to_string(parsed_num);
    if (resolved_core_num != default_core_num) {
      is_overridden = true;
    }
  }

  return SUCCESS;
}

graphStatus GePlatformInfosManager::ResolvePlatformInfos(
    const uint32_t device_id,
    const std::string &soc_version,
    const std::string &core_type,
    const ge::OpDescPtr &op_desc,
    const fe::PlatformInfo &default_platform_info,
    const fe::PlatFormInfos &fallback_platform_infos,
    std::shared_ptr<const fe::PlatFormInfos> &resolved_platform_infos,
    bool &is_core_num_overridden) {
  resolved_platform_infos = nullptr;
  is_core_num_overridden = false;

  std::map<std::string, std::string> soc_info;
  auto &fallback_platform_infos_ref = const_cast<fe::PlatFormInfos &>(fallback_platform_infos);
  if (!fallback_platform_infos_ref.GetPlatformResWithLock(kSocInfo, soc_info)) {
    GELOGE(FAILED, "Get fallback SoCInfo failed.");
    return FAILED;
  }

  std::string default_aicore_num = std::to_string(default_platform_info.soc_info.ai_core_cnt);
  std::string default_vector_core_num = std::to_string(default_platform_info.soc_info.vector_core_cnt);
  if (soc_info.find(kAiCoreCntIni) != soc_info.end()) {
    default_aicore_num = soc_info[kAiCoreCntIni];
  }
  if (soc_info.find(kVectorCoreCntIni) != soc_info.end()) {
    default_vector_core_num = soc_info[kVectorCoreCntIni];
  }

  std::string resolved_aicore_num = default_aicore_num;
  std::string resolved_vector_core_num = default_vector_core_num;

  const int32_t max_aicore_num = static_cast<int32_t>(default_platform_info.soc_info.ai_core_cnt);
  const int32_t max_vector_core_num = static_cast<int32_t>(default_platform_info.soc_info.vector_core_cnt);

  const uint64_t session_id = GetContext().SessionId();
  std::string session_aicore_num;
  std::string session_vector_core_num;
  if (GetSessionCoreNum(session_id, session_aicore_num, session_vector_core_num)) {
    const auto aicore_ret = ApplyCoreNumOption(AICORE_NUM,
                                               session_aicore_num,
                                               max_aicore_num,
                                               default_aicore_num,
                                               resolved_aicore_num,
                                               is_core_num_overridden);
    if (aicore_ret != SUCCESS) {
      return aicore_ret;
    }
    const auto vector_ret = ApplyCoreNumOption(kVectorCoreNum,
                                               session_vector_core_num,
                                               max_vector_core_num,
                                               default_vector_core_num,
                                               resolved_vector_core_num,
                                               is_core_num_overridden);
    if (vector_ret != SUCCESS) {
      return vector_ret;
    }
  } else {
    std::string global_aicore_num;
    std::string global_vector_core_num;
    (void)GetThreadLocalContext().GetOption(AICORE_NUM, global_aicore_num);
    (void)GetThreadLocalContext().GetOption(kVectorCoreNum, global_vector_core_num);

    const auto aicore_ret = ApplyCoreNumOption(AICORE_NUM,
                                               global_aicore_num,
                                               max_aicore_num,
                                               default_aicore_num,
                                               resolved_aicore_num,
                                               is_core_num_overridden);
    if (aicore_ret != SUCCESS) {
      return aicore_ret;
    }
    const auto vector_ret = ApplyCoreNumOption(kVectorCoreNum,
                                               global_vector_core_num,
                                               max_vector_core_num,
                                               default_vector_core_num,
                                               resolved_vector_core_num,
                                               is_core_num_overridden);
    if (vector_ret != SUCCESS) {
      return vector_ret;
    }
  }

  if (op_desc != nullptr) {
    std::string op_aicore_num;
    std::string op_vector_core_num;

    if (ge::AttrUtils::GetStr(op_desc, kAiCoreNumOp, op_aicore_num)) {
      const auto ret = ApplyCoreNumOption(kAiCoreNumOp,
                                          op_aicore_num,
                                          max_aicore_num,
                                          default_aicore_num,
                                          resolved_aicore_num,
                                          is_core_num_overridden);
      if (ret != SUCCESS) {
        return ret;
      }
    }

    if (ge::AttrUtils::GetStr(op_desc, kVectorCoreNumOp, op_vector_core_num)) {
      const auto ret = ApplyCoreNumOption(kVectorCoreNumOp,
                                          op_vector_core_num,
                                          max_vector_core_num,
                                          default_vector_core_num,
                                          resolved_vector_core_num,
                                          is_core_num_overridden);
      if (ret != SUCCESS) {
        return ret;
      }
    }
  }

  if (!is_core_num_overridden) {
    return SUCCESS;
  }

  resolved_platform_infos = GetPlatformInfos(device_id,
                                             soc_version,
                                             core_type,
                                             resolved_aicore_num,
                                             resolved_vector_core_num);
  if (resolved_platform_infos == nullptr) {
    GELOGE(FAILED,
           "Resolve platform infos failed, device:%u, soc:%s, core_type:%s, aicore:%s, vector:%s",
           device_id,
           soc_version.c_str(),
           core_type.c_str(),
           resolved_aicore_num.c_str(),
           resolved_vector_core_num.c_str());
    return FAILED;
  }

  return SUCCESS;
}

void GePlatformInfosManager::SetSocCoreNum(const int32_t aicore_num, const int32_t vector_core_num) {
  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);
  soc_aicore_num_ = aicore_num;
  soc_vector_core_num_ = vector_core_num;
}

void GePlatformInfosManager::GetSocCoreNum(int32_t &aicore_num, int32_t &vector_core_num) const {
  std::shared_lock<std::shared_timed_mutex> read_lock(mutex_);
  aicore_num = soc_aicore_num_;
  vector_core_num = soc_vector_core_num_;
}

graphStatus GePlatformInfosManager::SetSessionCoreNum(const uint64_t session_id,
                                                      const std::string &aicore_num,
                                                      const std::string &vector_core_num) {
  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);

  if (aicore_num.empty() && vector_core_num.empty()) {
    (void)session_map_.erase(session_id);
    return SUCCESS;
  }

  if (!aicore_num.empty() && soc_aicore_num_ > 0) {
    int32_t parsed_aicore_num = 0;
    const auto ret = CoreNumUtils::ParseAndValidateCoreNum(AICORE_NUM,
                                                           aicore_num,
                                                           0,
                                                           soc_aicore_num_,
                                                           parsed_aicore_num);
    if (ret != SUCCESS) {
      return ret;
    }
  }

  if (!vector_core_num.empty() && soc_vector_core_num_ >= 0) {
    int32_t parsed_vector_core_num = 0;
    const auto ret = CoreNumUtils::ParseAndValidateCoreNum(kVectorCoreNum,
                                                           vector_core_num,
                                                           0,
                                                           soc_vector_core_num_,
                                                           parsed_vector_core_num);
    if (ret != SUCCESS) {
      return ret;
    }
  }

  session_map_[session_id] = std::make_pair(aicore_num, vector_core_num);
  return SUCCESS;
}

bool GePlatformInfosManager::GetSessionCoreNum(const uint64_t session_id,
                                               std::string &aicore_num,
                                               std::string &vector_core_num) const {
  std::shared_lock<std::shared_timed_mutex> read_lock(mutex_);
  const auto it = session_map_.find(session_id);
  if (it == session_map_.end()) {
    return false;
  }

  aicore_num = it->second.first;
  vector_core_num = it->second.second;
  return true;
}

void GePlatformInfosManager::RemoveSession(const uint64_t session_id) {
  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);
  (void)session_map_.erase(session_id);
}

void GePlatformInfosManager::Clear() {
  std::unique_lock<std::shared_timed_mutex> write_lock(mutex_);
  cache_.clear();
  session_map_.clear();
}
}  // namespace ge

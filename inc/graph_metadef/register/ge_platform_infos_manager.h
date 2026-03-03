/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INC_REGISTER_GE_PLATFORM_INFOS_MANAGER_H
#define INC_REGISTER_GE_PLATFORM_INFOS_MANAGER_H

#include <cstdint>
#include <memory>
#include <string>
#include <shared_mutex>
#include <unordered_map>
#include <utility>

#include "graph/ge_error_codes.h"
#include "graph/op_desc.h"
#include "platform/platform_info_def.h"
#include "platform/platform_infos_def.h"

namespace ge {

struct PlatformKey {
  uint32_t device_id = 0U;
  std::string soc_version;
  std::string core_type;
  std::string aicore_num;
  std::string vector_core_num;

  bool operator==(const PlatformKey &other) const {
    return (device_id == other.device_id) &&
           (soc_version == other.soc_version) &&
           (core_type == other.core_type) &&
           (aicore_num == other.aicore_num) &&
           (vector_core_num == other.vector_core_num);
  }
};

struct PlatformKeyHash {
  std::size_t operator()(const PlatformKey &key) const {
    const std::size_t h0 = std::hash<uint32_t>{}(key.device_id);
    const std::size_t hs = std::hash<std::string>{}(key.soc_version);
    const std::size_t hc = std::hash<std::string>{}(key.core_type);
    const std::size_t h1 = std::hash<std::string>{}(key.aicore_num);
    const std::size_t h2 = std::hash<std::string>{}(key.vector_core_num);
    return (((h0 ^ (hs << 1U)) ^ (hc << 2U)) ^ (h1 << 3U)) ^ (h2 << 4U);
  }
};

class GePlatformInfosManager {
 public:
  static GePlatformInfosManager &GetInstance();

  GePlatformInfosManager(const GePlatformInfosManager &) = delete;
  GePlatformInfosManager &operator=(const GePlatformInfosManager &) = delete;

  std::shared_ptr<const fe::PlatFormInfos> GetPlatformInfos(uint32_t device_id,
                                                            const std::string &soc_version,
                                                            const std::string &core_type,
                                                            const std::string &aicore_num,
                                                            const std::string &vector_core_num);

  graphStatus ResolvePlatformInfos(uint32_t device_id,
                                   const std::string &soc_version,
                                   const std::string &core_type,
                                   const ge::OpDescPtr &op_desc,
                                   const fe::PlatformInfo &default_platform_info,
                                   const fe::PlatFormInfos &fallback_platform_infos,
                                   std::shared_ptr<const fe::PlatFormInfos> &resolved_platform_infos,
                                   bool &is_core_num_overridden);

  void GetSocCoreNum(int32_t &aicore_num, int32_t &vector_core_num) const;
  void SetSocCoreNum(int32_t aicore_num, int32_t vector_core_num);

  graphStatus SetSessionCoreNum(uint64_t session_id,
                                const std::string &aicore_num,
                                const std::string &vector_core_num);
  bool GetSessionCoreNum(uint64_t session_id, std::string &aicore_num, std::string &vector_core_num) const;
  void RemoveSession(uint64_t session_id);
  void Clear();

 private:
  GePlatformInfosManager() = default;
  ~GePlatformInfosManager() = default;

  std::shared_ptr<fe::PlatFormInfos> CreatePlatformInfosInternal(uint32_t device_id,
                                                                 const std::string &core_type,
                                                                 const std::string &aicore_num,
                                                                 const std::string &vector_core_num) const;

  graphStatus ApplyCoreNumOption(const std::string &param_name,
                                 const std::string &core_num_str,
                                 int32_t max_core_num,
                                 const std::string &default_core_num,
                                 std::string &resolved_core_num,
                                 bool &is_overridden) const;

 private:
  mutable std::shared_timed_mutex mutex_;

  std::unordered_map<PlatformKey, std::shared_ptr<fe::PlatFormInfos>, PlatformKeyHash> cache_;

  std::unordered_map<uint64_t, std::pair<std::string, std::string>> session_map_;

  int32_t soc_aicore_num_{0};
  int32_t soc_vector_core_num_{0};
};

}  // namespace ge

#endif  // INC_REGISTER_GE_PLATFORM_INFOS_MANAGER_H

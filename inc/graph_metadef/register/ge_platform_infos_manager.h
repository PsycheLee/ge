/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INC_GRAPH_METADEF_REGISTER_GE_PLATFORM_INFOS_MANAGER_H_
#define INC_GRAPH_METADEF_REGISTER_GE_PLATFORM_INFOS_MANAGER_H_

#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <string>
#include <unordered_map>

#include "platform/platform_infos_def.h"

namespace ge {
struct PlatformKey {
  int32_t aicore_num;
  int32_t vector_core_num;

  bool operator==(const PlatformKey &other) const {
    return (aicore_num == other.aicore_num) && (vector_core_num == other.vector_core_num);
  }
};

struct PlatformKeyHash {
  std::size_t operator()(const PlatformKey &key) const {
    const auto h1 = std::hash<int32_t> {}(key.aicore_num);
    const auto h2 = std::hash<int32_t> {}(key.vector_core_num);
    return h1 ^ (h2 << 1U);
  }
};

struct CoreNumPair {
  int32_t aicore_num;
  int32_t vector_core_num;
};

class GePlatformInfosManager {
 public:
  static GePlatformInfosManager &GetInstance();

  GePlatformInfosManager(const GePlatformInfosManager &) = delete;
  GePlatformInfosManager &operator=(const GePlatformInfosManager &) = delete;

  void Initialize(int32_t device_id, const std::string &soc_version);
  void Finalize();

  fe::PlatFormInfos *GetPlatformInfos(int32_t aicore_num, int32_t vector_core_num);

  void SetSocCoreNum(int32_t aicore_num, int32_t vector_core_num);
  void GetSocCoreNum(int32_t &aicore_num, int32_t &vector_core_num) const;

  void SetAvailableCoreNum(int32_t aicore_num, int32_t vector_core_num);
  void GetAvailableCoreNum(int32_t &aicore_num, int32_t &vector_core_num) const;

  void SetDeviceCoreNum(int32_t aicore_num, int32_t vector_core_num);
  void GetDeviceCoreNum(int32_t &aicore_num, int32_t &vector_core_num) const;

  void SetGlobalCoreNum(int32_t aicore_num, int32_t vector_core_num);
  void GetGlobalCoreNum(int32_t &aicore_num, int32_t &vector_core_num) const;

  void SetSessionCoreNum(uint64_t session_id, int32_t aicore_num, int32_t vector_core_num);
  bool GetSessionCoreNum(uint64_t session_id, int32_t &aicore_num, int32_t &vector_core_num) const;
  void RemoveSession(uint64_t session_id);

 private:
  GePlatformInfosManager() = default;
  ~GePlatformInfosManager() = default;

  static CoreNumPair MakeCoreNumPair(int32_t aicore_num, int32_t vector_core_num);
  int32_t GetDeviceIdUnlocked() const;
  std::shared_ptr<fe::PlatFormInfos> CreatePlatformInfosInternal(int32_t aicore_num, int32_t vector_core_num) const;

 private:
  mutable std::shared_timed_mutex mutex_;
  int32_t device_id_ = -1;
  std::string soc_version_;
  std::unordered_map<PlatformKey, std::shared_ptr<fe::PlatFormInfos>, PlatformKeyHash> cache_;
  CoreNumPair soc_core_num_ {0, 0};
  CoreNumPair available_core_num_ {-1, -1};
  CoreNumPair device_core_num_ {-1, -1};
  CoreNumPair global_core_num_ {-1, -1};
  std::unordered_map<uint64_t, CoreNumPair> session_map_;
};
}  // namespace ge

#endif  // INC_GRAPH_METADEF_REGISTER_GE_PLATFORM_INFOS_MANAGER_H_

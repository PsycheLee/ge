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
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>

#include "platform/platform_infos_def.h"

namespace ge {

struct PlatformKey {
  std::string aicore_num;
  std::string vector_core_num;

  bool operator==(const PlatformKey &other) const {
    return (aicore_num == other.aicore_num) && (vector_core_num == other.vector_core_num);
  }
};

struct PlatformKeyHash {
  std::size_t operator()(const PlatformKey &key) const {
    const std::size_t h1 = std::hash<std::string>{}(key.aicore_num);
    const std::size_t h2 = std::hash<std::string>{}(key.vector_core_num);
    return h1 ^ (h2 << 1U);
  }
};

class GePlatformInfosManager {
 public:
  static GePlatformInfosManager &GetInstance();

  GePlatformInfosManager(const GePlatformInfosManager &) = delete;
  GePlatformInfosManager &operator=(const GePlatformInfosManager &) = delete;

  /**
   * @brief 获取 PlatformInfos 对象
   * @return 返回裸指针。注意：调用方不需要也严禁 delete 该指针。
   */
  fe::PlatFormInfos* GetPlatformInfos(const std::string &aicore_num,
                                      const std::string &vector_core_num);

  /**
   * @brief 根据 Session 获取 PlatformInfos
   * @return 返回裸指针。如果找不到且无默认值，可能返回 nullptr。
   */
  fe::PlatFormInfos* GetPlatformInfosBySessionSafe(uint64_t session_id);

  void GetSocCoreNum(int32_t &aicore_num, int32_t &vector_core_num) const;
  void SetSocCoreNum(int32_t aicore_num, int32_t vector_core_num);

  void SetSessionCoreNum(uint64_t session_id, const std::string &aicore_num, const std::string &vector_core_num);
  bool GetSessionCoreNum(uint64_t session_id, std::string &aicore_num, std::string &vector_core_num) const;
  void RemoveSession(uint64_t session_id);

  /**
     * @brief 设置默认 PlatFormInfos
     * @param platform_infos 传入对象引用，内部会自动拷贝并管理内存
     */
  void SetDefaultPlatFormInfos(const fe::PlatFormInfos& platform_infos);

  /**
   * @brief 获取默认 PlatFormInfos
   * @return 返回裸指针
   */
  fe::PlatFormInfos* GetDefaultPlatFormInfos() const;

  /**
   * @brief 设置默认 PlatformInfo
   * @param platform_info 传入对象引用，内部会自动拷贝并管理内存
   */
  void SetDefaultPlatformInfo(const fe::PlatformInfo& platform_info);

  /**
   * @brief 获取默认 PlatformInfo
   * @return 返回裸指针
   */
  fe::PlatformInfo* GetDefaultPlatformInfo() const;



 private:
  GePlatformInfosManager() = default;
  ~GePlatformInfosManager() = default;

  std::shared_ptr<fe::PlatFormInfos> CreatePlatformInfosInternal(const std::string &aicore_num,
                                                                 const std::string &vector_core_num);

 private:
  mutable std::shared_timed_mutex mutex_;

  // 修正：Value 必须是 shared_ptr 才能实现享元共享
  std::unordered_map<PlatformKey, std::shared_ptr<fe::PlatFormInfos>, PlatformKeyHash> cache_;

  std::unordered_map<uint64_t, std::pair<std::string, std::string>> session_map_;

  std::shared_ptr<fe::PlatFormInfos> default_platform_infos_;
  std::shared_ptr<fe::PlatformInfo> default_platform_info_;

  int32_t soc_aicore_num_{0};
  int32_t soc_vector_core_num_{0};
};

}  // namespace ge

#endif  // INC_REGISTER_GE_PLATFORM_INFOS_MANAGER_H

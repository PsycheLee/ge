/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef OPTIMIZE_PLATFORM_COMMON_PLATFORM_CONTEXT_H
#define OPTIMIZE_PLATFORM_COMMON_PLATFORM_CONTEXT_H

#include <string>
namespace optimize {
struct PlatformInfo {
  std::string name;
};

class PlatformContext {
 public:
  static PlatformContext &GetInstance() {
    static PlatformContext instance;
    return instance;
  }

  void Initialize(const PlatformInfo &info) {
    if (!initialized_) {
      current_platform_ = info;
      initialized_ = true;
    }
  }

  PlatformContext(const PlatformContext &) = delete;
  PlatformContext &operator=(const PlatformContext &) = delete;
  PlatformContext(PlatformContext &&) = delete;
  PlatformContext &operator=(PlatformContext &&) = delete;

  const PlatformInfo &GetCurrentPlatform() const {
    return current_platform_;
  }

  void Reset() {
    initialized_ = false;
    current_platform_ = {""};
  }

 private:
  PlatformContext() = default;
  PlatformInfo current_platform_;
  bool initialized_ = false;
};
}  // namespace optimize
#endif  // OPTIMIZE_PLATFORM_COMMON_PLATFORM_CONTEXT_H

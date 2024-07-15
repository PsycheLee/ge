/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RT_CACHE_EXECUTOR_OPTION_H
#define AIR_CXX_RT_CACHE_EXECUTOR_OPTION_H

#include "framework/runtime/executor_option/executor_option.h"

namespace gert {
enum class RtCacheMode {
  /**
   * 关闭
   */
  kTurnOff,

  /**
   * 开启HostCache。
   * 若开启此选项，按照输入shape来缓存执行数据，省去部分只依赖输入shape的执行节点（infershape/tiling/malloc等),
   * 节约host调度时间
   */
  kHostCache,

  /**
   * 开启DeviceCache。todo, 待支持以后补充描述。
   */
  kDeviceCache,

  kEnd
};
class VISIBILITY_EXPORT RtCacheExecutorOption : public ExecutorOption {
 public:
  RtCacheExecutorOption() : ExecutorOption(ExecutorType::kHostCache), rt_cache_mode_(RtCacheMode::kTurnOff) {}
  explicit RtCacheExecutorOption(RtCacheMode rt_cache_mode)
      : ExecutorOption(ExecutorType::kHostCache), rt_cache_mode_(rt_cache_mode) {}
  const RtCacheMode &GetCacheMode() const {
    return rt_cache_mode_;
  }

 private:
  /**
   * 动态shape运行时Cache的模式。
   * 启用该模式，会通过缓存运行时数据的方式，提升host/device调度性能。
   */
  RtCacheMode rt_cache_mode_;
};
}  // namespace gert

#endif  // AIR_CXX_RT_CACHE_EXECUTOR_OPTION_H

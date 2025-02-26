/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_UTILS_AUTO_FUSE_CONFIG_H_
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_UTILS_AUTO_FUSE_CONFIG_H_
#include <cstdint>
#include <cstdlib>

namespace ge {
class AutoFuseConfig {
 public:
  struct FusionStrategySolverConfig {
    uint32_t max_fuse_rounds = 10U;  // 尝试融合的最大次数
    int64_t max_proximity = 64;  // 融合节点里原始节点的最小排序和最大排序差值，较大可能会导致内存峰值增加
    size_t max_fusion_size = 64U;  // 融合节点里原始节点最大个数
  };

 public:
  static const AutoFuseConfig &Config();
  static AutoFuseConfig &MutableConfig();

  AutoFuseConfig(const AutoFuseConfig &) = delete;
  AutoFuseConfig &operator=(const AutoFuseConfig &) = delete;
  AutoFuseConfig(AutoFuseConfig &&) = delete;
  AutoFuseConfig &operator=(AutoFuseConfig &&) = delete;

  int64_t GetMaxFusedLoopOps() const {
    return max_fused_loop_ops_;
  }

  int64_t GetMaxFusedLoopLoads() const {
    return max_fused_loop_loads_;
  }

  const FusionStrategySolverConfig &GetFusionStrategySolver() const {
    return fusion_strategy_solver_;
  }

  FusionStrategySolverConfig &GetMutableFusionStrategySolver() {
    return fusion_strategy_solver_;
  }

 private:
  AutoFuseConfig() {}
  static AutoFuseConfig &Instance();
  // Lowering config
  int64_t max_fused_loop_ops_{64};   // loop融合循环节点的最大loop ops数
  int64_t max_fused_loop_loads_{4};  // loop融合循环节点的最大load数
  FusionStrategySolverConfig fusion_strategy_solver_;
};

}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_UTILS_AUTO_FUSE_CONFIG_H_

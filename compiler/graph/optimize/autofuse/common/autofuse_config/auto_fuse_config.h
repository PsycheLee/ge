/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef COMMON_AUTOFUSE_CONFIG_AUTO_FUSE_CONFIG_H_
#define COMMON_AUTOFUSE_CONFIG_AUTO_FUSE_CONFIG_H_
#include <cstdint>
#include <cstdlib>
#include <string>
#include <iostream>
#include <memory>
#include "common/checker.h"
#include "ge_common/ge_api_types.h"

namespace ge {  
// ATT环境变量
constexpr char_t kExperimentalAutofusionAttTilingAlgorithm[] = "experimental_autofusion_att_tiling_algorithm";
constexpr char_t kExperimentalAutofusionAttMaxIterNum[] = "experimental_autofusion_att_max_iter_num";
constexpr char_t kExperimentalAutofusionAttSolutionAccuracyLevel[] =
    "experimental_autofusion_att_solution_accuracy_level";
constexpr char_t kExperimentalAutofusionAttUbRatio[] = "experimental_autofusion_att_ub_ratio";
constexpr char_t kExperimentalAutofusionAttEnableSmallShapeStrategy[] = "experimental_autofusion_att_enable_small_shape_strategy";
template <typename T>
class AutoFuseConfigValue {
 public:
  AutoFuseConfigValue(const T &&t, const std::vector<T> &&valid_range) : default_val_(t), valid_range_(valid_range) {}
  Status SetVal(const T &t) {
    bool valid = false;
    GE_ASSERT_SUCCESS(IsValid(t, valid));
    if (valid) {
      val_ = t;
    } else {
      val_ = default_val_;
    }
    return SUCCESS;
  }
  T GetVal() const {
    return val_;
  }
  Status IsValid(const T &input, bool &is_valid) {
    if constexpr (std::is_integral_v<T>) {
      constexpr int32_t kRangeSize = 2;
      GE_ASSERT_TRUE(valid_range_.size() == kRangeSize,
                     "Error: valid_range must have exactly two elements for int type.");
      int min_val = std::min(valid_range_[0], valid_range_[1]);
      int max_val = std::max(valid_range_[0], valid_range_[1]);
      is_valid = (input >= min_val) && (input <= max_val);
    } else if constexpr (std::is_same_v<T, std::string>) {
      is_valid = std::find(valid_range_.begin(), valid_range_.end(), input) != valid_range_.end();
    }
    return SUCCESS;
  }
 private:
  T val_;
  T default_val_;
  std::vector<T> valid_range_;
};

class AutoFuseConfigBase {
 public:
  AutoFuseConfigBase() = default;
  virtual ~AutoFuseConfigBase() = default;
  virtual Status Init(const std::string &path) {
    (void)path;
    return GRAPH_SUCCESS;
  };
};

class FusionStrategySolverConfig : AutoFuseConfigBase {
 public:
  FusionStrategySolverConfig() = default;
  ~FusionStrategySolverConfig() override = default;
  uint32_t max_fuse_rounds = 10U;  // 尝试融合的最大次数
  int64_t max_proximity = 64;      // 融合节点里原始节点的最小排序和最大排序差值，较大可能会导致内存峰值增加
  size_t max_fusion_size = 64U;    // 融合节点里原始节点最大个数
};

class LoweringStrategyConfig : AutoFuseConfigBase {
 public:
  LoweringStrategyConfig() = default;
  ~LoweringStrategyConfig() override = default;
  int64_t max_fused_loop_ops{64};       // loop融合循环节点的最大loop ops数
  int64_t max_fused_loop_loads{4};      // loop融合循环节点的最大load数
  int64_t max_k_for_vectorize_mm{256};  // 在n=1时，k小于等于该值，则触发将mm转换为mul+reduce的vector计算
};

class AttStrategyConfig : AutoFuseConfigBase {
 public:
  AttStrategyConfig() = default;
  ~AttStrategyConfig() override = default;
  Status Init(const std::string &path) override;
  std::string tiling_algorithm{};  // ATT tiling选择算法(范围：AxesReorder|HighPerf|Golden)
  int64_t max_iter_num{100};       // tiling求解最大迭代次数(过低可能会导致求不出解，过高可能求解时间过长，范围：1-2000)
  int64_t solution_accuracy_level{0};  // 求解的精度，级别越高表示求解精度越高(Kernel性能越好)，当前范围仅有0-1
  int64_t ub_ratio{80};  // ub占用率，百分比，当前范围0-100
  int64_t enable_small_shape_strategy{0};  // 是否开启小shape快速求解策略(0:不开启，1:开启)
};

class AutoFuseConfig {
 public:
  static const AutoFuseConfig &Config();
  static AutoFuseConfig &MutableConfig();

  AutoFuseConfig(const AutoFuseConfig &) = delete;
  AutoFuseConfig &operator=(const AutoFuseConfig &) = delete;
  AutoFuseConfig(AutoFuseConfig &&) = delete;
  AutoFuseConfig &operator=(AutoFuseConfig &&) = delete;
  static const LoweringStrategyConfig &GetLoweringConfig() {
    return Config().lowering_strategy_config_;
  }
  static LoweringStrategyConfig &MutableLoweringConfig() {
    return MutableConfig().lowering_strategy_config_;
  }
  static const FusionStrategySolverConfig &GetFusionStrategySolverConfig() {
    return Config().fusion_strategy_solver_;
  }
  static FusionStrategySolverConfig &MutableFusionStrategySolver() {
    return MutableConfig().fusion_strategy_solver_;
  }
  static const AttStrategyConfig &GetAttStrategyConfig() {
    return Config().att_strategy_config_;
  }
  static AttStrategyConfig &MutableAttStrategyConfig() {
    return MutableConfig().att_strategy_config_;
  }

 private:
  AutoFuseConfig() = default;
  static AutoFuseConfig &Instance();
  LoweringStrategyConfig lowering_strategy_config_;
  FusionStrategySolverConfig fusion_strategy_solver_;
  AttStrategyConfig att_strategy_config_;
};

}  // namespace ge

#endif  // COMMON_AUTOFUSE_CONFIG_AUTO_FUSE_CONFIG_H_

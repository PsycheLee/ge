/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_CAN_FUSE_FUSION_STRATEGY_REGISTRY_H_
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_CAN_FUSE_FUSION_STRATEGY_REGISTRY_H_
#include "fusion_strategy.h"
#include "graph/optimize/autofuse/utils/autofuse_attrs.h"

namespace ge {
class FusionStrategyRegistry {
 public:
  static FusionStrategyRegistry &Instance();

  void Register(std::unique_ptr<FusionStrategy> decider, loop::FuseType fuse_type) {
    fusion_strategy_[(1UL << static_cast<uint64_t>(fuse_type))] = std::move(decider);
    if (default_fusion_strategy_ == nullptr) {
      default_fusion_strategy_ = std::move(ComGraphMakeUnique<FusionStrategy>());
    }
  }
  const std::vector<FusionStrategy *> Get(uint64_t fuse_type) const {
    std::vector<FusionStrategy *> fusion_strategies;
    for (const auto &it : fusion_strategy_) {
      if ((it.first & fuse_type) != 0) {
        fusion_strategies.emplace_back(it.second.get());
      }
    }
    fusion_strategies.emplace_back(default_fusion_strategy_.get());
    return fusion_strategies;
  }

 private:
  FusionStrategyRegistry() = default;
  ~FusionStrategyRegistry() = default;
  FusionStrategyRegistry(const FusionStrategyRegistry &) = delete;
  FusionStrategyRegistry &operator=(const FusionStrategyRegistry &) = delete;

  std::unique_ptr<FusionStrategy> default_fusion_strategy_;
  std::map<uint64_t, std::unique_ptr<FusionStrategy>> fusion_strategy_;
};

#define REGISTER_FUSION_STRATEGY(class_name, fuse_type)                                                          \
  class class_name##Registrar {                                                                                  \
   public:                                                                                                       \
    class_name##Registrar() {                                                                                    \
      FusionStrategyRegistry::Instance().Register(ComGraphMakeUnique<class_name>(), fuse_type);                  \
    }                                                                                                            \
  };                                                                                                             \
  static class_name##Registrar class_name##_registrar_instance
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_CAN_FUSE_FUSION_STRATEGY_REGISTRY_H_

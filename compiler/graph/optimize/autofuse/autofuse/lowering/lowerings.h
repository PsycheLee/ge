/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_LOWERING_H_
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_LOWERING_H_

#include <functional>
#include <memory>
#include <vector>

#include "graph/node.h"
#include "loop_api.h"
#include "autofuse_frame/autofuse_frames.h"

namespace ge {
struct LoweringConfig {
  size_t max_loop_ops = 64U;
  size_t max_loop_loads = 4U;
  size_t max_buffer_readers = 4U;
};
constexpr LoweringConfig kLoweringConfig;

struct AscBackendFuseConfig {
  size_t min_ascend_ir_nodes = 1U;
};
constexpr AscBackendFuseConfig kAscBackendFuseConfig;

const std::string kAscBackend = "AscBackend";
const std::string kAscBackendNoKernelOp = "AscBackendNoKernelOp";

class LoweringManager {
 public:
  static graphStatus LoweringGraphToAscBackend(const ComputeGraphPtr &graph,
                                               const LoweringConfig &config = kLoweringConfig,
                                               const AscBackendFuseConfig &fuse_config = kAscBackendFuseConfig);
  static graphStatus Lowering(const NodePtr &node);
  static graphStatus LoweringGraph(const ComputeGraphPtr &graph, const LoweringConfig &config = kLoweringConfig);
  static graphStatus FusedLoopToAscBackendOp(const ComputeGraphPtr &graph,
                                             const AscBackendFuseConfig &config = kAscBackendFuseConfig, CounterPtr counter = nullptr);
  static graphStatus LiftingOneNodeAscBackendOp(const ComputeGraphPtr &graph);
  static ComputeGraphPtr GetFusedOriginComputeGraph(const AutoFuseAttrs &attrs);

  [[nodiscard]] bool IsLoweringRegistered(const std::string &op_type) const;
  static void Register(const std::string &op_type, const std::function<graphStatus(const NodePtr &)> &lower);

 private:
  LoweringManager() = default;
  ~LoweringManager() = default;

  static LoweringManager &Instance();
  void RegisterImpl(const std::string &op_type, const std::function<graphStatus(const NodePtr &)> &lower);
  graphStatus LowerImpl(const NodePtr &node);
  std::map<std::string, std::function<graphStatus(const NodePtr &)>> lowerings_;
};

graphStatus Broadcast(const std::vector<loop::Index> &indices, loop::Index &broadcasted);
graphStatus LowerPointwise(const NodePtr &node,
                           const std::function<loop::LoopVar(const std::vector<loop::LoopVar> &)> &kernel);
graphStatus LowerReduction(const NodePtr &node, loop::ReduceType reduce_type);

#define REGISTER_LOWERING(T)                           \
  static graphStatus Lowering##T(const NodePtr &node); \
  const static bool kLowering##T##Registered = []() {  \
    LoweringManager::Register(#T, Lowering##T);        \
    return true;                                       \
  }();                                                 \
  static graphStatus Lowering##T(const NodePtr &node)

#define REGISTER_LOWERING_WITH_EXISTED(OP, FUNC) \
  REGISTER_LOWERING(OP) {                        \
    return FUNC(node);                           \
  }

#define REGISTER_POINTWISE_LOWER(OP, LOOP_OP)                                                          \
  REGISTER_LOWERING(OP) {                                                                              \
    return LowerPointwise(node, [](const std::vector<loop::LoopVar> &vars) { return LOOP_OP(vars); }); \
  }

#define REGISTER_REDUCTION_LOWER(OP, REDUCE_TYPE) \
  REGISTER_LOWERING(OP) {                         \
    return LowerReduction(node, REDUCE_TYPE);     \
  }
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_LOWERING_H_

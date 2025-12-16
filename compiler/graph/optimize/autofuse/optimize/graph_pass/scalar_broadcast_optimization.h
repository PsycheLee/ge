/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef OPTIMIZE_PLATFORM_COMMON_GRAPH_PASS_SCALAR_BROADCAST_OPTIMIZATION_H
#define OPTIMIZE_PLATFORM_COMMON_GRAPH_PASS_SCALAR_BROADCAST_OPTIMIZATION_H
#include "base_graph_pass.h"

namespace optimize {
class ScalarBroadcastOptimizationPass final : public BaseGraphPass {
 public:
  ScalarBroadcastOptimizationPass() = default;
  ~ScalarBroadcastOptimizationPass() override = default;
  Status RunPass(ge::AscGraph &graph) override;
  static Status IsNextNodeSupportScalarInput(const ascir::NodeView &brc_node, bool &is_supported);
  static Status GetNodeScalarInputList(const ge::NodePtr &node, std::vector<bool> &is_scalar_list);
};
}  // namespace optimize

#endif  // OPTIMIZE_PLATFORM_COMMON_GRAPH_PASS_SCALAR_BROADCAST_OPTIMIZATION_H

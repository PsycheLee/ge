/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_ASC_IR_LOWERER_H_
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_ASC_IR_LOWERER_H_

#include <functional>
#include <memory>
#include <vector>

#include "graph/node.h"
#include "loop_api.h"
#include "autofuse_frame/autofuse_frames.h"

namespace ge {
class AscIrLowerer {
 public:
  explicit AscIrLowerer(CounterPtr counter = nullptr) : counter_(counter) {}
  graphStatus Lowering(const ComputeGraphPtr &graph);
  graphStatus Lifting(const ComputeGraphPtr &graph) const;

 private:
  bool do_lowered_ = false;
  graphStatus RemoveDirectNodeUnusedEdges(const ComputeGraphPtr &graph);
  graphStatus PruneUnusedNodesAfterLifting(const ge::ComputeGraphPtr &graph) const;
  graphStatus DfxForAscBackendOp(const ComputeGraphPtr &graph) const;
  std::set<NodePtr> replaced_nodes_;
  CounterPtr counter_ = nullptr;
};
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_ASC_IR_LOWERER_H_

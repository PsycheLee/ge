/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/optimize/mem_layout_conflict_optimize/mem_layout_conflict_util.h"
#include "graph/optimize/mem_layout_conflict_optimize/checker/check_register.h"
#include "graph/optimize/mem_layout_conflict_optimize/checker/checker_log.h"
#include "graph/utils/op_type_utils.h"

namespace ge {
namespace {
bool IsInFftsSubGraph(const NodePtr &node) {
  if ((node->GetOwnerComputeGraph() != nullptr) && (node->GetOwnerComputeGraph()->GetParentNode() != nullptr)) {
    const auto parent_node = node->GetOwnerComputeGraph()->GetParentNode();
    if ((parent_node->GetType() == ge::PARTITIONEDCALL) && (parent_node->GetOpDesc() != nullptr)) {
      if (parent_node->GetOpDesc()->HasAttr(ge::ATTR_NAME_FFTS_SUB_GRAPH)
          || parent_node->GetOpDesc()->HasAttr(ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH)) {
        GELOGI("[MemConflict] graph %s is ffts+ subgraph, parent node: %s.",
               node->GetOwnerComputeGraph()->GetName().c_str(), node->GetName().c_str());
        return true;
      }
    }
  }
  return false;
}
}
Status ImmutableOutputAndNoPaddingContinuousInputChecker(CheckFuncContext &context) {
  auto immutable_node_index_io = context.node_a;
  auto continuous_node = context.node_b;
  if (MemLayoutConflictUtil::IsContainTargetType(context.type_b, ANCHOR_ATTR_IMMUTABLE_ADDRESS_OUTPUT)) {
    immutable_node_index_io = context.node_b;
    continuous_node = context.node_a;
  }
  if (IsInFftsSubGraph(continuous_node.node_)) {
    GELOGI("[MemConflict] continuous_node %s is in ffts+ subgraph, skip insert identity. immutable_node: %s, ",
           continuous_node.ToString().c_str(), immutable_node_index_io.ToString().c_str());
    return SUCCESS;
  }

  context.result.insert(continuous_node.node_->GetInDataAnchor(continuous_node.index_));
  GE_MEM_LAYOUT_CONFLICT_LOGI(context, continuous_node);
  return SUCCESS;
}
REGISTER_FUNC(ANCHOR_ATTR_IMMUTABLE_ADDRESS_OUTPUT, ANCHOR_ATTR_NOPADDING_CONTINUOUS_INPUT,
              ImmutableOutputAndNoPaddingContinuousInputChecker);
}  // namespace ge

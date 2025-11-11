/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "reduce_fusion_strategy.h"
#include "can_fuse/backend/backend_utils.h"
#include "utils/autofuse_attrs.h"
#include "can_fuse/strategy/fusion_strategy_registry.h"
#include "utils/not_fuse_reason_code.h"
#include "utils/auto_fuse_config.h"
#include "can_fuse/backend/asc_graph_axis_mapping.h"

namespace ge {
bool ReduceFusionStrategy::CanFuse(const NodePtr &node1, const NodePtr &node2) {
  // reduce不支持水平融合
  if (BackendUtils::IsHorizontal(node1, node2)) {
    GELOGI(
        "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][node1 and node2 have horizontal link, and one "
        "node is Reduce]", node1->GetNamePtr(), node1->GetType().c_str(), node2->GetNamePtr(),
        node2->GetType().c_str(), ge::NotFuseReasonCode(ge::NotFuseReason::kReduceCanNotFuseHorizontal));
    return false;
  }
  // reduce后融合小于等于3个原始图节点的elementwise
  // reduce最多只能向后融合3个elementwise
  // 与reduce后融合的elementwise节点，它的输入有多个的话则不能融合
  const auto attr1 = BackendUtils::GetNodeAutoFuseAttr(node1);
  GE_ASSERT_NOTNULL(attr1);
  const auto attr2 = BackendUtils::GetNodeAutoFuseAttr(node2);
  GE_ASSERT_NOTNULL(attr2);
  if (attr1->HasFuseType(loop::FuseType::kReduction)) {
    uint64_t supported_type = (1UL << static_cast<uint64_t>(loop::FuseType::kPointwise));
    if (attr2->GetAllFuseType() != supported_type) {
      GELOGI(
          "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][Reduce can only backward fuse with "
          "elementwise nodes]",
          node1->GetNamePtr(), node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str(),
          ge::NotFuseReasonCode(ge::NotFuseReason::kReduceCanOnlyBackwardFuse3Elementwise));
      return false;
    }
    const auto config = autofuse::AutoFuseConfig::Config().GetFusionStrategySolver();
    const auto reduce_fused_elementwise_num = attr1->GetReduceFusedElementwiseNodeNum();
    if (reduce_fused_elementwise_num >= config.max_reduce_can_fuse_elementwise_nums) {
      GELOGI(
          "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][Reduce can only backward fuse with at most"
          " 3 elementwise nodes]", node1->GetNamePtr(), node1->GetType().c_str(), node2->GetNamePtr(),
          node2->GetType().c_str(), ge::NotFuseReasonCode(ge::NotFuseReason::kReduceCanOnlyBackwardFuse3Elementwise));
      return false;
    }
    auto fusion_node_size = BackendUtils::GetComputeNodeNumInAscgraph(node2);
    if (fusion_node_size > config.max_compute_nodes_num_in_elementwise_ascgraph) {
      GELOGI(
          "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][In reduce fusion occasion, the elementwise "
          "node has at most 3 sub nodes in ascgraph]", node1->GetNamePtr(), node1->GetType().c_str(),
          node2->GetNamePtr(), node2->GetType().c_str(), ge::NotFuseReasonCode(ge::NotFuseReason::kReduceCanFuseWithin3SubNodes));
      return false;
    }
    if (node2->GetAllInDataAnchorsSize() > 1U && !BackendUtils::IsAllInputFromSameNode(node2)) {
      GELOGI("node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][In reduce fusion occasion, the elementwise "
          "node has more than one input, and all inputs from same node]", node1->GetNamePtr(), node2->GetType().c_str(),
          node2->GetNamePtr(), node2->GetType().c_str(), ge::NotFuseReasonCode(ge::NotFuseReason::kElementwiseHasMoreThanOneInput));
      return false;
    }
    //          data    data
    //           |       |
    //          load    load
    //            \     /
    //              Mul    scalar
    //               |       |
    //             reduce broadcast
    //               \       /
    //                  Mul
    // 上面图中的场景就是下面的Mul是一个elementwise节点，其中一个输入是scalar，但是在lowering阶段，scalar这条边去掉了，所以Mul的输入anchor
    // 只有1个，但是实际上在ascgraph中是有2个，这种场景也不融合。
    if (node2->GetAllInDataAnchorsSize() == 1U && BackendUtils::HasScalarInAscgraph(node2)) {
      GELOGI("node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][In reduce fusion occasion, the elementwise "
          "node only one input anchor, but it has two inputs in ascgraph, the other one input is scalar]",
          node1->GetNamePtr(), node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str(),
          ge::NotFuseReasonCode(ge::NotFuseReason::kElementwiseOnlyOneInDataAnchorButOtherInputIsScalar));
      return false;
    }
  }
  return true;
}
REGISTER_FUSION_STRATEGY(ReduceFusionStrategy, loop::FuseType::kReduction);
}
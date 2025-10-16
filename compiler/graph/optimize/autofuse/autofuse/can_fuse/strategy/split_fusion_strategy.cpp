/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "can_fuse/backend/backend_utils.h"
#include "utils/autofuse_attrs.h"
#include "can_fuse/strategy/fusion_strategy_registry.h"
#include "split_fusion_strategy.h"

namespace ge {
bool SplitFusionStrategy::CanFuse(const NodePtr &node1, const NodePtr &node2) {
  const auto attr1 = BackendUtils::GetNodeAutoFuseAttr(node1);
  GE_ASSERT_NOTNULL(attr1);
  const auto attr2 = BackendUtils::GetNodeAutoFuseAttr(node2);
  GE_ASSERT_NOTNULL(attr2);

  // node2为slice和split类型时，不支持垂直向前融合
  if (BackendUtils::IsVertical(node1, node2) && 
      (attr1->GetFuseType() != loop::FuseType::kSplit && attr2->HasFuseType(loop::FuseType::kSplit))) {
    return CanNotMergeSplit(node1, node2);
  }
  // split不向后融concat
  if (BackendUtils::IsVertical(node1, node2) &&
      (attr1->GetFuseType() == loop::FuseType::kSplit && attr2->HasFuseType(loop::FuseType::kConcat))) {
    return false;
  }
  return true;
}

bool SplitFusionStrategy::CanNotMergeSplit(const NodePtr &node1, const NodePtr &node2) {
  ComputeGraphPtr graph1;
  GE_ASSERT_SUCCESS(BackendUtils::GetNodeFusedGraph(node1, graph1));

  NodeFuseInfo node_fuse_info;
  GE_ASSERT_SUCCESS(node_fuse_info.UpdateNodeFuseInfo(node1, node2));
  for (const auto &subgraph_link: node_fuse_info.GetNode1ToNode2LinkMap()) {
    std::vector<ViewOpAttrInfo> attr_infos;
    if (BackendUtils::CurNodeInputIsSimplestLoad(node2, subgraph_link.second, attr_infos)) {
      GELOGD("node %s(%s) input index(%d) is simplest load, can fuse.", node2->GetName().c_str(),
             node2->GetType().c_str(), subgraph_link.second);
      return true;
    }
  }
  return false;
}

bool SplitFusionStrategy::CanMergeLoop(const NodePtr &node1, const NodePtr &node2) {
  auto attr1 = BackendUtils::GetNodeAutoFuseAttr(node1);
  GE_ASSERT_NOTNULL(attr1);
  auto attr2 = BackendUtils::GetNodeAutoFuseAttr(node2);
  GE_ASSERT_NOTNULL(attr2);
  // split不能循环合并，有FusedAscBackend场景使用HasFuseType判断
  if (!attr2->HasFuseType(loop::FuseType::kPointwise) || !attr2->HasFuseType(loop::FuseType::kSplit)) {
    GELOGI("node1 %s(*) and node2 %s(Split) can not merge.", node1->GetNamePtr(), node2->GetNamePtr());
    return false;
  }
  return true;
}

uint32_t SplitFusionStrategy::GetFusionPairPriority(const NodePtr &node1, const NodePtr &node2) {
  auto attr = BackendUtils::GetNodeAutoFuseAttr(node2);
  GE_ASSERT_NOTNULL(attr);
  uint32_t fusion_priority = kDefaultFusionPriority;
  // 首轮融合才要处理，只有AscBackend场景
  if (attr->GetFuseType() == loop::FuseType::kSplit) {
    fusion_priority = kHighFusionPriority;
    GELOGI("node1 %s(*) and node2 %s(Concat) priority:%u.", node1->GetNamePtr(), node2->GetNamePtr(),
           fusion_priority);
  } else {
    auto attr = BackendUtils::GetNodeAutoFuseAttr(node1);
    GE_ASSERT_NOTNULL(attr);
    if (attr->GetFuseType() == loop::FuseType::kSplit) {
      fusion_priority = kHighFusionPriority;
      GELOGI("node1 %s(Concat) and node2 %s(*) priority:%u.", node1->GetNamePtr(), node2->GetNamePtr(),
             fusion_priority);
    }
  }
  return fusion_priority;
}

REGISTER_FUSION_STRATEGY(SplitFusionStrategy, loop::FuseType::kSplit);
}
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "transpose_fusion_strategy.h"
#include <cstdlib>
#include <string>
#include "can_fuse/backend/backend_utils.h"
#include "utils/autofuse_attrs.h"
#include "can_fuse/strategy/fusion_strategy_registry.h"
#include "utils/not_fuse_reason_code.h"
#include "backend/backend_spec.h"

namespace ge {
bool HasLoad(const NodePtr &node) {
  const auto attr = node->GetOpDesc()->GetAttrsGroup<ge::AutoFuseAttrs>();
  GE_ASSERT_NOTNULL(attr);
  for (const auto &subnode : attr->GetAscGraph()->GetAllNodes()) {
    if (subnode->GetType() == kLoadType) {
      return  true;
    }
  }
  return false;
}

bool TransposeFusionStrategy::CanFuse(const NodePtr &node1, const NodePtr &node2) {
  const auto attr1 = BackendUtils::GetNodeAutoFuseAttr(node1);
  GE_ASSERT_NOTNULL(attr1);
  const auto attr2 = BackendUtils::GetNodeAutoFuseAttr(node2);
  GE_ASSERT_NOTNULL(attr2);

  if (CheckBroadcastNodeFusion(node1, node2, attr1, attr2)) {
    return false;
  }

  return CheckVerticalFusion(node1, node2, attr1, attr2);
}

bool TransposeFusionStrategy::CheckBroadcastNodeFusion(const NodePtr &node1, const NodePtr &node2,
    const AutoFuseAttrs *attr1, const AutoFuseAttrs *attr2) {
  auto const backend_spec = optimize::BackendSpec::GetInstance();
  uint32_t transpose_mode = backend_spec->transpose_mode;
  if (transpose_mode == static_cast<uint32_t>(optimize::TransposeMode::TRANSPOSE_MODE_UNNORMAL)) {
    return false;
  }

  if (BackendUtils::IsOnlyPointwise(node1) &&
      attr2->HasFuseType(loop::FuseType::kTranspose) &&
      (!BackendUtils::IsNodeAllInputsAreSimplestLoad(node1))) {
    GELOGD("Transpose don't support fusion with Broadcast type node.");
    return true;
  }
  if (BackendUtils::IsOnlyPointwise(node2) &&
      attr1->HasFuseType(loop::FuseType::kTranspose) &&
      (!BackendUtils::IsNodeAllInputsAreSimplestLoad(node2))) {
    GELOGD("Transpose don't support fusion with Broadcast type node.");
    return true;
  }
  return false;
}

bool TransposeFusionStrategy::CheckVerticalFusion(const NodePtr &node1, const NodePtr &node2,
    const AutoFuseAttrs *attr1, const AutoFuseAttrs *attr2) {
  if (!BackendUtils::IsVertical(node1, node2)) {
    return false;
  }

  if (attr1->HasFuseType(loop::FuseType::kTranspose) && BackendUtils::IsOnlyPointwise(node2)) {
    return true;
  }

  if (node1->GetOutAllNodes().size() > 1UL) {
    GELOGD("Node1 %s with single output and multiple refs, do not support fuse with Transpose.", node1->GetNamePtr());
    return false;
  }
  if (!HasLoad(node1)) {
    GELOGD("No LoadType in Node1 %s, do not support fuse with Transpose.", node1->GetNamePtr());
    return false;
  }
  if (BackendUtils::IsOnlyPointwise(node1) && attr2->HasFuseType(loop::FuseType::kTranspose)) {
    return true;
  }

  GELOGI("node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s]"
         "Transpose can only undergo vertical fusion with Pointwise.",
         node1->GetName().c_str(), node1->GetType().c_str(),
         node2->GetName().c_str(), node2->GetType().c_str(),
         ge::NotFuseReasonCode(ge::NotFuseReason::kTransposeCanNotFuseWithNotPointWise));
  return false;
}
REGISTER_FUSION_STRATEGY(TransposeFusionStrategy, loop::FuseType::kTranspose);
}
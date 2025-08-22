/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include "utils/not_fuse_reason_code.h"
#include "transpose_fusion_strategy.h"

namespace ge {
bool TransposeFusionStrategy::CanFuse(const NodePtr &node1, const NodePtr &node2) {
  const auto attr1 = BackendUtils::GetNodeAutoFuseAttr(node1);
  GE_ASSERT_NOTNULL(attr1);
  const auto attr2 = BackendUtils::GetNodeAutoFuseAttr(node2);
  GE_ASSERT_NOTNULL(attr2);

  // transpose只能和elementwise融合
  uint64_t supported_type = (1UL << static_cast<uint64_t>(loop::FuseType::kPointwise));
  if (attr1->HasFuseType(loop::FuseType::kTranspose) && (attr2->GetAllFuseType() == supported_type)) {
    return true;
  }
  if ((attr1->GetAllFuseType() == supported_type) && attr2->HasFuseType(loop::FuseType::kTranspose)) {
    return true;
  }
  GELOGI(
      "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][one node is Transpose and another node is not "
      "Pointwise, Transpose can only fuse with Pointwise]", node1->GetName().c_str(), node1->GetType().c_str(),
      node2->GetName().c_str(), node2->GetType().c_str(), ge::NotFuseReasonCode(ge::NotFuseReason::kTransposeCanNotFuseWithNotPointWise));
  return false;
}
REGISTER_FUSION_STRATEGY(TransposeFusionStrategy, loop::FuseType::kTranspose);
}
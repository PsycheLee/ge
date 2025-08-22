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
  return true;
}
REGISTER_FUSION_STRATEGY(ReduceFusionStrategy, loop::FuseType::kReduction);
}
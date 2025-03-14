/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "fusion_strategy.h"
#include "can_fuse/backend/backend_utils.h"
#include "utils/autofuse_attrs.h"

namespace ge {
bool FusionStrategy::CanFuse(const NodePtr &node1, const NodePtr &node2) {
  GELOGI("node1 %s(*) and node2 %s(*) can fuse.", node1->GetNamePtr(), node2->GetNamePtr());
  return true;
}

bool FusionStrategy::CanMergeLoop(const NodePtr &node1, const NodePtr &node2) {
  GELOGI("node1 %s(*) and node2 %s(*) can merge loop.", node1->GetNamePtr(), node2->GetNamePtr());
  return true;
}

uint32_t FusionStrategy::GetFusionPairPriority(const NodePtr &node1, const NodePtr &node2) {
  GELOGI("node1 %s(*) and node2 %s(*) priority:%u.", node1->GetNamePtr(), node2->GetNamePtr(), kDefaultFusionPriority);
  return kDefaultFusionPriority;
}
}  // namespace ge

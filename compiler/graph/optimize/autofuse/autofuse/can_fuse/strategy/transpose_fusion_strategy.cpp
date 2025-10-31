/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "transpose_fusion_strategy.h"
#include <cstdlib>
#include <string>
#include "can_fuse/backend/backend_utils.h"
#include "utils/autofuse_attrs.h"
#include "can_fuse/strategy/fusion_strategy_registry.h"
#include "utils/not_fuse_reason_code.h"
#include "backend/backend_spec.h"

namespace ge {
bool TransposeFusionStrategy::CanFuse(const NodePtr &node1, const NodePtr &node2) {
  const auto attr1 = BackendUtils::GetNodeAutoFuseAttr(node1);
  GE_ASSERT_NOTNULL(attr1);
  const auto attr2 = BackendUtils::GetNodeAutoFuseAttr(node2);
  GE_ASSERT_NOTNULL(attr2);
  constexpr uint64_t pointwise_type = (1UL << static_cast<uint64_t>(loop::FuseType::kPointwise));
  auto const backend_spec = optimize::BackendSpec::GetInstance();
  uint32_t transpose_mode = backend_spec->transpose_mode;
  if (transpose_mode == static_cast<uint32_t>(optimize::TransposeMode::TRANSPOSE_MODE_UNNORMAL)) { // 1:非normal模式
    // A5支持transpose向后融合elementwise
    if (attr1->HasFuseType(loop::FuseType::kTranspose) && attr2->HasFuseType(loop::FuseType::kTranspose)) {
      return false;
    }
    // transpose融合elementwise
    if (attr1->HasFuseType(loop::FuseType::kTranspose) && (attr2->GetAllFuseType() == pointwise_type)) {
      return true;
    }
    if ((attr1->GetAllFuseType() == pointwise_type) && attr2->HasFuseType(loop::FuseType::kTranspose)) {
      return true;
    }
    GELOGI(
        "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][In A5 mode, "
        "Transpose can only undergo vertical fusion with Pointwise."
        , node1->GetName().c_str(), node1->GetType().c_str(),
        node2->GetName().c_str(), node2->GetType().c_str(),
        ge::NotFuseReasonCode(ge::NotFuseReason::kTransposeCanNotFuseWithNotPointWise));
    return false;
  }
  // transpose只能和elementwise融合(A3默认行为)
  if (attr1->HasFuseType(loop::FuseType::kTranspose) && (attr2->GetAllFuseType() == pointwise_type)) {
    return true;
  }
  if ((attr1->GetAllFuseType() == pointwise_type) && attr2->HasFuseType(loop::FuseType::kTranspose)) {
    return true;
  }
  GELOGI(
      "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][one node is Transpose and another node is not "
      "Pointwise, Transpose can only fuse with Pointwise]", node1->GetName().c_str(), node1->GetType().c_str(),
      node2->GetName().c_str(), node2->GetType().c_str(),
      ge::NotFuseReasonCode(ge::NotFuseReason::kTransposeCanNotFuseWithNotPointWise));
  return false;
}
REGISTER_FUSION_STRATEGY(TransposeFusionStrategy, loop::FuseType::kTranspose);
}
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
#include "slice_split_fusion_strategy.h"

namespace ge {
bool SliceSplitFusionStrategy::CanFuse(const NodePtr &node1, const NodePtr &node2) {
  const auto attr1 = BackendUtils::GetNodeAutoFuseAttr(node1);
  GE_ASSERT_NOTNULL(attr1);
  const auto attr2 = BackendUtils::GetNodeAutoFuseAttr(node2);
  GE_ASSERT_NOTNULL(attr2);
  // node2为slice和split类型时，不支持垂直向前融合
  if (BackendUtils::IsVertical(node1, node2) && 
      (attr1->GetFuseType() != loop::FuseType::kSliceSplit && attr2->HasFuseType(loop::FuseType::kSliceSplit))) {
    GELOGD("node1 %s(not Split/Slice) and node2 %s(Split/Slice) can not fuse", node1->GetName().c_str(),
           node2->GetName().c_str());
    return false;
  }
  if (BackendUtils::IsVertical(node1, node2) &&
      attr1->GetFuseType() == loop::FuseType::kSliceSplit && !attr2->HasFuseType(loop::FuseType::kSliceSplit)) {
    GELOGI("node1 name is %s, type is %s.", node1->GetName().c_str(), node1->GetType().c_str());
    auto buffer = node1->GetOutDataAnchor(0).get();
    GE_ASSERT_NOTNULL(buffer);
    const auto desc = buffer->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(buffer->GetIdx());
    GE_ASSERT_NOTNULL(desc);
    const auto sym_attr = desc->GetAttrsGroup<SymbolicDescAttr>();
    GE_ASSERT_NOTNULL(sym_attr);
    std::vector<Expression> output_dims = sym_attr->symbolic_tensor.GetOriginSymbolShape().GetDims();
    GE_ASSERT_TRUE(output_dims.size() > 0, "node [%s] output end dim is 0.", node1->GetName().c_str());
    auto index = output_dims.size() - 1;
    GELOGI("slice op output end dim is %s.", output_dims[index].Serialize().get());
    if (output_dims[index] == Symbol(1)) {
      return false;
    }
  }
  return true;
}
REGISTER_FUSION_STRATEGY(SliceSplitFusionStrategy, loop::FuseType::kSliceSplit);
}
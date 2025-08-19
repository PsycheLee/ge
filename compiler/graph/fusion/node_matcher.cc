/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#include <cstring>
#include "node_matcher.h"
#include "graph/utils/constant_utils.h"
#include "graph/utils/op_type_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/type_utils.h"
#include "common/ge_common/debug/ge_log.h"
#include "common/checker.h"
#include "common/math/math_util.h"

namespace ge {
namespace fusion{
namespace {
template<typename T>
bool IsTensorDataEqualWith(ConstGeTensorPtr &a_tensor, ConstGeTensorPtr &b_tensor, size_t shape_size) {
  const auto *a_value = reinterpret_cast<const T *>(a_tensor->GetData().data());
  const auto *b_value = reinterpret_cast<const T *>(b_tensor->GetData().data());
  for (size_t i = 0U; i < shape_size; ++i) {
    if(!IsEqualWith(a_value[i], b_value[i])) {
      return false;
    }
  }
  return true;
}
// todo make user decide match logic of const value to support more datatype expand in the future
bool IsValueEqualWith(ConstGeTensorPtr &a_tensor, ConstGeTensorPtr &b_tensor) {
  const auto &a_tensor_desc = a_tensor->GetTensorDesc();
  const auto &b_tensor_desc = b_tensor->GetTensorDesc();

  if (!TensorUtils::IsShapeEqual(a_tensor_desc.GetShape(), b_tensor_desc.GetShape())) {
    return false;
  }

  if (a_tensor_desc.GetDataType() != b_tensor_desc.GetDataType()) {
    return false;
  }

  if (a_tensor->GetData().GetSize() != b_tensor->GetData().GetSize()) {
    return false;
  }
  const size_t ele_count = a_tensor_desc.GetShape().IsScalar() ? 1U : a_tensor_desc.GetShape().GetShapeSize();
  switch (a_tensor_desc.GetDataType()) {
    case ge::DT_INT32:
      return IsTensorDataEqualWith<int32_t>(a_tensor, b_tensor, ele_count);
    case ge::DT_UINT32:
      return IsTensorDataEqualWith<uint32_t>(a_tensor, b_tensor, ele_count);
    case ge::DT_INT64:
      return IsTensorDataEqualWith<int64_t>(a_tensor, b_tensor, ele_count);
    case ge::DT_FLOAT:
      return IsTensorDataEqualWith<float>(a_tensor, b_tensor, ele_count);
    case ge::DT_DOUBLE:
      return IsTensorDataEqualWith<double>(a_tensor, b_tensor, ele_count);
    default:
      GELOGW("Not support tensor match with datatype of %s, please try customize tensor match if needed",
             TypeUtils::DataTypeToSerialString(a_tensor_desc.GetDataType()).c_str());
      return false;
  }
}

// todo make user decide if find node cross subgraph
NodePtr GetRealConst(const NodePtr &node) {
  if (ConstantUtils::IsRealConst(node->GetOpDesc())) {
    return node;
  } else if (OpTypeUtils::IsSubgraphInnerData(node->GetOpDesc())){
    auto real_node = ge::NodeUtils::GetInNodeCrossSubgraph(node);
    GE_ASSERT_NOTNULL(real_node);
    if (!ConstantUtils::IsRealConst(real_node->GetOpDesc())) {
      GELOGI("[Matching][Const]The type of %s is not constant.", real_node->GetTypePtr());
      return nullptr;
    }
    return real_node;
  }
  return nullptr;
}
} // namespace
bool ConstantWithValueMatcher::IsMatch(const NodePtr &p_node, const NodePtr &t_node) const {
  auto real_const = GetRealConst(t_node);
  if (real_const == nullptr) {
    return false;
  }

  ConstGeTensorPtr p_tensor;
  if (!ConstantUtils::GetWeight(p_node->GetOpDesc(), 0, p_tensor)) {
    // no weight in pattern, only match type in t_node
    return true;
  }

  ConstGeTensorPtr t_tensor;
  if (!ConstantUtils::GetWeight(real_const->GetOpDesc(), 0, t_tensor)) {
    GELOGW("[Matching][Const]%s has no weight which is invalid const.", t_node->GetNamePtr());
    return false;
  }
  return IsValueEqualWith(p_tensor, t_tensor);
}

bool NormalNodeMatcher::IsMatch(const NodePtr &p_node, const NodePtr &t_node) const {
  const auto &p_node_type = p_node->GetTypePtr();
  const auto &t_node_type = t_node->GetTypePtr();
  // todo make op type fuzzy
  // todo check ir attr if needed
  return strcmp(p_node_type, t_node_type) == 0;
}

bool ConstantMatcher::IsMatch(const NodePtr &p_node, const NodePtr &t_node) const {
  (void) p_node;
  return ConstantUtils::IsRealConst(t_node->GetOpDesc());
}
}  // namespace fusion
}  // namespace ge

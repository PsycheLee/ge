/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "lowering_impl.h"
#include "common/checker.h"
#include "graph_metadef/graph/debug/ge_util.h"
#include "graph/debug/ge_op_types.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "backend/backend_spec.h"
#include "can_fuse/backend/backend_utils.h"
#include "lowering/asc_lowerer/loop_common.h"

namespace ge {
using namespace autofuse;
namespace {
constexpr int transpose_two_perms = 2;
constexpr int transpose_three_perms = 3;
constexpr int transpose_four_perms = 4;
constexpr int transpose_five_perms = 5;
using Permutation = std::vector<int64_t>;
const std::set<Permutation> SUPPORTED_TWO_PERMS = {
    {1,0}
};
const std::set<Permutation> SUPPORTED_THREE_PERMS = {
    {0,2,1},
    {1,0,2},
    {1,2,0},
    {2,0,1},
    {2,1,0}
};
const std::set<Permutation> SUPPORTED_FOUR_PERMS = {
    {0,1,3,2},
    {0,2,1,3},
    {0,2,3,1},
    {0,3,1,2},
    {0,3,2,1},
    {1,0,2,3},
    {1,2,0,3},
    {1,2,3,0},
    {2,0,1,3},
    {2,1,0,3},
    {2,3,0,1},
    {2,3,1,0},
    {3,0,1,2},
    {3,1,2,0},
    {3,2,0,1}
};

bool IsPermSupported(const Permutation &perm, uint32_t transpose_mode) {
  if (transpose_mode == static_cast<uint32_t>(optimize::TransposeMode::TRANSPOSE_MODE_UNNORMAL)) { // 1:非normal模式
    // 先直接判断是否小于等于5维，后续添加合轴后的维度判断
    return perm.size() <= transpose_five_perms;
  }
  switch (perm.size()) {
    case transpose_two_perms:
      return SUPPORTED_TWO_PERMS.find(perm) != SUPPORTED_TWO_PERMS.end();
    case transpose_three_perms:
      return SUPPORTED_THREE_PERMS.find(perm) != SUPPORTED_THREE_PERMS.end();
    case transpose_four_perms:
      return SUPPORTED_FOUR_PERMS.find(perm) != SUPPORTED_FOUR_PERMS.end();
    default:
      return false;
  }
}

graphStatus GetTransposePerms(const NodePtr &node, std::vector<int64_t> &perm) {
  if (!AttrUtils::GetListInt(node->GetOpDesc(), "perm", perm)) {
    const auto op = ge::OpDescUtils::CreateOperatorFromNode(node);
    ge::Tensor perm_tensor;
    GE_WARN_ASSERT(op.GetInputConstData("perm", perm_tensor) == ge::SUCCESS,
                   "Skip lowering node %s, as: Failed to get perm dim", node->GetNamePtr());

    const std::vector<int64_t> dims = perm_tensor.GetTensorDesc().GetShape().GetDims();
    GE_WARN_ASSERT(dims.size() == 1U,
                   "Skip lowering node %s, as: Perm dims(%zu) is not 1.", node->GetNamePtr(), dims.size());
    GE_WARN_ASSERT(perm_tensor.GetData() != nullptr,
                   "Skip lowering node %s, as: Perm dims value is null.", node->GetNamePtr());

    const ge::DataType tensor_dtype = perm_tensor.GetTensorDesc().GetDataType();
    for (int64_t i = 0L; i < dims[0]; ++i) {
      if (tensor_dtype == ge::DT_INT32) {
        int32_t axis = *reinterpret_cast<const int32_t *>(perm_tensor.GetData() + i * sizeof(int32_t));
        perm.emplace_back(axis);
      } else if (tensor_dtype == ge::DT_INT64) {
        int64_t axis = *reinterpret_cast<const int64_t *>(perm_tensor.GetData() + i * sizeof(int64_t));
        perm.emplace_back(axis);
      } else {
        GE_WARN_ASSERT(false, "Skip lowering node %s, as: Multiples must be int32 or int64", node->GetNamePtr());
      }
    }
  }
  return GRAPH_SUCCESS;
}
}

graphStatus LowerTranspose(const NodePtr &node) {
  //暂时添加环境变量控制是否启用
  if (!ge::AutoFuseConfig::LoweringConfig().experimental_lowering_transpose) {
    GELOGI(
        "Skip lowering node %s, you can enable it by setting AUTOFUSE_FLAGS=\"--autofuse_enable_pass=transpose\""
        " and unsetting AUTOFUSE_FLAGS=\"--autofuse_disable_pass=transpose\"",
        node->GetNamePtr());
    return GRAPH_FAILED;
  }

  const auto x_anchor = node->GetInDataAnchor(0);
  GE_ASSERT_NOTNULL(x_anchor);
  auto src = x_anchor->GetPeerOutAnchor();
  if (src != nullptr) {
    loop::GetKernelBox(src).Realize();
  }
  std::vector<ge::Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS,
                 "Skip lowering node %s, as: Failed to get input shape.", node->GetNamePtr());
  auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  const ge::DataType input_dtype = desc->GetDataType();
  if (input_dtype != DT_FLOAT16 && input_dtype != DT_FLOAT) {
    GELOGI("Skip lowering node %s, as input dtype is not float32 or float16, not lowering.", node->GetNamePtr());
    return GRAPH_FAILED;
  }

  auto x = loop::Load(node->GetInDataAnchor(0));
  std::vector<int64_t> perm;
  auto ret = GetTransposePerms(node, perm);
  if (ret != GRAPH_SUCCESS) {
    return ret;
  }

  const auto backend_spec = optimize::BackendSpec::GetInstance();
  GE_CHECK_NOTNULL(backend_spec);
  uint32_t transpose_mode = backend_spec->transpose_mode;
  auto transpose_can_lower = IsPermSupported(perm, transpose_mode);
  if (transpose_can_lower != true) {
    GELOGI("dims or perm is not supported, not lowering.");
    return GRAPH_FAILED;
  }
  x = loop::Transpose(x, dims, perm);
  loop::Store(node->GetOutDataAnchor(0), x).Realize();
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING_WITH_EXISTED(Transpose, LowerTranspose);
REGISTER_LOWERING_WITH_EXISTED(TransposeD, LowerTranspose);
}
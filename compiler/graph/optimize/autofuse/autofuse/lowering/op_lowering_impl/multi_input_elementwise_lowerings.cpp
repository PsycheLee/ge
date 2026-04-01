/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
 */

#include "lowering_impl.h"
#include <iomanip>
#include <sstream>
#include "common/checker.h"
#include "graph_metadef/graph/debug/ge_util.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/debug/ge_op_types.h"
#include "graph/graph.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "utils/autofuse_attrs.h"
#include "utils/autofuse_utils.h"
#include "utils/auto_fuse_config.h"
#include "lowering/asc_lowerer/asc_overrides.h"
#include "lowering/asc_lowerer/loop_common.h"
#include "lowering/op_helper/stridedslice.h"
#include "backend/backend_spec.h"
#include "can_fuse/backend/backend_utils.h"
#include "lowering/op_helper/cube.h"

namespace ge {
using namespace autofuse;
namespace {
}
REGISTER_LOWERING(AddN) {
  loop::Index broadcasted;
  std::vector<loop::Index> indices;
  for (auto &in_anchor : node->GetAllInDataAnchors()) {
    auto src = in_anchor->GetPeerOutAnchor();
    GE_WARN_ASSERT(src != nullptr,
                   "Skip lowering node %s, as: Input anchor is nullptr", node->GetName().c_str());
    auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
    GE_ASSERT_NOTNULL(desc);
    auto sym_attr = desc->GetAttrsGroup<SymbolicDescAttr>();
    GE_WARN_ASSERT(sym_attr != nullptr,
                   "Skip lowering node %s, as: No symbolic desc attr.", node->GetName().c_str());
    indices.emplace_back(sym_attr->symbolic_tensor.GetOriginSymbolShape().GetDims());
  }
  GE_ASSERT_GRAPH_SUCCESS(Broadcast(indices, broadcasted));

  auto sum = loop::Broadcast(loop::Load(node->GetInDataAnchor(0)), indices[0], broadcasted);
  for (size_t i = 1U; i < node->GetAllInDataAnchorsSize(); i++) {
    sum = loop::Add(
        sum, loop::Broadcast(loop::Load(node->GetInDataAnchor(static_cast<int32_t>(i))), indices[i], broadcasted));
  }
  loop::Store(node->GetOutDataAnchor(0), sum);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(ClipByValue) {
  loop::Index broadcasted;
  std::vector<loop::Index> indices;

  auto x = node->GetInDataAnchor(0);
  GE_ASSERT_NOTNULL(x);
  auto y = node->GetInDataAnchor(1);
  GE_ASSERT_NOTNULL(y);
  auto z = node->GetInDataAnchor(2);
  GE_ASSERT_NOTNULL(z);

  auto input_tensor = x->GetPeerOutAnchor();
  auto clip_value_min = y->GetPeerOutAnchor();
  auto clip_value_max = z->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(input_tensor);
  GE_ASSERT_NOTNULL(clip_value_min);
  GE_ASSERT_NOTNULL(clip_value_max);
  std::vector<Expression> input_tensor_dims;
  std::vector<Expression> clip_value_min_dims;
  std::vector<Expression> clip_value_max_dims;
  GE_WARN_ASSERT(loop::GetBufferShape(input_tensor, input_tensor_dims) == GRAPH_SUCCESS,
                 "Skip lowering node %s, as: Failed to get input_tensor shape.", node->GetNamePtr());
  GE_WARN_ASSERT(loop::GetBufferShape(clip_value_min, clip_value_min_dims) == GRAPH_SUCCESS,
                 "Skip lowering node %s, as: Failed to get clip_value_min shape.", node->GetNamePtr());
  GE_WARN_ASSERT(loop::GetBufferShape(clip_value_max, clip_value_max_dims) == GRAPH_SUCCESS,
                 "Skip lowering node %s, as: Failed to get clip_value_max shape.", node->GetNamePtr());

  auto UnsqueezeToMatchRank = [&](loop::LoopVar tensor, std::vector<Expression> &dims) {
    if (dims.size() < input_tensor_dims.size()) {
      const size_t num_unsqueeze = input_tensor_dims.size() - dims.size();
      for (size_t i = 0U; i < num_unsqueeze; i++) {
        tensor = loop::Unsqueeze(tensor, static_cast<int64_t>(i));
        dims.emplace(dims.begin(), Symbol(1));
      }
    }
    return tensor;
  };

  auto clip_value_min_tensor = UnsqueezeToMatchRank(loop::Load(y), clip_value_min_dims);
  auto clip_value_max_tensor = UnsqueezeToMatchRank(loop::Load(z), clip_value_max_dims);

  indices.emplace_back(input_tensor_dims);
  indices.emplace_back(clip_value_min_dims);
  indices.emplace_back(clip_value_max_dims);

  GE_WARN_ASSERT_GRAPH_SUCCESS(Broadcast(indices, broadcasted));
  constexpr size_t clip_value_min_idx = 1U;
  constexpr size_t clip_value_max_idx = 2U;
  auto clip_value_min_var = loop::Broadcast(clip_value_min_tensor, indices[clip_value_min_idx], broadcasted);
  auto clip_value_max_var = loop::Broadcast(clip_value_max_tensor, indices[clip_value_max_idx], broadcasted);

  auto minimum = loop::Minimum(loop::Load(x), clip_value_max_var);
  (void)loop::Store(node->GetOutDataAnchor(0), loop::Maximum(minimum, clip_value_min_var));
  return GRAPH_SUCCESS;
}
}
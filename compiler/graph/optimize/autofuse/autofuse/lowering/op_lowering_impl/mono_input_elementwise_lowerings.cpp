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

REGISTER_LOWERING(Cast) {
  auto x = loop::Load(node->GetInDataAnchor(0));
  int32_t data_type = 0;
  GE_ASSERT_TRUE(ge::AttrUtils::GetInt(node->GetOpDesc(), "dst_type", data_type));
  GE_WARN_ASSERT(static_cast<ge::DataType>(data_type) != ge::DT_BOOL,
                 "Skip lowering node %s, as: Dst type no support bool.", node->GetName().c_str());
  loop::Store(node->GetOutDataAnchor(0), loop::Cast(x, static_cast<ge::DataType>(data_type)));
  return GRAPH_SUCCESS;
}
REGISTER_LOWERING(Square) {
  auto x = loop::Load(node->GetInDataAnchor(0));
  loop::Store(node->GetOutDataAnchor(0), loop::Mul(x, x));
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(SquaredDifference) {
  auto kernel = [](const std::vector<loop::LoopVar> &vars) -> loop::LoopVar {
    auto sub = loop::Sub(vars[0], vars[1]);
    return loop::Mul(sub, sub);
  };
  return LowerPointwise(node, kernel);
}

REGISTER_LOWERING(ZerosLike) {
  LOWERING_WARN_RECORD_REASON(node->GetOutNodesSize() == 1U, node, "Node single out anchor has multi-reference");
  auto after_node = node->GetOutNodes().at(0);
  GE_ASSERT_NOTNULL(after_node);
  LOWERING_WARN_RECORD_REASON(find(reduce_types.begin(), reduce_types.end(), after_node->GetType()) == reduce_types.end(),
    node, "After node is reduce type, fuse them is meaningless");
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  GE_ASSERT_NOTNULL(src->GetOwnerNode());
  GE_ASSERT_NOTNULL(src->GetOwnerNode()->GetOpDesc());
  auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  GE_ASSERT_NOTNULL(desc);
  auto dtype = desc->GetDataType();
  std::vector<Expression> dims;
  LOWERING_WARN_RECORD_REASON(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS,
    node, "Failed to get input shape.");

  loop::LoopVar scalar_var = loop::Scalar("0", dtype);
  std::vector<loop::BroadcastOp::DimKind> status(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  status.resize(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  (void)loop::Store(node->GetOutDataAnchor(0), loop::Broadcast(scalar_var, status));
  return GRAPH_SUCCESS;
}

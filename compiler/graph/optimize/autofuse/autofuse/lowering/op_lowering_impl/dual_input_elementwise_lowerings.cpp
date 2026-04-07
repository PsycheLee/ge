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

REGISTER_LOWERING(BiasAdd) {
  std::vector<Expression> dims;
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  LOWERING_WARN_RECORD_REASON(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS,
    node, "Failed to get input shape.");
  std::string data_format;
  GE_ASSERT(AttrUtils::GetStr(node->GetOpDesc(), "data_format", data_format));

  int32_t offset = -1;
  if (data_format == "NHWC") {
    offset = dims.size() - 1;
  } else if (data_format == "NCHW") {
    offset = dims.size() - 3;
  } else {
    GELOGI("biasAdd data format can only be NHWC or NCHW.");
    return GRAPH_FAILED;
  }

  std::vector<loop::BroadcastOp::DimKind> status;
  status.resize(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  status[offset] = loop::BroadcastOp::DimKind::NORMAL;
  std::vector<loop::LoopVar> vars = {loop::Load(node->GetInDataAnchor(0)),
                                     loop::Broadcast(loop::Load(node->GetInDataAnchor(1)), status)};
  auto out_anchor = node->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(out_anchor);
  (void)loop::Store(out_anchor, loop::Add(vars));
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(Fill) {
  auto after_node = node->GetOutNodes().at(0);
  GE_ASSERT_NOTNULL(after_node);
  LOWERING_WARN_RECORD_REASON(find(reduce_types.begin(), reduce_types.end(), after_node->GetType()) == reduce_types.end(),
    node, "After node is reduce type, fuse them is meaningless");
  std::vector<loop::Index> indices;
  std::vector<Expression> src_dims;
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(1));
  auto src = node->GetInDataAnchor(1)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  LOWERING_WARN_RECORD_REASON(loop::GetBufferShape(src, src_dims) == GRAPH_SUCCESS,
    node, "Failed to get 1-input shape.");
  indices.emplace_back(src_dims);

  std::vector<Expression> dims;
  LOWERING_WARN_RECORD_REASON(loop::GetBufferShape(node->GetOutDataAnchor(0), dims) == GRAPH_SUCCESS,
    node, "Failed to get output shape.");
  indices.emplace_back(dims);
  loop::Index broadcast;
  LOWERING_WARN_RECORD_REASON(Broadcast(indices, broadcast) == GRAPH_SUCCESS, node, "Failed to do broadcast.");
  (void)loop::Store(node->GetOutDataAnchor(0),
                    loop::Broadcast(loop::Load(node->GetInDataAnchor(1)), src_dims, broadcast));
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(SigmoidGrad) {
  auto x = node->GetInDataAnchor(0);
  GE_ASSERT_NOTNULL(x);
  auto y = node->GetInDataAnchor(1);
  GE_ASSERT_NOTNULL(y);
  auto src = x->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  GE_ASSERT_NOTNULL(src->GetOwnerNode());
  GE_ASSERT_NOTNULL(src->GetOwnerNode()->GetOpDesc());
  auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  GE_ASSERT_NOTNULL(desc);
  auto dtype = desc->GetDataType();
  auto sub_x = loop::Sub(loop::Scalar("1", dtype), loop::Load(x));
  auto mul_x = loop::Mul(loop::Load(x), sub_x);
  (void)loop::Store(node->GetOutDataAnchor(0), loop::Mul(mul_x, loop::Load(y)));
  return GRAPH_SUCCESS;
}
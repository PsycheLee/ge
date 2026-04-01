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
#include "graph/debug/ge_attr_define.h"
#include "graph/debug/ge_op_types.h"
#include "graph/graph.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "utils/autofuse_utils.h"
#include "lowering/asc_lowerer/loop_common.h"

namespace ge {
using namespace autofuse;
namespace {

// 检查是否因为尾轴太小而跳过lowering
// 返回true表示应该跳过，false表示继续lowering
static bool ShouldSkipLoweringForSmallLastAxis(const NodePtr &node,
                                              const std::vector<Expression> &src_dims,
                                              const std::vector<size_t> &reduce_axes_u,
                                              const InDataAnchorPtr &reduce_anchor) {
  // 输入tensor的dim>1
  if (src_dims.size() <= 1) {
    return false;
  }

  const size_t last_axis_idx = src_dims.size() - 1;
  const size_t second_last_axis_idx = src_dims.size() - 2;

  // 检查尾轴和倒数第二个轴是否不同（即是否在reduce_axes中只有一个）
  bool last_axis_in_reduce = std::find(reduce_axes_u.begin(), reduce_axes_u.end(), last_axis_idx) != reduce_axes_u.end();
  bool second_last_axis_in_reduce = std::find(reduce_axes_u.begin(), reduce_axes_u.end(), second_last_axis_idx) != reduce_axes_u.end();
  // 当尾轴和倒数第二个轴不同时
  if (last_axis_in_reduce != second_last_axis_in_reduce) {
    // 获取尾轴的大小
    const auto &last_axis_expr = src_dims[last_axis_idx];
    // 判断是否为常量表达式
    if (!last_axis_expr.IsConstExpr()) {
      // 如果不是常量，无法判断，不跳过
      return false;
    }

    // 获取输入数据类型大小
    ge::DataType input_dtype = ge::DT_FLOAT;
    const auto input_op_desc = reduce_anchor->GetPeerOutAnchor()->GetOwnerNode()->GetOpDesc();
    if (input_op_desc != nullptr && input_op_desc->GetOutputDescPtr(0) != nullptr) {
      input_dtype = input_op_desc->GetOutputDescPtr(0)->GetDataType();
    }
    size_t dtype_size = ge::GetSizeByDataType(input_dtype);

    // 先用IsConstExpr判断是否为常量，再用GetConstValue获取值
    int64_t last_axis_size = 0;
    (void)last_axis_expr.GetConstValue(last_axis_size);

    // 判断尾轴大小乘以dtypesize < 64时，返回true（跳过lowering）
    if (last_axis_size > 0 && (static_cast<size_t>(last_axis_size) * dtype_size < 64ULL)) {
      GELOGI("Skip lowering node %s, as: Last axis size[%ld] * dtype_size[%zu] < 64.",
               node->GetNamePtr(), last_axis_size, dtype_size);
      return true;
    }
  }

  return false;
}

graphStatus GetReduceDims(const NodePtr &node, std::vector<int64_t> &reduce_axes, const std::string &input = "axes",
                          const std::string &attr = "axes") {
  size_t num_inputs = node->GetAllInDataAnchorsSize();
  if (num_inputs == 1U) {
    LOWERING_WARN_RECORD_REASON(AttrUtils::GetListInt(node->GetOpDesc(), attr, reduce_axes), node,
                                "Failed to get listint attr :%s", attr.c_str());
    return GRAPH_SUCCESS;
  }
  GE_ASSERT(num_inputs == 2U);
  const auto op = ge::OpDescUtils::CreateOperatorFromNode(node);
  ge::Tensor axes_tensor;
  LOWERING_WARN_RECORD_REASON(op.GetInputConstData(input.c_str(), axes_tensor) == ge::SUCCESS, node,
                              "GetInputConstData failed, input is dynamic axes");

  const std::vector<int64_t> dims = axes_tensor.GetTensorDesc().GetShape().GetDims();
  LOWERING_WARN_RECORD_REASON(dims.size() <= 1U, node, "Reduce axis must be a scalar or vector");
  const int64_t num_axes = dims.empty() ? 1 : dims[0];
  LOWERING_WARN_RECORD_REASON(num_axes >= 0, node, "Reduce axis must be positive");
  LOWERING_WARN_RECORD_REASON(axes_tensor.GetData() != nullptr, node, "Input axes tensor is null");

  ge::DataType tensor_dtype = axes_tensor.GetTensorDesc().GetDataType();
  for (int64_t i = 0; i < num_axes; ++i) {
    if (tensor_dtype == ge::DT_INT32) {
      int32_t axis = *reinterpret_cast<const int32_t *>(axes_tensor.GetData() + i * sizeof(int32_t));
      reduce_axes.emplace_back(axis);
    } else if (tensor_dtype == ge::DT_INT64) {
      int64_t axis = *reinterpret_cast<const int64_t *>(axes_tensor.GetData() + i * sizeof(int64_t));
      reduce_axes.emplace_back(axis);
    } else {
      LOWERING_WARN_RECORD_REASON(false, node, "Reduce axis must be int32 or int64");
    }
  }

  return GRAPH_SUCCESS;
}
}

graphStatus LowerReduction(const NodePtr &node, loop::ReduceType reduce_type) {
  std::vector<int64_t> reduce_axes;
  string input = "axes";
  if (node->GetAllInDataAnchorsSize() == 2U) {
    auto op_desc = node->GetOpDesc();
    GE_ASSERT(op_desc != nullptr);
    input = op_desc->GetInputNameByIndex(1U);
  }
  // 不需要重复打印跳过lowering日志，这里不需要再用 LOWERING_WARN_RECORD_REASON 宏
  GE_WARN_ASSERT(GetReduceDims(node, reduce_axes, input) == GRAPH_SUCCESS);
  const auto reduce_anchor = node->GetInDataAnchor(0);
  GE_ASSERT_NOTNULL(reduce_anchor);
  std::vector<Expression> src_dims;
  LOWERING_WARN_RECORD_REASON(loop::GetBufferShape(reduce_anchor, src_dims) == GRAPH_SUCCESS, node,
                              "Input %s has no sym shape", loop::BufferName(reduce_anchor).c_str());
  const auto out_anchor = node->GetOutDataAnchor(0);
  std::vector<Expression> dst_dims;
  LOWERING_WARN_RECORD_REASON(loop::GetBufferShape(out_anchor, dst_dims) == GRAPH_SUCCESS, node,
                              "Output %s no sym shape",	loop::BufferName(out_anchor).c_str());
  vector<size_t> reduce_axes_u;
  for (auto reduce_dim : reduce_axes) {
    if (reduce_dim < 0) {
      LOWERING_WARN_RECORD_REASON(reduce_dim + static_cast<int64_t>(src_dims.size()) >= 0, node,
                                 "Reduce axis %ld over rank %zu", reduce_dim, src_dims.size());
      reduce_dim += static_cast<int64_t>(src_dims.size());
    }
    LOWERING_WARN_RECORD_REASON(
      reduce_dim >= 0 && static_cast<size_t>(reduce_dim) < src_dims.size(), node,
      "Reduce axis %ld must >=0 and within rank %zu", reduce_dim, src_dims.size());
    reduce_axes_u.emplace_back(static_cast<size_t>(reduce_dim));
  }

  // 检查是否需要跳过lowering：当输入tensor的dim>1，并且尾轴和倒数第二个轴不同时为A轴或者R轴
  // 判断尾轴大小乘以dtypesize < 64时，返回true（跳过lowering）
  // 调用函数内未调用记录宏，故此处需要
  LOWERING_WARN_RECORD_REASON(
    !ShouldSkipLoweringForSmallLastAxis(node, src_dims, reduce_axes_u, reduce_anchor), node, "Last axis is too small");

  (void)loop::StoreReduction(reduce_type, out_anchor, loop::Load(reduce_anchor), src_dims, reduce_axes_u);
  return GRAPH_SUCCESS;
}

REGISTER_REDUCTION_LOWER(ReduceSum, loop::ReduceType::SUM);
REGISTER_REDUCTION_LOWER(ReduceSumD, loop::ReduceType::SUM);
REGISTER_REDUCTION_LOWER(ReduceMean, loop::ReduceType::MEAN);
REGISTER_REDUCTION_LOWER(ReduceMeanD, loop::ReduceType::MEAN);
REGISTER_REDUCTION_LOWER(ReduceMax, loop::ReduceType::MAX);
REGISTER_REDUCTION_LOWER(ReduceMaxD, loop::ReduceType::MAX);
REGISTER_REDUCTION_LOWER(ReduceMin, loop::ReduceType::MIN);
REGISTER_REDUCTION_LOWER(ReduceMinD, loop::ReduceType::MIN);
REGISTER_REDUCTION_LOWER(ReduceProd, loop::ReduceType::PROD);
REGISTER_REDUCTION_LOWER(ReduceProdD, loop::ReduceType::PROD);

REGISTER_LOWERING(BiasAddGrad) {
  std::vector<Expression> dims;
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  LOWERING_WARN_RECORD_REASON(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS,
                              node, "Failed to get 0-input shape");
  std::string data_format;
  GE_ASSERT(AttrUtils::GetStr(node->GetOpDesc(), "data_format", data_format));
  size_t offset = 0U;
  if (data_format == "NCHW") {
    GE_ASSERT(dims.size() >= 3U);
    offset = dims.size() - 3U;
  } else if (data_format == "NHWC") {
    GE_ASSERT(!dims.empty());
    offset = dims.size() - 1U;
  } else {
    GELOGI("BiasAddGrad data format can only be NHWC or NCHW.");
    return GRAPH_FAILED;
  }
  std::vector<size_t> reduced_axis;
  for (size_t i = 0U; i < dims.size(); i++) {
    if (i != offset) {
      reduced_axis.emplace_back(i);
    }
  }
  auto x = loop::Load(node->GetInDataAnchor(0));
  loop::StoreReduction(loop::ReduceType::SUM, node->GetOutDataAnchor(0), x, dims, reduced_axis);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(L2Loss) {
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  GE_ASSERT_NOTNULL(src->GetOwnerNode());
  GE_ASSERT_NOTNULL(src->GetOwnerNode()->GetOpDesc());
  auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  GE_ASSERT_NOTNULL(desc);
  auto dtype = desc->GetDataType();
  auto x1 = loop::Load(node->GetInDataAnchor(0));
  auto square_res = loop::Mul(x1, x1);
  vector<Expression> dims;
  LOWERING_WARN_RECORD_REASON(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS,
                              node, "Failed to get 0-input shape");
  std::vector<loop::BroadcastOp::DimKind> status(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  status.resize(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  loop::LoopVar scalar_value = loop::Scalar("0.5", dtype);
  auto scalar_value_brc = loop::Broadcast(scalar_value, status);
  auto mul_res = loop::Mul(square_res, scalar_value_brc);
  std::vector<size_t> reduced_axis;
  for (size_t i = 0U; i < dims.size(); i++) {
    reduced_axis.emplace_back(i);
  }
  loop::StoreReduction(loop::ReduceType::SUM, node->GetOutDataAnchor(0), mul_res, dims, reduced_axis);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(LayerNormBetaGammaBackpropV2) {
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(1));
  auto dy = loop::Load(node->GetInDataAnchor(0));
  auto res_for_gamma = loop::Load(node->GetInDataAnchor(1));
  auto mul = loop::Mul(dy, res_for_gamma);
  std::vector<loop::Index> indices;
  std::vector<ge::Expression> dy_dims;
  std::vector<ge::Expression> res_for_gamma_dims;
  auto src_dy = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src_dy);
  LOWERING_WARN_RECORD_REASON(loop::GetBufferShape(src_dy, dy_dims) == GRAPH_SUCCESS,
                              node, "Failed to get 0-th input symbol");
  auto src_res_for_gamma = node->GetInDataAnchor(1)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src_res_for_gamma);
  LOWERING_WARN_RECORD_REASON(loop::GetBufferShape(src_res_for_gamma, res_for_gamma_dims) == GRAPH_SUCCESS,
                              node, "Failed to get 0-th input symbol");
  indices.emplace_back(dy_dims);
  indices.emplace_back(res_for_gamma_dims);
  loop::Index mul_shape;
  Broadcast(indices, mul_shape);

  // dy_shape compare with output_shape for get the reduce_axis. dy_shape [s0, s1, s2]  output_shape[s0, s1]
  // reduce_axis[2]
  std::vector<size_t> reduce_axis;
  std::vector<Expression> output_dims;
  vector<int64_t> shape_gamma;
  AttrUtils::GetListInt(node->GetOpDesc(), "shape_gamma", shape_gamma);
  auto it = find(shape_gamma.begin(), shape_gamma.end(), -1);
  if (it == shape_gamma.end()) {
    for (size_t i = 0; i < shape_gamma.size(); i++) {
      reduce_axis.emplace_back(i);
    }
  } else {
    for (size_t i = 0; i < shape_gamma.size(); i++) {
      if (shape_gamma[i] == -1) {
        reduce_axis.emplace_back(i);
      }
    }
  }

  auto pd_gamma = loop::StoreReduction(loop::ReduceType::SUM, node->GetOutDataAnchor(0), mul, mul_shape, reduce_axis);
  auto pd_beta = loop::StoreReduction(loop::ReduceType::SUM, node->GetOutDataAnchor(1), dy, dy_dims, reduce_axis);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(SquareSumV1) {
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto x_anchor = loop::Load(node->GetInDataAnchor(0));
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  std::vector<int64_t> axis;
  GE_ASSERT(AttrUtils::GetListInt(node->GetOpDesc(), "axis", axis));

  auto pow = loop::Mul(x_anchor, x_anchor);
  std::vector<ge::Expression> dims;
  LOWERING_WARN_RECORD_REASON(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS,
                              node, "Failed to get 0-th input symbol");
  int32_t dim_num = dims.size();
  std::vector<size_t> reduce_axis;

  for (size_t i = 0; i < axis.size(); i++) {
    int64_t dim = axis[i] < 0 ? static_cast<int64_t>(dim_num) + axis[i] : axis[i];
    reduce_axis.emplace_back(static_cast<size_t>(dim));
  }

  loop::StoreReduction(loop::ReduceType::SUM, node->GetOutDataAnchor(0), pow, dims, reduce_axis);
  return GRAPH_SUCCESS;
}
}
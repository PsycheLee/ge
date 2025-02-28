/* Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <cstdlib>
#include <cstdint>
#include "graph/compute_graph.h"
#include "exe_graph/runtime/infer_symbol_shape_context.h"
#include "common/checker.h"
#include "common/types.h"
#include "graph/symbolic.h"
#include "register/op_impl_registry.h"
#include "register/op_impl_register_v2_impl.h"

namespace ge {
namespace {
const size_t kStridedSliceXInputIdx = 0;
const size_t kStridedSliceBeginInputIdx = 1;
const size_t kStridedSliceEndInputIdx = 2;
const size_t kStridedSliceStridesInputIdx = 3;
const size_t kStridedSliceBeginMaskIdx = 0;
const size_t kStridedSliceEndMaskIdx = 1;
const size_t kStridedSliceEllipsisMaskIdx = 2;
const size_t kStridedSliceNewAxisMaskIdx = 3;
const size_t kStridedSliceShrinkMaskIdx = 4;
const int32_t kStridedSliceNewAxis = -2;
const int32_t kStridedSliceShrinkAxis = -1;

struct StridedSliceProcContext {
  gert::SymbolShape intput_shape;
  std::vector<int64_t> input_begin_value;
  std::vector<int64_t> input_end_value;
  std::vector<int64_t> input_strides_value;
  uint64_t begin_mask;
  uint64_t end_mask;
  uint64_t ellipsis_mask;
  uint64_t new_axis_mask;
  uint64_t shrink_axis_mask;
  int32_t ellipsis_idx;
  int32_t ellipsis_range;
  std::vector<int64_t> new_shape;
  std::vector<int64_t> new_begin;
  std::vector<int64_t> new_end;
  std::vector<int64_t> new_strides;
};

graphStatus GetConstIntFromExpression(const Expression &expr, DataType dt, int64_t &value) {
  if (dt == DT_INT32) {
    int32_t tmp_value = 0;
    GE_ASSERT_TRUE(expr.GetConstValue<int32_t>(tmp_value));
    value = static_cast<int64_t>(tmp_value);
  } else if (dt == DT_INT64) {
    GE_ASSERT_TRUE(expr.GetConstValue<int64_t>(value));
  } else {
    GELOGE(PARAM_INVALID, "dt must in [int32, int64]");
    return ge::PARAM_INVALID;
  }
  return ge::GRAPH_SUCCESS;
}

bool StridedSliceGetValueList(const gert::SymbolTensor &input_tensor, DataType dt, std::vector<int64_t> &res) {
  res.reserve(input_tensor.GetSymbolicValue()->size());
  for (const auto &expr : *input_tensor.GetSymbolicValue()) {
    int64_t value;
    if (GetConstIntFromExpression(expr, dt, value) == GRAPH_SUCCESS) {
      res.push_back(value);
    } else {
      return false;
    }
  }
  return true;
}

bool StridedSliceIsBitSet(const uint64_t mask, const int32_t i) {
  uint64_t bit_i = static_cast<uint64_t>(1) << i;
  return (bit_i & mask) != 0U;
}
graphStatus StridedSliceGetInputs(gert::InferSymbolShapeContext *context, StridedSliceProcContext &proc_context) {
  auto shape_begin = context->GetInputSymbolShape(kStridedSliceBeginInputIdx);
  GE_ASSERT_NOTNULL(shape_begin);
  auto shape_end = context->GetInputSymbolShape(kStridedSliceEndInputIdx);
  GE_ASSERT_NOTNULL(shape_end);
  auto shape_strides = context->GetInputSymbolShape(kStridedSliceStridesInputIdx);
  GE_ASSERT_NOTNULL(shape_strides);
  auto tensor_begin = context->GetInputSymbolTensor(kStridedSliceBeginInputIdx);
  GE_ASSERT_NOTNULL(tensor_begin);
  auto tensor_end = context->GetInputSymbolTensor(kStridedSliceEndInputIdx);
  GE_ASSERT_NOTNULL(tensor_end);
  auto tensor_strides = context->GetInputSymbolTensor(kStridedSliceStridesInputIdx);
  GE_ASSERT_NOTNULL(tensor_strides);
  // 校验begin end strides为向量
  GE_ASSERT_TRUE(shape_begin->GetDimNum() == 1);
  GE_ASSERT_TRUE(shape_end->GetDimNum() == 1);
  GE_ASSERT_TRUE(shape_strides->GetDimNum() == 1);
  // 校验begin end strides长度相同且不能为符号
  auto begin_range = tensor_begin->GetSymbolicValue()->size();
  GE_ASSERT_EQ(begin_range, tensor_end->GetSymbolicValue()->size());
  GE_ASSERT_EQ(begin_range, tensor_strides->GetSymbolicValue()->size());
  // 校验begin不为空且长度不超过input
  GE_ASSERT_TRUE(begin_range > 0 && begin_range <= proc_context.intput_shape.GetDimNum());
  GE_ASSERT_TRUE(StridedSliceGetValueList(
      *tensor_begin, context->GetInputDesc(kStridedSliceBeginInputIdx)->GetDataType(), proc_context.input_begin_value));
  GE_ASSERT_TRUE(StridedSliceGetValueList(*tensor_end, context->GetInputDesc(kStridedSliceEndInputIdx)->GetDataType(),
                                          proc_context.input_end_value));
  GE_ASSERT_TRUE(StridedSliceGetValueList(*tensor_strides,
                                          context->GetInputDesc(kStridedSliceStridesInputIdx)->GetDataType(),
                                          proc_context.input_strides_value));
  return SUCCESS;
}

graphStatus StridedSliceGetAttrs(gert::InferSymbolShapeContext *context, StridedSliceProcContext &proc_context) {
  auto attrs = context->GetAttrs();
  GE_ASSERT_NOTNULL(attrs);
  auto mask_begin = attrs->GetAttrPointer<int64_t>(kStridedSliceBeginMaskIdx);
  GE_ASSERT_NOTNULL(mask_begin);
  auto mask_end = attrs->GetAttrPointer<int64_t>(kStridedSliceEndMaskIdx);
  GE_ASSERT_NOTNULL(mask_end);
  auto mask_ellipsis = attrs->GetAttrPointer<int64_t>(kStridedSliceEllipsisMaskIdx);
  GE_ASSERT_NOTNULL(mask_ellipsis);
  auto mask_new_axis = attrs->GetAttrPointer<int64_t>(kStridedSliceNewAxisMaskIdx);
  GE_ASSERT_NOTNULL(mask_new_axis);
  auto mask_shrink_axis = attrs->GetAttrPointer<int64_t>(kStridedSliceShrinkMaskIdx);
  GE_ASSERT_NOTNULL(mask_shrink_axis);
  proc_context.begin_mask = static_cast<uint64_t>(*mask_begin);
  proc_context.end_mask = static_cast<uint64_t>(*mask_end);
  proc_context.ellipsis_mask = static_cast<uint64_t>(*mask_ellipsis);
  proc_context.new_axis_mask = static_cast<uint64_t>(*mask_new_axis);
  proc_context.shrink_axis_mask = static_cast<uint64_t>(*mask_shrink_axis);
  // 如果设置了ellipsis_mask
  if (proc_context.ellipsis_mask != 0U) {
    // 校验ellipsis_mask只能有一位为1
    GE_ASSERT_TRUE((proc_context.ellipsis_mask & (proc_context.ellipsis_mask - 1)) == 0U);
    // 屏蔽对应位置的new_axis_mask和shrink_mask，将ellplsis_mask取反后跟new_axis_mask、shrink_axis_mask想与
    proc_context.new_axis_mask &= ~proc_context.ellipsis_mask;
    proc_context.shrink_axis_mask &= ~proc_context.ellipsis_mask;
  }
  return SUCCESS;
}

void StridedSliceProcEllipsisMask(StridedSliceProcContext &context) {
  if (context.ellipsis_idx == 0U) {
    return;
  }
  auto begin_len = context.input_begin_value.size();
  for (int32_t i = 0; i < static_cast<int32_t>(begin_len); ++i) {
    if (StridedSliceIsBitSet(context.ellipsis_mask, i)) {
      context.ellipsis_idx = i;
      break;
    }
  }
  context.ellipsis_range = context.intput_shape.GetDimNum() - begin_len;
}

void StridedSliceProcNewAxisMask(StridedSliceProcContext &context) {
  // 处理new_axis_mask，分为两部分：
  // 如果新增的维度在ellipsis位之前，直接插入一个为1的维度即可
  // 如果新增的维度在ellipsis之后，由于ellipsis屏蔽的影响，新增维度需要往后移动一段区间，如果移动的距离大于此时shape的长度，
  // 直接在最后面插入一个为1的维度

  // 新shape初始话为input大小
  auto input_dim_num = context.intput_shape.GetDimNum();
  for (int32_t i = 0; i < static_cast<int32_t>(input_dim_num); ++i) {
    context.new_shape.push_back(i);
  }
  if (context.new_axis_mask == 0U) {
    return;
  }
  int32_t begin_len = context.input_begin_value.size();
  if (context.ellipsis_mask == 0U) {
    for (int32_t i = 0; i < begin_len; ++i) {
      if (StridedSliceIsBitSet(context.new_axis_mask, i)) {
        context.new_shape.insert(context.new_shape.begin() + i, kStridedSliceNewAxis);
      }
    }
    return;
  }

  int32_t new_axis_num = 0;
  // 计算需要新增多少维度
  for (int32_t i = 0; i < begin_len; ++i) {
    if (StridedSliceIsBitSet(context.new_axis_mask, i)) {
      new_axis_num++;
    }
  }
  // ellipsis_idx前新增维度
  for (int32_t i = 0; i < context.ellipsis_idx; ++i) {
    if (StridedSliceIsBitSet(context.new_axis_mask, i)) {
      context.new_shape.insert(context.new_shape.begin() + i, kStridedSliceNewAxis);
    }
  }
  // ellipsis_idx后新增维度，由于ellipsis的屏蔽效果需要跳过一定维度
  context.ellipsis_range += new_axis_num;
  for (int32_t i = context.ellipsis_idx + 1; i < begin_len; ++i) {
    if (StridedSliceIsBitSet(context.new_axis_mask, i)) {
      auto idx = i + context.ellipsis_range;
      if (idx >= static_cast<int32_t>(context.new_shape.size())) {
        context.new_shape.push_back(kStridedSliceNewAxis);
      } else {
        context.new_shape.insert(context.new_shape.begin() + idx, kStridedSliceNewAxis);
      }
    }
  }
}

void StridedSliceProcNormalInputs(StridedSliceProcContext &context, int32_t idx) {
  // 处理begin
  // todo 如果stride为负数，需要设置为range
  if (StridedSliceIsBitSet(context.begin_mask, idx)) {
    context.new_begin.push_back(0);
  } else {
    context.new_begin.push_back(context.input_begin_value[idx]);
  }
  // 处理end，-1代表取对应维度的range
  // todo 如果stride为负数需要设置为0
  if (StridedSliceIsBitSet(context.end_mask, idx)) {
    context.new_end.push_back(-1);
  } else {
    context.new_end.push_back(context.input_end_value[idx]);
  }
  context.new_strides.push_back(context.input_strides_value[idx]);
}
void StridedSliceProcDefInputs(StridedSliceProcContext &context) {
  context.new_begin.push_back(0);
  context.new_end.push_back(-1);
  context.new_strides.push_back(1);
}
// 处理begin end strides
void StridedSliceProcInputs(StridedSliceProcContext &context) {
  // 处理ellipsis_mask，ellipsis对应的区间begin end strides设置为[0, -1, 1]，标识使用原shape数据
  // todo 如果begin end，需要归一化
  // 如果begin end为负需要加上range归一化成正数，如果归一化后仍然为负数，需要归一化成0
  // 如果begin end大于range需要归一化成range
  // 保证begin end: [0, range]
  // 如果没有设置ellipsis_mask
  if (context.ellipsis_mask == 0U) {
    int32_t i = 0;
    for (; i < static_cast<int32_t>(context.input_begin_value.size()); ++i) {
      StridedSliceProcNormalInputs(context, i);
    }
    for (; i < static_cast<int32_t>(context.new_shape.size()); ++i) {
      StridedSliceProcDefInputs(context);
    }
  } else {
    // [0, ellipsis_idx)
    for (int32_t i = 0; i < context.ellipsis_idx; ++i) {
      StridedSliceProcNormalInputs(context, i);
    }
    // [ellipsis_idx, ellipsis_idx + ellipsis_len]
    for (int32_t i = 0; i < context.ellipsis_range + 1; ++i) {
      StridedSliceProcDefInputs(context);
    }
    // (ellipsis_idx + ellipsis_len, new_shape.size())
    for (int32_t i = context.ellipsis_idx + 1; i < static_cast<int32_t>(context.input_begin_value.size()); ++i) {
      StridedSliceProcNormalInputs(context, i);
    }
  }
}
bool StridedSliceIsShrinkSet(uint64_t shrink_axis_mask, int32_t i, const std::vector<int64_t> &new_shape) {
  return StridedSliceIsBitSet(shrink_axis_mask, i) && new_shape[i] != kStridedSliceNewAxis;
}
void StridedSliceProcShrinkMask(StridedSliceProcContext &context) {
  if (context.shrink_axis_mask == 0U) {
    return;
  }
  // 处理shrink_mask
  if (context.ellipsis_mask == 0U) {
    for (int32_t i = 0; i < static_cast<int32_t>(context.input_begin_value.size()); ++i) {
      if (StridedSliceIsShrinkSet(context.shrink_axis_mask, i, context.new_shape)) {
        context.new_shape[i] = kStridedSliceShrinkAxis;
      }
    }
  } else {
    for (int32_t i = 0; i < context.ellipsis_idx; ++i) {
      if (StridedSliceIsShrinkSet(context.shrink_axis_mask, i, context.new_shape)) {
        context.new_shape[i] = kStridedSliceShrinkAxis;
      }
    }
    for (int32_t i = context.ellipsis_idx + 1; i < static_cast<int32_t>(context.input_begin_value.size()); ++i) {
      if (StridedSliceIsShrinkSet(context.shrink_axis_mask, i, context.new_shape)) {
        context.new_shape[i + context.ellipsis_range] = kStridedSliceShrinkAxis;
      }
    }
  }
}

void StridedSliceCalOutputSym(const Expression &begin_sym, const Expression &end_sym, int64_t stride_val,
                              gert::SymbolShape *output) {
  if (begin_sym == end_sym) {
    output->AppendDim(Symbol(0));
  } else {
    // (begin - end - 1) / stride + 1
    auto stride_sym = Symbol(stride_val);
    auto out_dim_num = ((end_sym - begin_sym - Symbol(1)) / stride_sym) + Symbol(1);
    output->AppendDim(out_dim_num);
  }
}

void StridedSliceProcOutput(StridedSliceProcContext &context, gert::SymbolShape *output) {
  for (int32_t i = 0; i < static_cast<int32_t>(context.new_shape.size()); ++i) {
    auto val = context.new_shape[i];
    if (val >= 0) {
      auto begin_val = context.new_begin[i];
      auto end_val = context.new_end[i];
      auto stride_val = context.new_strides[i];
      if (begin_val == 0 && end_val == -1 && stride_val == 1) {
        output->AppendDim(context.intput_shape.GetDim(val));
      } else {
        auto begin_sym = Symbol(begin_val);
        Expression end_sym = end_val != -1 ? Symbol(end_val) : context.intput_shape.GetDim(val);
        StridedSliceCalOutputSym(begin_sym, end_sym, stride_val, output);
      }
    } else if (val == kStridedSliceNewAxis) {
      output->AppendDim(Symbol(1));
    }
  }
}

// todo 目前只做一种简单的情况，begin end stride合法，即：
// begin end stride均为正数(begin可以为0)
// begin <= end <= range
graphStatus InferShape4StridedSlice(gert::InferSymbolShapeContext *context) {
  auto shape_x = context->GetInputSymbolShape(kStridedSliceXInputIdx);
  GE_ASSERT_NOTNULL(shape_x);
  StridedSliceProcContext proc_context;
  proc_context.intput_shape = *shape_x;
  GE_ASSERT_SUCCESS(StridedSliceGetInputs(context, proc_context), "Get inputs failed");
  GE_ASSERT_SUCCESS(StridedSliceGetAttrs(context, proc_context), "Get attrs failed");
  StridedSliceProcEllipsisMask(proc_context);
  StridedSliceProcNewAxisMask(proc_context);
  StridedSliceProcInputs(proc_context);
  StridedSliceProcShrinkMask(proc_context);
  auto shape_output = context->GetOutputSymbolShape(0);
  GE_ASSERT_NOTNULL(shape_output);
  StridedSliceProcOutput(proc_context, shape_output);
  return GRAPH_SUCCESS;
}

IMPL_OP_INFER_SYMBOL_SHAPE(StridedSlice).InferSymbolShape(InferShape4StridedSlice);
}  // namespace
}  // namespace ge
/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
const size_t kStridedSliceXInputIdx = 0U;
const size_t kStridedSliceBeginInputIdx = 0U;
const size_t kStridedSliceEndInputIdx = 1U;
const size_t kStridedSliceStridesInputIdx = 2U;
const size_t kStridedSliceBeginMaskIdx = 3U;
const size_t kStridedSliceEndMaskIdx = 4U;
const size_t kStridedSliceEllipsisMaskIdx = 5U;
const size_t kStridedSliceNewAxisMaskIdx = 6U;
const size_t kStridedSliceShrinkMaskIdx = 7U;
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

bool StridedSliceIsBitSet(const uint64_t mask, const int32_t i) {
  uint64_t bit_i = static_cast<uint64_t>(1) << i;
  return (bit_i & mask) != 0U;
}

graphStatus StridedSliceGetInputs(gert::InferSymbolShapeContext *context, StridedSliceProcContext &proc_context) {
  auto attrs = context->GetAttrs();
  GE_ASSERT_NOTNULL(attrs);
  auto shape_begin = attrs->GetListInt(kStridedSliceBeginInputIdx);
  GE_ASSERT_NOTNULL(shape_begin);
  auto shape_end = attrs->GetListInt(kStridedSliceEndInputIdx);
  GE_ASSERT_NOTNULL(shape_end);
  auto shape_strides = attrs->GetListInt(kStridedSliceStridesInputIdx);
  GE_ASSERT_NOTNULL(shape_strides);
  auto begin_range = shape_begin->GetSize();
  GE_ASSERT_EQ(begin_range, shape_end->GetSize());
  GE_ASSERT_EQ(begin_range, shape_strides->GetSize());
  GE_ASSERT_TRUE(begin_range > 0 && begin_range <= proc_context.intput_shape.GetDimNum());
  for (size_t i = 0; i < begin_range; i++) {
    int64_t expr_value = 0;
    expr_value = shape_begin->GetData()[i];
    proc_context.input_begin_value.push_back(expr_value);
  }
  for (size_t i = 0; i < shape_end->GetSize(); i++) {
    int64_t expr_value = 0;
    expr_value = shape_end->GetData()[i];
    proc_context.input_end_value.push_back(expr_value);
  }
  for (size_t i = 0; i < shape_strides->GetSize(); i++) {
    int64_t expr_value = 0;
    expr_value = shape_strides->GetData()[i];
    proc_context.input_strides_value.push_back(expr_value);
  }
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
  if (proc_context.ellipsis_mask != 0U) {
    GE_ASSERT_TRUE((proc_context.ellipsis_mask & (proc_context.ellipsis_mask - 1U)) == 0U);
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
  for (int32_t i = 0; i < begin_len; ++i) {
    if (StridedSliceIsBitSet(context.new_axis_mask, i)) {
      new_axis_num++;
    }
  }
  for (int32_t i = 0; i < context.ellipsis_idx; ++i) {
    if (StridedSliceIsBitSet(context.new_axis_mask, i)) {
      context.new_shape.insert(context.new_shape.begin() + i, kStridedSliceNewAxis);
    }
  }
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
  if (StridedSliceIsBitSet(context.begin_mask, idx)) {
    context.new_begin.push_back(0);
  } else {
    context.new_begin.push_back(context.input_begin_value[idx]);
  }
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

void StridedSliceProcInputs(StridedSliceProcContext &context) {
  if (context.ellipsis_mask == 0U) {
    int32_t i = 0;
    for (; i < static_cast<int32_t>(context.input_begin_value.size()); ++i) {
      StridedSliceProcNormalInputs(context, i);
    }
    for (; i < static_cast<int32_t>(context.new_shape.size()); ++i) {
      StridedSliceProcDefInputs(context);
    }
  } else {
    for (int32_t i = 0; i < context.ellipsis_idx; ++i) {
      StridedSliceProcNormalInputs(context, i);
    }
    for (int32_t i = 0; i < context.ellipsis_range + 1; ++i) {
      StridedSliceProcDefInputs(context);
    }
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

graphStatus InferShape4StridedSliceD(gert::InferSymbolShapeContext *context) {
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

IMPL_OP_INFER_SYMBOL_SHAPE(StridedSliceD).InferSymbolShape(InferShape4StridedSliceD);
} // namespace
} // namespace ge
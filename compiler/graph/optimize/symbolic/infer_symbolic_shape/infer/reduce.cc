/* Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <cstdlib>
#include "graph/compute_graph.h"
#include "exe_graph/runtime/infer_symbol_shape_context.h"
#include "common/checker.h"
#include "common/types.h"
#include "graph/symbolic.h"
#include "register/op_impl_registry.h"
#include "graph/utils/type_utils.h"
#include "register/op_impl_register_v2_impl.h"

namespace ge {
namespace {
template <typename T1, typename T2>
bool IsDimValid(const T1 shape_size, const T2 dim_value) {
  int64_t minimum_num = static_cast<int64_t>(shape_size) * static_cast<int64_t>(-1);
  int64_t maximum_num = static_cast<int64_t>(shape_size) - 1;
  return static_cast<int64_t>(dim_value) >= minimum_num && static_cast<int64_t>(dim_value) <= maximum_num;
}

template <typename T>
graphStatus ReduceDimsWithoutKeepDims(const gert::SymbolShape *x_shape, const std::vector<T> &axes_dims,
                                      const size_t axes_size, gert::SymbolShape *output_shape) {
  T dim_num = x_shape->GetDimNum();
  output_shape->MutableDims().clear();
  for (T j = 0; j < dim_num; ++j) {
    bool reduce_flag = false;
    for (size_t i = 0; i < axes_size; ++i) {
      if (!IsDimValid(dim_num, axes_dims[i])) {
        GELOGE(PARAM_INVALID, "axes_dims[%d] is invalid", i);
        return PARAM_INVALID;
      }
      T dim = axes_dims[i] < 0 ? axes_dims[i] + dim_num : axes_dims[i];
      if (dim == j) {
        reduce_flag = true;
        break;
      }
    }
    if (!reduce_flag) {
      output_shape->AppendDim(x_shape->GetDim(j));
    }
  }
  GELOGD("ReduceDimsWithoutKeepDims is SUCCESS");
  return GRAPH_SUCCESS;
}

template <typename T>
graphStatus ReduceDimsWithKeepDims(const gert::SymbolShape *x_shape, const std::vector<T> &axes_dims,
                                   const size_t axes_size, gert::SymbolShape *output_shape) {
  T dim_num = x_shape->GetDimNum();
  const bool is_scalar = dim_num == 0;
  *output_shape = *x_shape;
  if (is_scalar) {
    // no need to update output shape, when input is scalar
    return GRAPH_SUCCESS;
  }
  for (size_t i = 0; i < axes_size; ++i) {
    if (!IsDimValid(dim_num, axes_dims[i])) {
      GELOGE(PARAM_INVALID, "axes_dims[%d] is invalid", i);
      return PARAM_INVALID;
    }
    T dim = axes_dims[i] < 0 ? axes_dims[i] + dim_num : axes_dims[i];
    output_shape->MutableDims().at(dim) = Symbol(1);
  }
  GELOGD("ReduceDimsWithKeepDims is SUCCESS");
  return GRAPH_SUCCESS;
}

template <typename T>
graphStatus ReduceDims(const gert::SymbolShape *x_shape, const gert::SymbolTensor *axes_tensor, size_t axes_size,
                       const bool keep_dims, gert::SymbolShape *output_shape) {
  auto exps = *axes_tensor->GetSymbolicValue();
  std::vector<T> axes_dims_const;
  axes_dims_const.reserve(axes_size);
  for (size_t i = 0; i < axes_size; ++i) {
    GE_ASSERT_TRUE(exps[i].GetConstValue<T>(axes_dims_const[i]), "Invalid symbol for axes");
  }
  if (keep_dims) {
    return ReduceDimsWithKeepDims<T>(x_shape, axes_dims_const, axes_size, output_shape);
  }
  return ReduceDimsWithoutKeepDims<T>(x_shape, axes_dims_const, axes_size, output_shape);
}

graphStatus InferShape4ReduceCommon(gert::InferSymbolShapeContext *context) {
  auto in_shape = context->GetInputSymbolShape(0);
  GE_ASSERT_NOTNULL(in_shape);
  auto axes_tensor = context->GetInputSymbolTensor(1);
  GE_ASSERT_NOTNULL(axes_tensor);
  GE_ASSERT_NOTNULL(axes_tensor->GetSymbolicValue());
  auto out_shape = context->GetOutputSymbolShape(0);
  GE_ASSERT_NOTNULL(out_shape);
  auto attrs = context->GetAttrs();
  GE_ASSERT_NOTNULL(attrs);
  const bool *keep_dims = attrs->GetAttrPointer<bool>(0);
  GE_ASSERT_NOTNULL(keep_dims);
  if (axes_tensor->GetSymbolicValue()->empty()) {
    *out_shape = *in_shape;
    GELOGD("axes is empty tensor, will ignore infer, set output shape = input shape");
    return ge::GRAPH_SUCCESS;
  }
  auto axes_size = axes_tensor->GetSymbolicValue()->size();
  auto dtype = context->GetInputDesc(1)->GetDataType();
  GE_ASSERT(dtype == DT_INT32 || dtype == DT_INT64, "axes datatype %s, must in (DT_INT32，DT_INT64)",
            TypeUtils::DataTypeToSerialString(dtype).c_str());
  if (dtype == DT_INT32) {
    return ReduceDims<int32_t>(in_shape, axes_tensor, axes_size, *keep_dims, out_shape);
  }
  return ReduceDims<int64_t>(in_shape, axes_tensor, axes_size, *keep_dims, out_shape);
}

graphStatus InferShape4ReduceDCommon(gert::InferSymbolShapeContext *context) {
  auto in_shape = context->GetInputSymbolShape(0);
  GE_ASSERT_NOTNULL(in_shape);
  auto out_shape = context->GetOutputSymbolShape(0);
  GE_ASSERT_NOTNULL(out_shape);
  auto attrs = context->GetAttrs();
  GE_ASSERT_NOTNULL(attrs);
  auto axes = attrs->GetListInt(0);
  GE_ASSERT_NOTNULL(axes);
  const bool *keep_dims = attrs->GetAttrPointer<bool>(1);
  GE_ASSERT_NOTNULL(keep_dims);
  auto axes_size = axes->GetSize();
  if (axes_size == 0) {
    *out_shape = *in_shape;
    GELOGD("axes is empty tensor, will ignore infer, set output shape = input shape");
    return ge::GRAPH_SUCCESS;
  }
  std::vector<int64_t> reduce_axes;
  reduce_axes.resize(axes->GetSize());
  for (size_t i = 0; i < axes->GetSize(); ++i) {
    reduce_axes.at(i) = axes->GetData()[i];
  }
  if (*keep_dims) {
    return ReduceDimsWithKeepDims<int64_t>(in_shape, reduce_axes, axes_size, out_shape);
  }
  return ReduceDimsWithoutKeepDims<int64_t>(in_shape, reduce_axes, axes_size, out_shape);
}

IMPL_OP_INFER_SYMBOL_SHAPE(ReduceSum).InferSymbolShape(InferShape4ReduceCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(ReduceMax).InferSymbolShape(InferShape4ReduceCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(ReduceMin).InferSymbolShape(InferShape4ReduceCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(ReduceProd).InferSymbolShape(InferShape4ReduceCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(ReduceMean).InferSymbolShape(InferShape4ReduceCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(ReduceAll).InferSymbolShape(InferShape4ReduceCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(ReduceAny).InferSymbolShape(InferShape4ReduceCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(ReduceSumD).InferSymbolShape(InferShape4ReduceDCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(ReduceMaxD).InferSymbolShape(InferShape4ReduceDCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(ReduceMinD).InferSymbolShape(InferShape4ReduceDCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(ReduceProdD).InferSymbolShape(InferShape4ReduceDCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(ReduceMeanD).InferSymbolShape(InferShape4ReduceDCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(ReduceAllD).InferSymbolShape(InferShape4ReduceDCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(ReduceAnyD).InferSymbolShape(InferShape4ReduceDCommon);
}  // namespace
}  // namespace ge
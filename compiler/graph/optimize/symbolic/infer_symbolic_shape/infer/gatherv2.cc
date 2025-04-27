/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include "register/op_impl_registry.h"
#include "register/op_impl_register_v2_impl.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_infer_util.h"

namespace ge {
namespace {

bool CheckAndUpdateAxis(int64_t &axis, int64_t shape_dim_num) {
  if (axis >= 0) {
    return shape_dim_num == 0 ? axis == 0 : axis < shape_dim_num;
  } else {
    const bool check_res = (axis >= -shape_dim_num);
    if (check_res) {
      axis += shape_dim_num;
    }
    return check_res;
  }
}

/**
 * GatherV2 算子的符号化shape推导
 * 【算子功能】按照指定的轴(axis)，从输入数据中取给定下标(indices)的数据，每次取整个轴(下标)的数据，并按照下标顺序组织取出来的数据。
 * 【算子约束】
 * 【推导逻辑】
 */
graphStatus InferShape4GatherV2(gert::InferSymbolShapeContext *context) {
  constexpr size_t axes_idx = 2U;
  auto in_shape = context->GetInputSymbolShape(0);
  GE_ASSERT_NOTNULL(in_shape);
  // 可能是标量、向量或者张量
  auto indies_shape = context->GetInputSymbolShape(1);
  GE_ASSERT_NOTNULL(indies_shape);
  auto axes_tensor = context->GetInputSymbolTensor(axes_idx);
  GE_ASSERT_NOTNULL(axes_tensor);
  if (axes_tensor->GetSymbolicValue() == nullptr) {
    GELOGW("Symbol Infer unsupported, get symbolic value is nullptr, node %s[%s]", context->GetNodeName(), context->GetNodeType());
    return UNSUPPORTED;
  }
  auto axes_size = static_cast<int32_t>(axes_tensor->GetSymbolicValue()->size());
  GE_ASSERT_EQ(axes_size, 1);
  int64_t axis = 0;
  auto axes_desc = context->GetInputDesc(axes_idx);
  GE_ASSERT_NOTNULL(axes_desc);
  GE_ASSERT_GRAPH_SUCCESS(SymbolicInferUtil::GetConstInt(axes_tensor, axes_desc->GetDataType(), axis));
  auto attrs = context->GetAttrs();
  GE_ASSERT_NOTNULL(attrs);
  auto batchdims = attrs->GetAttrPointer<int64_t>(0);
  GE_ASSERT_NOTNULL(batchdims);
  int64_t batch_dims = *batchdims;
  int64_t in_real_dim_cnt = in_shape->GetDimNum();
  // 如果是标量为0，如果是向量为1
  int64_t rank_indices = indies_shape->GetDimNum();
  GE_ASSERT_TRUE(CheckAndUpdateAxis(batch_dims, rank_indices),
                 "Expected batch_dims in the range [-%ld, %ld), but got %ld", rank_indices, rank_indices, batch_dims);
  gert::SymbolShape real_in_shape = gert::SymbolShape();
  for (int64_t i = 0; i < in_real_dim_cnt; i++) {
    real_in_shape.AppendDim(in_shape->GetDim(i));
  }
  if (in_shape->IsScalar()) {
    GELOGD("GatherCommInfer in_shape is scalar, set it's shape to (1,)");
    real_in_shape.AppendDim(Symbol(1));
    in_real_dim_cnt = 1;
  }
  GE_ASSERT_TRUE(in_real_dim_cnt >= 1, "in_real_dim_cnt:%d must be greater than 1", in_real_dim_cnt);
  GE_ASSERT_TRUE(batch_dims < in_real_dim_cnt, "batch_dims:%d must be less than rank x:%d", batch_dims,
                 in_real_dim_cnt);
  // todo 添加guard in_shape和indies_shape前batch_dims的维度相同
  GE_ASSERT_TRUE(CheckAndUpdateAxis(axis, in_real_dim_cnt), "axis:%d is invaild, in_real_dim_cnt:%d", axis,
                 in_real_dim_cnt);
  GE_ASSERT_TRUE(batch_dims <= axis, "batch_dims:%d is must be less or equal to axis:%d", batch_dims, axis);
  auto out_shape = context->GetOutputSymbolShape(0);
  GE_ASSERT_NOTNULL(out_shape);
  for (int64_t i = 0; i < axis; i++) {
    out_shape->AppendDim(real_in_shape.GetDim(i));
  }
  for (int64_t i = 0L; i < batch_dims; i++) {
    ASSERT_SYMBOL_EQ(real_in_shape.GetDim(i), indies_shape->GetDim(i));
  }
  for (int64_t i = batch_dims; i < rank_indices; i++) {
    out_shape->AppendDim(indies_shape->GetDim(i));
  }
  for (int64_t i = axis + 1; i < in_real_dim_cnt; i++) {
    out_shape->AppendDim(real_in_shape.GetDim(i));
  }
  return GRAPH_SUCCESS;
}

IMPL_OP_INFER_SYMBOL_SHAPE(GatherV2).InferSymbolShape(InferShape4GatherV2);
}  // namespace
}  // namespace ge
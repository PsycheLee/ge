/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "common/checker.h"
using namespace gert;
namespace ops {
ge::graphStatus OpExecuteDoNothing(OpExecuteContext *) {
  return ge::GRAPH_SUCCESS;
}
ge::graphStatus InferShapeDoNothing(InferShapeContext *context) {
  return ge::GRAPH_SUCCESS;
}
ge::graphStatus InferDatatypeDoNothing(InferDataTypeContext *context) {
  return ge::GRAPH_SUCCESS;
}
ge::graphStatus InferShapeForAdd(InferShapeContext *context) {
  GELOGD("InferShapeForAdd");
  auto input_shape_0 = *context->GetInputShape(0);
  auto input_shape_1 = *context->GetInputShape(1);
  auto output_shape = context->GetOutputShape(0);
  if (input_shape_0.GetDimNum() != input_shape_1.GetDimNum()) {
    auto min_num = std::min(input_shape_0.GetDimNum(), input_shape_1.GetDimNum());
    auto max_num = std::max(input_shape_0.GetDimNum(), input_shape_1.GetDimNum());
    if (min_num != 1) {
      GELOGE(ge::PARAM_INVALID, "Add param invalid, input_shape_0.GetDimNum() is %zu,  input_shape_1.GetDimNum() is %zu",
             input_shape_0.GetDimNum(), input_shape_1.GetDimNum());
    } else {
      if (input_shape_1.GetDimNum() > 1) {
        *output_shape = input_shape_1;
      } else {
        *output_shape = input_shape_0;
      }
      return ge::GRAPH_SUCCESS;
    }
  }
  if (input_shape_0.GetDimNum() == 0) {
    *output_shape = input_shape_1;
    return ge::GRAPH_SUCCESS;
  }
  if (input_shape_1.GetDimNum() == 0) {
    *output_shape = input_shape_0;
    return ge::GRAPH_SUCCESS;
  }
  output_shape->SetDimNum(input_shape_0.GetDimNum());
  for (size_t i = 0; i < input_shape_0.GetDimNum(); ++i) {
    output_shape->SetDim(i, std::max(input_shape_0.GetDim(i), input_shape_1.GetDim(i)));
  }

  return ge::GRAPH_SUCCESS;
}

struct AddCompileInfo {
  int64_t a;
  int64_t b;
};
ge::graphStatus TilingForAdd(TilingContext *context) {
  GELOGD("TilingForAdd");
  auto ci = context->GetCompileInfo<AddCompileInfo>();
  GE_ASSERT_NOTNULL(ci);
  auto tiling_data = context->GetRawTilingData();
  GE_ASSERT_NOTNULL(tiling_data);
  tiling_data->Append(*ci);
  tiling_data->Append(ci->a);
  return ge::GRAPH_SUCCESS;
}
ge::graphStatus TilingParseForAdd(TilingParseContext *context) {
  auto compile_info = context->GetCompiledInfo<AddCompileInfo>();
  compile_info->a = 10;
  compile_info->b = 200;
  return ge::GRAPH_SUCCESS;
}

IMPL_OP(Add).InferShape(InferShapeForAdd).Tiling(TilingForAdd).TilingParse<AddCompileInfo>(TilingParseForAdd)
            .OpExecuteFunc(OpExecuteDoNothing);

ge::graphStatus InferShapeForMul(InferShapeContext *context) {
  auto input_shape_0 = *context->GetInputShape(0);
  auto input_shape_1 = *context->GetInputShape(1);
  auto output_shape = context->GetOutputShape(0);

  if (input_shape_0.GetDimNum() != input_shape_1.GetDimNum()) {
    return ge::GRAPH_FAILED;
  }
  output_shape->SetDimNum(input_shape_0.GetDimNum());
  for (size_t i = 0; i < input_shape_0.GetDimNum(); ++i) {
    output_shape->SetDim(i, input_shape_0.GetDim(i) * input_shape_1.GetDim(i));
  }
  return ge::GRAPH_SUCCESS;
}
IMPL_OP(Mul).InferShape(InferShapeForMul);

ge::graphStatus InferShapeForIdentityN(InferShapeContext *context) {
  auto extend_kernel_context = reinterpret_cast<ExtendedKernelContext *>(context);
  auto input_num = extend_kernel_context->GetComputeNodeInputNum();
  for (size_t i = 0U; i < input_num; ++i) {
    auto x_shape = context->GetInputShape(i);
    auto y_shape = context->GetOutputShape(i);
    if ((x_shape == nullptr) || (y_shape == nullptr)) {
      return ge::GRAPH_FAILED;
    }
    *y_shape = *x_shape;
  }
  return ge::GRAPH_SUCCESS;
}
IMPL_OP(Identity).InferShape(InferShapeForIdentityN);
IMPL_OP(MemcpyAsync).InferShape(InferShapeForIdentityN);
IMPL_OP(IdentityN).InferShape(InferShapeForIdentityN);


ge::graphStatus InferShapeForMinimumGrad(InferShapeContext *context) {
  if (context->GetAttrs()->GetBool(0)) {  // grad_x
    *context->GetOutputShape(0) = *context->GetInputShape(1);
  }
  if (context->GetAttrs()->GetBool(1)) {  // grad_y
    *context->GetOutputShape(1) = *context->GetInputShape(2);
  }
  return ge::GRAPH_SUCCESS;
}
IMPL_OP(MinimumGrad).InferShape(InferShapeForMinimumGrad);

constexpr int64_t kPrivateAttrValue = 0;
IMPL_OP(FileConstant)
    .PrivateAttr("offset", kPrivateAttrValue)
    .PrivateAttr("length", kPrivateAttrValue)
    .PrivateAttr("location", "");

IMPL_OP(ConstPlaceHolder);

IMPL_OP(ConditionCalc);

IMPL_OP(StatelessIf).InputsDataDependency({0});

IMPL_OP(If).InputsDataDependency({0});
IMPL_OP(_If).InputsDataDependency({0});

IMPL_OP(Case).InputsDataDependency({0});

IMPL_OP(NetOutput).InferDataType(InferDatatypeDoNothing).InferShape(InferShapeDoNothing);
IMPL_OP(Data).InferDataType(InferDatatypeDoNothing).InferShape(InferShapeDoNothing);
IMPL_OP(Const).InferDataType(InferDatatypeDoNothing).InferShape(InferShapeDoNothing);
IMPL_OP(Constant).InferDataType(InferDatatypeDoNothing).InferShape(InferShapeDoNothing);
IMPL_OP(Variable).InferDataType(InferDatatypeDoNothing).InferShape(InferShapeDoNothing);
IMPL_OP(FileConstant).InferDataType(InferDatatypeDoNothing).InferShape(InferShapeDoNothing);

IMPL_OP(PartitionedCall);

IMPL_OP(While);
IMPL_OP(MoeFFN).TilingInputsDataDependency({1});
IMPL_OP(IFN).TilingInputsDataDependency({1}, {TilingPlacement::TILING_ON_HOST, TilingPlacement::TILING_ON_AICPU});
ge::graphStatus InferShapeForAsString(InferShapeContext *context) {
  auto input_shape_0 = *context->GetInputShape(0);
  auto output_shape = context->GetOutputShape(0);
  GE_ASSERT_NOTNULL(output_shape);
  *output_shape = input_shape_0;
  return ge::GRAPH_SUCCESS;
}
IMPL_OP(AsString).InferShape(InferShapeForAsString);
}  // namespace ops

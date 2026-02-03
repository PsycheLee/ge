/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Compatibility layer for migrating from old ES API to new ES API
#ifndef ES_ALL_OPS_H_
#define ES_ALL_OPS_H_

#include "es_graph_builder.h"
#include "es_tensor_holder.h"
#include "es_c_graph_builder.h"
#include "es_c_tensor_holder.h"
#include "compliant_node_builder.h"

// Include all ES ops headers
#include "es_ops/es_Abs.h"
#include "es_ops/es_Add.h"
#include "es_ops/es_AddN.h"
#include "es_ops/es_AddV2.h"
#include "es_ops/es_ApplyAdagradD.h"
#include "es_ops/es_ApplyAdamD.h"
#include "es_ops/es_ApplyGradientDescent.h"
#include "es_ops/es_Axpy.h"
#include "es_ops/es_BatchMatMulV2.h"
#include "es_ops/es_BatchMatMulV3.h"
#include "es_ops/es_BiasAdd.h"
#include "es_ops/es_BiasAddGrad.h"
#include "es_ops/es_BitwiseAnd.h"
#include "es_ops/es_BNInferenceD.h"
#include "es_ops/es_BroadcastTo.h"
#include "es_ops/es_BroadcastToD.h"
#include "es_ops/es_Cast.h"
#include "es_ops/es_ClipByValue.h"
#include "es_ops/es_Concat.h"
#include "es_ops/es_ConcatD.h"
#include "es_ops/es_ConcatV2.h"
#include "es_ops/es_ConcatV2D.h"
#include "es_ops/es_Div.h"
#include "es_ops/es_DivNoNan.h"
#include "es_ops/es_DynamicQuant.h"
#include "es_ops/es_Elu.h"
#include "es_ops/es_EluGrad.h"
#include "es_ops/es_Exp.h"
#include "es_ops/es_ExpandDims.h"
#include "es_ops/es_FileConstant.h"
#include "es_ops/es_Fill.h"
#include "es_ops/es_FusedMulAddN.h"
#include "es_ops/es_Gather.h"
#include "es_ops/es_GatherV2.h"
#include "es_ops/es_IsNan.h"
#include "es_ops/es_L2Loss.h"
#include "es_ops/es_LayerNormBetaGammaBackpropV2.h"
#include "es_ops/es_LeakyRelu.h"
#include "es_ops/es_LeakyReluGrad.h"
#include "es_ops/es_Log.h"
#include "es_ops/es_Log1p.h"
#include "es_ops/es_LogAddExp.h"
#include "es_ops/es_LogicalAnd.h"
#include "es_ops/es_LogicalNot.h"
#include "es_ops/es_MatMul.h"
#include "es_ops/es_MatMulV2.h"
#include "es_ops/es_MatMulV3.h"
#include "es_ops/es_Maximum.h"
#include "es_ops/es_Mul.h"
#include "es_ops/es_Muls.h"
#include "es_ops/es_Pack.h"
#include "es_ops/es_Pad.h"
#include "es_ops/es_Reciprocal.h"
#include "es_ops/es_ReduceAll.h"
#include "es_ops/es_ReduceAny.h"
#include "es_ops/es_ReduceMax.h"
#include "es_ops/es_ReduceProdD.h"
#include "es_ops/es_ReduceSum.h"
#include "es_ops/es_ReduceSumD.h"
#include "es_ops/es_Relu.h"
#include "es_ops/es_ReluGrad.h"
#include "es_ops/es_Reshape.h"
#include "es_ops/es_Rsqrt.h"
#include "es_ops/es_RsqrtGrad.h"
#include "es_ops/es_Select.h"
#include "es_ops/es_SelectV2.h"
#include "es_ops/es_Sigmoid.h"
#include "es_ops/es_SigmoidGrad.h"
#include "es_ops/es_Slice.h"
#include "es_ops/es_SliceD.h"
#include "es_ops/es_SoftmaxV2.h"
#include "es_ops/es_Split.h"
#include "es_ops/es_SplitD.h"
#include "es_ops/es_SplitV.h"
#include "es_ops/es_Sqrt.h"
#include "es_ops/es_Square.h"
#include "es_ops/es_SquaredDifference.h"
#include "es_ops/es_SquareSumV1.h"
#include "es_ops/es_Squeeze.h"
#include "es_ops/es_StridedSlice.h"
#include "es_ops/es_StridedSliceD.h"
#include "es_ops/es_Sub.h"
#include "es_ops/es_Tanh.h"
#include "es_ops/es_TanhGrad.h"
#include "es_ops/es_Tile.h"
#include "es_ops/es_TileD.h"
#include "es_ops/es_Transpose.h"
#include "es_ops/es_TransposeD.h"
#include "es_ops/es_Unique.h"
#include "es_ops/es_Unsqueeze.h"
#include "es_ops/es_ZerosLike.h"

// Type aliases for backward compatibility
using EsbGraph = EsCGraphBuilder;
using EsbTensor = EsCTensorHolder;

namespace es {

// Wrapper class to provide backward compatible API
class Graph {
 public:
  explicit Graph(const char *name) : builder_(name) {}

  ge::es::EsTensorHolder CreateInput(int64_t index) {
    return builder_.CreateInput(index);
  }

  ge::es::EsTensorHolder CreateInput(int64_t index, const char *name, const char *type) {
    return builder_.CreateInput(index, name, type);
  }

  ge::es::EsTensorHolder CreateScalar(int64_t value) {
    return builder_.CreateScalar(value);
  }

  ge::es::EsTensorHolder CreateScalar(int32_t value) {
    return builder_.CreateScalar(value);
  }

  ge::es::EsTensorHolder CreateScalar(float value) {
    return builder_.CreateScalar(value);
  }

  ge::es::EsTensorHolder CreateVector(const std::vector<int64_t> &value) {
    return builder_.CreateVector(value);
  }

  ge::es::EsTensorHolder CreateConst(const std::vector<int64_t> &value, const std::vector<int64_t> dims) {
    return builder_.CreateConst(value, dims);
  }

  ge::es::EsTensorHolder CreateConst(const std::vector<int32_t> &value, const std::vector<int64_t> dims) {
    return builder_.CreateConst(value, dims);
  }

  ge::es::EsTensorHolder CreateConst(const std::vector<float> &value, const std::vector<int64_t> dims) {
    return builder_.CreateConst(value, dims);
  }

  ge::es::EsTensorHolder CreateVariable(int32_t index, const char *name) {
    return builder_.CreateVariable(index, name);
  }

  void SetOutput(const ge::es::EsTensorHolder &tensor, int64_t index) {
    ge::es::EsGraphBuilder::SetOutput(tensor, index);
  }

  EsCGraphBuilder *GetEsbGraph() {
    return builder_.GetCGraphBuilder();
  }

  EsCGraphBuilder *GetCGraphBuilder() {
    return builder_.GetCGraphBuilder();
  }

  std::unique_ptr<ge::Graph> Build() {
    return builder_.BuildAndReset();
  }

  std::unique_ptr<ge::Graph> BuildAndReset() {
    return builder_.BuildAndReset();
  }

 private:
  ge::es::EsGraphBuilder builder_;
};

// Wrapper class for Tensor with backward compatibility
class Tensor : public ge::es::EsTensorHolder {
 public:
  using ge::es::EsTensorHolder::EsTensorHolder;
  Tensor() = default;
  Tensor(const ge::es::EsTensorHolder &other) : ge::es::EsTensorHolder(other) {}
  Tensor(ge::es::EsTensorHolder &&other) : ge::es::EsTensorHolder(std::move(other)) {}
  Tensor &operator=(const ge::es::EsTensorHolder &other) {
    ge::es::EsTensorHolder::operator=(other);
    return *this;
  }
  Tensor &operator=(ge::es::EsTensorHolder &&other) {
    ge::es::EsTensorHolder::operator=(std::move(other));
    return *this;
  }

  // Backward compatibility alias
  EsCTensorHolder *GetEsbTensor() const {
    return GetCTensorHolder();
  }
};

}  // namespace es

// Re-export ge::es functions to es namespace for compatibility
namespace es {
// Basic math
using ge::es::Abs;
using ge::es::Add;
using ge::es::AddN;
using ge::es::AddV2;
using ge::es::Axpy;
using ge::es::BitwiseAnd;
using ge::es::Cast;
using ge::es::ClipByValue;
using ge::es::Div;
using ge::es::DivNoNan;
using ge::es::Exp;
using ge::es::ExpandDims;
using ge::es::Fill;
using ge::es::FusedMulAddN;
using ge::es::IsNan;
using ge::es::L2Loss;
using ge::es::Log;
using ge::es::Log1p;
using ge::es::LogAddExp;
using ge::es::LogicalAnd;
using ge::es::LogicalNot;
using ge::es::Maximum;
using ge::es::Mul;
using ge::es::Muls;
// using ge::es::Neg;  // Not implemented yet
// using ge::es::Pow;  // Not implemented yet
using ge::es::Reciprocal;
using ge::es::RsqrtGrad;
using ge::es::Square;
using ge::es::SquaredDifference;
using ge::es::SquareSumV1;
using ge::es::Sqrt;
using ge::es::Sub;
using ge::es::ZerosLike;

// Activation
using ge::es::Elu;
using ge::es::EluGrad;
// using ge::es::Gelu;  // Not implemented yet
using ge::es::LeakyRelu;
using ge::es::LeakyReluGrad;
using ge::es::Relu;
using ge::es::ReluGrad;
using ge::es::Sigmoid;
using ge::es::SigmoidGrad;
// using ge::es::Softmax;  // Not implemented yet
using ge::es::SoftmaxV2;
using ge::es::Tanh;
using ge::es::TanhGrad;

// Reduce
using ge::es::ReduceAll;
using ge::es::ReduceAny;
using ge::es::ReduceMax;
// using ge::es::ReduceMean;  // Not implemented yet
// using ge::es::ReduceMin;  // Not implemented yet
using ge::es::ReduceProdD;
using ge::es::ReduceSum;
using ge::es::ReduceSumD;

// Shape
using ge::es::BroadcastTo;
using ge::es::BroadcastToD;
using ge::es::Reshape;
// using ge::es::Shape;  // Not implemented yet
using ge::es::Slice;
using ge::es::SliceD;
using ge::es::Squeeze;
using ge::es::StridedSlice;
using ge::es::StridedSliceD;
using ge::es::Tile;
using ge::es::TileD;
using ge::es::Transpose;
using ge::es::TransposeD;
using ge::es::Unsqueeze;

// Index
using ge::es::Gather;
using ge::es::GatherV2;
using ge::es::Pack;
using ge::es::Select;
using ge::es::SelectV2;
using ge::es::Split;
using ge::es::SplitD;
using ge::es::SplitV;
using ge::es::Unique;

// Concat
using ge::es::Concat;
using ge::es::ConcatD;
using ge::es::ConcatV2;

// MatMul
// using ge::es::BatchMatMul;  // Not implemented yet
using ge::es::BatchMatMulV2;
using ge::es::BatchMatMulV3;
using ge::es::MatMul;
using ge::es::MatMulV2;
using ge::es::MatMulV3;

// Conv
// using ge::es::AvgPool;  // Not implemented yet
// using ge::es::Conv2D;  // Not implemented yet
// using ge::es::MaxPool;  // Not implemented yet

// Norm
using ge::es::BiasAdd;
using ge::es::BiasAddGrad;
using ge::es::BNInferenceD;
// using ge::es::LayerNorm;  // Not implemented yet
using ge::es::LayerNormBetaGammaBackpropV2;

// Optimizer
using ge::es::ApplyAdagradD;
using ge::es::ApplyAdamD;
using ge::es::ApplyGradientDescent;

// Quant
using ge::es::DynamicQuant;

// Other
// using ge::es::Assign;  // Not implemented yet
// using ge::es::AssignAdd;  // Not implemented yet
using ge::es::FileConstant;
// using ge::es::Identity;  // Not implemented yet
using ge::es::Pad;
}  // namespace es

// Backward compatibility alias for CompliantOpDescBuilder
namespace ge {
using CompliantOpDescBuilder = ge::es::CompliantNodeBuilder;
}  // namespace ge

#endif  // ES_ALL_OPS_H_

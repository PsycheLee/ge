/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "ascir_register.h"
#include "ascir_codegen_impl.h"
#include "graph/types.h"
#include "graph/tensor.h"

namespace ge {
namespace ascir {
EXPORT_GENERATOR()

// todo:: 暂时先定义一个AscIrAttSub用于注册, 后面att根据需要替换成具体的impl子类
class AscIrAttSub : public ge::ascir::AscIrAtt {
  virtual void *GetApiPerf() const {
    return nullptr;
  }

  virtual void *GetMicroApiPerf() const {
    return nullptr;
  }
  virtual void *GetAscendCApiPerfTable() const {
    return nullptr;
  }
};

const std::vector<std::string> v1_soc_versions{"ascend910b1", "ascend910b2", "ascend910b3", "ascend910b4"};

REG_ASC_IR(Data)
    .Inputs({})
    .Output("y", "T")
    .DataType("T", TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64,
                              DT_FLOAT16, DT_FLOAT})
    .StartNode()
    .Attr<int64_t>("index")
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::DataAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32,
                                                         DT_INT64, DT_UINT64, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Scalar)
    .Inputs({})
    .Output("y", "T")
    .DataType("T", TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64,
                              DT_FLOAT16, DT_FLOAT})
    .StartNode()
    .Attr<std::string>("value")
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::ScalarAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32,
                                                         DT_INT64, DT_UINT64, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(IndexExpr)
    .Inputs({})
    .Output("y", "T")
    .DataType("T", TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64,
                              DT_FLOAT16, DT_FLOAT})
    .StartNode()
    .Attr<int64_t>("expr")
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::IndexExprAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32,
                                                         DT_INT64, DT_UINT64, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Output)
    .Input("x", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64,
                              DT_FLOAT16, DT_FLOAT})
    .Attr<int64_t>("index")
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::OutputAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32,
                                                         DT_INT64, DT_UINT64, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Workspace)
    .Input("x", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64,
                              DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::WorkspaceAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32,
                                                         DT_INT64, DT_UINT64, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Load)
    .Input("x", "T")
    .Output("y", "T")
    .DataType("T",
              TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16, DT_FLOAT, DT_INT64})
    .Attr<Expression>("offset")
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::LoadAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32,
                                                         DT_FLOAT16, DT_FLOAT, DT_INT64}}}});

REG_ASC_IR(Store)
    .Input("x", "T")
    .Output("y", "T")
    .DataType("T",
              TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16, DT_FLOAT, DT_INT64})
    .Attr<Expression>("offset")
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::StoreAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32,
                                                         DT_FLOAT16, DT_FLOAT, DT_INT64}}}});

// todo: Broadcast DT_INT64 后面根据需要放开
REG_ASC_IR(Broadcast)
    .Input("x", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcBroadCastTmpSize")
    .DataType("T",
              TensorType{DT_UINT8, DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT, DT_INT8, DT_UINT16, DT_UINT32, DT_UINT64})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::BroadcastAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_UINT8, DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT, DT_INT8,
                                                         DT_UINT16, DT_UINT32, DT_UINT64}}}});

REG_ASC_IR(RemovePad)
    .Input("x", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
           ge::ascir::AscIrImplCreator<ge::ascir::RemovePadAscIrCodegenImpl>(),
           {{"T", OrderedTensorTypeList{DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Pad)
    .Input("x", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
           ge::ascir::AscIrImplCreator<ge::ascir::PadAscIrCodegenImpl>(),
           {{"T", OrderedTensorTypeList{DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16, DT_FLOAT}}}});

// todo: Nop DT_INT64 后面根据需要放开
REG_ASC_IR(Nop)
    .Input("x", "T")
    .Output("y", "T")
    .DataType("T",
              TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_UINT64, DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::NopAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32,
                                                         DT_UINT64, DT_FLOAT16, DT_FLOAT}}}});

/* cast 暂时先放开int64->float, 以下类型, 暂不放开
 * T1:DT_INT64, DT_INT64, DT_INT64, DT_INT64,
 * T2:DT_FLOAT, DT_UINT8, DT_FLOAT16, DT_UINT64,
 */
REG_ASC_IR(Cast)
    .Input("x", "T1")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcCastTmpSize")
    .DataType("T1", OrderedTensorTypeList{DT_FLOAT,   DT_FLOAT,   DT_FLOAT,   DT_FLOAT,   DT_FLOAT,   DT_FLOAT,
                                          DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16,
                                          DT_FLOAT16, DT_INT4,    DT_UINT8,   DT_UINT8,   DT_UINT8,   DT_UINT8,
                                          DT_UINT8,   DT_UINT8,   DT_INT8,    DT_INT8,    DT_INT16,   DT_INT16,
                                          DT_INT16,   DT_INT32,   DT_INT32,   DT_INT32,   DT_INT32,   DT_INT32,
                                          DT_INT64,   DT_BF16,    DT_BF16,    DT_UINT32,  DT_UINT16,  DT_UINT64})
    .DataType("T2", OrderedTensorTypeList{DT_FLOAT,  DT_FLOAT16, DT_INT64,   DT_INT32, DT_INT16,   DT_BF16,
                                          DT_FLOAT,  DT_INT32,   DT_INT16,   DT_INT8,  DT_UINT8,   DT_INT4,
                                          DT_INT64,  DT_FLOAT16, DT_FLOAT16, DT_FLOAT, DT_INT32,   DT_INT16,
                                          DT_INT8,   DT_INT4,    DT_FLOAT16, DT_UINT8, DT_FLOAT16, DT_FLOAT,
                                          DT_UINT16, DT_FLOAT,   DT_INT64,   DT_INT16, DT_FLOAT16, DT_UINT32,
                                          DT_INT32,  DT_FLOAT,   DT_INT32,   DT_INT32, DT_INT16,   DT_INT64})
    .Impl(v1_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
           ge::ascir::AscIrImplCreator<ge::ascir::CastAscIrCodegenImpl>(),
           {{"T1", OrderedTensorTypeList{DT_FLOAT,   DT_FLOAT,   DT_FLOAT,   DT_FLOAT,   DT_FLOAT,   DT_FLOAT,
                                         DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16,
                                         DT_FLOAT16, DT_INT4,    DT_UINT8,   DT_UINT8,   DT_UINT8,   DT_UINT8,
                                         DT_UINT8,   DT_UINT8,   DT_INT8,    DT_INT8,    DT_INT16,   DT_INT16,
                                         DT_INT16,   DT_INT32,   DT_INT32,   DT_INT32,   DT_INT32,   DT_INT32,
                                         DT_INT64,   DT_BF16,    DT_BF16,    DT_UINT32,  DT_UINT16,  DT_UINT64}},
            {"T2", OrderedTensorTypeList{DT_FLOAT,  DT_FLOAT16, DT_INT64,   DT_INT32, DT_INT16,   DT_BF16,
                                         DT_FLOAT,  DT_INT32,   DT_INT16,   DT_INT8,  DT_UINT8,   DT_INT4,
                                         DT_INT64,  DT_FLOAT16, DT_FLOAT16, DT_FLOAT, DT_INT32,   DT_INT16,
                                         DT_INT8,   DT_INT4,    DT_FLOAT16, DT_UINT8, DT_FLOAT16, DT_FLOAT,
                                         DT_UINT16, DT_FLOAT,   DT_INT64,   DT_INT16, DT_FLOAT16, DT_UINT32,
                                         DT_INT32,  DT_FLOAT,   DT_INT32,   DT_INT32, DT_INT16,   DT_INT64}}}});

REG_ASC_IR(Abs)
    .Input("x", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::AbsAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Exp)
    .Input("x", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::ExpAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Ln)
    .Input("x", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::LnAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Sqrt)
    .Input("x", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::SqrtAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Rsqrt)
    .Input("x", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcRsqrtTmpSize")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::RsqrtAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Reciprocal)
    .Input("x", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcDefaultTmpSize")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::ReciprocalAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Erf)
    .Input("x", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcErfTmpSize")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::ErfAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}}});

// todo: Sign DT_INT64 后面根据需要放开
REG_ASC_IR(Sign)
    .Input("x", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcSignTmpSize")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT32})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::SignAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT, DT_INT32}}}});

REG_ASC_IR(Tanh)
    .Input("x", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcTanhTmpSize")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::TanhAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Isnan)
    .Input("x", "T1")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcIsnanTmpSize")
    .DataType("T1", TensorType{DT_FLOAT16, DT_FLOAT})
    .DataType("T2", TensorType{DT_UINT8})
    .Impl(v1_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
           ge::ascir::AscIrImplCreator<ge::ascir::IsnanAscIrCodegenImpl>(),
           {{"T1", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}, {"T2", OrderedTensorTypeList{DT_UINT8}}}});

REG_ASC_IR(IsFinite)
    .Input("x", "T1")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcIsFiniteTmpSize")
    .DataType("T1", TensorType{DT_FLOAT16, DT_FLOAT})
    .DataType("T2", TensorType{DT_UINT8})
    .Impl(v1_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
           ge::ascir::AscIrImplCreator<ge::ascir::IsFiniteAscIrCodegenImpl>(),
           {{"T1", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}, {"T2", OrderedTensorTypeList{DT_UINT8}}}});

REG_ASC_IR(Relu)
    .Input("x", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_INT32, DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::ReluAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT32, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Neg)
    .Input("x", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::NegAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT}}}});

// todo: LogicalNot DT_INT64 后面根据需要放开
REG_ASC_IR(LogicalNot)
    .Input("x", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcLogicalNotTmpSize")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT, DT_UINT8, DT_INT16, DT_INT32})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::LogicalNotAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT, DT_UINT8, DT_INT16, DT_INT32}}}});

REG_ASC_IR(Max)
    .Input("x", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcReduceTmpSize")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::MaxAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Sum)
    .Input("x", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcReduceTmpSize")
    .DataType("T", TensorType{DT_FLOAT, DT_INT32})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::SumAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT, DT_INT32}}}});

REG_ASC_IR(Min)
    .Input("x", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcReduceTmpSize")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::MinAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Mean)
    .Input("x", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcReduceTmpSize")
    .DataType("T", TensorType{DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::MeanAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT}}}});

REG_ASC_IR(Prod)
    .Input("x", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcReduceTmpSize")
    .DataType("T", TensorType{DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::ProdAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT}}}});

REG_ASC_IR(Sigmoid)
    .Input("x", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcSigmoidTmpSize")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::SigmoidAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Any)
    .Input("x", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcReduceTmpSize")
    .DataType("T", TensorType{DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::AnyAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT}}}});

REG_ASC_IR(All)
    .Input("x", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcReduceTmpSize")
    .DataType("T", TensorType{DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::AllAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT}}}});

REG_ASC_IR(Add)
    .Input("x1", "T")
    .Input("x2", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::AddAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Sub)
    .Input("x1", "T")
    .Input("x2", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcSubTmpSize")
    .DataType("T", TensorType{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::SubAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Div)
    .Input("x1", "T")
    .Input("x2", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcDivTmpSize")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::DivAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Mul)
    .Input("x1", "T")
    .Input("x2", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::MulAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Minimum)
    .Input("x1", "T")
    .Input("x2", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::MinimumAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Maximum)
    .Input("x1", "T")
    .Input("x2", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::MaximumAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(TrueDiv)
    .Input("x1", "T")
    .Input("x2", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcTrueDivTmpSize")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::TrueDivAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}}});

// todo:LogicalOr DT_INT64 后面根据需要放开
REG_ASC_IR(LogicalOr)
    .Input("x1", "T1")
    .Input("x2", "T1")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcLogicalOrTmpSize")
    .DataType("T1", TensorType{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT, DT_UINT8})
    .DataType("T2", TensorType{DT_UINT8})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::LogicalOrAscIrCodegenImpl>(),
                            {{"T1", OrderedTensorTypeList{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT, DT_UINT8}},
                             {"T2", OrderedTensorTypeList{DT_UINT8}}}});

// todo:LogicalAnd DT_INT64 后面根据需要放开
REG_ASC_IR(LogicalAnd)
    .Input("x1", "T1")
    .Input("x2", "T1")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcLogicalAndTmpSize")
    .DataType("T1", TensorType{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT, DT_UINT8})
    .DataType("T2", TensorType{DT_UINT8})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::LogicalAndAscIrCodegenImpl>(),
                            {{"T1", OrderedTensorTypeList{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT, DT_UINT8}},
                             {"T2", OrderedTensorTypeList{DT_UINT8}}}});

REG_ASC_IR(Pow)
    .Input("x1", "T")
    .Input("x2", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcPowTmpSize")
    .DataType("T", TensorType{DT_INT32, DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::PowAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT32, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(ClipByValue)
    .Input("x1", "T")
    .Input("x2", "T")
    .Input("x3", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcClipByValueTmpSize")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::ClipByValueAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}}});

// todo:Ge Eq Ne Gt Le  DT_INT64 后面根据需要放开
REG_ASC_IR(Ge)
    .Input("x1", "T1")
    .Input("x2", "T1")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcGeTmpSize")
    .DataType("T1", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT64})
    .DataType("T2", TensorType{DT_UINT8})
    .Impl(v1_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
           ge::ascir::AscIrImplCreator<ge::ascir::GeAscIrCodegenImpl>(),
           {{"T1", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT, DT_INT64}}, {"T2", OrderedTensorTypeList{DT_UINT8}}}});

REG_ASC_IR(Eq)
    .Input("x1", "T1")
    .Input("x2", "T1")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcEqTmpSize")
    .DataType("T1", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT32, DT_INT64})
    .DataType("T2", TensorType{DT_UINT8})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::EqAscIrCodegenImpl>(),
                            {{"T1", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT, DT_INT32, DT_INT64}},
                             {"T2", OrderedTensorTypeList{DT_UINT8}}}});

REG_ASC_IR(Ne)
    .Input("x1", "T1")
    .Input("x2", "T1")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcNeTmpSize")
    .DataType("T1", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT64})
    .DataType("T2", TensorType{DT_UINT8})
    .Impl(v1_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
           ge::ascir::AscIrImplCreator<ge::ascir::NeAscIrCodegenImpl>(),
           {{"T1", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT, DT_INT64}}, {"T2", OrderedTensorTypeList{DT_UINT8}}}});

REG_ASC_IR(Gt)
    .Input("x1", "T1")
    .Input("x2", "T1")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcGtTmpSize")
    .DataType("T1", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT32, DT_INT64})
    .DataType("T2", TensorType{DT_UINT8})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::GtAscIrCodegenImpl>(),
                            {{"T1", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT, DT_INT32, DT_INT64}},
                             {"T2", OrderedTensorTypeList{DT_UINT8}}}});

REG_ASC_IR(Le)
    .Input("x1", "T1")
    .Input("x2", "T1")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcLeTmpSize")
    .DataType("T1", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT64})
    .DataType("T2", TensorType{DT_UINT8})
    .Impl(v1_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
           ge::ascir::AscIrImplCreator<ge::ascir::LeAscIrCodegenImpl>(),
           {{"T1", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT, DT_INT64}}, {"T2", OrderedTensorTypeList{DT_UINT8}}}});

REG_ASC_IR(Lt)
    .Input("x1", "T1")
    .Input("x2", "T1")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcLtTmpSize")
    .DataType("T1", TensorType{DT_FLOAT16, DT_FLOAT})
    .DataType("T2", TensorType{DT_UINT8})
    .Impl(v1_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
           ge::ascir::AscIrImplCreator<ge::ascir::LtAscIrCodegenImpl>(),
           {{"T1", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}, {"T2", OrderedTensorTypeList{DT_UINT8}}}});

// todo:Concat DT_INT64 后面根据需要放开
REG_ASC_IR(Concat)
    .DynamicInput("x", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcConcatTmpSize")
    .DataType("T",
              TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_UINT64, DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::ConcatAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32,
                                                         DT_UINT64, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Select)
    .Input("x1", "T1")
    .Input("x2", "T2")
    .Input("x3", "T2")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcSelectTmpSize")
    .DataType("T1", TensorType{DT_UINT8})
    .DataType("T2", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT16, DT_INT32, DT_INT64})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::SelectAscIrCodegenImpl>(),
                            {{"T1", OrderedTensorTypeList{DT_INT8}},
                             {"T2", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT, DT_INT16, DT_INT32, DT_INT64}}}});

REG_ASC_IR(Where)
    .Input("x1", "T1")
    .Input("x2", "T2")
    .Input("x3", "T2")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcWhereTmpSize")
    .DataType("T1", TensorType{DT_UINT8})
    .DataType("T2", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT16, DT_INT32, DT_INT64})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::WhereAscIrCodegenImpl>(),
                            {{"T1", OrderedTensorTypeList{DT_INT8}},
                             {"T2", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT, DT_INT16, DT_INT32, DT_INT64}}}});

// Ub2ub是在sched阶段添加的，不需要在py构图中对外体现
// todo:Ub2ub DT_INT64 后面根据需要放开
REG_ASC_IR(Ub2ub)
    .Input("x", "T")
    .Output("y", "T")
    .DataType("T",
              TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_UINT64, DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::Ub2ubAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32,
                                                         DT_UINT64, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(LeakyRelu)
    .Input("x", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT})
    .Attr<float>("negative_slope")
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::LeakyReluAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}}});

// todo:BitwiseAnd DT_INT64 后面根据需要放开
REG_ASC_IR(BitwiseAnd)
    .Input("x1", "T")
    .Input("x2", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcDefaultTmpSize")
    .DataType("T", TensorType{DT_INT16, DT_UINT16, DT_INT32, DT_UINT8})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::BitwiseAndAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_INT16, DT_UINT16, DT_INT32, DT_UINT8}}}});

REG_ASC_IR(Gather)
    .Input("x1", "T1")
    .Input("x2", "T2")
    .Output("y", "T1")
    .CalcTmpBufSize("CalcGatherTmpSize")
    .DataType("T1", TensorType{DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16, DT_BF16, DT_FLOAT})
    .DataType("T2", TensorType{DT_INT32, DT_INT64})
    .Attr<int64_t>("axis")
    .Impl(v1_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
           ge::ascir::AscIrImplCreator<ge::ascir::GatherAscIrCodegenImpl>(),
           {{"T1", OrderedTensorTypeList{DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16, DT_BF16, DT_FLOAT}},
            {"T2", OrderedTensorTypeList{DT_INT32, DT_INT64}}}});

REG_ASC_IR(Transpose)
    .Input("x", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16, DT_FLOAT})
    .ApiTilingDataType("ConfusionTransposeTiling")
    .Impl(v1_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
           ge::ascir::AscIrImplCreator<ge::ascir::TransposeAscIrCodegenImpl>(),
           {{"T", OrderedTensorTypeList{DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16, DT_FLOAT}}}});

// todo:目前前端dt构图用到了FlashSoftmax，暂时无法删除
REG_ASC_IR(FlashSoftmax)
    .Inputs({"x1", "x2", "x3"})
    .Outputs({"y1", "y2", "y3"})
    .UseFirstInputDataType()
    .Impl({}, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
               ge::ascir::AscIrImplCreator<ge::ascir::AscIrCodegen>(),
               {{"T1", OrderedTensorTypeList{DT_INT8, DT_INT16}}, {"T2", OrderedTensorTypeList{DT_UINT8, DT_INT16}}}});

REG_ASC_IR(FloorDiv)
    .Input("x1", "T")
    .Input("x2", "T")
    .Output("y", "T")
    .CalcTmpBufSize("GetInputDataSizeTmpBuffer")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::FloorDivAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Gelu)
    .Input("x", "T")
    .Output("y", "T")
    .CalcTmpBufSize("GetInputDataSizeTmpBuffer")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT})
    .Impl(v1_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttSub>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::GeluAscIrCodegenImpl>(),
                            {{"T", OrderedTensorTypeList{DT_FLOAT16, DT_FLOAT}}}});
}  // namespace ascir
}  // namespace ge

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
#include "v2_ascir_codegen_impl.h"
#include "graph/types.h"
#include "graph/tensor.h"
namespace ge {
namespace ascir {
EXPORT_GENERATOR()

// todo:: 暂时先定义一个AscIrAttStubV2用于注册, 后面att根据需要替换成具体的impl子类
class AscIrAttStubV2 : public ge::ascir::AscIrAtt {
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

const std::vector<std::string> v2_soc_versions{"Ascend910_9591", "Ascend910_950z", "Ascend910_957b",
                                               "Ascend910_957d", "Ascend910_9589", "Ascend910_958a",
                                               "Ascend910_958b", "Ascend910_9599", "Ascend910_9581"};

REG_ASC_IR(VectorFunc)
    .DynamicInput("x", "T")
    .DynamicOutput("y", "T")
    .Attr<std::string>("sub_graph_name")
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::VfAscIrCodegenImpl>(),
                            {{"T", TensorType::ALL()}}});

REG_ASC_IR(Data)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::DataAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64,
                                              DT_UINT64, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Scalar)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::ScalarAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64,
                                              DT_UINT64, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(IndexExpr)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::IndexExprAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64,
                                              DT_UINT64, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Output)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::OutputAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64,
                                              DT_UINT64, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Workspace)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::WorkspaceAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64,
                                              DT_UINT64, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Load)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::LoadAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16,
                                              DT_FLOAT, DT_INT64}}}});

REG_ASC_IR(Nddma)
    .Input("x", "T")
    .Output("y", "T")
    .Attr<Expression>("offset")
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::NddmaAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16,
                                              DT_FLOAT, DT_INT64}}}});

REG_ASC_IR(Store)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::StoreAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16,
                                              DT_FLOAT, DT_INT64}}}});

// todo: Broadcast DT_INT64 后面根据需要放开
REG_ASC_IR(Broadcast)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::BroadcastAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_UINT8, DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT, DT_INT8, DT_UINT16,
                                              DT_UINT32, DT_UINT64}}}});

REG_ASC_IR(RemovePad)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::RemovePadAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Pad)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::PadAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16, DT_FLOAT}}}});

// todo: Nop DT_INT64 后面根据需要放开
REG_ASC_IR(Nop)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::NopAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_UINT64,
                                              DT_FLOAT16, DT_FLOAT}}}});

/* cast 暂时先放开int64->float, 以下类型, 暂不放开
 * T1:DT_INT64, DT_INT64, DT_INT64, DT_INT64,
 * T2:DT_FLOAT, DT_UINT8, DT_FLOAT16, DT_UINT64,
 */
REG_ASC_IR(Cast)
    .Impl(v2_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
           ge::ascir::AscIrImplCreator<ge::ascir::CastAscIrCodegenImplV2>(),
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
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::AbsAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Exp)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::ExpAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Ln)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::LnAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Sqrt)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::SqrtAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Rsqrt)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::RsqrtAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Reciprocal)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::ReciprocalAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Erf)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::ErfAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT}}}});

// todo: Sign DT_INT64 后面根据需要放开
REG_ASC_IR(Sign)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::SignAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT32}}}});

REG_ASC_IR(Tanh)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::TanhAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Isnan)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::IsnanAscIrCodegenImplV2>(),
                            {{"T1", TensorType{DT_FLOAT16, DT_FLOAT}}, {"T2", TensorType{DT_UINT8}}}});

REG_ASC_IR(IsFinite)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::IsFiniteAscIrCodegenImplV2>(),
                            {{"T1", TensorType{DT_FLOAT16, DT_FLOAT}}, {"T2", TensorType{DT_UINT8}}}});

REG_ASC_IR(Relu)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::ReluAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT32, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Neg)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::NegAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT}}}});

// todo: LogicalNot DT_INT64 后面根据需要放开
REG_ASC_IR(LogicalNot)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::LogicalNotAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT, DT_UINT8, DT_INT16, DT_INT32}}}});

REG_ASC_IR(Max)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::MaxAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Sum)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::SumAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT, DT_INT32}}}});

REG_ASC_IR(Min)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::MinAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Mean)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::MeanAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT}}}});

REG_ASC_IR(Prod)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::ProdAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT}}}});

REG_ASC_IR(Sigmoid)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::SigmoidAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Any)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::AnyAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT}}}});

REG_ASC_IR(All)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::AllAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT}}}});

REG_ASC_IR(Add)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::AddAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Sub)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::SubAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Div)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::DivAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Mul)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::MulAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Minimum)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::MinimumAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Maximum)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::MaximumAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(TrueDiv)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::TrueDivAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT}}}});

// todo:LogicalOr DT_INT64 后面根据需要放开
REG_ASC_IR(LogicalOr)
    .Impl(v2_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
           ge::ascir::AscIrImplCreator<ge::ascir::LogicalOrAscIrCodegenImplV2>(),
           {{"T1", TensorType{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT, DT_UINT8}}, {"T2", TensorType{DT_UINT8}}}});

// todo:LogicalAnd DT_INT64 后面根据需要放开
REG_ASC_IR(LogicalAnd)
    .Impl(v2_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
           ge::ascir::AscIrImplCreator<ge::ascir::LogicalAndAscIrCodegenImplV2>(),
           {{"T1", TensorType{DT_INT16, DT_INT32, DT_FLOAT16, DT_FLOAT, DT_UINT8}}, {"T2", TensorType{DT_UINT8}}}});

REG_ASC_IR(Pow)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::PowAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT32, DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(ClipByValue)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::ClipByValueAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT}}}});

// todo:Ge Eq Ne Gt Le  DT_INT64 后面根据需要放开
REG_ASC_IR(Ge)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::GeAscIrCodegenImplV2>(),
                            {{"T1", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT64}}, {"T2", TensorType{DT_UINT8}}}});

REG_ASC_IR(Eq)
    .Impl(v2_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
           ge::ascir::AscIrImplCreator<ge::ascir::EqAscIrCodegenImplV2>(),
           {{"T1", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT32, DT_INT64}}, {"T2", TensorType{DT_UINT8}}}});

REG_ASC_IR(Ne)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::NeAscIrCodegenImplV2>(),
                            {{"T1", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT64}}, {"T2", TensorType{DT_UINT8}}}});

REG_ASC_IR(Gt)
    .Impl(v2_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
           ge::ascir::AscIrImplCreator<ge::ascir::GtAscIrCodegenImplV2>(),
           {{"T1", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT32, DT_INT64}}, {"T2", TensorType{DT_UINT8}}}});

REG_ASC_IR(Le)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::LeAscIrCodegenImplV2>(),
                            {{"T1", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT64}}, {"T2", TensorType{DT_UINT8}}}});

REG_ASC_IR(Lt)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::LtAscIrCodegenImplV2>(),
                            {{"T1", TensorType{DT_FLOAT16, DT_FLOAT}}, {"T2", TensorType{DT_UINT8}}}});

// todo:Concat DT_INT64 后面根据需要放开
REG_ASC_IR(Concat)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::ConcatAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_UINT64,
                                              DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Select)
    .Impl(v2_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
           ge::ascir::AscIrImplCreator<ge::ascir::SelectAscIrCodegenImplV2>(),
           {{"T1", TensorType{DT_UINT8}}, {"T2", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT16, DT_INT32, DT_INT64}}}});

REG_ASC_IR(Where)
    .Impl(v2_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
           ge::ascir::AscIrImplCreator<ge::ascir::WhereAscIrCodegenImplV2>(),
           {{"T1", TensorType{DT_UINT8}}, {"T2", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT16, DT_INT32, DT_INT64}}}});

// Ub2ub是在sched阶段添加的，不需要在py构图中对外体现
// todo:Ub2ub DT_INT64 后面根据需要放开
REG_ASC_IR(Ub2ub)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::Ub2ubAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_UINT64,
                                              DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(LeakyRelu)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::LeakyReluAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT}}}});

// todo:BitwiseAnd DT_INT64 后面根据需要放开
REG_ASC_IR(BitwiseAnd)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::BitwiseAndAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT16, DT_UINT16, DT_INT32, DT_UINT8}}}});

REG_ASC_IR(Gather)
    .Impl(v2_soc_versions,
          {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
           ge::ascir::AscIrImplCreator<ge::ascir::GatherAscIrCodegenImplV2>(),
           {{"T1", TensorType{DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16, DT_BF16, DT_FLOAT}},
            {"T2", TensorType{DT_INT32, DT_INT64}}}});

REG_ASC_IR(Transpose)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::TransposeAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16, DT_FLOAT}}}});

// todo:目前前端dt构图用到了FlashSoftmax，暂时无法删除
REG_ASC_IR(FlashSoftmax)
    .Impl({}, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
               ge::ascir::AscIrImplCreator<ge::ascir::AscIrCodegen>(),
               {{"T1", TensorType{DT_INT8, DT_INT16}}, {"T2", TensorType{DT_UINT8, DT_INT16}}}});

REG_ASC_IR(FloorDiv)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::FloorDivAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT}}}});

REG_ASC_IR(Gelu)
    .Impl(v2_soc_versions, {ge::ascir::AscIrImplCreator<AscIrAttStubV2>(),
                            ge::ascir::AscIrImplCreator<ge::ascir::GeluAscIrCodegenImplV2>(),
                            {{"T", TensorType{DT_FLOAT16, DT_FLOAT}}}});

}  // namespace ascir
}

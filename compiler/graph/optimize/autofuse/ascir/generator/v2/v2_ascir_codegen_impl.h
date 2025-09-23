/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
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

#ifndef __V2_ASCIR_CODEGEN_IMPL__
#define __V2_ASCIR_CODEGEN_IMPL__

#include <algorithm>
#include "ascendc_ir.h"
#include "../../reg_func/v1/defalut_reg_func.h"
#include "../../reg_func/v2/defalut_reg_func_v2.h"
#include "symbolizer/symbolic_utils.h"

namespace ge {
namespace ascir {

inline bool OnlySecondInputSupportScalar(const std::vector<bool> &is_scalar_list) {
  GE_ASSERT_EQ(is_scalar_list.size(), 2UL);
  return is_scalar_list[0] == false && is_scalar_list[1] == true;
}

/*********************************************************************************/
class VfAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "VfCall";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"utils_reg_base.h"};
  }
};

/*********************************************************************************/
class DataAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Data";
  }
  virtual std::string GetMicroApiCallName() const {
    return "MicroApiCall";
  }
};

class ScalarAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Scalar";
  }
  virtual std::string GetMicroApiCallName() const {
    return "MicroApiCall";
  }
};

class IndexExprAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "IndexExpr";
  }
};

class OutputAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetMicroApiCallName() const {
    return "MicroApiCall";
  }
  virtual std::string GetApiName() const {
    return "Output";
  }
};

class WorkspaceAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Workspace";
  }
};

class LoadAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "LoadRegApiCall";
  }
  virtual std::string GetApiName() const {
    return "Load";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {std::string("datacopy") + std::string("_reg_base.h")};
  }
  virtual std::string GetMicroApiCallName() const {
    return "MicroLoadApiCall";
  }

  virtual std::string GetMicroApiName() const {
    return "Load";
  }
};

class NddmaAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "NddmaApiCall";
  }
  virtual std::string GetApiName() const {
    return "DataCopyNddma";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"datacopy_nddma_reg_base.h"};
  }
};

class BroadcastAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "BroadcastRegApiCall";
  }
  virtual std::string GetApiName() const {
    return "BroadcastExtend";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {std::string("broadcast") + std::string("_reg_base.h"), "duplicate.h"};
  }
  // 返回api call类的名称
  virtual std::string GetMicroApiCallName() const {
    return "MicroScalarBroadcastApiCall";
  }

  // 返回api的名称
  virtual std::string GetMicroApiName() const {
    return "Duplicate";
  }

  virtual bool IsVectorFunctionSupported(const ge::AscNode &node) const {
    AscNodeInputs node_inputs = node.inputs;
    auto vectorized_strides = node_inputs[0].attr.vectorized_strides;
    return std::all_of(vectorized_strides.begin(), vectorized_strides.end(), [](const Expression &i)
                       { return ge::SymbolicUtils::StaticCheckEq(i, ge::sym::kSymbolZero) == ge::TriBool::kTrue; });
  }
};

class NopAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Nop";
  }
};

class CastAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcCastTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "CastApiCall";
  }
  virtual std::string GetApiName() const {
    return "Cast";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"cast.h"};
  }

  virtual std::string GetMicroApiCallName() const {
    return "MicroCastApiCall";
  }

  virtual std::string GetMicroApiName() const {
    return "Cast";
  }

  virtual bool IsVectorFunctionSupported(const ge::AscNode &node) const {
    std::map<ge::DataType, std::set<ge::DataType>> unsopport_map = {
      {DT_UINT8, {DT_FLOAT}}
    };
    AscNodeInputs node_inputs = node.inputs;
    AscNodeOutputs node_outputs = node.outputs;
    uint32_t input_dtype_size = GetSizeByDataType(node_inputs[0].attr.dtype);
    uint32_t output_dtype_size = GetSizeByDataType(node_outputs[0].attr.dtype);
    // Cast只能处理2倍及以内位宽变化的场景
    if ((input_dtype_size > output_dtype_size * 2U) || (output_dtype_size > input_dtype_size * 2U)) {
      return false;
    }

    auto iter = unsopport_map.find(node_inputs[0].attr.dtype);
    if (iter != unsopport_map.end()) {
      if (iter->second.find(node_outputs[0].attr.dtype) != iter->second.end()) {
        return false;
      }
    }
    return true;
  }
};

class AbsAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "UnaryApiCall";
  }
  virtual std::string GetApiName() const {
    return "Abs";
  }

  virtual std::string GetMicroApiCallName() const {
    return "MicroApiCall";
  }

  virtual std::string GetMicroApiName() const {
    return "Abs";
  }

  virtual bool IsVectorFunctionSupported(const ge::AscNode &node) const {
    (void)node;
    return true;
  }

  bool IsInplaceSupported(const ge::AscNode &abs_node) const override {
    (void) abs_node;
    return true;
  }
};

class ExpAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "UnaryApiCall";
  }
  virtual std::string GetApiName() const {
    return "Exp";
  }

  virtual std::string GetMicroApiCallName() const {
    return "MicroApiCall";
  }

  virtual std::string GetMicroApiName() const {
    return "Exp";
  }

  virtual bool IsVectorFunctionSupported(const ge::AscNode &node) const {
    (void)node;
    return true;
  }

  bool IsInplaceSupported(const ge::AscNode &exp_node) const override {
    (void) exp_node;
    return true;
  }
};

class RemovePadAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "RemovePadApiCall";
  }
  virtual std::string GetApiName() const {
    return "RemovePad";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"removepad.h"};
  }
};

class PadAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcPadTmpSize(node);
  }
  virtual std::string GetApiTilingTypeName() const {
    return "PadTiling";
  }
  virtual std::string GetApiCallName() const {
    return "PadApiCall";
  }
  virtual std::string GetApiName() const {
    return "Pad";
  }
};

class LnAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "UnaryApiCall";
  }
  virtual std::string GetApiName() const {
    return "Ln";
  }

  virtual std::string GetMicroApiCallName() const {
    return "MicroApiCall";
  }

  virtual std::string GetMicroApiName() const {
    return "Ln";
  }

  virtual bool IsVectorFunctionSupported(const ge::AscNode &node) const {
    (void)node;
    return true;
  }

  bool IsInplaceSupported(const ge::AscNode &ln_node) const override {
    (void) ln_node;
    return true;
  }
};

class SqrtAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "UnaryApiCall";
  }
  virtual std::string GetApiName() const {
    return "Sqrt";
  }

  virtual std::string GetMicroApiCallName() const {
    return "MicroApiCall";
  }

  virtual std::string GetMicroApiName() const {
    return "Sqrt";
  }

  virtual bool IsVectorFunctionSupported(const ge::AscNode &node) const {
    (void)node;
    return true;
  }

  bool IsInplaceSupported(const ge::AscNode &sqrt_node) const override {
    (void) sqrt_node;
    return true;
  }
};

class RsqrtAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "UnaryApiCall";
  }
  virtual std::string GetApiName() const {
    return "Rsqrt";
  }
  bool IsInplaceSupported(const ge::AscNode &rsqrt_node) const override {
    (void) rsqrt_node;
    return true;
  }
};

class NegAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "NegApiCall";
  }
  virtual std::string GetApiName() const {
    return "Neg";
  }

  virtual std::string GetMicroApiCallName() const {
    return "MicroApiCall";
  }

  virtual std::string GetMicroApiName() const {
    return "Neg";
  }

  virtual bool IsVectorFunctionSupported(const ge::AscNode &node) const {
    (void)node;
    return true;
  }

  bool IsInplaceSupported(const ge::AscNode &neg_node) const override {
    (void) neg_node;
    return true;
  }
};

class ReluAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "UnaryApiCall";
  }
  virtual std::string GetApiName() const {
    return "Relu";
  }

  virtual std::string GetMicroApiCallName() const {
    return "MicroApiCall";
  }

  virtual std::string GetMicroApiName() const {
    return "Relu";
  }

  virtual bool IsVectorFunctionSupported(const ge::AscNode &node) const {
    (void)node;
    return true;
  }

  bool IsInplaceSupported(const ge::AscNode &relu_node) const override {
    (void) relu_node;
    return true;
  }
};

class ReciprocalAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "UnaryApiCall";
  }
  virtual std::string GetApiName() const {
    return "Reciprocal";
  }
  bool IsInplaceSupported(const ge::AscNode &reciprocal_node) const override {
    (void) reciprocal_node;
    return true;
  }
};

class SignAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcSignTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "UnaryTmpApiCall";
  }
  virtual std::string GetApiName() const {
    return "SignExtend";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"cast.h", "sign.h"};
  }
};

class IsnanAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "UnaryBitWidthChangeApiCallV2";
  }
  virtual std::string GetApiName() const {
    return "IsNan";
  }
};

class IsFiniteAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "UnaryBitWidthChangeApiCallV2";
  }
  virtual std::string GetApiName() const {
    return "IsFinite";
  }
};

class LogicalNotAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcLogicalNotTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "UnaryApiTmpV2Call";
  }
  virtual std::string GetApiName() const {
    return "LogicalNotExtend";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {std::string("logical_not") + std::string("_reg_base.h")};
  }
  bool IsInplaceSupported(const ge::AscNode &not_node) const override {
    (void) not_node;
    return true;
  }
};

class MaxAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcReduceTmpSizeV2(node);
  }

  virtual std::string GetApiCallName() const {
    return "RegReduceApiCall";
  }
  virtual std::string GetApiName() const {
    return "Max";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"reduce_init.h"};
  }
};

class SumAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcReduceTmpSizeV2(node);
  }

  virtual std::string GetApiCallName() const {
    return "RegReduceApiCall";
  }
  virtual std::string GetApiName() const {
    return "Sum";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"reduce_init.h"};
  }
};

class MinAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcReduceTmpSizeV2(node);
  }

  virtual std::string GetApiCallName() const {
    return "RegReduceApiCall";
  }
  virtual std::string GetApiName() const {
    return "Min";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"reduce_init.h"};
  }
};

class MeanAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcReduceTmpSizeV2(node);
  }

  virtual std::string GetApiCallName() const {
    return "RegReduceApiCall";
  }
  virtual std::string GetApiName() const {
    return "Mean";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"reduce_init.h"};
  }
};

class ProdAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcReduceTmpSizeV2(node);
  }

  virtual std::string GetApiCallName() const {
    return "RegReduceApiCall";
  }
  virtual std::string GetApiName() const {
    return "Prod";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"reduce_init.h"};
  }
};

class AnyAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcReduceTmpSizeV2(node);
  }

  virtual std::string GetApiCallName() const {
    return "RegReduceApiCall";
  }
  virtual std::string GetApiName() const {
    return "Any";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"reduce_init.h"};
  }
};

class AllAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcReduceTmpSizeV2(node);
  }

  virtual std::string GetApiCallName() const {
    return "RegReduceApiCall";
  }
  virtual std::string GetApiName() const {
    return "All";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"reduce_init.h"};
  }
};

class GeAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcGeTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "CompareApiCall";
  }
  virtual std::string GetApiName() const {
    return "GE";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"compare.h", "compare_v2.h"};
  }

  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    return OnlySecondInputSupportScalar(is_scalar_list); // 不支持调换
  }
};

class EqAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcEqTmpSize(node);
  }

  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    return OnlySecondInputSupportScalar(is_scalar_list);
  }
  bool IsScalarInputSupportedIfExchangeInputs(const std::vector<bool> &is_scalar_list) const override {
    GE_ASSERT_EQ(is_scalar_list.size(), 2UL);
    return OnlySecondInputSupportScalar({is_scalar_list[1], is_scalar_list[0]});
  }

  virtual std::string GetApiCallName() const {
    return "CompareApiCall";
  }
  virtual std::string GetApiName() const {
    return "EQ";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"compare.h", "compare_v2.h"};
  }
};

class NeAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcNeTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "CompareApiCall";
  }
  virtual std::string GetApiName() const {
    return "NE";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"compare.h", "compare_v2.h"};
  }

  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    return OnlySecondInputSupportScalar(is_scalar_list);
  }
  bool IsScalarInputSupportedIfExchangeInputs(const std::vector<bool> &is_scalar_list) const override {
    GE_ASSERT_EQ(is_scalar_list.size(), 2UL);
    return OnlySecondInputSupportScalar({is_scalar_list[1], is_scalar_list[0]});
  }
};

class GtAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcGtTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "CompareApiCall";
  }
  virtual std::string GetApiName() const {
    return "GT";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"compare.h", "compare_v2.h"};
  }

  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    return OnlySecondInputSupportScalar(is_scalar_list); // 不支持调换
  }
};

class LeAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcLeTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "CompareApiCall";
  }

  virtual std::string GetApiName() const {
    return "LE";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"compare.h", "compare_v2.h"};
  }

  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    return OnlySecondInputSupportScalar(is_scalar_list); // 不支持调换
  }
};

class LtAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcLtTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "CompareApiCall";
  }
  virtual std::string GetApiName() const {
    return "LT";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"compare.h", "compare_v2.h"};
  }

  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    return OnlySecondInputSupportScalar(is_scalar_list); // 不支持调换
  }
};

class SigmoidAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcSigmoidTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "UnaryApiTmpV2Call";
  }
  virtual std::string GetApiName() const {
    return "Sigmoid";
  }
};

class Ub2ubAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "UnaryApiCall";
  }
  virtual std::string GetApiName() const {
    return "DataCopy";
  }
};

/**************************************************************/
class DivAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcDivTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "BinaryApicall";
  }
  virtual std::string GetApiName() const {
    return "Div";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"scalar_div.h"};
  }

  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    (void)is_scalar_list; // 支持任意输入是scalar
    return true;
  }
  bool IsInplaceSupported(const ge::AscNode &div_node) const override {
    (void) div_node;
    return true;
  }
};

class SubAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcSubTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "BinaryApicall";
  }
  virtual std::string GetApiName() const {
    return "Sub";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"subs.h"};
  }

  virtual std::string GetMicroApiCallName() const {
    return "MicroApiCall";
  }

  virtual std::string GetMicroApiName() const {
    return "Sub";
  }

  virtual bool IsVectorFunctionSupported(const ge::AscNode &node) const {
    (void)node;
    return true;
  }

  bool IsInplaceSupported(const ge::AscNode &sub_node) const override {
    (void) sub_node;
    return true;
  }
};

class AddAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "BinaryApicall";
  }
  virtual std::string GetApiName() const {
    return "Add";
  }

  virtual std::string GetMicroApiCallName() const {
    return "MicroApiCall";
  }

  virtual std::string GetMicroApiName() const {
    return "Add";
  }

  virtual bool IsVectorFunctionSupported(const ge::AscNode &node) const {
    (void)node;
    return true;
  }
  bool IsInplaceSupported(const ge::AscNode &add_node) const override {
    (void) add_node;
    return true;
  }
};

class MulAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "BinaryApicall";
  }
  virtual std::string GetApiName() const {
    return "Mul";
  }

  virtual std::string GetMicroApiCallName() const {
    return "MicroApiCall";
  }

  virtual std::string GetMicroApiName() const {
    return "Mul";
  }

  virtual bool IsVectorFunctionSupported(const ge::AscNode &node) const {
    (void)node;
    return true;
  }
  bool IsInplaceSupported(const ge::AscNode &mul_node) const override {
    (void) mul_node;
    return true;
  }
};

class TrueDivAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcTrueDivTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "BinaryApicall";
  }
  virtual std::string GetApiName() const {
    return "Div";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"scalar_div.h"};
  }

  virtual std::string GetMicroApiCallName() const {
    return "MicroApiCall";
  }

  virtual std::string GetMicroApiName() const {
    return "Div";
  }

  virtual bool IsVectorFunctionSupported(const ge::AscNode &node) const {
    (void)node;
    return true;
  }
  bool IsInplaceSupported(const ge::AscNode &true_div_node) const override {
    (void) true_div_node;
    return true;
  }
};

class MinimumAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "BinaryApicall";
  }
  virtual std::string GetApiName() const {
    return "AscendC::Min";
  }

  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    return OnlySecondInputSupportScalar(is_scalar_list);
  }
  bool IsScalarInputSupportedIfExchangeInputs(const std::vector<bool> &is_scalar_list) const override {
    GE_ASSERT_EQ(is_scalar_list.size(), 2UL);
    return OnlySecondInputSupportScalar({is_scalar_list[1], is_scalar_list[0]});
  }

  virtual std::string GetMicroApiCallName() const {
    return "MicroApiCall";
  }

  virtual std::string GetMicroApiName() const {
    return "Min";
  }

  virtual bool IsVectorFunctionSupported(const ge::AscNode &node) const {
    (void)node;
    return true;
  }
  bool IsInplaceSupported(const ge::AscNode &minimum_node) const override {
    (void) minimum_node;
    return true;
  }
};

class MaximumAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "BinaryApicall";
  }
  virtual std::string GetApiName() const {
    return "AscendC::Max";
  }

  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    return OnlySecondInputSupportScalar(is_scalar_list);
  }
  bool IsScalarInputSupportedIfExchangeInputs(const std::vector<bool> &is_scalar_list) const override {
    GE_ASSERT_EQ(is_scalar_list.size(), 2UL);
    return OnlySecondInputSupportScalar({is_scalar_list[1], is_scalar_list[0]});
  }

  virtual std::string GetMicroApiCallName() const {
    return "MicroApiCall";
  }

  virtual std::string GetMicroApiName() const {
    return "Max";
  }

  virtual bool IsVectorFunctionSupported(const ge::AscNode &node) const {
    (void)node;
    return true;
  }
  bool IsInplaceSupported(const ge::AscNode &maximum_node) const override {
    (void) maximum_node;
    return true;
  }
};
/*********************************************************************************/

class WhereAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcWhereTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "WhereApiCall";
  }
  virtual std::string GetApiName() const {
    return "Where";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"duplicate.h", "where.h"};
  }

  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    GE_ASSERT_EQ(is_scalar_list.size(), 3UL);
    return is_scalar_list[0] == false; // 除第1个外都支持Scalar
  }
};

class SelectAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcSelectTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "WhereApiCall";
  }
  virtual std::string GetApiName() const {
    return "Select";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"duplicate.h", "where.h"};
  }

  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    GE_ASSERT_EQ(is_scalar_list.size(), 3UL);
    return is_scalar_list[0] == false; // 除第1个外都支持Scalar
  }
};
/*********************************************************************************/
class LeakyReluAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "LeakyReluApiCall";
  }
  virtual std::string GetApiName() const {
    return "LeakyRelu";
  }

  virtual std::string GetMicroApiCallName() const {
    return "MicroLeakyReluApiCall";
  }

  virtual std::string GetMicroApiName() const {
    return "LeakyRelu";
  }

  virtual bool IsVectorFunctionSupported(const ge::AscNode &node) const {
    (void)node;
    return true;
  }
  bool IsInplaceSupported(const ge::AscNode &leaky_relu_node) const override {
    (void) leaky_relu_node;
    return true;
  }
};
/*********************************************************************************/
class ClipByValueAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcClipByValueTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ClipByValueApiCall";
  }
  virtual std::string GetApiName() const {
    return "ClipByValue";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"clipbyvalue_reg_base.h"};
  }
  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    (void)is_scalar_list; // 支持任意输入是scalar
    return true;
  }
};
/*********************************************************************************/
class StoreAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "StoreRegApiCall";
  }
  virtual std::string GetApiName() const {
    return "Store";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {std::string("datacopy") + std::string("_reg_base.h")};
  }
  virtual std::string GetMicroApiCallName() const {
    return "MicroStoreApiCall";
  }

  virtual std::string GetMicroApiName() const {
    return "Store";
  }
};
/*********************************************************************************/
class ConcatAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcConcatTmpSizeV2(node);
  }

  virtual std::string GetApiCallName() const {
    return "ConcatRegApiCall";
  }
  virtual std::string GetApiName() const {
    return "Concat";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"concat_reg_base.h"};
  }
};
/*********************************************************************************/
class GatherAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcGatherTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "GatherApiCall";
  }
  virtual std::string GetApiName() const {
    return "GatherExtend";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"gather_reg_base.h"};
  }
};
/*********************************************************************************/
class TransposeAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiTilingTypeName() const {
    return "ConfusionTransposeTiling";
  }

  virtual std::string GetApiCallName() const {
    return "TransposeApiCall";
  }
  virtual std::string GetApiName() const {
    return "Transpose";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"transpose_base_type.h", "transpose.h"};
  }
};
/*********************************************************************************/

class ErfAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcErfTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "UnaryApiTmpV2Call";
  }
  virtual std::string GetApiName() const {
    return "Erf";
  }
};

class TanhAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcTanhTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "UnaryApiTmpV2Call";
  }
  virtual std::string GetApiName() const {
    return "Tanh";
  }
};

class GeluAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return GetInputDataSizeTmpBuffer(node);
  }

  virtual std::string GetApiCallName() const {
    return "UnaryApiTmpV2Call";
  }
  virtual std::string GetApiName() const {
    return "Gelu";
  }
};
/*********************************************************************************/
class LogicalOrAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcLogicalOrTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "BinaryTmpApiCall";
  }
  virtual std::string GetApiName() const {
    return "LogicalOr";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"logical.h"};
  }

  virtual std::string GetMicroApiCallName() const {
    return "MicroApiCall";
  }

  virtual std::string GetMicroApiName() const {
    return "Or";
  }

  virtual bool IsVectorFunctionSupported(const ge::AscNode &node) const {
    (void)node;
    return true;
  }

  bool IsInplaceSupported(const ge::AscNode &or_node) const override {
    (void) or_node;
    return true;
  }
};

class LogicalAndAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcLogicalAndTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "BinaryTmpApiCall";
  }
  virtual std::string GetApiName() const {
    return "LogicalAnd";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"logical.h"};
  }

  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    return OnlySecondInputSupportScalar(is_scalar_list);
  }
  bool IsScalarInputSupportedIfExchangeInputs(const std::vector<bool> &is_scalar_list) const override {
    GE_ASSERT_EQ(is_scalar_list.size(), 2UL);
    return OnlySecondInputSupportScalar({is_scalar_list[1], is_scalar_list[0]});
  }
  bool IsInplaceSupported(const ge::AscNode &and_node) const override {
    (void) and_node;
    return true;
  }
};

class BitwiseAndAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "BinaryApiCallV2";
  }
  virtual std::string GetApiName() const {
    return "BitwiseAnd";
  }

  virtual std::string GetMicroApiCallName() const {
    return "MicroApiCall";
  }

  virtual std::string GetMicroApiName() const {
    return "And";
  }

  virtual bool IsVectorFunctionSupported(const ge::AscNode &node) const {
    (void)node;
    return true;
  }
};

class FloorDivAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return GetInputDataSizeTmpBuffer(node);
  }

  virtual std::string GetApiCallName() const {
    return "BinaryTmpApiCall";
  }
  virtual std::string GetApiName() const {
    return "FloorDivExtend";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"floor_div.h"};
  }
};
/*********************************************************************************/

class PowAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcPowTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "PowApiCall";
  }
  virtual std::string GetApiName() const {
    return "Pow";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"pow.h"};
  }

  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    // 不支持全scalar输入
    return !std::all_of(is_scalar_list.begin(), is_scalar_list.end(), [](bool i) { return i; });
  }
};

class AxpyAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcAxpyTmpSize(node);
  }
  virtual std::string GetApiCallName() const {
    return "AxpyApiCall";
  }
  virtual std::string GetApiName() const {
    return "AxpyExtend";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"axpy.h"};
  }
  bool IsInplaceSupported(const ge::AscNode &axpy_node) const override {
    (void)axpy_node;
    return true;
  }
};

}  // namespace ascir
}  // namespace ge

#endif  //__ASCIR_CODEGEN_IMPL__
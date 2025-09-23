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

#ifndef __V1_ASCIR_CODEGEN_IMPL__
#define __V1_ASCIR_CODEGEN_IMPL__

#include "ascendc_ir.h"
#include "../../reg_func/v1/defalut_reg_func.h"

namespace ge {
namespace ascir {

inline bool OnlySecondInputSupportScalar(const std::vector<bool> &is_scalar_list) {
  GE_ASSERT_EQ(is_scalar_list.size(), 2UL);
  return is_scalar_list[0] == false && is_scalar_list[1] == true;
}

/*********************************************************************************/
class DataAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Data";
  }
};

class ScalarAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Scalar";
  }
};

class IndexExprAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "IndexExpr";
  }
};

class OutputAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Output";
  }
};

class WorkspaceAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Workspace";
  }
};

class LoadAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "LoadApiCall";
  }
  virtual std::string GetApiName() const {
    return "Load";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"datacopy.h"};
  }
};

class BroadcastAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcBroadCastTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "BroadcastApiCall";
  }
  virtual std::string GetApiName() const {
    return "Broadcast";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"duplicate.h", "broadcast.h"};
  }
};

class NopAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Nop";
  }
};

class CastAscIrCodegenImpl : public AscIrCodegen {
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
};

class AbsAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "UnaryApiCall";
  }
  virtual std::string GetApiName() const {
    return "Abs";
  }
  bool IsInplaceSupported(const ge::AscNode &abs_node) const override {
    (void) abs_node;
    return true;
  }
};

class ExpAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "UnaryApiCall";
  }
  virtual std::string GetApiName() const {
    return "Exp";
  }
  bool IsInplaceSupported(const ge::AscNode &exp_node) const override {
    (void) exp_node;
    return true;
  }
};

class RemovePadAscIrCodegenImpl : public AscIrCodegen {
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

class PadAscIrCodegenImpl : public AscIrCodegen {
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

class LnAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "UnaryApiCall";
  }
  virtual std::string GetApiName() const {
    return "Ln";
  }
  bool IsInplaceSupported(const ge::AscNode &ln_node) const override {
    (void) ln_node;
    return true;
  }
};

class SqrtAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "UnaryApiCall";
  }
  virtual std::string GetApiName() const {
    return "Sqrt";
  }
  bool IsInplaceSupported(const ge::AscNode &sqrt_node) const override {
    (void) sqrt_node;
    return true;
  }
};

class RsqrtAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcRsqrtTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "RsqrtApiCall";
  }
  virtual std::string GetApiName() const {
    return "RsqrtExtend";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"rsqrt.h"};
  }
  bool IsInplaceSupported(const ge::AscNode &rsqrt_node) const override {
    (void) rsqrt_node;
    return true;
  }
};

class NegAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "NegApiCall";
  }
  virtual std::string GetApiName() const {
    return "Neg";
  }
  bool IsInplaceSupported(const ge::AscNode &neg_node) const override {
    (void) neg_node;
    return true;
  }
};

class ReluAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "UnaryApiCall";
  }
  virtual std::string GetApiName() const {
    return "Relu";
  }
  bool IsInplaceSupported(const ge::AscNode &relu_node) const override {
    (void) relu_node;
    return true;
  }
};

class ReciprocalAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcDefaultTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "UnaryTmpApiCall";
  }
  virtual std::string GetApiName() const {
    return "ReciprocalExtend";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"reciprocal.h"};
  }
  bool IsInplaceSupported(const ge::AscNode &reciprocal_node) const override {
    (void) reciprocal_node;
    return true;
  }
};

class SignAscIrCodegenImpl : public AscIrCodegen {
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

class IsnanAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcIsnanTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "UnaryBitWidthChangeApiCall";
  }
  virtual std::string GetApiName() const {
    return "IsnanExtend";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"isnan.h"};
  }
};

class IsFiniteAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcIsFiniteTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "UnaryBitWidthChangeApiCall";
  }
  virtual std::string GetApiName() const {
    return "IsFiniteExtend";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"isfinite.h"};
  }
};

class LogicalNotAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcLogicalNotTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "LogicalNotApiCall";
  }
  virtual std::string GetApiName() const {
    return "LogicalNot";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"logical_not.h"};
  }
  bool IsInplaceSupported(const ge::AscNode &not_node) const override {
    (void) not_node;
    return true;
  }
};

class MaxAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcReduceTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ReduceApiCall";
  }
  virtual std::string GetApiName() const {
    return "Max";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"reduce_init.h", "reduce.h"};
  }
};

class SumAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcReduceTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ReduceApiCall";
  }
  virtual std::string GetApiName() const {
    return "Sum";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"reduce_init.h", "reduce.h"};
  }
};

class MinAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcReduceTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ReduceApiCall";
  }
  virtual std::string GetApiName() const {
    return "Min";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"reduce_init.h", "reduce.h"};
  }
};

class MeanAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcReduceTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ReduceApiCall";
  }
  virtual std::string GetApiName() const {
    return "Mean";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"reduce_init.h", "reduce.h"};
  }
};

class ProdAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcReduceTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ReduceApiCall";
  }
  virtual std::string GetApiName() const {
    return "Prod";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"reduce_init.h", "reduce.h"};
  }
};

class AnyAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcReduceTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ReduceApiCall";
  }
  virtual std::string GetApiName() const {
    return "Any";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"reduce_init.h", "reduce.h"};
  }
};

class AllAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcReduceTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ReduceApiCall";
  }
  virtual std::string GetApiName() const {
    return "All";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"reduce_init.h", "reduce.h"};
  }
};

class GeAscIrCodegenImpl : public AscIrCodegen {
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

class EqAscIrCodegenImpl : public AscIrCodegen {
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

class NeAscIrCodegenImpl : public AscIrCodegen {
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
  bool IsScalarInputSupportedIfExchangeInputs(const std::vector<bool> &is_scalar_list) const override {
    GE_ASSERT_EQ(is_scalar_list.size(), 2UL);
    return OnlySecondInputSupportScalar({is_scalar_list[1], is_scalar_list[0]});
  }
  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    return OnlySecondInputSupportScalar(is_scalar_list);
  }
};

class GtAscIrCodegenImpl : public AscIrCodegen {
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

class LeAscIrCodegenImpl : public AscIrCodegen {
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

class LtAscIrCodegenImpl : public AscIrCodegen {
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

class SigmoidAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcSigmoidTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "UnaryTmpApiCall";
  }
  virtual std::string GetApiName() const {
    return "SigmoidExtend";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"sigmoid.h"};
  }
};

class Ub2ubAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "UnaryApiCall";
  }
  virtual std::string GetApiName() const {
    return "DataCopy";
  }
};

/**************************************************************/
class DivAscIrCodegenImpl : public AscIrCodegen {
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

class SubAscIrCodegenImpl : public AscIrCodegen {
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
  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    (void)is_scalar_list; // 支持任意输入是scalar
    return true;
  }
  bool IsInplaceSupported(const ge::AscNode &sub_node) const override {
    (void) sub_node;
    return true;
  }
};

class AddAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "BinaryApicall";
  }
  virtual std::string GetApiName() const {
    return "Add";
  }
  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    return OnlySecondInputSupportScalar(is_scalar_list);
  }
  bool IsScalarInputSupportedIfExchangeInputs(const std::vector<bool> &is_scalar_list) const override {
    GE_ASSERT_EQ(is_scalar_list.size(), 2UL);
    return OnlySecondInputSupportScalar({is_scalar_list[1], is_scalar_list[0]});
  }
  bool IsInplaceSupported(const ge::AscNode &add_node) const override {
    (void) add_node;
    return true;
  }
};

class MulAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "BinaryApicall";
  }
  virtual std::string GetApiName() const {
    return "Mul";
  }
  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    return OnlySecondInputSupportScalar(is_scalar_list);
  }
  bool IsScalarInputSupportedIfExchangeInputs(const std::vector<bool> &is_scalar_list) const override {
    GE_ASSERT_EQ(is_scalar_list.size(), 2UL);
    return OnlySecondInputSupportScalar({is_scalar_list[1], is_scalar_list[0]});
  }
  bool IsInplaceSupported(const ge::AscNode &mul_node) const override {
    (void) mul_node;
    return true;
  }
};

class TrueDivAscIrCodegenImpl : public AscIrCodegen {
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
  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    (void)is_scalar_list; // 支持任意输入是scalar
    return true;
  }
  bool IsInplaceSupported(const ge::AscNode &true_div_node) const override {
    (void) true_div_node;
    return true;
  }
};

class MinimumAscIrCodegenImpl : public AscIrCodegen {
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
  bool IsInplaceSupported(const ge::AscNode &minimum_node) const override {
    (void) minimum_node;
    return true;
  }
};

class MaximumAscIrCodegenImpl : public AscIrCodegen {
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
  bool IsInplaceSupported(const ge::AscNode &maximum_node) const override {
    (void) maximum_node;
    return true;
  }
};
/*********************************************************************************/

class WhereAscIrCodegenImpl : public AscIrCodegen {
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

class SelectAscIrCodegenImpl : public AscIrCodegen {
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
class LeakyReluAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "LeakyReluApiCall";
  }
  virtual std::string GetApiName() const {
    return "LeakyRelu";
  }
  bool IsInplaceSupported(const ge::AscNode &leaky_relu_node) const override {
    (void) leaky_relu_node;
    return true;
  }
};
/*********************************************************************************/
class ClipByValueAscIrCodegenImpl : public AscIrCodegen {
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
    return {"clipbyvalue.h"};
  }
  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    (void)is_scalar_list; // 支持任意输入是scalar
    return true;
  }
};
/*********************************************************************************/
class StoreAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "StoreApiCall";
  }
  virtual std::string GetApiName() const {
    return "Store";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"datacopy.h"};
  }
};
/*********************************************************************************/
class ConcatAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcConcatTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ConcatApiCall";
  }
  virtual std::string GetApiName() const {
    return "Concat";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"concat.h"};
  }
};
/*********************************************************************************/
class GatherAscIrCodegenImpl : public AscIrCodegen {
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
    return {"gather.h"};
  }
};
/*********************************************************************************/
class TransposeAscIrCodegenImpl : public AscIrCodegen {
 public:
   virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcDefaultTmpSize(node);
  }
  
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

class ErfAscIrCodegenImpl : public AscIrCodegen {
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

class TanhAscIrCodegenImpl : public AscIrCodegen {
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

class GeluAscIrCodegenImpl : public AscIrCodegen {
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
class LogicalOrAscIrCodegenImpl : public AscIrCodegen {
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
  bool IsScalarInputSupportedIfExchangeInputs(const std::vector<bool> &is_scalar_list) const override {
    GE_ASSERT_EQ(is_scalar_list.size(), 2UL);
    return OnlySecondInputSupportScalar({is_scalar_list[1], is_scalar_list[0]});
  }
  bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const override {
    return OnlySecondInputSupportScalar(is_scalar_list);
  }
  bool IsInplaceSupported(const ge::AscNode &or_node) const override {
    (void) or_node;
    return true;
  }
};

class LogicalAndAscIrCodegenImpl : public AscIrCodegen {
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

class BitwiseAndAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcDefaultTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "BinaryTmpApiCall";
  }
  virtual std::string GetApiName() const {
    return "BitwiseAndExtend";
  }
  virtual std::vector<std::string> LoadApiHeaderFiles() const {
    return {"bitwise_and.h"};
  }
};

class FloorDivAscIrCodegenImpl : public AscIrCodegen {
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

class PowAscIrCodegenImpl : public AscIrCodegen {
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

class AxpyAscIrCodegenImpl : public AscIrCodegen {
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
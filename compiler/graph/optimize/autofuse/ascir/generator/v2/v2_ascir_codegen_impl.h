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

#include "ascendc_ir.h"
#include "../../reg_func/defalut_reg_func.h"
namespace ge {
namespace ascir {

/*********************************************************************************/
class VfAscIrCodegenImpl : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "VfCall";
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
};

class ScalarAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Scalar";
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
    return "LoadApiCall";
  }
  virtual std::string GetApiName() const {
    return "Load";
  }
};

class BroadcastAscIrCodegenImplV2 : public AscIrCodegen {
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
};

class AbsAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Abs";
  }
};

class ExpAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Exp";
  }
};

class RemovePadAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "RemovePad";
  }
};

class PadAscIrCodegenImplV2 : public AscIrCodegen {
 public:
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
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Ln";
  }
};

class SqrtAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Sqrt";
  }
};

class RsqrtAscIrCodegenImplV2 : public AscIrCodegen {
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
};

class NegAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Neg";
  }
};

class ReluAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Relu";
  }
};

class ReciprocalAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcDefaultTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "ReciprocalExtend";
  }
};

class SignAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcSignTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "SignExtend";
  }
};

class IsnanAscIrCodegenImplV2 : public AscIrCodegen {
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
};

class IsFiniteAscIrCodegenImplV2 : public AscIrCodegen {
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
};

class LogicalNotAscIrCodegenImplV2 : public AscIrCodegen {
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
};

class MaxAscIrCodegenImplV2 : public AscIrCodegen {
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
};

class SumAscIrCodegenImplV2 : public AscIrCodegen {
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
};

class MinAscIrCodegenImplV2 : public AscIrCodegen {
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
};

class MeanAscIrCodegenImplV2 : public AscIrCodegen {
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
};

class ProdAscIrCodegenImplV2 : public AscIrCodegen {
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
};

class AnyAscIrCodegenImplV2 : public AscIrCodegen {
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
};

class AllAscIrCodegenImplV2 : public AscIrCodegen {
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
};

class EqAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcEqTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "CompareApiCall";
  }
  virtual std::string GetApiName() const {
    return "EQ";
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
};

class SigmoidAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcSigmoidTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "SigmoidExtend";
  }
};

class Ub2ubAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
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
};

class AddAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "BinaryApicall";
  }
  virtual std::string GetApiName() const {
    return "Add";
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
};

class MinimumAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "BinaryApicall";
  }
  virtual std::string GetApiName() const {
    return "AscendC::Min";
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
};
/*********************************************************************************/
class StoreAscIrCodegenImplV2 : public AscIrCodegen {
 public:
  virtual std::string GetApiCallName() const {
    return "StoreApiCall";
  }
  virtual std::string GetApiName() const {
    return "Store";
  }
};
/*********************************************************************************/
class ConcatAscIrCodegenImplV2 : public AscIrCodegen {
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
};

class BitwiseAndAscIrCodegenImplV2 : public AscIrCodegen {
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
};

}  // namespace ascir
}  // namespace ge

#endif  //__ASCIR_CODEGEN_IMPL__
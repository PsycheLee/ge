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

#ifndef __ASCIR_CODEGEN_IMPL__
#define __ASCIR_CODEGEN_IMPL__

#include "ascendc_ir.h"
#include "../../reg_func/defalut_reg_func.h"

namespace ge {
namespace ascir {

/*********************************************************************************/
class DataAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Data";
  }
};

class ScalarAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Scalar";
  }
};

class IndexExprAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "IndexExpr";
  }
};

class OutputAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Output";
  }
};

class WorkspaceAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Workspace";
  }
};

class LoadAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Load";
  }
};

class BroadcastAscIrCodegenImpl {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcBroadCastTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Broadcast";
  }
};

class NopAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Nop";
  }
};

class CastAscIrCodegenImpl {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcCastTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Cast";
  }
};

class AbsAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Abs";
  }
};

class ExpAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Exp";
  }
};

class RemovePadAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "RemovePad";
  }
};

class LnAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Ln";
  }
};

class SqrtAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Sqrt";
  }
};

class RsqrtAscIrCodegenImpl {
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

class NegAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Neg";
  }
};

class ReluAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "Relu";
  }
};

class ReciprocalAscIrCodegenImpl {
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

class SignAscIrCodegenImpl {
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

class IsnanAscIrCodegenImpl {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcIsnanTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "IsnanExtend";
  }
};

class IsFiniteAscIrCodegenImpl {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcIsFiniteTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "IsFiniteExtend";
  }
};

class LogicalNotAscIrCodegenImpl {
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

class MaxAscIrCodegenImpl {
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

class SumAscIrCodegenImpl {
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

class MinAscIrCodegenImpl {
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

class MeanAscIrCodegenImpl {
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

class ProdAscIrCodegenImpl {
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

class AnyAscIrCodegenImpl {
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

class AllAscIrCodegenImpl {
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

class GeAscIrCodegenImpl {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcGeTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "GE";
  }
};

class EqAscIrCodegenImpl {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcEqTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "EQ";
  }
};

class NeAscIrCodegenImpl {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcNeTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "NE";
  }
};

class GtAscIrCodegenImpl {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcGtTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "GT";
  }
};

class LeAscIrCodegenImpl {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcLeTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }

  virtual std::string GetApiName() const {
    return "LE";
  }
};

class LtAscIrCodegenImpl {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcLtTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "LT";
  }
};

class SigmoidAscIrCodegenImpl {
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

class Ub2ubAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "ApiCall";
  }
  virtual std::string GetApiName() const {
    return "DataCopy";
  }
};

/**************************************************************/
class DivAscIrCodegenImpl {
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

class SubAscIrCodegenImpl {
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

class AddAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "BinaryApicall";
  }
  virtual std::string GetApiName() const {
    return "Add";
  }
};

class MulAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "BinaryApicall";
  }
  virtual std::string GetApiName() const {
    return "Mul";
  }
};

class TrueDivAscIrCodegenImpl {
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

class MinimumAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "BinaryApicall";
  }
  virtual std::string GetApiName() const {
    return "AscendC::Min";
  }
};

class MaximumAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "BinaryApicall";
  }
  virtual std::string GetApiName() const {
    return "AscendC::Max";
  }
};
/*********************************************************************************/

class WhereAscIrCodegenImpl {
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

class SelectAscIrCodegenImpl {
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
class LeakyReluAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "LeakyReluApiCall";
  }
  virtual std::string GetApiName() const {
    return "LeakyRelu";
  }
};
/*********************************************************************************/
class ClipByValueAscIrCodegenImpl {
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
class StoreAscIrCodegenImpl {
 public:
  virtual std::string GetApiCallName() const {
    return "StoreApiCall";
  }
  virtual std::string GetApiName() const {
    return "Store";
  }
};
/*********************************************************************************/
class ConcatAscIrCodegenImpl {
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
class GatherAscIrCodegenImpl {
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
class TransposeAscIrCodegenImpl {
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

class ErfAscIrCodegenImpl {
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

class TanhAscIrCodegenImpl {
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

class GeluAscIrCodegenImpl {
 public:
  virtual std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) {
    return CalcDefaultTmpSize(node);
  }

  virtual std::string GetApiCallName() const {
    return "UnaryApiTmpV2Call";
  }
  virtual std::string GetApiName() const {
    return "Gelu";
  }
};
/*********************************************************************************/
class LogicalOrAscIrCodegenImpl {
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

class LogicalAndAscIrCodegenImpl {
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

class BitwiseAndAscIrCodegenImpl {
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

class FloorDivAscIrCodegenImpl {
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

class PowAscIrCodegenImpl {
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
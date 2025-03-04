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
#include "graph/types.h"
#include "graph/tensor.h"

namespace ge {
namespace ascir {
EXPORT_GENERATOR()

REG_ASC_IR_START_NODE(Data).Attr<int64_t>("index");
REG_ASC_IR_START_NODE(Scalar).Attr<std::string>("value");
REG_ASC_IR_START_NODE(IndexExpr).Attr<int64_t>("expr");

// todo:codegen切换Constant到Scalar后，废弃Constant
REG_ASC_IR_START_NODE(Constant).Attr<float>("value").Attr<ge::DataType>("dtype");

REG_ASC_IR_1IO(Output).Attr<int64_t>("index");
REG_ASC_IR_1IO(Workspace).StartNode();
REG_ASC_IR_1IO(Load).UseFirstInputDataType().UseFirstInputView().Attr<std::string>("offset");
REG_ASC_IR_1IO(Broadcast).UseFirstInputDataType();
REG_ASC_IR_1IO(Store).UseFirstInputDataType().UseFirstInputView().Attr<std::string>("offset");
REG_ASC_IR_1IO(Nop).UseFirstInputDataType();
REG_ASC_IR_1IO(Cast);
REG_ASC_IR_1IO(Abs).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_1IO(Exp).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_1IO(Sqrt).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_1IO(Rsqrt).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_1IO(Reciprocal).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_1IO(Erf).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_1IO(Sign).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_1IO(Tanh).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_1IO(Isnan).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_1IO(Relu).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_1IO(Neg).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_1IO(LogicalNot).UseFirstInputDataType().UseFirstInputView();

REG_ASC_IR_1IO(Max).UseFirstInputDataType();
REG_ASC_IR_1IO(Sum).UseFirstInputDataType();
REG_ASC_IR_1IO(Min).UseFirstInputDataType();
REG_ASC_IR_1IO(Mean).UseFirstInputDataType();
REG_ASC_IR_1IO(Prod).UseFirstInputDataType();
REG_ASC_IR_1IO(Sigmoid).UseFirstInputDataType();

REG_ASC_IR_2I1O(Add).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_2I1O(Sub).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_2I1O(Div).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_2I1O(Mul).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_2I1O(Minimum).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_2I1O(Maximum).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_2I1O(TrueDiv).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_2I1O(LogicalOr).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_2I1O(LogicalAnd).UseFirstInputDataType().UseFirstInputView();

REG_ASC_IR_2I1O(Ge).UseFirstInputView();
REG_ASC_IR_2I1O(Eq).UseFirstInputView();
REG_ASC_IR_2I1O(Ne).UseFirstInputView();
REG_ASC_IR_2I1O(Gt).UseFirstInputView();
REG_ASC_IR_2I1O(Le).UseFirstInputView();

REG_ASC_IR_1IO(Muls).UseFirstInputDataType().UseFirstInputView();

REG_ASC_IR(Concat).DynamicInput("x").Outputs({"y"}).UseFirstInputDataType();

REG_ASC_IR(Select)
    .Inputs({"x1", "x2", "x3"})
    .Outputs({"y"})
    .UseSecondInputDataType();

REG_ASC_IR(Where)
    .Inputs({"x1", "x2", "x3"})
    .Outputs({"y"})
    .UseSecondInputDataType();
REG_ASC_IR_1IO(ZerosLike).UseFirstInputDataType().UseFirstInputView();

// gtc 用的暂时保留
REG_ASC_IR_2I1O(Dropout).UseFirstInputDataType();

REG_ASC_IR(FlashSoftmax)
    .Inputs({"x1", "x2", "x3"})
    .Outputs({"y1", "y2", "y3"})
    .UseFirstInputDataType();
REG_ASC_IR_START_NODE(TbufData);

REG_ASC_IR_2I1O(MatMul).UseFirstInputDataType();

}  // namespace ascir
}

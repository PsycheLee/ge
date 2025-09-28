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
namespace ge {
namespace ascir {
EXPORT_GENERATOR()

// todo: to be deleted，无输入节点需要图提供特别的接口
REG_ASC_IR_START_NODE_WITH_ATTR(Data);
REG_ASC_IR_START_NODE(Constant);
REG_ASC_IR_START_NODE(Workspace);
REG_ASC_IR_START_NODE(TbufData);
REG_ASC_IR_1IO(Output);

REG_ASC_IR_1IO(Load).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_1IO(Broadcast).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_1IO(Store).UseFirstInputDataType().UseFirstInputView();

//这里先打桩用来测试
REG_ASC_IR_1IO(WorkspaceWithInput).UseFirstInputDataType().UseFirstInputView();

/*
 * todo nop比较特别，不确定是不是缺陷，原定义中，GEIR与ASCIR是不同的，GEIR多了个必选属性
namespace ge {
REG_OP(Nop)
    .REQUIRED_ATTR(dst_type, Int)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Nop)
}

namespace ascir::ops {
REG_OPS(Nop)
OPS_INPUT(0, x)
OPS_OUTPUT(0, y)
END_OPS(Nop)
}
 */
REG_ASC_IR_1IO(Nop).UseFirstInputDataType();
REG_ASC_IR_1IO(Cast).UseFirstInputView();

REG_ASC_IR_1IO(Abs).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_1IO(Exp).UseFirstInputDataType().UseFirstInputView();

REG_ASC_IR_1IO(Max).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_1IO(Sum).UseFirstInputDataType().UseFirstInputView();

REG_ASC_IR_2I1O(Add).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_2I1O(Sub).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_2I1O(Div).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_2I1O(Mul).UseFirstInputDataType().UseFirstInputView();

REG_ASC_IR_2I1O(GT).UseFirstInputDataType().UseFirstInputView();
REG_ASC_IR_2I1O(Muls).UseFirstInputDataType().UseFirstInputView();

REG_ASC_IR_2I1O(Axpy).UseFirstInputDataType().UseFirstInputView();

REG_ASC_IR(Where).Input("x1", "T1").Input("x2", "T2").Input("x3", "T2").Output("y", "T2")
    .DataType("T1", TensorType{DT_UINT8})
    .DataType("T2", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT16, DT_INT32, DT_INT64});

REG_ASC_IR_2I1O(MatMul).UseFirstInputDataType();

REG_ASC_IR(FlashSoftmax)
.Inputs({"x1", "x2", "x3"})
    .Outputs({"y1", "y2", "y3"})
    .UseFirstInputDataType();
REG_ASC_IR_2I1O(Dropout).UseFirstInputDataType();
REG_ASC_IR_2I1O(Select).UseFirstInputDataType();
// 适配add_layer_norm新增的api
REG_ASC_IR(CalcMean)
    .Inputs({"x1", "x2", "x3"})
    .Outputs({"y1", "y2", "y3"})
    .Attr<int64_t>("reduce_axis")
    .DataTypes({PromptDtype(0U), 0U, PromptDtype(0U)})
    .Views({ReduceView(0U, "reduce_axis"), 0U, 0U});
REG_ASC_IR(CalcMeanSlice)
    .Inputs({"x1", "x2", "x3"})
    .Outputs({"y1", "y2", "y3"})
    .Attr<int64_t>("reduce_axis")
    .DataTypes({PromptDtype(0U), 0U, PromptDtype(0U)})
    .Views({ReduceView(0U, "reduce_axis"), 0U, 0U});
REG_ASC_IR(CalcRstd).Inputs({"x1", "x2", "x3"}).Outputs({"y1", "y2"}).DataTypes({0U, 1U}).Views({0U, 1U});
REG_ASC_IR(CalcRstdSlice).Inputs({"x1", "x2"}).Outputs({"y1", "y2"}).DataTypes({0U, 1U}).Views({0U, 1U});
REG_ASC_IR(VFWelfordPart1Update)
    .Inputs({"x1", "x2", "x3"})
    .Outputs({"y1", "y2", "y3", "y4"})
    .DataTypes({0U, PromptDtype(0U), PromptDtype(0U), PromptDtype(0U)})
    .UseFirstInputView();
REG_ASC_IR(VFWelfordPart1Finalize)
    .Inputs({"x1", "x2"})
    .Outputs({"y1", "y2"})
    .Attr<int64_t>("reduce_axis_input0")
    .Attr<int64_t>("reduce_axis_input1")
    .UseFirstInputDataType()
    .Views({ReduceView(0U, "reduce_axis_input0"), ReduceView(0U, "reduce_axis_input1")});
REG_ASC_IR(VFCalcYWelford).Inputs({"x1", "x2", "x3"}).Outputs({"y1"}).UseSecondInputDataType().UseFirstInputView();
REG_ASC_IR(CalcY).Inputs({"x1", "x2", "x3", "x4"}).Outputs({"y1"}).UseSecondInputDataType().UseFirstInputView();
REG_ASC_IR(Concat).DynamicInput("x", "T").Output("y", "T").CalcTmpBufSize("CalcConcatTmpSize")
    .DataType("T", TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64, DT_FLOAT16, DT_FLOAT});
REG_ASC_IR(Transpose).Input("x", "T").Output("y", "T")
    .DataType("T", TensorType{DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16, DT_FLOAT})
    .ApiTilingDataType("ConfusionTransposeTiling");
REG_ASC_IR(Ge)
    .Input("x1", "T1")
    .Input("x2", "T1")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcGeTmpSize")
    .UseFirstInputView()
    .DataType("T1", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT64})
    .DataType("T2", TensorType{DT_UINT8});
REG_ASC_IR(Eq)
    .Input("x1", "T1")
    .Input("x2", "T1")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcEqTmpSize")
    .UseFirstInputView()
    .DataType("T1", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT64, DT_INT32})
    .DataType("T2", TensorType{DT_UINT8});
REG_ASC_IR(Pad)
    .Input("x", "T")
    .Output("y", "T")
    .CalcTmpBufSize("CalcPadTmpSize")
    .DataType("T", TensorType{DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_FLOAT16, DT_FLOAT})
    .ApiTilingDataType("PadTiling");

REG_ASC_IR(Scalar)
    .Inputs({})
    .Output("y", "T")
    .DataType("T", TensorType{DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64,
                              DT_FLOAT16, DT_FLOAT})
    .StartNode()
    .Attr<std::string>("value");

REG_ASC_IR(Ne)
    .Input("x1", "T1")
    .Input("x2", "T1")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcNeTmpSize")
    .UseFirstInputView()
    .DataType("T1", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT64})
    .DataType("T2", TensorType{DT_UINT8});
REG_ASC_IR(Gt)
    .Input("x1", "T1")
    .Input("x2", "T1")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcGtTmpSize")
    .UseFirstInputView()
    .DataType("T1", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT64, DT_INT32})
    .DataType("T2", TensorType{DT_UINT8});
REG_ASC_IR(Le)
    .Input("x1", "T1")
    .Input("x2", "T1")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcLeTmpSize")
    .UseFirstInputView()
    .DataType("T1", TensorType{DT_FLOAT16, DT_FLOAT, DT_INT64})
    .DataType("T2", TensorType{DT_UINT8});
REG_ASC_IR(Lt)
    .Input("x1", "T1")
    .Input("x2", "T1")
    .Output("y", "T2")
    .CalcTmpBufSize("CalcLtTmpSize")
    .UseFirstInputView()
    .DataType("T1", TensorType{DT_FLOAT16, DT_FLOAT})
    .DataType("T2", TensorType{DT_UINT8});
REG_ASC_IR(LogicalNot).Input("x", "T").Output("y", "T").CalcTmpBufSize("CalcLogicalNotTmpSize")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT, DT_UINT8, DT_INT16, DT_INT32});
REG_ASC_IR(Rsqrt).Input("x", "T").Output("y", "T").CalcTmpBufSize("CalcRsqrtTmpSize")
    .DataType("T", TensorType{DT_FLOAT16, DT_FLOAT});

REG_ASC_IR(VectorFunc)
    .DynamicInput("x", "T")
    .DynamicOutput("y", "T")
    .Attr<std::string>("sub_graph_name");
}  // namespace ascir
}

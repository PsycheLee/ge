// Generated from asc-ir definition files, any modification made to this file may be overwritten after compile.
// If you want to add self-defined asc-ir, please create a seperated header file.
#ifndef ASCIR_OPS_ASCIR_OPS_H_
#define ASCIR_OPS_ASCIR_OPS_H_

#include "ascir_ops_utils.h"

#include "cg_utils.h"

// Defined at ascir_builtin_ops.cpp:23
namespace ge {
REG_OP(Data)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Data)
}
namespace ascir {
namespace ops {
REG_OPS(Data)
  OPS_INPUT(0, x)
  OPS_OUTPUT(0, y)
END_OPS(Data)
}
}

// Defined at ascir_builtin_ops.cpp:24
namespace ge {
REG_OP(Workspace)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Workspace)
}
namespace ascir {
namespace ops {
REG_OPS(Workspace)
  OPS_INPUT(0, x)
  OPS_OUTPUT(0, y)
END_OPS(Workspace)
}
}

// Defined at ascir_builtin_ops.cpp:25
namespace ge {
REG_OP(Output)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Output)
}
namespace ascir {
namespace ops {
REG_OPS(Output)
  OPS_INPUT(0, x)
  OPS_OUTPUT(0, y)
END_OPS(Output)
}
}

// Defined at ascir_builtin_ops.cpp:27
namespace ge {
REG_OP(Load)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Load)
}
namespace ascir {
namespace ops {
REG_OPS(Load)
  OPS_INPUT(0, x)
  OPS_OUTPUT(0, y)
END_OPS(Load)
}
}

// Defined at ascir_builtin_ops.cpp:28
namespace ge {
REG_OP(Broadcast)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Broadcast)
}
namespace ascir {
namespace ops {
REG_OPS(Broadcast)
  OPS_INPUT(0, x)
  OPS_OUTPUT(0, y)
END_OPS(Broadcast)
}
}

// Defined at ascir_builtin_ops.cpp:29
namespace ge {
REG_OP(Store)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Store)
}
namespace ascir {
namespace ops {
REG_OPS(Store)
  OPS_INPUT(0, x)
  OPS_OUTPUT(0, y)
END_OPS(Store)
}
}

// Defined at ascir_builtin_ops.cpp:47
namespace ge {
REG_OP(Nop)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Nop)
}
namespace ascir {
namespace ops {
REG_OPS(Nop)
  OPS_INPUT(0, x)
  OPS_OUTPUT(0, y)
END_OPS(Nop)
}
}

// Defined at ascir_builtin_ops.cpp:48
namespace ge {
REG_OP(Cast)
    .REQUIRED_ATTR(dst_type, Int)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Cast)
}
namespace ascir {
namespace ops {
REG_OPS_WITH_ATTR(Cast)
  OPS_ATTR_NAME_START()
    OPS_ATTR_NAME(dst_type)
  OPS_ATTR_NAME_END()
  OPS_ATTR(dst_type, ge::DataType)
  OPS_INPUT(0, x)
  OPS_OUTPUT(0, y)
END_OPS(Cast)
}
}

// Defined at ascir_builtin_ops.cpp:53
namespace ge {
REG_OP(Abs)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Abs)
}
namespace ascir {
namespace ops {
REG_OPS(Abs)
  OPS_INPUT(0, x)
  OPS_OUTPUT(0, y)
END_OPS(Abs)
}
}

// Defined at ascir_builtin_ops.cpp:54
namespace ge {
REG_OP(Max)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Max)
}
namespace ascir {
namespace ops {
REG_OPS(Max)
  OPS_INPUT(0, x)
  OPS_OUTPUT(0, y)
END_OPS(Max)
}
}

// Defined at ascir_builtin_ops.cpp:55
namespace ge {
REG_OP(Sum)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Sum)
}
namespace ascir {
namespace ops {
REG_OPS(Sum)
  OPS_INPUT(0, x)
  OPS_OUTPUT(0, y)
END_OPS(Sum)
}
}

// Defined at ascir_builtin_ops.cpp:56
namespace ge {
REG_OP(Sub)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Sub)
}
namespace ascir {
namespace ops {
REG_OPS(Sub)
  OPS_INPUT(0, x1)
  OPS_INPUT(1, x2)
  OPS_OUTPUT(0, y)
END_OPS(Sub)
}
}

// Defined at ascir_builtin_ops.cpp:57
namespace ge {
REG_OP(Div)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Div)
}
namespace ascir {
namespace ops {
REG_OPS(Div)
  OPS_INPUT(0, x1)
  OPS_INPUT(1, x2)
  OPS_OUTPUT(0, y)
END_OPS(Div)
}
}

// Defined at ascir_builtin_ops.cpp:58
namespace ge {
REG_OP(Exp)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Exp)
}
namespace ascir {
namespace ops {
REG_OPS(Exp)
  OPS_INPUT(0, x)
  OPS_OUTPUT(0, y)
END_OPS(Exp)
}
}

// Defined at ascir_builtin_ops.cpp:60
namespace ge {
REG_OP(MatMul)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(MatMul)
}
namespace ascir {
namespace ops {
REG_OPS(MatMul)
  OPS_INPUT(0, x1)
  OPS_INPUT(1, x2)
  OPS_OUTPUT(0, y)
END_OPS(MatMul)
}
}

// Defined at ascir_builtin_ops.cpp:61
namespace ge {
REG_OP(Muls)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Muls)
}
namespace ascir {
namespace ops {
REG_OPS(Muls)
  OPS_INPUT(0, x1)
  OPS_INPUT(1, x2)
  OPS_OUTPUT(0, y)
END_OPS(Muls)
}
}

// Defined at ascir_builtin_ops.cpp:62
namespace ge {
REG_OP(Mul)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Mul)
}
namespace ascir {
namespace ops {
REG_OPS(Mul)
  OPS_INPUT(0, x1)
  OPS_INPUT(1, x2)
  OPS_OUTPUT(0, y)
END_OPS(Mul)
}
}

// Defined at ascir_builtin_ops.cpp:63
namespace ge {
REG_OP(Add)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Add)
}
namespace ascir {
namespace ops {
REG_OPS(Add)
  OPS_INPUT(0, x1)
  OPS_INPUT(1, x2)
  OPS_OUTPUT(0, y)
END_OPS(Add)
}
}

// Defined at ascir_builtin_ops.cpp:65
namespace ge {
REG_OP(TbufData)
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(TbufData)
}
namespace ascir {
namespace ops {
REG_OPS(TbufData)
  OPS_OUTPUT(0, y)
END_OPS(TbufData)
}
}

// Defined at ascir_builtin_ops.cpp:67
namespace ge {
REG_OP(FlashSoftmax)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .INPUT(x3, TensorType::ALL())
    .OUTPUT(y1, TensorType::ALL())
    .OUTPUT(y2, TensorType::ALL())
    .OUTPUT(y3, TensorType::ALL())
.OP_END_FACTORY_REG(FlashSoftmax)
}
namespace ascir {
namespace ops {
REG_OPS(FlashSoftmax)
  OPS_INPUT(0, x1)
  OPS_INPUT(1, x2)
  OPS_INPUT(2, x3)
  OPS_OUTPUT(0, y1)
  OPS_OUTPUT(1, y2)
  OPS_OUTPUT(2, y3)
END_OPS(FlashSoftmax)
}
}

// Defined at ascir_builtin_ops.cpp:68
namespace ge {
REG_OP(Dropout)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Dropout)
}
namespace ascir {
namespace ops {
REG_OPS(Dropout)
  OPS_INPUT(0, x1)
  OPS_INPUT(1, x2)
  OPS_OUTPUT(0, y)
END_OPS(Dropout)
}
}

// Defined at ascir_builtin_ops.cpp:69
namespace ge {
REG_OP(Select)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG(Select)
}
namespace ascir {
namespace ops {
REG_OPS(Select)
  OPS_INPUT(0, x1)
  OPS_INPUT(1, x2)
  OPS_OUTPUT(0, y)
END_OPS(Select)
}
}

namespace ascir {
namespace cg {
inline ascir::ops::Data Data(const char *name, ascir::Graph &graph) {
  ascir::ops::Data op(name);
  graph.AddNode(op);

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  THROW(PadOutputViewToSched(op.y));

  return op;
}
inline ascir::ops::Data Data(const char *name, ascir::Graph &graph, ge::DataType dt, const std::vector<ascir::AxisId> &axes, const std::vector<ascir::SizeExpr> &repeats, const std::vector<ascir::SizeExpr> &strides) {
  ascir::ops::Data op(name);
  graph.AddNode(op);

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  op.y.axis = axes;
  op.y.repeats = repeats;
  op.y.strides = strides;

  THROW(PadOutputViewToSched(op.y));

  return op;
}
inline ascir::ops::Data ContiguousData(const char *name, ascir::Graph &graph, ge::DataType dt, const std::vector<ascir::Axis> &axes) {
  ascir::ops::Data op(name);
  graph.AddNode(op);

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  op.y.SetContiguousView(axes);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
inline ascir::ops::Workspace Workspace(const char *name, ascir::Graph &graph) {
  ascir::ops::Workspace op(name);
  graph.AddNode(op);

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  THROW(PadOutputViewToSched(op.y));

  return op;
}
inline ascir::ops::Workspace Workspace(const char *name, ascir::Graph &graph, ge::DataType dt, const std::vector<ascir::AxisId> &axes, const std::vector<ascir::SizeExpr> &repeats, const std::vector<ascir::SizeExpr> &strides) {
  ascir::ops::Workspace op(name);
  graph.AddNode(op);

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  op.y.axis = axes;
  op.y.repeats = repeats;
  op.y.strides = strides;

  THROW(PadOutputViewToSched(op.y));

  return op;
}
inline ascir::ops::Workspace ContiguousWorkspace(const char *name, ascir::Graph &graph, ge::DataType dt, const std::vector<ascir::Axis> &axes) {
  ascir::ops::Workspace op(name);
  graph.AddNode(op);

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  op.y.SetContiguousView(axes);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
template <const int I0>
ascir::ops::Output Output(const char *name, const OperatorOutput<I0> &x_in) {
  ascir::ops::Output op(name);
  AddToGraphFollowOp(*(x_in.__op), op);

  op.x = x_in;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  THROW(PadOutputViewToSched(op.y));

  return op;
}
template <const int I0>
ascir::ops::Load Load(const char *name, const OperatorOutput<I0> &x_in) {
  ascir::ops::Load op(name);
  AddToGraphFollowOp(*(x_in.__op), op);

  op.x = x_in;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);
  op.y.axis = static_cast<std::vector<AxisId>>(x_in.axis);
  op.y.repeats = static_cast<std::vector<SizeExpr>>(x_in.repeats);
  op.y.strides = static_cast<std::vector<SizeExpr>>(x_in.strides);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
template <const int I0>
ascir::ops::Broadcast Broadcast(const char *name, const OperatorOutput<I0> &x_in) {
  ascir::ops::Broadcast op(name);
  AddToGraphFollowOp(*(x_in.__op), op);

  op.x = x_in;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
template <const int I0>
ascir::ops::Store Store(const char *name, const OperatorOutput<I0> &x_in) {
  ascir::ops::Store op(name);
  AddToGraphFollowOp(*(x_in.__op), op);

  op.x = x_in;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);
  op.y.axis = static_cast<std::vector<AxisId>>(x_in.axis);
  op.y.repeats = static_cast<std::vector<SizeExpr>>(x_in.repeats);
  op.y.strides = static_cast<std::vector<SizeExpr>>(x_in.strides);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
template <const int I0>
ascir::ops::Nop Nop(const char *name, const OperatorOutput<I0> &x_in) {
  ascir::ops::Nop op(name);
  AddToGraphFollowOp(*(x_in.__op), op);

  op.x = x_in;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
template <const int I0>
ascir::ops::Cast Cast(const char *name, const OperatorOutput<I0> &x_in, const ge::DataType &dst_type) {
  ascir::ops::Cast op(name);
  AddToGraphFollowOp(*(x_in.__op), op);

  op.x = x_in;

  op.dst_type = dst_type;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dst_type;
  op.y.axis = static_cast<std::vector<AxisId>>(x_in.axis);
  op.y.repeats = static_cast<std::vector<SizeExpr>>(x_in.repeats);
  op.y.strides = static_cast<std::vector<SizeExpr>>(x_in.strides);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
template <const int I0>
ascir::ops::Abs Abs(const char *name, const OperatorOutput<I0> &x_in) {
  ascir::ops::Abs op(name);
  AddToGraphFollowOp(*(x_in.__op), op);

  op.x = x_in;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);
  op.y.axis = static_cast<std::vector<AxisId>>(x_in.axis);
  op.y.repeats = static_cast<std::vector<SizeExpr>>(x_in.repeats);
  op.y.strides = static_cast<std::vector<SizeExpr>>(x_in.strides);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
template <const int I0>
ascir::ops::Max Max(const char *name, const OperatorOutput<I0> &x_in) {
  ascir::ops::Max op(name);
  AddToGraphFollowOp(*(x_in.__op), op);

  op.x = x_in;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
template <const int I0>
ascir::ops::Sum Sum(const char *name, const OperatorOutput<I0> &x_in) {
  ascir::ops::Sum op(name);
  AddToGraphFollowOp(*(x_in.__op), op);

  op.x = x_in;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
template <const int I0, const int I1>
ascir::ops::Sub Sub(const char *name, const OperatorOutput<I0> &x1_in, const OperatorOutput<I1> &x2_in) {
  ascir::ops::Sub op(name);
  AddToGraphFollowOp(*(x1_in.__op), op);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y.axis = static_cast<std::vector<AxisId>>(x1_in.axis);
  op.y.repeats = static_cast<std::vector<SizeExpr>>(x1_in.repeats);
  op.y.strides = static_cast<std::vector<SizeExpr>>(x1_in.strides);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
template <const int I0, const int I1>
ascir::ops::Div Div(const char *name, const OperatorOutput<I0> &x1_in, const OperatorOutput<I1> &x2_in) {
  ascir::ops::Div op(name);
  AddToGraphFollowOp(*(x1_in.__op), op);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y.axis = static_cast<std::vector<AxisId>>(x1_in.axis);
  op.y.repeats = static_cast<std::vector<SizeExpr>>(x1_in.repeats);
  op.y.strides = static_cast<std::vector<SizeExpr>>(x1_in.strides);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
template <const int I0>
ascir::ops::Exp Exp(const char *name, const OperatorOutput<I0> &x_in) {
  ascir::ops::Exp op(name);
  AddToGraphFollowOp(*(x_in.__op), op);

  op.x = x_in;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);
  op.y.axis = static_cast<std::vector<AxisId>>(x_in.axis);
  op.y.repeats = static_cast<std::vector<SizeExpr>>(x_in.repeats);
  op.y.strides = static_cast<std::vector<SizeExpr>>(x_in.strides);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
template <const int I0, const int I1>
ascir::ops::MatMul MatMul(const char *name, const OperatorOutput<I0> &x1_in, const OperatorOutput<I1> &x2_in) {
  ascir::ops::MatMul op(name);
  AddToGraphFollowOp(*(x1_in.__op), op);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
template <const int I0, const int I1>
ascir::ops::Muls Muls(const char *name, const OperatorOutput<I0> &x1_in, const OperatorOutput<I1> &x2_in) {
  ascir::ops::Muls op(name);
  AddToGraphFollowOp(*(x1_in.__op), op);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y.axis = static_cast<std::vector<AxisId>>(x1_in.axis);
  op.y.repeats = static_cast<std::vector<SizeExpr>>(x1_in.repeats);
  op.y.strides = static_cast<std::vector<SizeExpr>>(x1_in.strides);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
template <const int I0, const int I1>
ascir::ops::Mul Mul(const char *name, const OperatorOutput<I0> &x1_in, const OperatorOutput<I1> &x2_in) {
  ascir::ops::Mul op(name);
  AddToGraphFollowOp(*(x1_in.__op), op);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y.axis = static_cast<std::vector<AxisId>>(x1_in.axis);
  op.y.repeats = static_cast<std::vector<SizeExpr>>(x1_in.repeats);
  op.y.strides = static_cast<std::vector<SizeExpr>>(x1_in.strides);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
template <const int I0, const int I1>
ascir::ops::Add Add(const char *name, const OperatorOutput<I0> &x1_in, const OperatorOutput<I1> &x2_in) {
  ascir::ops::Add op(name);
  AddToGraphFollowOp(*(x1_in.__op), op);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y.axis = static_cast<std::vector<AxisId>>(x1_in.axis);
  op.y.repeats = static_cast<std::vector<SizeExpr>>(x1_in.repeats);
  op.y.strides = static_cast<std::vector<SizeExpr>>(x1_in.strides);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
inline ascir::ops::TbufData TbufData(const char *name, ascir::Graph &graph) {
  ascir::ops::TbufData op(name);
  graph.AddNode(op);

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  THROW(PadOutputViewToSched(op.y));

  return op;
}
inline ascir::ops::TbufData TbufData(const char *name, ascir::Graph &graph, ge::DataType dt, const std::vector<ascir::AxisId> &axes, const std::vector<ascir::SizeExpr> &repeats, const std::vector<ascir::SizeExpr> &strides) {
  ascir::ops::TbufData op(name);
  graph.AddNode(op);

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  op.y.axis = axes;
  op.y.repeats = repeats;
  op.y.strides = strides;

  THROW(PadOutputViewToSched(op.y));

  return op;
}
inline ascir::ops::TbufData ContiguousTbufData(const char *name, ascir::Graph &graph, ge::DataType dt, const std::vector<ascir::Axis> &axes) {
  ascir::ops::TbufData op(name);
  graph.AddNode(op);

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  op.y.SetContiguousView(axes);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
template <const int I0, const int I1, const int I2>
ascir::ops::FlashSoftmax FlashSoftmax(const char *name, const OperatorOutput<I0> &x1_in, const OperatorOutput<I1> &x2_in, const OperatorOutput<I2> &x3_in) {
  ascir::ops::FlashSoftmax op(name);
  AddToGraphFollowOp(*(x1_in.__op), op);

  op.x1 = x1_in;
  op.x2 = x2_in;
  op.x3 = x3_in;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y1.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y2.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y3.dtype = static_cast<ge::DataType>(x1_in.dtype);

  THROW(PadOutputViewToSched(op.y1));
  THROW(PadOutputViewToSched(op.y2));
  THROW(PadOutputViewToSched(op.y3));

  return op;
}
template <const int I0, const int I1>
ascir::ops::Dropout Dropout(const char *name, const OperatorOutput<I0> &x1_in, const OperatorOutput<I1> &x2_in) {
  ascir::ops::Dropout op(name);
  AddToGraphFollowOp(*(x1_in.__op), op);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
template <const int I0, const int I1>
ascir::ops::Select Select(const char *name, const OperatorOutput<I0> &x1_in, const OperatorOutput<I1> &x2_in) {
  ascir::ops::Select op(name);
  AddToGraphFollowOp(*(x1_in.__op), op);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);

  THROW(PadOutputViewToSched(op.y));

  return op;
}
}
}

#endif  // ASCIR_OPS_ASCIR_OPS_H_

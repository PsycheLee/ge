// Generated from asc-ir definition files, any modification made to this file may be overwritten after compile.
// If you want to add self-defined asc-ir, please create a seperated header file.
#ifndef ASCIR_OPS_ASCIR_OPS_H_
#define ASCIR_OPS_ASCIR_OPS_H_

#include "ascend_ir/ascend_ir_core/ascend_ir.h"

#include "ascend_ir/ascend_reg_ops.h"

#include "utils/cg_utils.h"

#include <variant>
#include <type_traits>
#include <tuple>

// Defined at ascir_stub_builtin_ops.cc:15
namespace ge {
REG_OP(Data)
    .REQUIRED_ATTR(index, Int)
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Data)
}
namespace ge {
namespace ascir_op {
struct Data : public ge::op::Data {
  static constexpr const char *Type = "Data";
  using AscDataNodeAttr = ge::AscDataNodeAttr;
  AscDataNodeAttr &attr;
  AscOpOutput y;
  int64_t &index;
  inline Data(const char *name, AscGraph &graph) : ge::op::Data(name), attr(AscDataNodeAttr::GetAttrGroup(*this)),
    y(this, 0),
    index(attr.index) {
    graph.AddNode(*this) ;
  }
  inline Data(const char *name) : ge::op::Data(name), attr(AscDataNodeAttr::GetAttrGroup(*this)),
    y(this, 0),
    index(attr.index) {}
};
}
}

namespace ge {
REG_OP(Reduction)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Reduction)
}
namespace ge {
namespace ascir_op {
struct Reduction : public ge::op::Reduction {
  static constexpr const char *Type = "Reduction";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Reduction(const char *name) : ge::op::Reduction(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x(this),
    y(this, 0) {}
};
}
}


// Defined at ascir_stub_builtin_ops.cc:18
namespace ge {
REG_OP(Workspace)
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Workspace)
}
namespace ge {
namespace ascir_op {
struct Workspace : public ge::op::Workspace {
  static constexpr const char *Type = "Workspace";
  AscNodeAttr &attr;
  AscOpOutput y;
  inline Workspace(const char *name, AscGraph &graph) : ge::op::Workspace(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    y(this, 0) {
    graph.AddNode(*this) ;
  }
  inline Workspace(const char *name) : ge::op::Workspace(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:19
namespace ge {
REG_OP(TbufData)
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(TbufData)
}
namespace ge {
namespace ascir_op {
struct TbufData : public ge::op::TbufData {
  static constexpr const char *Type = "TbufData";
  AscNodeAttr &attr;
  AscOpOutput y;
  inline TbufData(const char *name, AscGraph &graph) : ge::op::TbufData(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    y(this, 0) {
    graph.AddNode(*this) ;
  }
  inline TbufData(const char *name) : ge::op::TbufData(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:20
namespace ge {
REG_OP(Output)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Output)
}
namespace ge {
namespace ascir_op {
struct Output : public ge::op::Output {
  static constexpr const char *Type = "Output";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Output(const char *name) : ge::op::Output(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:22
namespace ge {
REG_OP(Load)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Load)
}
namespace ge {
namespace ascir_op {
struct Load : public ge::op::Load {
  static constexpr const char *Type = "Load";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Load(const char *name) : ge::op::Load(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:23
namespace ge {
REG_OP(Broadcast)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Broadcast)
}
namespace ge {
namespace ascir_op {
struct Broadcast : public ge::op::Broadcast {
  static constexpr const char *Type = "Broadcast";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Broadcast(const char *name) : ge::op::Broadcast(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:24
namespace ge {
REG_OP(Store)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Store)
}
namespace ge {
namespace ascir_op {
struct Store : public ge::op::Store {
  static constexpr const char *Type = "Store";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Store(const char *name) : ge::op::Store(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:27
namespace ge {
REG_OP(WorkspaceWithInput)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(WorkspaceWithInput)
}
namespace ge {
namespace ascir_op {
struct WorkspaceWithInput : public ge::op::WorkspaceWithInput {
  static constexpr const char *Type = "WorkspaceWithInput";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline WorkspaceWithInput(const char *name) : ge::op::WorkspaceWithInput(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:46
namespace ge {
REG_OP(Nop)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Nop)
}
namespace ge {
namespace ascir_op {
struct Nop : public ge::op::Nop {
  static constexpr const char *Type = "Nop";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Nop(const char *name) : ge::op::Nop(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:50
namespace ge {
REG_OP(Abs)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Abs)
}
namespace ge {
namespace ascir_op {
struct Abs : public ge::op::Abs {
  static constexpr const char *Type = "Abs";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Abs(const char *name) : ge::op::Abs(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:51
namespace ge {
REG_OP(Exp)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Exp)
}
namespace ge {
namespace ascir_op {
struct Exp : public ge::op::Exp {
  static constexpr const char *Type = "Exp";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Exp(const char *name) : ge::op::Exp(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:53
namespace ge {
REG_OP(Max)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Max)
}
namespace ge {
namespace ascir_op {
struct Max : public ge::op::Max {
  static constexpr const char *Type = "Max";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Max(const char *name) : ge::op::Max(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:54
namespace ge {
REG_OP(Sum)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Sum)
}
namespace ge {
namespace ascir_op {
struct Sum : public ge::op::Sum {
  static constexpr const char *Type = "Sum";
  AscNodeAttr &attr;
  AscOpInput<0> x;
  AscOpOutput y;
  inline Sum(const char *name) : ge::op::Sum(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:56
namespace ge {
REG_OP(Add)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Add)
}
namespace ge {
namespace ascir_op {
struct Add : public ge::op::Add {
  static constexpr const char *Type = "Add";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Add(const char *name) : ge::op::Add(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:57
namespace ge {
REG_OP(Sub)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Sub)
}
namespace ge {
namespace ascir_op {
struct Sub : public ge::op::Sub {
  static constexpr const char *Type = "Sub";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Sub(const char *name) : ge::op::Sub(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:58
namespace ge {
REG_OP(Div)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Div)
}
namespace ge {
namespace ascir_op {
struct Div : public ge::op::Div {
  static constexpr const char *Type = "Div";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Div(const char *name) : ge::op::Div(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:59
namespace ge {
REG_OP(Mul)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Mul)
}
namespace ge {
namespace ascir_op {
struct Mul : public ge::op::Mul {
  static constexpr const char *Type = "Mul";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Mul(const char *name) : ge::op::Mul(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:61
namespace ge {
REG_OP(GT)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(GT)
}
namespace ge {
namespace ascir_op {
struct GT : public ge::op::GT {
  static constexpr const char *Type = "GT";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline GT(const char *name) : ge::op::GT(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:62
namespace ge {
REG_OP(Muls)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Muls)
}
namespace ge {
namespace ascir_op {
struct Muls : public ge::op::Muls {
  static constexpr const char *Type = "Muls";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Muls(const char *name) : ge::op::Muls(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:65
namespace ge {
REG_OP(MatMul)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OPTIONAL_INPUT(x3, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(MatMul)
}
namespace ge {
namespace ascir_op {
struct MatMul : public ge::op::MatMul {
  static constexpr const char *Type = "MatMul";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpInput<2> x3;
  AscOpOutput y;
  inline MatMul(const char *name) : ge::op::MatMul(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    x3(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:71
namespace ge {
REG_OP(FlashSoftmax)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .INPUT(x3, TensorType::ALL())
    .OUTPUT(y1, TensorType::ALL())
    .OUTPUT(y2, TensorType::ALL())
    .OUTPUT(y3, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(FlashSoftmax)
}
namespace ge {
namespace ascir_op {
struct FlashSoftmax : public ge::op::FlashSoftmax {
  static constexpr const char *Type = "FlashSoftmax";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpInput<2> x3;
  AscOpOutput y1;
  AscOpOutput y2;
  AscOpOutput y3;
  inline FlashSoftmax(const char *name) : ge::op::FlashSoftmax(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    x3(this),
    y1(this, 0),
    y2(this, 1),
    y3(this, 2) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:75
namespace ge {
REG_OP(Dropout)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Dropout)
}
namespace ge {
namespace ascir_op {
struct Dropout : public ge::op::Dropout {
  static constexpr const char *Type = "Dropout";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Dropout(const char *name) : ge::op::Dropout(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:76
namespace ge {
REG_OP(Select)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Select)
}
namespace ge {
namespace ascir_op {
struct Select : public ge::op::Select {
  static constexpr const char *Type = "Select";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y;
  inline Select(const char *name) : ge::op::Select(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:78
namespace ge {
REG_OP(CalcMean)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .INPUT(x3, TensorType::ALL())
    .OUTPUT(y1, TensorType::ALL())
    .OUTPUT(y2, TensorType::ALL())
    .OUTPUT(y3, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(CalcMean)
}
namespace ge {
namespace ascir_op {
struct CalcMean : public ge::op::CalcMean {
  static constexpr const char *Type = "CalcMean";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpInput<2> x3;
  AscOpOutput y1;
  AscOpOutput y2;
  AscOpOutput y3;
  inline CalcMean(const char *name) : ge::op::CalcMean(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    x3(this),
    y1(this, 0),
    y2(this, 1),
    y3(this, 2) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:79
namespace ge {
REG_OP(CalcMeanSlice)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .INPUT(x3, TensorType::ALL())
    .OUTPUT(y1, TensorType::ALL())
    .OUTPUT(y2, TensorType::ALL())
    .OUTPUT(y3, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(CalcMeanSlice)
}
namespace ge {
namespace ascir_op {
struct CalcMeanSlice : public ge::op::CalcMeanSlice {
  static constexpr const char *Type = "CalcMeanSlice";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpInput<2> x3;
  AscOpOutput y1;
  AscOpOutput y2;
  AscOpOutput y3;
  inline CalcMeanSlice(const char *name) : ge::op::CalcMeanSlice(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    x3(this),
    y1(this, 0),
    y2(this, 1),
    y3(this, 2) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:80
namespace ge {
REG_OP(CalcRstd)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .INPUT(x3, TensorType::ALL())
    .OUTPUT(y1, TensorType::ALL())
    .OUTPUT(y2, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(CalcRstd)
}
namespace ge {
namespace ascir_op {
struct CalcRstd : public ge::op::CalcRstd {
  static constexpr const char *Type = "CalcRstd";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpInput<2> x3;
  AscOpOutput y1;
  AscOpOutput y2;
  inline CalcRstd(const char *name) : ge::op::CalcRstd(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    x3(this),
    y1(this, 0),
    y2(this, 1) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:81
namespace ge {
REG_OP(CalcRstdSlice)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y1, TensorType::ALL())
    .OUTPUT(y2, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(CalcRstdSlice)
}
namespace ge {
namespace ascir_op {
struct CalcRstdSlice : public ge::op::CalcRstdSlice {
  static constexpr const char *Type = "CalcRstdSlice";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y1;
  AscOpOutput y2;
  inline CalcRstdSlice(const char *name) : ge::op::CalcRstdSlice(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    y1(this, 0),
    y2(this, 1) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:82
namespace ge {
REG_OP(VFWelfordPart1Update)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .INPUT(x3, TensorType::ALL())
    .OUTPUT(y1, TensorType::ALL())
    .OUTPUT(y2, TensorType::ALL())
    .OUTPUT(y3, TensorType::ALL())
    .OUTPUT(y4, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(VFWelfordPart1Update)
}
namespace ge {
namespace ascir_op {
struct VFWelfordPart1Update : public ge::op::VFWelfordPart1Update {
  static constexpr const char *Type = "VFWelfordPart1Update";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpInput<2> x3;
  AscOpOutput y1;
  AscOpOutput y2;
  AscOpOutput y3;
  AscOpOutput y4;
  inline VFWelfordPart1Update(const char *name) : ge::op::VFWelfordPart1Update(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    x3(this),
    y1(this, 0),
    y2(this, 1),
    y3(this, 2),
    y4(this, 3) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:86
namespace ge {
REG_OP(VFWelfordPart1Finalize)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .OUTPUT(y1, TensorType::ALL())
    .OUTPUT(y2, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(VFWelfordPart1Finalize)
}
namespace ge {
namespace ascir_op {
struct VFWelfordPart1Finalize : public ge::op::VFWelfordPart1Finalize {
  static constexpr const char *Type = "VFWelfordPart1Finalize";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpOutput y1;
  AscOpOutput y2;
  inline VFWelfordPart1Finalize(const char *name) : ge::op::VFWelfordPart1Finalize(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    y1(this, 0),
    y2(this, 1) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:87
namespace ge {
REG_OP(VFCalcYWelford)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .INPUT(x3, TensorType::ALL())
    .OUTPUT(y1, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(VFCalcYWelford)
}
namespace ge {
namespace ascir_op {
struct VFCalcYWelford : public ge::op::VFCalcYWelford {
  static constexpr const char *Type = "VFCalcYWelford";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpInput<2> x3;
  AscOpOutput y1;
  inline VFCalcYWelford(const char *name) : ge::op::VFCalcYWelford(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    x3(this),
    y1(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:88
namespace ge {
REG_OP(Concat)
    .DYNAMIC_INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(Concat)
}
namespace ge {
namespace ascir_op {
struct Concat : public ge::op::Concat {
  static constexpr const char *Type = "Concat";
  AscNodeAttr &attr;
  AscOpDynamicInput<0> x;
  AscOpOutput y;
  inline Concat(const char *name) : ge::op::Concat(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:89
namespace ge {
REG_OP(FakeOpA)
    .DYNAMIC_INPUT(dx, TensorType::ALL())
    .OPTIONAL_INPUT(x2, TensorType::ALL())
    .INPUT(x3, TensorType::ALL())
    .INPUT(x4, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(FakeOpA)
}
namespace ge {
namespace ascir_op {
struct FakeOpA : public ge::op::FakeOpA {
  static constexpr const char *Type = "FakeOpA";
  AscNodeAttr &attr;
  AscOpDynamicInput<0> dx;
  AscOpInput<1> x2;
  AscOpInput<2> x3;
  AscOpInput<3> x4;
  AscOpOutput y;
  inline FakeOpA(const char *name) : ge::op::FakeOpA(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    dx(this),
    x2(this),
    x3(this),
    x4(this),
    y(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:90
namespace ge {
REG_OP(CalcY)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .INPUT(x3, TensorType::ALL())
    .INPUT(x4, TensorType::ALL())
    .OUTPUT(y1, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(CalcY)
}
namespace ge {
namespace ascir_op {
struct CalcY : public ge::op::CalcY {
  static constexpr const char *Type = "CalcY";
  AscNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpInput<2> x3;
  AscOpInput<3> x4;
  AscOpOutput y1;
  inline CalcY(const char *name) : ge::op::CalcY(name), attr(AscNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    x3(this),
    x4(this),
    y1(this, 0) {}
};
}
}

// Defined at ascir_stub_builtin_ops.cc:91
namespace ge {
REG_OP(CalcMeanStub)
    .REQUIRED_ATTR(reduce_axis_dim, Int)
    .INPUT(x1, TensorType::ALL())
    .INPUT(x2, TensorType::ALL())
    .INPUT(x3, TensorType::ALL())
    .OUTPUT(y1, TensorType::ALL())
    .OUTPUT(y2, TensorType::ALL())
    .OUTPUT(y3, TensorType::ALL())
    .OUTPUT(y4, TensorType::ALL())
.OP_END_FACTORY_REG_WITHOUT_REGISTER(CalcMeanStub)
}
namespace ge {
namespace ascir_op {
struct CalcMeanStub : public ge::op::CalcMeanStub {
  static constexpr const char *Type = "CalcMeanStub";
struct AscCalcMeanStubNodeAttr: public AscNodeAttr {
  ~AscCalcMeanStubNodeAttr() override = default;
  static AscCalcMeanStubNodeAttr &GetAttrGroup(ge::Operator &op) {
    auto opdesc = ge::OpDescUtils::GetOpDescFromOperator(op).get();
    CHECK_NOTNULL_WITH_THROW_EXCEPTION(opdesc);
    auto attr_group = opdesc->GetOrCreateAttrsGroup<AscCalcMeanStubNodeAttr>();
    CHECK_NOTNULL_WITH_THROW_EXCEPTION(attr_group);
    return *attr_group;
  };
  std::unique_ptr<AttrGroupsBase> Clone() override {
    return ComGraphMakeUnique<AscCalcMeanStubNodeAttr>(*this);
  };
  int64_t reduce_axis_dim;
};
  AscCalcMeanStubNodeAttr &attr;
  AscOpInput<0> x1;
  AscOpInput<1> x2;
  AscOpInput<2> x3;
  AscOpOutput y1;
  AscOpOutput y2;
  AscOpOutput y3;
  AscOpOutput y4;
  int64_t &reduce_axis_dim;
  inline CalcMeanStub(const char *name) : ge::op::CalcMeanStub(name), attr(AscCalcMeanStubNodeAttr::GetAttrGroup(*this)),
    x1(this),
    x2(this),
    x3(this),
    y1(this, 0),
    y2(this, 1),
    y3(this, 2),
    y4(this, 3),
    reduce_axis_dim(attr.reduce_axis_dim) {}
};
}
}

namespace ge {
namespace ascir {
namespace cg {
inline auto Data(const char *name, ge::AscGraph &graph, const int64_t &index) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Data>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.index = index;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Data(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::AxisId> &axis_ids, const std::vector<ge::Expression> &repeats, const std::vector<ge::Expression> &strides, const int64_t &index) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Data>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.index = index;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  *op.y.axis = axis_ids;
  *op.y.repeats = repeats;
  *op.y.strides = strides;

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto ContiguousData(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::Axis> &axes, const int64_t &index) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Data>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.index = index;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  op.y.SetContiguousView(axes);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Data(const char *name, ge::AscGraph &graph) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Data>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Data(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::AxisId> &axis_ids, const std::vector<ge::Expression> &repeats, const std::vector<ge::Expression> &strides) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Data>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  *op.y.axis = axis_ids;
  *op.y.repeats = repeats;
  *op.y.strides = strides;

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto ContiguousData(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::Axis> &axes) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Data>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  op.y.SetContiguousView(axes);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Workspace(const char *name, ge::AscGraph &graph) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Workspace>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Workspace(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::AxisId> &axis_ids, const std::vector<ge::Expression> &repeats, const std::vector<ge::Expression> &strides) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Workspace>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  *op.y.axis = axis_ids;
  *op.y.repeats = repeats;
  *op.y.strides = strides;

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto ContiguousWorkspace(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::Axis> &axes) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Workspace>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  op.y.SetContiguousView(axes);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto TbufData(const char *name, ge::AscGraph &graph) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::TbufData>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto TbufData(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::AxisId> &axis_ids, const std::vector<ge::Expression> &repeats, const std::vector<ge::Expression> &strides) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::TbufData>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  *op.y.axis = axis_ids;
  *op.y.repeats = repeats;
  *op.y.strides = strides;

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto ContiguousTbufData(const char *name, ge::AscGraph &graph, ge::DataType dt, const std::vector<ge::Axis> &axes) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::TbufData>(name, graph);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = dt;
  op.y.SetContiguousView(axes);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Output(const char *name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Output>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Load(const char *name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Load>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);
  // set tmp view to store input view and apply view transform
  View x_tmp = {*x_in.axis, *x_in.repeats, *x_in.strides};
  auto trans_infos = CodeGenUtils::GetOwnerGraphAscAttr(op.y.GetOwnerOp())->trans_info_road;
  auto y_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y_in_api_sched_axis, op.attr.sched.axis, std::move(x_tmp)).second;
    std::tie(*op.y.axis, *op.y.repeats, *op.y.strides) = std::make_tuple(axes, repeats, strides);
  }

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Broadcast(const char *name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Broadcast>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Store(const char *name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Store>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);
  // set tmp view to store input view and apply view transform
  View x_tmp = {*x_in.axis, *x_in.repeats, *x_in.strides};
  auto trans_infos = CodeGenUtils::GetOwnerGraphAscAttr(op.y.GetOwnerOp())->trans_info_road;
  auto y_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y_in_api_sched_axis, op.attr.sched.axis, std::move(x_tmp)).second;
    std::tie(*op.y.axis, *op.y.repeats, *op.y.strides) = std::make_tuple(axes, repeats, strides);
  }

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Store(const char *name, const ge::AscOpOutput &ub_in, ge::AscOpOutput &gm_output) {
  auto store_out = Store(name, ub_in);
  auto &gm_producer = const_cast<Operator &>(gm_output.GetOwnerOp());
  auto &store_op = const_cast<Operator &>(store_out.GetOwnerOp());
  gm_producer.SetInput(0U, store_op, 0U);
  AddEdgeForNode(store_op, 0U, gm_producer, 0U);
  auto *gm_producer_attr = CodeGenUtils::GetOwnerOpAscAttr(gm_producer);
  gm_producer_attr->sched.exec_order = CodeGenUtils::GenNextExecId(store_op);
}
inline auto WorkspaceWithInput(const char *name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::WorkspaceWithInput>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);
  // set tmp view to store input view and apply view transform
  View x_tmp = {*x_in.axis, *x_in.repeats, *x_in.strides};
  auto trans_infos = CodeGenUtils::GetOwnerGraphAscAttr(op.y.GetOwnerOp())->trans_info_road;
  auto y_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y_in_api_sched_axis, op.attr.sched.axis, std::move(x_tmp)).second;
    std::tie(*op.y.axis, *op.y.repeats, *op.y.strides) = std::make_tuple(axes, repeats, strides);
  }

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Nop(const char *name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Nop>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}

inline auto Abs(const char *name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Abs>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);
  // set tmp view to store input view and apply view transform
  View x_tmp = {*x_in.axis, *x_in.repeats, *x_in.strides};
  auto trans_infos = CodeGenUtils::GetOwnerGraphAscAttr(op.y.GetOwnerOp())->trans_info_road;
  auto y_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y_in_api_sched_axis, op.attr.sched.axis, std::move(x_tmp)).second;
    std::tie(*op.y.axis, *op.y.repeats, *op.y.strides) = std::make_tuple(axes, repeats, strides);
  }

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Exp(const char *name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Exp>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);
  // set tmp view to store input view and apply view transform
  View x_tmp = {*x_in.axis, *x_in.repeats, *x_in.strides};
  auto trans_infos = CodeGenUtils::GetOwnerGraphAscAttr(op.y.GetOwnerOp())->trans_info_road;
  auto y_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y_in_api_sched_axis, op.attr.sched.axis, std::move(x_tmp)).second;
    std::tie(*op.y.axis, *op.y.repeats, *op.y.strides) = std::make_tuple(axes, repeats, strides);
  }

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Max(const char *name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Max>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Sum(const char *name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Sum>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x = x_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Add(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Add>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);
  // set tmp view to store input view and apply view transform
  View x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto trans_infos = CodeGenUtils::GetOwnerGraphAscAttr(op.y.GetOwnerOp())->trans_info_road;
  auto y_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y.axis, *op.y.repeats, *op.y.strides) = std::make_tuple(axes, repeats, strides);
  }

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Sub(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Sub>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);
  // set tmp view to store input view and apply view transform
  View x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto trans_infos = CodeGenUtils::GetOwnerGraphAscAttr(op.y.GetOwnerOp())->trans_info_road;
  auto y_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y.axis, *op.y.repeats, *op.y.strides) = std::make_tuple(axes, repeats, strides);
  }

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Div(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Div>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);
  // set tmp view to store input view and apply view transform
  View x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto trans_infos = CodeGenUtils::GetOwnerGraphAscAttr(op.y.GetOwnerOp())->trans_info_road;
  auto y_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y.axis, *op.y.repeats, *op.y.strides) = std::make_tuple(axes, repeats, strides);
  }

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Mul(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Mul>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);
  // set tmp view to store input view and apply view transform
  View x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto trans_infos = CodeGenUtils::GetOwnerGraphAscAttr(op.y.GetOwnerOp())->trans_info_road;
  auto y_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y.axis, *op.y.repeats, *op.y.strides) = std::make_tuple(axes, repeats, strides);
  }

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto GT(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::GT>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);
  // set tmp view to store input view and apply view transform
  View x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto trans_infos = CodeGenUtils::GetOwnerGraphAscAttr(op.y.GetOwnerOp())->trans_info_road;
  auto y_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y.axis, *op.y.repeats, *op.y.strides) = std::make_tuple(axes, repeats, strides);
  }

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Muls(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Muls>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);
  // set tmp view to store input view and apply view transform
  View x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto trans_infos = CodeGenUtils::GetOwnerGraphAscAttr(op.y.GetOwnerOp())->trans_info_road;
  auto y_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y.axis, *op.y.repeats, *op.y.strides) = std::make_tuple(axes, repeats, strides);
  }

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto MatMul(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::MatMul>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto MatMul(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in, const ge::AscOpOutput &x3_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::MatMul>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;
  op.x3 = x3_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto FlashSoftmax(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in, const ge::AscOpOutput &x3_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::FlashSoftmax>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;
  op.x3 = x3_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y1.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y2.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y3.dtype = static_cast<ge::DataType>(x1_in.dtype);

  op.y1.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y2.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y3.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y1));
  THROW(PadOutputViewToSched(op.y2));
  THROW(PadOutputViewToSched(op.y3));
  *op.y1.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y1.axis, op.attr.sched.loop_axis);
  *op.y2.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y2.axis, op.attr.sched.loop_axis);
  *op.y3.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y3.axis, op.attr.sched.loop_axis);

  return std::make_tuple(op.y1 ,op.y2 ,op.y3);
}
inline auto Dropout(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Dropout>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto Select(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Select>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x1_in.dtype);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto CalcMean(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in, const ge::AscOpOutput &x3_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::CalcMean>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;
  op.x3 = x3_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y1.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y2.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y3.dtype = static_cast<ge::DataType>(x1_in.dtype);

  op.y1.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y2.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y3.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y1));
  THROW(PadOutputViewToSched(op.y2));
  THROW(PadOutputViewToSched(op.y3));
  *op.y1.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y1.axis, op.attr.sched.loop_axis);
  *op.y2.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y2.axis, op.attr.sched.loop_axis);
  *op.y3.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y3.axis, op.attr.sched.loop_axis);

  return std::make_tuple(op.y1 ,op.y2 ,op.y3);
}
inline auto CalcMeanSlice(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in, const ge::AscOpOutput &x3_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::CalcMeanSlice>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;
  op.x3 = x3_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y1.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y2.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y3.dtype = static_cast<ge::DataType>(x1_in.dtype);

  op.y1.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y2.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y3.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y1));
  THROW(PadOutputViewToSched(op.y2));
  THROW(PadOutputViewToSched(op.y3));
  *op.y1.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y1.axis, op.attr.sched.loop_axis);
  *op.y2.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y2.axis, op.attr.sched.loop_axis);
  *op.y3.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y3.axis, op.attr.sched.loop_axis);

  return std::make_tuple(op.y1 ,op.y2 ,op.y3);
}
inline auto CalcRstd(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in, const ge::AscOpOutput &x3_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::CalcRstd>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;
  op.x3 = x3_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y1.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y2.dtype = static_cast<ge::DataType>(x1_in.dtype);

  op.y1.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y2.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y1));
  THROW(PadOutputViewToSched(op.y2));
  *op.y1.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y1.axis, op.attr.sched.loop_axis);
  *op.y2.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y2.axis, op.attr.sched.loop_axis);

  return std::make_tuple(op.y1 ,op.y2);
}
inline auto CalcRstdSlice(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::CalcRstdSlice>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y1.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y2.dtype = static_cast<ge::DataType>(x1_in.dtype);

  op.y1.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y2.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y1));
  THROW(PadOutputViewToSched(op.y2));
  *op.y1.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y1.axis, op.attr.sched.loop_axis);
  *op.y2.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y2.axis, op.attr.sched.loop_axis);

  return std::make_tuple(op.y1 ,op.y2);
}
inline auto VFWelfordPart1Update(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in, const ge::AscOpOutput &x3_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::VFWelfordPart1Update>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;
  op.x3 = x3_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y1.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y2.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y3.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y4.dtype = static_cast<ge::DataType>(x1_in.dtype);
  // set tmp view to store input view and apply view transform
  View x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto trans_infos = CodeGenUtils::GetOwnerGraphAscAttr(op.y1.GetOwnerOp())->trans_info_road;
  auto y1_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y1_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y1.axis, *op.y1.repeats, *op.y1.strides) = std::make_tuple(axes, repeats, strides);
  }
  // set tmp view to store input view and apply view transform
  x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto y2_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y2_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y2.axis, *op.y2.repeats, *op.y2.strides) = std::make_tuple(axes, repeats, strides);
  }
  // set tmp view to store input view and apply view transform
  x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto y3_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y3_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y3.axis, *op.y3.repeats, *op.y3.strides) = std::make_tuple(axes, repeats, strides);
  }
  // set tmp view to store input view and apply view transform
  x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto y4_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y4_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y4.axis, *op.y4.repeats, *op.y4.strides) = std::make_tuple(axes, repeats, strides);
  }

  op.y1.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y2.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y3.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y4.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y1));
  THROW(PadOutputViewToSched(op.y2));
  THROW(PadOutputViewToSched(op.y3));
  THROW(PadOutputViewToSched(op.y4));
  *op.y1.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y1.axis, op.attr.sched.loop_axis);
  *op.y2.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y2.axis, op.attr.sched.loop_axis);
  *op.y3.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y3.axis, op.attr.sched.loop_axis);
  *op.y4.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y4.axis, op.attr.sched.loop_axis);

  return std::make_tuple(op.y1 ,op.y2 ,op.y3 ,op.y4);
}
inline auto VFWelfordPart1Finalize(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::VFWelfordPart1Finalize>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y1.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y2.dtype = static_cast<ge::DataType>(x1_in.dtype);

  op.y1.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y2.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y1));
  THROW(PadOutputViewToSched(op.y2));
  *op.y1.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y1.axis, op.attr.sched.loop_axis);
  *op.y2.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y2.axis, op.attr.sched.loop_axis);

  return std::make_tuple(op.y1 ,op.y2);
}
inline auto VFCalcYWelford(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in, const ge::AscOpOutput &x3_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::VFCalcYWelford>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;
  op.x3 = x3_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y1.dtype = static_cast<ge::DataType>(x2_in.dtype);
  // set tmp view to store input view and apply view transform
  View x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto trans_infos = CodeGenUtils::GetOwnerGraphAscAttr(op.y1.GetOwnerOp())->trans_info_road;
  auto y1_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y1_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y1.axis, *op.y1.repeats, *op.y1.strides) = std::make_tuple(axes, repeats, strides);
  }

  op.y1.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y1));
  *op.y1.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y1.axis, op.attr.sched.loop_axis);

  return op.y1;
}
inline auto Concat(const char *name, const ge::AscOpOutput &x_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::Concat>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);


  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(x_in.dtype);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto FakeOpA(const char *name, const ge::AscOpOutput &dx_in, const ge::AscOpOutput &x3_in, const ge::AscOpOutput &x4_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::FakeOpA>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x3 = x3_in;
  op.x4 = x4_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(dx_in.dtype);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto FakeOpA(const char *name, const ge::AscOpOutput &dx_in, const ge::AscOpOutput &x2_in, const ge::AscOpOutput &x3_in, const ge::AscOpOutput &x4_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::FakeOpA>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x2 = x2_in;
  op.x3 = x3_in;
  op.x4 = x4_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y.dtype = static_cast<ge::DataType>(dx_in.dtype);

  op.y.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y));
  *op.y.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y.axis, op.attr.sched.loop_axis);

  return op.y;
}
inline auto CalcY(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in, const ge::AscOpOutput &x3_in, const ge::AscOpOutput &x4_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::CalcY>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;
  op.x3 = x3_in;
  op.x4 = x4_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y1.dtype = static_cast<ge::DataType>(x2_in.dtype);
  // set tmp view to store input view and apply view transform
  View x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto trans_infos = CodeGenUtils::GetOwnerGraphAscAttr(op.y1.GetOwnerOp())->trans_info_road;
  auto y1_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y1_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y1.axis, *op.y1.repeats, *op.y1.strides) = std::make_tuple(axes, repeats, strides);
  }

  op.y1.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y1));
  *op.y1.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y1.axis, op.attr.sched.loop_axis);

  return op.y1;
}
inline auto CalcMeanStub(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in, const ge::AscOpOutput &x3_in, const int64_t &reduce_axis_dim) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::CalcMeanStub>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;
  op.x3 = x3_in;

  op.reduce_axis_dim = reduce_axis_dim;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y1.dtype = DtypeTransformUtils::Prompt(static_cast<ge::DataType>(x1_in.dtype));
  op.y2.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y3.dtype = DtypeTransformUtils::Prompt(static_cast<ge::DataType>(x1_in.dtype));
  op.y4.dtype = static_cast<ge::DataType>(11);
  // set tmp view to store input view and apply view transform
  View x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto trans_infos = CodeGenUtils::GetOwnerGraphAscAttr(op.y1.GetOwnerOp())->trans_info_road;
  auto y1_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::ReduceView(AxisUtils::UpdateViewIfCrossLoop(trans_infos, y1_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second, reduce_axis_dim);
    std::tie(*op.y1.axis, *op.y1.repeats, *op.y1.strides) = std::make_tuple(axes, repeats, strides);
  }
  // set tmp view to store input view and apply view transform
  x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto y2_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y2_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y2.axis, *op.y2.repeats, *op.y2.strides) = std::make_tuple(axes, repeats, strides);
  }
  // set tmp view to store input view and apply view transform
  x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto y3_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y3_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y3.axis, *op.y3.repeats, *op.y3.strides) = std::make_tuple(axes, repeats, strides);
  }
  // set tmp view to store input view and apply view transform
  x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto y4_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y4_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y4.axis, *op.y4.repeats, *op.y4.strides) = std::make_tuple(axes, repeats, strides);
  }

  op.y1.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y2.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y3.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y4.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y1));
  THROW(PadOutputViewToSched(op.y2));
  THROW(PadOutputViewToSched(op.y3));
  THROW(PadOutputViewToSched(op.y4));
  *op.y1.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y1.axis, op.attr.sched.loop_axis);
  *op.y2.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y2.axis, op.attr.sched.loop_axis);
  *op.y3.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y3.axis, op.attr.sched.loop_axis);
  *op.y4.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y4.axis, op.attr.sched.loop_axis);

  return std::make_tuple(op.y1 ,op.y2 ,op.y3 ,op.y4);
}
inline auto CalcMeanStub(const char *name, const ge::AscOpOutput &x1_in, const ge::AscOpOutput &x2_in, const ge::AscOpOutput &x3_in) {
  const auto &op_ptr = std::make_shared<ge::ascir_op::CalcMeanStub>(name);
  auto &op = *op_ptr;
  const auto &desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  desc->SetExtAttr(RELATED_OP, op_ptr);

  op.x1 = x1_in;
  op.x2 = x2_in;
  op.x3 = x3_in;

  op.attr.sched.exec_order = CodeGenUtils::GenNextExecId(op);
  SET_SCHED_AXIS_IF_IN_CONTEXT();

  op.y1.dtype = DtypeTransformUtils::Prompt(static_cast<ge::DataType>(x1_in.dtype));
  op.y2.dtype = static_cast<ge::DataType>(x1_in.dtype);
  op.y3.dtype = DtypeTransformUtils::Prompt(static_cast<ge::DataType>(x1_in.dtype));
  op.y4.dtype = static_cast<ge::DataType>(11);
  // set tmp view to store input view and apply view transform
  View x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto trans_infos = CodeGenUtils::GetOwnerGraphAscAttr(op.y1.GetOwnerOp())->trans_info_road;
  auto y1_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y1_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y1.axis, *op.y1.repeats, *op.y1.strides) = std::make_tuple(axes, repeats, strides);
  }
  // set tmp view to store input view and apply view transform
  x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto y2_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y2_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y2.axis, *op.y2.repeats, *op.y2.strides) = std::make_tuple(axes, repeats, strides);
  }
  // set tmp view to store input view and apply view transform
  x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto y3_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y3_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y3.axis, *op.y3.repeats, *op.y3.strides) = std::make_tuple(axes, repeats, strides);
  }
  // set tmp view to store input view and apply view transform
  x1_tmp = {*x1_in.axis, *x1_in.repeats, *x1_in.strides};
  auto y4_in_api_sched_axis = CodeGenUtils::GetOwnerOpAscAttr(x1_in.GetOwnerOp())->sched.axis;
  {
    const auto &[axes, repeats, strides] = AxisUtils::UpdateViewIfCrossLoop(trans_infos, y4_in_api_sched_axis, op.attr.sched.axis, std::move(x1_tmp)).second;
    std::tie(*op.y4.axis, *op.y4.repeats, *op.y4.strides) = std::make_tuple(axes, repeats, strides);
  }

  op.y1.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y2.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y3.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  op.y4.mem->tensor_id = CodeGenUtils::GenNextTensorId(op);
  THROW(PadOutputViewToSched(op.y1));
  THROW(PadOutputViewToSched(op.y2));
  THROW(PadOutputViewToSched(op.y3));
  THROW(PadOutputViewToSched(op.y4));
  *op.y1.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y1.axis, op.attr.sched.loop_axis);
  *op.y2.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y2.axis, op.attr.sched.loop_axis);
  *op.y3.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y3.axis, op.attr.sched.loop_axis);
  *op.y4.vectorized_axis = AxisUtils::GetDefaultVectorizedAxis(*op.y4.axis, op.attr.sched.loop_axis);

  return std::make_tuple(op.y1 ,op.y2 ,op.y3 ,op.y4);
}
}
}
}

#endif  // ASCIR_OPS_ASCIR_OPS_H_

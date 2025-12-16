#ifndef __PYASCIR_H__
#define __PYASCIR_H__

#include <Python.h>

#ifdef __cplusplus
extern "C" {
#endif

void pyautofuse_type_init();
void pyascir_type_init();
void pyascir_types_type_init();

PyMODINIT_FUNC PyInit_ascir(void);
PyMODINIT_FUNC PyInit_pyautofuse(void);

#ifdef __cplusplus
}
#endif
// 定义统一的算子注册列表
#define REGISTERED_OPS \
  OP(Data)             \
  OP(Scalar)           \
  OP(Workspace)        \
  OP(Output)           \
  OP(IndexExpr)        \
  OP(Load)             \
  OP(Broadcast)        \
  OP(Store)            \
  OP(Cast)             \
  OP(Abs)              \
  OP(Exp)              \
  OP(Sqrt)             \
  OP(Rsqrt)            \
  OP(RemovePad)        \
  OP(Pad)              \
  OP(Neg)              \
  OP(Relu)             \
  OP(Reciprocal)       \
  OP(Erf)              \
  OP(Sign)             \
  OP(Tanh)             \
  OP(Isnan)            \
  OP(Max)              \
  OP(Any)              \
  OP(All)              \
  OP(Sum)              \
  OP(Min)              \
  OP(Mean)             \
  OP(Prod)             \
  OP(Ge)               \
  OP(Ne)               \
  OP(Eq)               \
  OP(Gt)               \
  OP(Le)               \
  OP(Add)              \
  OP(Sub)              \
  OP(Div)              \
  OP(Mul)              \
  OP(TrueDiv)          \
  OP(Minimum)          \
  OP(Maximum)          \
  OP(LogicalOr)        \
  OP(LogicalNot)       \
  OP(LogicalAnd)       \
  OP(Select)           \
  OP(Sigmoid)          \
  OP(Concat)           \
  OP(MatMul)           \
  OP(BatchMatMul)      \
  OP(Where)            \
  OP(Gather)           \
  OP(Transpose)        \
  OP(BitwiseAnd)       \
  OP(Ln)               \
  OP(Lt)               \
  OP(Pow)              \
  OP(ClipByValue)      \
  OP(LeakyRelu)        \
  OP(Nop)              \
  OP(Transpose)        \
  OP(IsFinite)         \
  OP(FloorDiv)         \
  OP(Gelu)             \
  OP(Split)             \
  OP(Axpy)
#endif

#ifndef __ASCIR_H__
#define __ASCIR_H__

#include <vector>
#include "graph/graph.h"

#include "compute_graph.h"
#include "graph_utils_ex.h"
#include "op_desc_utils.h"
#include "ascend_ir_core/ascend_ir.h"
//#include "ascir_ops.h"

//using namespace ge::ascir_op;

namespace ascir {
  using Graph = ge::AscGraph;
  using HintGraph = ge::AscGraph;
  using ImplGraph = ge::AscGraph;
  using NodeView = ge::AscNodePtr;
  using NodeViewVisitorConst = ge::AscNodeVisitor;
  using AxisId = ge::AxisId;
  using Axis = ge::Axis;
  using TensorAttr = ge::AscTensor;
  using SizeExpr = ge::Expression;
  //using TensorView = ge::AscTensorAttr*;
  using TensorView = ge::AscTensor;
  using TensorPtr = ge::AscTensorAttr*;
  using SizeVar = ge::SizeVar;

  // enum
  using ComputeType = ge::ComputeType;
  using ComputeUnit = ge::ComputeUnit;
  using ApiType = ge::ApiType;
  using AllocType = ge::AllocType;
  using MemHardware = ge::MemHardware;
  using Position = ge::Position;

  // id  int64_t
  using Identifier = int64_t;
  using TensorId = Identifier;
  using BufId = Identifier;
  using QueId = Identifier;
  using MergeScopeId = Identifier;
  using ReuseId = Identifier;

}

#endif
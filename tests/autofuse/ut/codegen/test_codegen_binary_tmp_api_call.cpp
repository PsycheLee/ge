#include "gtest/gtest.h"

#include "node_utils_ex.h"
#include "graph_utils.h"

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "codegen_kernel.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "common_utils.h"
#include "api_call_factory.h"
#include "leaky_relu_api_call.h"

using namespace ge;
using namespace ge::ops;
using namespace ge::ascir_op;
using namespace codegen;

TEST(CodegenKernel, BinaryTmpApicall) {
  ge::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Load load_op("load");
  ge::ascir_op::LogicalOr logical_or_op("logical_or");
  graph.AddNode(logical_or_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id};
  *load_op.y.axis = {z0.id, z1.id};
  *load_op.y.repeats = {s0, s1};
  *load_op.y.strides = {s1, One};
  logical_or_op.x1 = load_op.y;
  logical_or_op.x2 = load_op.y;
  *logical_or_op.y.axis = {z0.id, z1.id};
  *logical_or_op.y.repeats = {s0, s1};
  *logical_or_op.y.strides = {s1, One};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z1.id};
  load->outputs[0].attr.vectorized_strides = {One};
  load->outputs[0].attr.dtype = ge::DT_FLOAT;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto logical_or = graph.FindNode("logical_or");
  logical_or->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  logical_or->attr.api.type = ge::ApiType::kAPITypeCompute;
  logical_or->attr.api.unit = ge::ComputeUnit::kUnitVector;
  logical_or->attr.sched.loop_axis = z0.id;
  logical_or->outputs[0].attr.vectorized_axis = {z1.id};
  logical_or->outputs[0].attr.vectorized_strides = {One};
  logical_or->outputs[0].attr.dtype = ge::DT_INT16;
  logical_or->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  logical_or->outputs[0].attr.mem.tensor_id = 1;
  logical_or->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  logical_or->outputs[0].attr.que.id = 2;
  logical_or->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(logical_or->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;

  auto call = ApiCallFactory::Instance().Create(logical_or->GetType());
}

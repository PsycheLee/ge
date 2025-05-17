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
#include "clip_by_value_api_call.h"

using namespace std;
using namespace ascir;
using namespace ge;
using namespace ge::ops;
using namespace ge::ascir_op;
using namespace codegen;

void ClipByValueFloat_BeforeAutofuse(ge::AscGraph &graph, codegen::Tiler &tiler, ge::DataType data_type) {
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);

  tiler.AddAxis(z0);
  tiler.AddSizeVar(ge::SizeVar(s0));

  int order = 0;

  Data x1("x1");
  graph.AddNode(x1);
  x1.attr.sched.axis = {z0.id};
  x1.y.dtype = data_type;
  *x1.y.axis = {z0.id};

  Data x2("x2");
  graph.AddNode(x2);
  x2.attr.sched.axis = {z0.id};
  x2.y.dtype = data_type;
  *x2.y.axis = {z0.id};

  Data x3("x3");
  graph.AddNode(x3);
  x3.attr.sched.axis = {z0.id};
  x3.y.dtype = data_type;
  *x3.y.axis = {z0.id};

  Load load1("load1");
  graph.AddNode(load1);
  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id};
  *load1.y.axis = {z0.id};
  *load1.y.repeats = {s0};
  *load1.y.strides = {One};

  Load load2("load2");
  graph.AddNode(load2);
  load2.x = x2.y;
  load2.attr.sched.axis = {z0.id};
  *load2.y.axis = {z0.id};
  *load2.y.repeats = {s0};
  *load2.y.strides = {One};

  Load load3("load3");
  graph.AddNode(load3);
  load3.x = x3.y;
  load3.attr.sched.axis = {z0.id};
  *load3.y.axis = {z0.id};
  *load3.y.repeats = {s0};
  *load3.y.strides = {One};

  ClipByValue clipbyvalue("clipbyvalue");
  graph.AddNode(clipbyvalue);
  clipbyvalue.x1 = load1.y;
  clipbyvalue.x2 = load2.y;
  clipbyvalue.x3 = load3.y;
  clipbyvalue.attr.sched.axis = {z0.id};
  clipbyvalue.attr.tmp_buffers = {{{ge::Symbol(8192), -1}, MemAttr()}};

  Store store("store");
  graph.AddNode(store);
  store.x = clipbyvalue.y;
  store.attr.sched.axis = {z0.id};
  *store.y.axis = {z0.id};
  *store.y.repeats = {s0};
  *store.y.strides = {One};

  Output y("y");
  graph.AddNode(y);
  y.x = store.y;
  y.attr.sched.axis = {z0.id};
}

void ClipByValueFloat_AfterInferOutput(ge::AscGraph &graph, ge::DataType data_type) {
  auto x1 = graph.FindNode("x1");
  x1->attr.api.compute_type = ComputeType::kComputeInvalid;

  auto x2 = graph.FindNode("x2");
  x2->attr.api.compute_type = ComputeType::kComputeInvalid;

  auto x3 = graph.FindNode("x3");
  x3->attr.api.compute_type = ComputeType::kComputeInvalid;

  auto load1 = graph.FindNode("load1");
  load1->outputs[0].attr.dtype = data_type;
  load1->attr.api.compute_type = ComputeType::kComputeLoad;

  auto load2 = graph.FindNode("load2");
  load2->outputs[0].attr.dtype = data_type;
  load2->attr.api.compute_type = ComputeType::kComputeLoad;

  auto load3 = graph.FindNode("load3");
  load3->outputs[0].attr.dtype = data_type;
  load3->attr.api.compute_type = ComputeType::kComputeLoad;

  auto clipbyvalue = graph.FindNode("clipbyvalue");
  clipbyvalue->outputs[0].attr.dtype = data_type;
  clipbyvalue->outputs[0].attr.axis = load1->outputs[0].attr.axis;
  clipbyvalue->outputs[0].attr.repeats = load1->outputs[0].attr.repeats;
  clipbyvalue->outputs[0].attr.strides = load1->outputs[0].attr.strides;
  clipbyvalue->attr.api.compute_type = ComputeType::kComputeElewise;

  auto store = graph.FindNode("store");
  store->outputs[0].attr.dtype = data_type;
  store->attr.api.compute_type = ComputeType::kComputeStore;

  auto y = graph.FindNode("y");
  y->attr.api.compute_type = ComputeType::kComputeInvalid;
}

void ClipByValueFloat_AfterGetApiInfo(ge::AscGraph &graph) {
  auto x1 = graph.FindNode("x1");
  x1->attr.api.type = ApiType::kAPITypeBuffer;
  x1->attr.api.unit = ComputeUnit::kUnitNone;

  auto x2 = graph.FindNode("x2");
  x2->attr.api.type = ApiType::kAPITypeBuffer;
  x2->attr.api.unit = ComputeUnit::kUnitNone;

  auto x3 = graph.FindNode("x3");
  x3->attr.api.type = ApiType::kAPITypeBuffer;
  x3->attr.api.unit = ComputeUnit::kUnitNone;

  auto load1 = graph.FindNode("load1");
  load1->attr.api.type = ApiType::kAPITypeCompute;
  load1->attr.api.unit = ComputeUnit::kUnitMTE2;

  auto load2 = graph.FindNode("load2");
  load2->attr.api.type = ApiType::kAPITypeCompute;
  load2->attr.api.unit = ComputeUnit::kUnitMTE2;

  auto load3 = graph.FindNode("load3");
  load3->attr.api.type = ApiType::kAPITypeCompute;
  load3->attr.api.unit = ComputeUnit::kUnitMTE2;

  auto clipbyvalue = graph.FindNode("clipbyvalue");
  clipbyvalue->attr.api.type = ApiType::kAPITypeCompute;
  clipbyvalue->attr.api.unit = ComputeUnit::kUnitVector;

  auto store = graph.FindNode("store");
  store->attr.api.type = ApiType::kAPITypeCompute;
  store->attr.api.unit = ComputeUnit::kUnitMTE2;

  auto y = graph.FindNode("y");
  y->attr.api.type = ApiType::kAPITypeBuffer;
  y->attr.api.unit = ComputeUnit::kUnitNone;
}

void ClipByValueFloat_AfterScheduler(ge::AscGraph &graph) {
  auto z0 = graph.GetAllAxis()[0]->id;

  auto [z0T, z0t] = graph.TileSplit(z0);
  auto [z0TB, z0Tb] = graph.BlockSplit(z0T->id);

  auto load1 = graph.FindNode("load1");
  graph.ApplySplit(load1, z0T->id, z0t->id);
  graph.ApplySplit(load1, z0TB->id, z0Tb->id);
  load1->attr.sched.loop_axis = z0Tb->id;
  load1->outputs[0].attr.vectorized_axis = {z0t->id,};
  load1->outputs[0].attr.vectorized_strides = {One,};

  auto load2 = graph.FindNode("load2");
  graph.ApplySplit(load2, z0T->id, z0t->id);
  graph.ApplySplit(load2, z0TB->id, z0Tb->id);
  load2->attr.sched.loop_axis = z0Tb->id;
  load2->outputs[0].attr.vectorized_axis = {z0t->id,};
  load2->outputs[0].attr.vectorized_strides = {One,};

  auto load3 = graph.FindNode("load3");
  graph.ApplySplit(load3, z0T->id, z0t->id);
  graph.ApplySplit(load3, z0TB->id, z0Tb->id);
  load3->attr.sched.loop_axis = z0Tb->id;
  load3->outputs[0].attr.vectorized_axis = {z0t->id,};
  load3->outputs[0].attr.vectorized_strides = {One,};

  auto clipbyvalue = graph.FindNode("clipbyvalue");
  graph.ApplySplit(clipbyvalue, z0T->id, z0t->id);
  graph.ApplySplit(clipbyvalue, z0TB->id, z0Tb->id);
  clipbyvalue->attr.sched.loop_axis = z0Tb->id;
  clipbyvalue->outputs[0].attr.vectorized_axis = {z0t->id,};
  clipbyvalue->outputs[0].attr.vectorized_strides = {One,};

  auto store = graph.FindNode("store");
  graph.ApplySplit(store, z0T->id, z0t->id);
  graph.ApplySplit(store, z0TB->id, z0Tb->id);
  store->attr.sched.loop_axis = z0Tb->id;
  store->outputs[0].attr.vectorized_axis = {z0t->id,};
  store->outputs[0].attr.vectorized_strides = {One,};
}

void ClipByValueFloat_AfterQueBufAlloc(ge::AscGraph &graph) {
  int tensor_id = 0;

  auto x1 = graph.FindNode("x1");
  x1->outputs[0].attr.mem.tensor_id = tensor_id++;
  x1->outputs[0].attr.mem.alloc_type = AllocType::kAllocTypeGlobal;
  x1->outputs[0].attr.mem.hardware = MemHardware::kMemHardwareGM;
  x1->outputs[0].attr.mem.position = Position::kPositionGM;

  auto x2 = graph.FindNode("x2");
  x2->outputs[0].attr.mem.tensor_id = tensor_id++;
  x2->outputs[0].attr.mem.alloc_type = AllocType::kAllocTypeGlobal;
  x2->outputs[0].attr.mem.hardware = MemHardware::kMemHardwareGM;
  x2->outputs[0].attr.mem.position = Position::kPositionGM;

  auto x3 = graph.FindNode("x3");
  x3->outputs[0].attr.mem.tensor_id = tensor_id++;
  x3->outputs[0].attr.mem.alloc_type = AllocType::kAllocTypeGlobal;
  x3->outputs[0].attr.mem.hardware = MemHardware::kMemHardwareGM;
  x3->outputs[0].attr.mem.position = Position::kPositionGM;

  auto load1 = graph.FindNode("load1");
  load1->outputs[0].attr.mem.tensor_id = tensor_id++;
  load1->outputs[0].attr.mem.alloc_type = AllocType::kAllocTypeQueue;
  load1->outputs[0].attr.mem.hardware = MemHardware::kMemHardwareUB;
  load1->outputs[0].attr.mem.position = Position::kPositionVecIn;
  load1->outputs[0].attr.buf.id = ge::kIdNone;
  load1->outputs[0].attr.que.id = 0;
  load1->outputs[0].attr.mem.reuse_id = 0;
  load1->outputs[0].attr.que.depth = 1;
  load1->outputs[0].attr.que.buf_num = 1;
  load1->outputs[0].attr.opt.ref_tensor = ge::kIdNone;
  load1->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto load2 = graph.FindNode("load2");
  load2->outputs[0].attr.mem.tensor_id = tensor_id++;
  load2->outputs[0].attr.mem.alloc_type = AllocType::kAllocTypeQueue;
  load2->outputs[0].attr.mem.hardware = MemHardware::kMemHardwareUB;
  load2->outputs[0].attr.mem.position = Position::kPositionVecIn;
  load2->outputs[0].attr.buf.id = ge::kIdNone;
  load2->outputs[0].attr.que.id = 1;
  load2->outputs[0].attr.mem.reuse_id = 1;
  load2->outputs[0].attr.que.depth = 1;
  load2->outputs[0].attr.que.buf_num = 1;
  load2->outputs[0].attr.opt.ref_tensor = ge::kIdNone;
  load2->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto load3 = graph.FindNode("load3");
  load3->outputs[0].attr.mem.tensor_id = tensor_id++;
  load3->outputs[0].attr.mem.alloc_type = AllocType::kAllocTypeQueue;
  load3->outputs[0].attr.mem.hardware = MemHardware::kMemHardwareUB;
  load3->outputs[0].attr.mem.position = Position::kPositionVecIn;
  load3->outputs[0].attr.buf.id = ge::kIdNone;
  load3->outputs[0].attr.que.id = 2;
  load3->outputs[0].attr.mem.reuse_id = 3;
  load3->outputs[0].attr.que.depth = 1;
  load3->outputs[0].attr.que.buf_num = 1;
  load3->outputs[0].attr.opt.ref_tensor = ge::kIdNone;
  load3->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto clipbyvalue = graph.FindNode("clipbyvalue");
  clipbyvalue->outputs[0].attr.mem.tensor_id = tensor_id++;
  clipbyvalue->outputs[0].attr.mem.alloc_type = AllocType::kAllocTypeQueue;
  clipbyvalue->outputs[0].attr.mem.hardware = MemHardware::kMemHardwareUB;
  clipbyvalue->outputs[0].attr.mem.position = Position::kPositionVecOut;
  clipbyvalue->outputs[0].attr.buf.id = ge::kIdNone;
  clipbyvalue->outputs[0].attr.que.id = 2;
  clipbyvalue->outputs[0].attr.mem.reuse_id = 4;
  clipbyvalue->outputs[0].attr.que.depth = 1;
  clipbyvalue->outputs[0].attr.que.buf_num = 1;
  clipbyvalue->outputs[0].attr.opt.ref_tensor = ge::kIdNone;
  clipbyvalue->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto store = graph.FindNode("store");
  store->outputs[0].attr.mem.tensor_id = tensor_id++;
  store->outputs[0].attr.mem.alloc_type = AllocType::kAllocTypeGlobal;
  store->outputs[0].attr.mem.hardware = MemHardware::kMemHardwareGM;
  store->outputs[0].attr.mem.position = Position::kPositionGM;
}

void ClipByValueFloat_AfterAutofuse(ge::AscGraph &graph, std::vector<ge::AscGraph> &impl_graphs, codegen::Tiler &tiler,
                                    ge::DataType data_type) {
  ClipByValueFloat_BeforeAutofuse(graph, tiler, data_type);
  ClipByValueFloat_AfterInferOutput(graph, data_type);

  impl_graphs.push_back(ge::AscGraph("clip_by_value_float_general_0_nil_0_nil"));
  impl_graphs[0].CopyFrom(graph);
  ClipByValueFloat_AfterGetApiInfo(impl_graphs[0]);
  ClipByValueFloat_AfterScheduler(impl_graphs[0]);
  ClipByValueFloat_AfterQueBufAlloc(impl_graphs[0]);
}

TEST(CodegenKernel, ClipByValueApiCall) {
  ge::AscGraph graph("clip_by_value_float");
  std::vector<ge::AscGraph> test_impl_graphs;
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);

  ClipByValueFloat_AfterAutofuse(graph, test_impl_graphs, tiler, ge::DT_FLOAT);

  auto load1 = graph.FindNode("load1");
  auto load2 = graph.FindNode("load2");
  auto load3 = graph.FindNode("load3");
  auto clipbyvalue = graph.FindNode("clipbyvalue");

  tpipe.AddTensor(load1->outputs[0]);
  tpipe.AddTensor(load2->outputs[0]);
  tpipe.AddTensor(load3->outputs[0]);
  tpipe.AddTensor(clipbyvalue->outputs[0]);

  codegen::ApiTensor x1;
  x1.id = load1->outputs[0].attr.mem.tensor_id;

  codegen::ApiTensor x2;
  x2.id = load2->outputs[0].attr.mem.tensor_id;

  codegen::ApiTensor x3;
  x3.id = load3->outputs[0].attr.mem.tensor_id;

  codegen::ClipByValueApiCall call("ClipByValue");
  EXPECT_EQ(call.Init(clipbyvalue), 0);
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);
  call.inputs.push_back(&x3);

  std::string result;
  call.Generate(tpipe, vector<ge::AxisId>{}, result);
  EXPECT_EQ(result, std::string{
      "ClipByValue(global_-1[0], global_-1[0], global_-1[0], global_-1[0], global_-1_actual_size, tmp_buf);\n"
  });
}
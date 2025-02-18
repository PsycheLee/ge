#include "ascend_ir.h"
#include "ascir_ops.h"
#include "ascir_utils.h"
#include "ascir_ops_utils.h"

using namespace std;
using namespace ge;
using namespace ge::ops;
using namespace ge::ascir_op;

void LoadAbsStore_BeforeAutofuse(ge::AscGraph &graph) {
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x("x");
  graph.AddNode(x);
  x.attr.sched.exec_order = 0;
  x.attr.sched.axis = {z0.id, z1.id, z2.id};
  x.y.dtype = ge::DT_FLOAT16;
  x.y.axis = {z0.id, z1.id, z2.id};

  Load load("load");
  graph.AddNode(load);
  load.x = x.y;
  load.attr.sched.exec_order = 1;
  load.attr.sched.axis = {z0.id, z1.id, z2.id};
  load.y.axis = {z0.id, z1.id, z2.id};
  load.y.repeats = {s0, s1, s2};
  load.y.strides = {s1*s2, s2, One};

  ge::ascir_op::Abs abs("abs");
  graph.AddNode(abs);
  abs.x = load.y;
  abs.attr.sched.exec_order = 2;
  abs.attr.sched.axis = {z0.id, z1.id, z2.id};
  abs.y.repeats = {s0, s1, s2};
  abs.y.strides = {s1*s2, s2, One};

  Store store("store");
  graph.AddNode(store);
  store.x = abs.y;
  store.attr.sched.exec_order = 3;
  store.attr.sched.axis = {z0.id, z1.id, z2.id};
  store.y.dtype = ge::DT_FLOAT16;
  store.y.axis = {z0.id, z1.id, z2.id};
  store.y.repeats = {s0, s1, s2};
  store.y.strides = {s1*s2, s2, One};

  Output y("y");
  graph.AddNode(y);
  y.x = store.y;
  y.attr.sched.exec_order = 4;
  y.attr.sched.axis = {z0.id, z1.id, z2.id};
  y.y.dtype = ge::DT_FLOAT16;
  y.y.axis = {z0.id, z1.id, z2.id};
}

void LoadAbsStore_BeforeAutofuse_z0_SplitTo_z0TBz0Tbz0t(ge::AscGraph &graph) {
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x("x", graph);
  x.attr.sched.exec_order = 0;
  x.attr.sched.axis = {z0.id, z1.id};
  x.y.dtype = ge::DT_FLOAT16;
  x.y.axis = {z0.id, z1.id};

  Load load("load");
  graph.AddNode(load);
  load.x = x.y;
  load.attr.sched.exec_order = 1;
  load.attr.sched.axis = {z0.id, z1.id};
  load.y.axis = {z0.id, z1.id};
  load.y.repeats = {s0, s1};
  load.y.strides = {s1, One};

  ge::ascir_op::Abs abs("abs");
  graph.AddNode(abs);
  abs.x = load.y;
  abs.attr.sched.exec_order = 2;
  abs.attr.sched.axis = {z0.id, z1.id};

  Store store("store");
  graph.AddNode(store);
  store.x = abs.y;
  store.attr.sched.exec_order = 3;
  store.attr.sched.axis = {z0.id, z1.id};
  store.y.dtype = ge::DT_FLOAT16;
  store.y.axis = {z0.id, z1.id};
  store.y.repeats = {s0, s1};
  store.y.strides = {s1, One};

  Output y("y");
  graph.AddNode(y);
  y.x = store.y;
  y.attr.sched.exec_order = 4;
  y.attr.sched.axis = {z0.id, z1.id};
  y.y.dtype = ge::DT_FLOAT16;
  y.y.axis = {z0.id, z1.id};
}

void LoadAbsStore_AfterInferOutput(ge::AscGraph &graph) {
  auto x = graph.FindNode("x");
  x->attr.hint.compute_type = ComputeType::COMPUTE_DATA;

  auto load = graph.FindNode("load");
  load->outputs[0].dtype = ge::DT_FLOAT16;
  load->attr.hint.compute_type = ComputeType::COMPUTE_LOAD;

  auto abs = graph.FindNode("abs");
  abs->outputs[0].dtype =(ge::DataType)load->outputs[0].dtype;
  abs->outputs[0].axis = load->outputs[0].axis;
  abs->outputs[0].repeats = load->outputs[0].repeats;
  abs->outputs[0].strides = load->outputs[0].strides;
  abs->attr.hint.compute_type = ComputeType::COMPUTE_ELEWISE;

  auto store = graph.FindNode("store");
  store->outputs[0].dtype = (ge::DataType)abs->outputs[0].dtype;
  store->attr.hint.compute_type = ComputeType::COMPUTE_STORE;

  auto y = graph.FindNode("y");
  y->attr.hint.compute_type = ComputeType::COMPUTE_DATA;
}

void LoadAbsStore_AfterGetApiInfo(ge::AscGraph &graph) {
  auto x = graph.FindNode("x");
  x->attr.api.type = ApiType::API_TYPE_BUFFER;
  x->attr.api.unit = ComputeUnit::UNIT_NONE;

  auto load = graph.FindNode("load");
  load->attr.api.type = ApiType::API_TYPE_COMPUTE;
  load->attr.api.unit = ComputeUnit::UNIT_MTE2;

  auto abs = graph.FindNode("abs");
  abs->attr.api.type = ApiType::API_TYPE_COMPUTE;
  abs->attr.api.unit = ComputeUnit::UNIT_VECTOR;

  auto store = graph.FindNode("store");
  store->attr.api.type = ApiType::API_TYPE_COMPUTE;
  store->attr.api.unit = ComputeUnit::UNIT_MTE2;

  auto y = graph.FindNode("y");
  y->attr.api.type = ApiType::API_TYPE_BUFFER;
  y->attr.api.unit = ComputeUnit::UNIT_NONE;
}

void LoadAbsStore_AfterScheduler(ge::AscGraph &graph) {
  auto all_axis = graph.GetAllAxis();
  auto z0 = all_axis[0]->id;
  auto z1 = all_axis[1]->id;
  auto z2 = all_axis[2]->id;

  auto [z1T, z1t] = graph.TileSplit(z1);
  std::vector<AxisId> axes{z0, z1T->id};
  auto block_axis = graph.MergeAxis(axes);
  auto [z0B, z0b] = graph.BlockSplit(block_axis->id);
  vector<AxisId> vectorized_axis{z1t->id, z2};
  vector<ge::Expression> vectorized_strides{Zero, One};
  auto size = ge::GetSizeByDataType(ge::DT_FLOAT16);
  vectorized_strides[0] = ge::sym::Align(graph.FindAxis(vectorized_axis[1])->size, 32 / size);

  // ApplySplit on load, abs, store
  auto load = graph.FindNode("load");
  graph.ApplySplit(load, z1T->id, z1t->id);
  graph.ApplySchedAxisMerge(load, block_axis->id);
  graph.ApplySplit(load, z0B->id, z0b->id);
  load->attr.sched.loop_axis = z0b->id;
  load->outputs[0].vectorized_axis = vectorized_axis;
  load->outputs[0].vectorized_strides = vectorized_strides;

  auto abs = graph.FindNode("abs");
  graph.ApplySplit(abs, z1T->id, z1t->id);
  graph.ApplySchedAxisMerge(abs, block_axis->id);
  graph.ApplySplit(abs, z0B->id, z0b->id);
  abs->attr.sched.loop_axis = z0b->id;
  abs->outputs[0].vectorized_axis = vectorized_axis;
  abs->outputs[0].vectorized_strides = vectorized_strides;

  auto store = graph.FindNode("store");
  graph.ApplySplit(store, z1T->id, z1t->id);
  graph.ApplySchedAxisMerge(store, block_axis->id);
  graph.ApplySplit(store, z0B->id, z0b->id);
  store->attr.sched.loop_axis = z0b->id;
  store->outputs[0].vectorized_axis = vectorized_axis;
  store->outputs[0].vectorized_strides = vectorized_strides;
}

void LoadAbsStore_AfterScheduler_z0z1z2_splitTo_z0z1TBz0z1Tbz1tz2(ge::AscGraph &graph) {
  auto all_axis = graph.GetAllAxis();
  auto z0 = all_axis[0]->id;
  auto z1 = all_axis[1]->id;
  auto z2 = all_axis[2]->id;

  auto [z1T, z1t] = graph.TileSplit(z1);
  std::vector<AxisId> axes{z0, z1T->id};
  auto block_axis = graph.MergeAxis(axes);
  auto [z0B, z0b] = graph.BlockSplit(block_axis->id);
  vector<AxisId> vectorized_axis{z1t->id, z2};
  vector<ge::Expression> vectorized_strides{One, One};
  auto size = ge::GetSizeByDataType(ge::DT_FLOAT16);
  vectorized_strides[0] = ge::sym::Align(graph.FindAxis(vectorized_axis[1])->size, 32 / size);

  all_axis = graph.GetAllAxis();
  auto m_axis = all_axis[block_axis->id];

  // ApplySplit on load, abs, store
  auto load = graph.FindNode("load");
  graph.ApplySplit(load, z1T->id, z1t->id);
  graph.ApplySchedAxisMerge(load, block_axis->id, m_axis->from);
  graph.ApplySplit(load, z0B->id, z0b->id);
  load->attr.sched.loop_axis = z0b->id;
  load->outputs[0].vectorized_axis = vectorized_axis;
  load->outputs[0].vectorized_strides = vectorized_strides;

  auto abs = graph.FindNode("abs");
  graph.ApplySplit(abs, z1T->id, z1t->id);
  graph.ApplySchedAxisMerge(abs, block_axis->id, m_axis->from);
  graph.ApplySplit(abs, z0B->id, z0b->id);
  abs->attr.sched.loop_axis = z0b->id;
  abs->outputs[0].vectorized_axis = vectorized_axis;
  abs->outputs[0].vectorized_strides = vectorized_strides;

  auto store = graph.FindNode("store");
  graph.ApplySplit(store, z1T->id, z1t->id);
  graph.ApplySchedAxisMerge(store, block_axis->id, m_axis->from);
  graph.ApplySplit(store, z0B->id, z0b->id);
  store->attr.sched.loop_axis = z0b->id;
  store->outputs[0].vectorized_axis = vectorized_axis;
  store->outputs[0].vectorized_strides = vectorized_strides;
}

void LoadAbsStore_AfterScheduler_z0_SplitTo_z0TBz0Tbz0t(ge::AscGraph &graph) {
  auto all_axis = graph.GetAllAxis();
  auto z0 = all_axis[0]->id;
  auto z1 = all_axis[1]->id;

  auto [z0T, z0t] = graph.TileSplit(z0);
  auto [z0TB, z0Tb] = graph.BlockSplit(z0T->id);
  vector<AxisId> vectorized_axis{z0t->id, z1};
  vector<ge::Expression> vectorized_strides{One, One};
  auto size = ge::GetSizeByDataType(ge::DT_FLOAT16);
  vectorized_strides[0] = ge::sym::Align(graph.FindAxis(vectorized_axis[1])->size, 32 / size);

  // ApplySplit on load, abs, store
  auto load = graph.FindNode("load");
  graph.ApplySplit(load, z0T->id, z0t->id);
  graph.ApplySplit(load, z0TB->id, z0Tb->id);
  load->attr.sched.loop_axis = z0Tb->id;
  load->outputs[0].vectorized_axis = vectorized_axis;
  load->outputs[0].vectorized_strides = vectorized_strides;

  auto abs = graph.FindNode("abs");
  graph.ApplySplit(abs, z0T->id, z0t->id);
  graph.ApplySplit(abs, z0TB->id, z0Tb->id);
  abs->attr.sched.loop_axis = z0Tb->id;
  abs->outputs[0].vectorized_axis = vectorized_axis;
  abs->outputs[0].vectorized_strides = vectorized_strides;

  auto store = graph.FindNode("store");
  graph.ApplySplit(store, z0T->id, z0t->id);
  graph.ApplySplit(store, z0TB->id, z0Tb->id);
  store->attr.sched.loop_axis = z0Tb->id;
  store->outputs[0].vectorized_axis = vectorized_axis;
  store->outputs[0].vectorized_strides = vectorized_strides;
}

void LoadAbsStore_AfterQueBufAlloc(ge::AscGraph &graph) {
  auto x = graph.FindNode("x");
  x->outputs[0].mem.tensor_id = 0;
  x->outputs[0].mem.alloc_type = AllocType::ALLOC_TYPE_GLOBAL;
  x->outputs[0].mem.hardware = MemHardware::MEM_HARDWARE_GM;
  x->outputs[0].mem.position = Position::POSITION_GM;
  x->outputs[0].buf.id = ge::kIdNone;
  x->outputs[0].que.id = ge::kIdNone;
  x->outputs[0].opt.ref_tensor = ge::kIdNone;
  x->outputs[0].opt.merge_scope = ge::kIdNone;

  auto load = graph.FindNode("load");
  load->outputs[0].mem.tensor_id = 1;
  load->outputs[0].mem.alloc_type = AllocType::ALLOC_TYPE_QUEUE;
  load->outputs[0].mem.hardware = MemHardware::MEM_HARDWARE_UB;
  load->outputs[0].mem.position = Position::POSITION_VECIN;
  load->outputs[0].buf.id = ge::kIdNone;
  load->outputs[0].que.id = 0;
  load->outputs[0].que.depth = 2;
  load->outputs[0].que.buf_num = 2;
  load->outputs[0].opt.ref_tensor = ge::kIdNone;
  load->outputs[0].opt.merge_scope = ge::kIdNone;

  auto abs = graph.FindNode("abs");
  abs->outputs[0].mem.tensor_id = 2;
  abs->outputs[0].mem.alloc_type = AllocType::ALLOC_TYPE_QUEUE;
  abs->outputs[0].mem.hardware = MemHardware::MEM_HARDWARE_UB;
  abs->outputs[0].mem.position = Position::POSITION_VECOUT;
  abs->outputs[0].buf.id = ge::kIdNone;
  abs->outputs[0].que.id = 1;
  abs->outputs[0].que.depth = 2;
  abs->outputs[0].que.buf_num = 2;
  abs->outputs[0].opt.ref_tensor = ge::kIdNone;
  abs->outputs[0].opt.merge_scope = ge::kIdNone;

  auto store = graph.FindNode("store");
  store->outputs[0].mem.tensor_id = 3;
  store->outputs[0].mem.alloc_type = AllocType::ALLOC_TYPE_GLOBAL;
  store->outputs[0].mem.hardware = MemHardware::MEM_HARDWARE_GM;
  store->outputs[0].mem.position = Position::POSITION_GM;
  store->outputs[0].buf.id = ge::kIdNone;
  store->outputs[0].que.id = ge::kIdNone;
  store->outputs[0].opt.ref_tensor = ge::kIdNone;
  store->outputs[0].opt.merge_scope = ge::kIdNone;
}

#include "ascend_ir.h"
#include "ascir_ops.h"
#include "ascir_utils.h"
#include "ascir_ops_utils.h"

using namespace std;
using namespace ge;
using namespace ge::ops;
using namespace ge::ascir_op;

void LoadConcatStore_BeforeAutofuse(ge::AscGraph &graph) {
    auto s0 = graph.CreateSizeVar("s0");
    auto s1 = graph.CreateSizeVar("s1");
    auto s2 = graph.CreateSizeVar("s2");

    auto z0 = graph.CreateAxis("z0", s0);
    auto zo = graph.CreateAxis("zo", s1 + s2);
    auto zo_s_0 = graph.CreateAxis("zo_s_0", Axis::Type::kAxisTypeOriginal, s1, {zo.id}, ge::kIdNone);
    auto zo_s_1 = graph.CreateAxis("zo_s_1", Axis::Type::kAxisTypeOriginal, s2, {zo.id}, ge::kIdNone);

    Data x1("x1", graph);
    Data x2("x2", graph);
    Load load1("load1");
    Load load2("load2");
    ge::ascir_op::Concat concat("concat");
    Store store("store");
    Output y("y");

    x1.attr.sched.axis = {z0.id, zo_s_0.id};
    x1.y.dtype = ge::DT_FLOAT;
    *x1.y.axis = {z0.id, zo_s_0.id};
    *x1.y.repeats = {s0, s1};
    *x1.y.strides = {s1, One};

    x2.attr.sched.axis = {z0.id, zo_s_1.id};
    x2.y.dtype = ge::DT_FLOAT;
    *x2.y.axis = {z0.id, zo_s_1.id};
    *x2.y.repeats = {s0, s2};
    *x2.y.strides = {s2, One};

    load1.x = x1.y;
    load1.attr.sched.axis = {z0.id, zo_s_0.id};
    load1.y.dtype = ge::DT_FLOAT;
    *load1.y.axis = {z0.id, zo_s_0.id};
    *load1.y.repeats = {s0, s1};
    *load1.y.strides = {s1, One};

    load2.x = x2.y;
    load2.attr.sched.axis = {z0.id, zo_s_1.id};
    load2.y.dtype = ge::DT_FLOAT;
    *load2.y.axis = {z0.id, zo_s_1.id};
    *load2.y.repeats = {s0, s2};
    *load2.y.strides = {s2, One};

    concat.x = {load1.y, load2.y};
    concat.attr.sched.axis = {z0.id, zo.id};
    concat.y.dtype = ge::DT_FLOAT;
    *concat.y.axis = {z0.id, zo.id};
    *concat.y.repeats = {s0, s1 + s2};
    *concat.y.strides = {s1+s2, One};

    store.x = concat.y;
    store.attr.sched.axis = {z0.id, zo.id};
    store.y.dtype = ge::DT_FLOAT;
    *store.y.axis = {z0.id, zo.id};
    *store.y.repeats = {s0, s1 + s2};
    *store.y.strides = {s1+s2, One};

    y.x = store.y;
    y.attr.sched.axis = {z0.id, zo.id};
    y.y.dtype = ge::DT_FLOAT;
    *y.y.axis = {z0.id, zo.id};
    *y.y.repeats = {s0, s1 + s2};
    *y.y.strides = {s1 + s2, One};
}

void LoadConcatStore_BeforeAutofuseConcatInterAxis(ge::AscGraph &graph) {
    auto s0 = graph.CreateSizeVar("s0");
    auto s1 = graph.CreateSizeVar("s1");
    auto s2 = graph.CreateSizeVar("s2");
    auto s3 = graph.CreateSizeVar("s3");

    auto z0 = graph.CreateAxis("z0", s0);
    auto z1 = graph.CreateAxis("z1", s1 + s2);
    auto z1_s_0 = graph.CreateAxis("z1_s_0", Axis::Type::kAxisTypeOriginal, s1, {z1.id}, ge::kIdNone);
    auto z1_s_1 = graph.CreateAxis("z1_s_1", Axis::Type::kAxisTypeOriginal, s2, {z1.id}, ge::kIdNone);
    auto z2 = graph.CreateAxis("z2", s3);

    Data x1("x1", graph);
    Data x2("x2", graph);
    Load load1("load1");
    Load load2("load2");
    ge::ascir_op::Concat concat("concat");
    Store store("store");
    Output y("y");

    x1.attr.sched.axis = {z0.id, z1_s_0.id, z2.id};
    x1.y.dtype = ge::DT_FLOAT;
    *x1.y.axis = {z0.id, z1_s_0.id, z2.id};
    *x1.y.repeats = {s0, s1, s3};
    *x1.y.strides = {s1*s3, s3, One};

    x2.attr.sched.axis = {z0.id, z1_s_1.id, z2.id};
    x2.y.dtype = ge::DT_FLOAT;
    *x2.y.axis = {z0.id, z1_s_1.id, z2.id};
    *x2.y.repeats = {s0, s2, s3};
    *x2.y.strides = {s2*s3, s3, One};

    load1.x = x1.y;
    load1.attr.sched.axis = {z0.id, z1_s_0.id, z2.id};
    load1.y.dtype = ge::DT_FLOAT;
    *load1.y.axis = {z0.id, z1_s_0.id, z2.id};
    *load1.y.repeats = {s0, s1, s3};
    *load1.y.strides = {s1*s3, s3, One};

    load2.x = x2.y;
    load2.attr.sched.axis = {z0.id, z1_s_1.id, z2.id};
    load2.y.dtype = ge::DT_FLOAT;
    *load2.y.axis = {z0.id, z1_s_1.id, z2.id};
    *load2.y.repeats = {s0, s2, s3};
    *load2.y.strides = {s2*s3, s3, One};

    concat.x = {load1.y, load2.y};
    concat.attr.sched.axis = {z0.id, z1.id, z2.id};
    concat.y.dtype = ge::DT_FLOAT;
    *concat.y.axis = {z0.id, z1.id, z2.id};
    *concat.y.repeats = {s0, s1 + s2, s3};
    *concat.y.strides = {(s1+s2)*s3, s3, One};

    store.x = concat.y;
    store.attr.sched.axis = {z0.id, z1.id, z2.id};
    store.y.dtype = ge::DT_FLOAT;
    *store.y.axis = {z0.id, z1.id, z2.id};
    *store.y.repeats = {s0, s1 + s2, s3};
    *store.y.strides = {(s1+s2)*s3, s3, One};

    y.x = store.y;
    y.attr.sched.axis = {z0.id, z1.id, z2.id};
    y.y.dtype = ge::DT_FLOAT;
    *y.y.axis = {z0.id, z1.id, z2.id};
    *y.y.repeats = {s0, s1 + s2, s3};
    *y.y.strides = {(s1+s2)*s3, s3, One};
}

void LoadConcatStore_BeforeAutofuse3dLastAxis(ge::AscGraph &graph) {
    auto s0 = graph.CreateSizeVar("s0");
    auto s1 = graph.CreateSizeVar("s1");
    auto s2 = graph.CreateSizeVar("s2");
    auto s3 = graph.CreateSizeVar("s3");

    auto z0 = graph.CreateAxis("z0", s0);
    auto z1 = graph.CreateAxis("z1", s1);
    auto z2 = graph.CreateAxis("z2", s2 + s3);
    auto z2_s_0 = graph.CreateAxis("z2_s_0", Axis::Type::kAxisTypeOriginal, s2, {z2.id}, ge::kIdNone);
    auto z2_s_1 = graph.CreateAxis("z2_s_1", Axis::Type::kAxisTypeOriginal, s3, {z2.id}, ge::kIdNone);


    Data x1("x1", graph);
    Data x2("x2", graph);
    Load load1("load1");
    Load load2("load2");
    ge::ascir_op::Concat concat("concat");
    Store store("store");
    Output y("y");

    x1.attr.sched.axis = {z0.id, z1.id, z2_s_0.id};
    x1.y.dtype = ge::DT_FLOAT;
    *x1.y.axis = {z0.id, z1.id, z2_s_0.id};
    *x1.y.repeats = {s0, s1, s2};
    *x1.y.strides = {s1*s2, s2, One};

    x2.attr.sched.axis = {z0.id, z1.id, z2_s_1.id};
    x2.y.dtype = ge::DT_FLOAT;
    *x2.y.axis = {z0.id, z1.id, z2_s_1.id};
    *x2.y.repeats = {s0, s1, s3};
    *x2.y.strides = {s1*s3, s3, One};

    load1.x = x1.y;
    load1.attr.sched.axis = {z0.id, z1.id, z2_s_0.id};
    load1.y.dtype = ge::DT_FLOAT;
    *load1.y.axis = {z0.id, z1.id, z2_s_0.id};
    *load1.y.repeats = {s0, s1, s2};
    *load1.y.strides = {s1*s2, s2, One};

    load2.x = x2.y;
    load2.attr.sched.axis = {z0.id, z1.id, z2_s_1.id};
    load2.y.dtype = ge::DT_FLOAT;
    *load2.y.axis = {z0.id, z1.id, z2_s_1.id};
    *load2.y.repeats = {s0, s1, s3};
    *load2.y.strides = {s1*s3, s3, One};

    concat.x = {load1.y, load2.y};
    concat.attr.sched.axis = {z0.id, z1.id, z2.id};
    concat.y.dtype = ge::DT_FLOAT;
    *concat.y.axis = {z0.id, z1.id, z2.id};
    *concat.y.repeats = {s0, s1, s2 + s3};
    *concat.y.strides = {s1*(s2+s3), s2 + s3, One};

    store.x = concat.y;
    store.attr.sched.axis = {z0.id, z1.id, z2.id};
    store.y.dtype = ge::DT_FLOAT;
    *store.y.axis = {z0.id, z1.id, z2.id};
    *store.y.repeats = {s0, s1, s2 + s3};
    *store.y.strides = {s1*(s2+s3), s2 + s3, One};

    y.x = store.y;
    y.attr.sched.axis = {z0.id, z1.id, z2.id};
    y.y.dtype = ge::DT_FLOAT;
    *y.y.axis = {z0.id, z1.id, z2.id};
    *y.y.repeats = {s0, s1, s2 + s3};
    *y.y.strides = {s1*(s2+s3), s2 + s3, One};
}

void LoadConcatStore_AfterInferOutput(ge::AscGraph &graph) {
    auto x1 = graph.FindNode("x1");
    x1->attr.api.compute_type = ComputeType::kComputeInvalid;

    auto x2 = graph.FindNode("x2");
    x2->attr.api.compute_type = ComputeType::kComputeInvalid;

    auto load1 = graph.FindNode("load1");
    load1->outputs[0].attr.dtype = ge::DT_FLOAT;
    load1->attr.api.compute_type = ComputeType::kComputeLoad;

    auto load2 = graph.FindNode("load2");
    load2->outputs[0].attr.dtype = ge::DT_FLOAT;
    load2->attr.api.compute_type = ComputeType::kComputeLoad;

    auto concat = graph.FindNode("concat");
    concat->outputs[0].attr.dtype =(ge::DataType)load1->outputs[0].attr.dtype;
    concat->attr.api.compute_type = ComputeType::kComputeConcat;

    auto store = graph.FindNode("store");
    store->outputs[0].attr.dtype = (ge::DataType)concat->outputs[0].attr.dtype;
    store->attr.api.compute_type = ComputeType::kComputeStore;

    auto y = graph.FindNode("y");
    y->attr.api.compute_type = ComputeType::kComputeInvalid;
}

void LoadConcatStore_AfterGetApiInfo(ge::AscGraph &graph) {
    auto x1 = graph.FindNode("x1");
    x1->attr.api.type = ApiType::kAPITypeBuffer;
    x1->attr.api.unit = ComputeUnit::kUnitNone;

    auto x2 = graph.FindNode("x2");
    x2->attr.api.type = ApiType::kAPITypeBuffer;
    x2->attr.api.unit = ComputeUnit::kUnitNone;

    auto load1 = graph.FindNode("load1");
    load1->attr.api.type = ApiType::kAPITypeCompute;
    load1->attr.api.unit = ComputeUnit::kUnitMTE2;

    auto load2 = graph.FindNode("load2");
    load2->attr.api.type = ApiType::kAPITypeCompute;
    load2->attr.api.unit = ComputeUnit::kUnitMTE2;

    auto concat = graph.FindNode("concat");
    concat->attr.api.type = ApiType::kAPITypeCompute;
    concat->attr.api.unit = ComputeUnit::kUnitVector;

    auto store = graph.FindNode("store");
    store->attr.api.type = ApiType::kAPITypeCompute;
    store->attr.api.unit = ComputeUnit::kUnitMTE2;

    auto y = graph.FindNode("y");
    y->attr.api.type = ApiType::kAPITypeBuffer;
    y->attr.api.unit = ComputeUnit::kUnitNone;
}

void LoadConcatStore_AfterScheduler(ge::AscGraph &graph) {
    auto all_axis = graph.GetAllAxis();
    auto z0 = all_axis[0]->id;
    auto zo = all_axis[1]->id;
    auto zo_s_0 = all_axis[2]->id;
    auto zo_s_1 = all_axis[3]->id;

    auto [z0T, z0t] = graph.TileSplit(z0);
    auto [z0TB, z0Tb] = graph.BlockSplit(z0T->id);
    vector<AxisId> vectorized_axis{z0t->id, zo};
    vector<ge::Expression> vectorized_strides{One, One};
    uint32_t align_size = 32 / sizeof(float);
    vectorized_strides[0] = ge::sym::Align(graph.FindAxis(vectorized_axis[1])->size, 8);
    vector<ge::Expression> vectorized_strides_x1{ge::sym::Align(graph.FindAxis(zo_s_0)->size, 8), One};
    vector<ge::Expression> vectorized_strides_x2{ge::sym::Align(graph.FindAxis(zo_s_1)->size, 8), One};

    // ApplySplit on x, load, abs, store
    auto x1 = graph.FindNode("x1");
    graph.ApplySplit(x1, z0T->id, z0t->id);
    graph.ApplySplit(x1, z0TB->id, z0Tb->id);
    x1->attr.sched.loop_axis = z0Tb->id;
    x1->outputs[0].attr.vectorized_axis = {z0t->id, zo_s_0};
    x1->outputs[0].attr.vectorized_strides = vectorized_strides_x1;

    auto x2 = graph.FindNode("x2");
    graph.ApplySplit(x2, z0T->id, z0t->id);
    graph.ApplySplit(x2, z0TB->id, z0Tb->id);
    x2->attr.sched.loop_axis = z0Tb->id;
    x2->outputs[0].attr.vectorized_axis = {z0t->id, zo_s_1};
    x2->outputs[0].attr.vectorized_strides = vectorized_strides_x2;

    auto load1 = graph.FindNode("load1");
    graph.ApplySplit(load1, z0T->id, z0t->id);
    graph.ApplySplit(load1, z0TB->id, z0Tb->id);
    load1->attr.sched.loop_axis = z0Tb->id;
    load1->outputs[0].attr.vectorized_axis = {z0t->id, zo_s_0};
    load1->outputs[0].attr.vectorized_strides = vectorized_strides_x1;

    auto load2 = graph.FindNode("load2");
    graph.ApplySplit(load2, z0T->id, z0t->id);
    graph.ApplySplit(load2, z0TB->id, z0Tb->id);
    load2->attr.sched.loop_axis = z0Tb->id;
    load2->outputs[0].attr.vectorized_axis = {z0t->id, zo_s_1};
    load2->outputs[0].attr.vectorized_strides = vectorized_strides_x2;

    auto concat = graph.FindNode("concat");
    graph.ApplySplit(concat, z0T->id, z0t->id);
    graph.ApplySplit(concat, z0TB->id, z0Tb->id);
    concat->attr.sched.loop_axis = z0Tb->id;
    concat->outputs[0].attr.vectorized_axis = vectorized_axis;
    concat->outputs[0].attr.vectorized_strides = vectorized_strides;

    auto store = graph.FindNode("store");
    graph.ApplySplit(store, z0T->id, z0t->id);
    graph.ApplySplit(store, z0TB->id, z0Tb->id);
    store->attr.sched.loop_axis = z0Tb->id;
    store->outputs[0].attr.vectorized_axis = vectorized_axis;
    store->outputs[0].attr.vectorized_strides = vectorized_strides;
}

void LoadConcatStore_AfterSchedulerConcatInterAxis(ge::AscGraph &graph) {
    auto all_axis = graph.GetAllAxis();
    auto z0 = all_axis[0]->id;
    auto z1 = all_axis[1]->id;
    auto z1_s_0 = all_axis[2]->id;
    auto z1_s_1 = all_axis[3]->id;
    auto z2 = all_axis[4]->id;

    auto [z0T, z0t] = graph.TileSplit(z0);
    auto [z0TB, z0Tb] = graph.BlockSplit(z0T->id);
    vector<AxisId> vectorized_axis{z0t->id, z1, z2};
    vector<ge::Expression> vectorized_strides{ge::sym::Align(graph.FindAxis(z1)->size * graph.FindAxis(z2)->size, 8),
      graph.FindAxis(z2)->size, One};
    uint32_t align_size = 32 / sizeof(float);
    vector<ge::Expression> vectorized_strides_x1{ge::sym::Align(graph.FindAxis(z1_s_0)->size * graph.FindAxis(z2)->size, 8),
      graph.FindAxis(z2)->size, One};
    vector<ge::Expression> vectorized_strides_x2{ge::sym::Align(graph.FindAxis(z1_s_1)->size * graph.FindAxis(z2)->size, 8),
      graph.FindAxis(z2)->size, One};

    // ApplySplit on x, load, abs, store
    auto x1 = graph.FindNode("x1");
    graph.ApplySplit(x1, z0T->id, z0t->id);
    graph.ApplySplit(x1, z0TB->id, z0Tb->id);
    x1->attr.sched.loop_axis = z0Tb->id;
    x1->outputs[0].attr.vectorized_axis = {z0t->id, z1_s_0, z2};
    x1->outputs[0].attr.vectorized_strides = vectorized_strides_x1;

    auto x2 = graph.FindNode("x2");
    graph.ApplySplit(x2, z0T->id, z0t->id);
    graph.ApplySplit(x2, z0TB->id, z0Tb->id);
    x2->attr.sched.loop_axis = z0Tb->id;
    x2->outputs[0].attr.vectorized_axis = {z0t->id, z1_s_1, z2};
    x2->outputs[0].attr.vectorized_strides = vectorized_strides_x2;

    auto load1 = graph.FindNode("load1");
    graph.ApplySplit(load1, z0T->id, z0t->id);
    graph.ApplySplit(load1, z0TB->id, z0Tb->id);
    load1->attr.sched.loop_axis = z0Tb->id;
    load1->outputs[0].attr.vectorized_axis = {z0t->id, z1_s_0, z2};
    load1->outputs[0].attr.vectorized_strides = vectorized_strides_x1;

    auto load2 = graph.FindNode("load2");
    graph.ApplySplit(load2, z0T->id, z0t->id);
    graph.ApplySplit(load2, z0TB->id, z0Tb->id);
    load2->attr.sched.loop_axis = z0Tb->id;
    load2->outputs[0].attr.vectorized_axis = {z0t->id, z1_s_1, z2};
    load2->outputs[0].attr.vectorized_strides = vectorized_strides_x2;

    auto concat = graph.FindNode("concat");
    graph.ApplySplit(concat, z0T->id, z0t->id);
    graph.ApplySplit(concat, z0TB->id, z0Tb->id);
    concat->attr.sched.loop_axis = z0Tb->id;
    concat->outputs[0].attr.vectorized_axis = vectorized_axis;
    concat->outputs[0].attr.vectorized_strides = vectorized_strides;

    auto store = graph.FindNode("store");
    graph.ApplySplit(store, z0T->id, z0t->id);
    graph.ApplySplit(store, z0TB->id, z0Tb->id);
    store->attr.sched.loop_axis = z0Tb->id;
    store->outputs[0].attr.vectorized_axis = vectorized_axis;
    store->outputs[0].attr.vectorized_strides = vectorized_strides;
}

void LoadConcatStore_AfterScheduler3dLastAxis(ge::AscGraph &graph) {
    auto all_axis = graph.GetAllAxis();
    auto z0 = all_axis[0]->id;
    auto z1 = all_axis[1]->id;
    auto z2 = all_axis[2]->id;
    auto z2_s_0 = all_axis[3]->id;
    auto z2_s_1 = all_axis[4]->id;

    auto [z0T, z0t] = graph.TileSplit(z0);
    auto [z0TB, z0Tb] = graph.BlockSplit(z0T->id);
    vector<AxisId> vectorized_axis{z0t->id, z1, z2};
    vector<ge::Expression> vectorized_strides{graph.FindAxis(z1)->size * ge::sym::Align(graph.FindAxis(z2)->size, 8),
      ge::sym::Align(graph.FindAxis(z2)->size, 8), One};
    uint32_t align_size = 32 / sizeof(float);
    vector<ge::Expression> vectorized_strides_x1{graph.FindAxis(z1)->size * ge::sym::Align(graph.FindAxis(z2_s_0)->size, 8),
      ge::sym::Align(graph.FindAxis(z2_s_0)->size, 8), One};
    vector<ge::Expression> vectorized_strides_x2{graph.FindAxis(z1)->size * ge::sym::Align(graph.FindAxis(z2_s_1)->size, 8),
      ge::sym::Align(graph.FindAxis(z2_s_1)->size, 8), One};

    // ApplySplit on x, load, abs, store
    auto x1 = graph.FindNode("x1");
    graph.ApplySplit(x1, z0T->id, z0t->id);
    graph.ApplySplit(x1, z0TB->id, z0Tb->id);
    x1->attr.sched.loop_axis = z0Tb->id;
    x1->outputs[0].attr.vectorized_axis = {z0t->id, z1, z2_s_0};
    x1->outputs[0].attr.vectorized_strides = vectorized_strides_x1;

    auto x2 = graph.FindNode("x2");
    graph.ApplySplit(x2, z0T->id, z0t->id);
    graph.ApplySplit(x2, z0TB->id, z0Tb->id);
    x2->attr.sched.loop_axis = z0Tb->id;
    x2->outputs[0].attr.vectorized_axis = {z0t->id, z1, z2_s_1};
    x2->outputs[0].attr.vectorized_strides = vectorized_strides_x2;

    auto load1 = graph.FindNode("load1");
    graph.ApplySplit(load1, z0T->id, z0t->id);
    graph.ApplySplit(load1, z0TB->id, z0Tb->id);
    load1->attr.sched.loop_axis = z0Tb->id;
    load1->outputs[0].attr.vectorized_axis = {z0t->id, z1, z2_s_0};
    load1->outputs[0].attr.vectorized_strides = vectorized_strides_x1;

    auto load2 = graph.FindNode("load2");
    graph.ApplySplit(load2, z0T->id, z0t->id);
    graph.ApplySplit(load2, z0TB->id, z0Tb->id);
    load2->attr.sched.loop_axis = z0Tb->id;
    load2->outputs[0].attr.vectorized_axis = {z0t->id, z1, z2_s_1};
    load2->outputs[0].attr.vectorized_strides = vectorized_strides_x2;

    auto concat = graph.FindNode("concat");
    graph.ApplySplit(concat, z0T->id, z0t->id);
    graph.ApplySplit(concat, z0TB->id, z0Tb->id);
    concat->attr.sched.loop_axis = z0Tb->id;
    concat->outputs[0].attr.vectorized_axis = vectorized_axis;
    concat->outputs[0].attr.vectorized_strides = vectorized_strides;

    auto store = graph.FindNode("store");
    graph.ApplySplit(store, z0T->id, z0t->id);
    graph.ApplySplit(store, z0TB->id, z0Tb->id);
    store->attr.sched.loop_axis = z0Tb->id;
    store->outputs[0].attr.vectorized_axis = vectorized_axis;
    store->outputs[0].attr.vectorized_strides = vectorized_strides;
}

void LoadConcatStore_AfterQueBufAlloc(ge::AscGraph &graph) {
    auto x1 = graph.FindNode("x1");
    x1->outputs[0].attr.mem.tensor_id = 0;
    x1->outputs[0].attr.mem.alloc_type = AllocType::kAllocTypeGlobal;
    x1->outputs[0].attr.mem.hardware = MemHardware::kMemHardwareGM;
    x1->outputs[0].attr.mem.position = Position::kPositionGM;
    x1->outputs[0].attr.buf.id = ge::kIdNone;
    x1->outputs[0].attr.que.id = ge::kIdNone;
    x1->outputs[0].attr.opt.ref_tensor = ge::kIdNone;
    x1->outputs[0].attr.opt.merge_scope = ge::kIdNone;

    auto x2 = graph.FindNode("x2");
    x2->outputs[0].attr.mem.tensor_id = 1;
    x2->outputs[0].attr.mem.alloc_type = AllocType::kAllocTypeGlobal;
    x2->outputs[0].attr.mem.hardware = MemHardware::kMemHardwareGM;
    x2->outputs[0].attr.mem.position = Position::kPositionGM;
    x2->outputs[0].attr.buf.id = ge::kIdNone;
    x2->outputs[0].attr.que.id = ge::kIdNone;
    x2->outputs[0].attr.opt.ref_tensor = ge::kIdNone;
    x2->outputs[0].attr.opt.merge_scope = ge::kIdNone;

    auto load1 = graph.FindNode("load1");
    load1->outputs[0].attr.mem.tensor_id = 2;
    load1->outputs[0].attr.mem.alloc_type = AllocType::kAllocTypeQueue;
    load1->outputs[0].attr.mem.hardware = MemHardware::kMemHardwareUB;
    load1->outputs[0].attr.mem.position = Position::kPositionVecIn;
    load1->outputs[0].attr.buf.id = ge::kIdNone;
    load1->outputs[0].attr.que.id = 0;
    load1->outputs[0].attr.que.depth = 2;
    load1->outputs[0].attr.que.buf_num = 2;
    load1->outputs[0].attr.opt.ref_tensor = ge::kIdNone;
    load1->outputs[0].attr.opt.merge_scope = ge::kIdNone;

    auto load2 = graph.FindNode("load2");
    load2->outputs[0].attr.mem.tensor_id = 3;
    load2->outputs[0].attr.mem.alloc_type = AllocType::kAllocTypeQueue;
    load2->outputs[0].attr.mem.hardware = MemHardware::kMemHardwareUB;
    load2->outputs[0].attr.mem.position = Position::kPositionVecIn;
    load2->outputs[0].attr.buf.id = ge::kIdNone;
    load2->outputs[0].attr.que.id = 1;
    load2->outputs[0].attr.que.depth = 2;
    load2->outputs[0].attr.que.buf_num = 2;
    load2->outputs[0].attr.opt.ref_tensor = ge::kIdNone;
    load2->outputs[0].attr.opt.merge_scope = ge::kIdNone;

    auto concat = graph.FindNode("concat");
    concat->outputs[0].attr.mem.tensor_id = 4;
    concat->outputs[0].attr.mem.alloc_type = AllocType::kAllocTypeQueue;
    concat->outputs[0].attr.mem.hardware = MemHardware::kMemHardwareUB;
    concat->outputs[0].attr.mem.position = Position::kPositionVecOut;
    concat->outputs[0].attr.buf.id = ge::kIdNone;
    concat->outputs[0].attr.que.id = 2;
    concat->outputs[0].attr.que.depth = 2;
    concat->outputs[0].attr.que.buf_num = 2;
    concat->outputs[0].attr.opt.ref_tensor = ge::kIdNone;
    concat->outputs[0].attr.opt.merge_scope = ge::kIdNone;

    auto store = graph.FindNode("store");
    store->outputs[0].attr.mem.tensor_id = 5;
    store->outputs[0].attr.mem.alloc_type = AllocType::kAllocTypeGlobal;
    store->outputs[0].attr.mem.hardware = MemHardware::kMemHardwareGM;
    store->outputs[0].attr.mem.position = Position::kPositionGM;
    store->outputs[0].attr.buf.id = ge::kIdNone;
    store->outputs[0].attr.que.id = ge::kIdNone;
    store->outputs[0].attr.opt.ref_tensor = ge::kIdNone;
    store->outputs[0].attr.opt.merge_scope = ge::kIdNone;
}

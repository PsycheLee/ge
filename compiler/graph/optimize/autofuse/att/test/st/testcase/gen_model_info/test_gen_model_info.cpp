#include <iostream>
#include "gtest/gtest.h"
#include "gen_model_info.h"
#include "ascir_ops.h"
#include "ascir_utils.h"
#include "tiling_code_generator.h"
#include "api_tiling_gen/gen_api_tiling.h"
#include "base/att_const_values.h"

using namespace ascir::ops;
using namespace att;

class TestGenModelInfo : public ::testing::Test {
 public:
  static void TearDownTestCase()
  {
    std::cout << "Test end." << std::endl;
  }
  static void SetUpTestCase()
  {
    std::cout << "Test begin." << std::endl;
  }
  void SetUp() override {
     // Code here will be called immediately after the constructor (right
     // before each test).
  }

  void TearDown() override {
     // Code here will be called immediately after each test (right
     // before the destructor).
  }
};


void FaBeforeAutoFuse(ascir::Graph &graph) {
  auto ONE = ascir::SizeExpr::One();
  auto ZERO = ascir::SizeExpr::Zero();

  auto B = graph.CreateSizeVar("B", 1, 100000);
  auto N = graph.CreateSizeVar("N", 1, 100000);
  auto G = graph.CreateSizeVar("G", 1, 100000);
  auto S1 = graph.CreateSizeVar("S1", 1, 100000);
  auto S2 = graph.CreateSizeVar("S2", 1, 100000);
  auto D = graph.CreateSizeVar("D", 1, 100000);
  auto BL = graph.CreateSizeVar("BL", 8);

  auto b = graph.CreateAxis("b", B);
  auto n = graph.CreateAxis("n", N);
  auto g = graph.CreateAxis("g", G);
  auto s1 = graph.CreateAxis("s1", S1);
  auto s2 = graph.CreateAxis("s2", S2);
  auto d = graph.CreateAxis("d", D);
  auto bl = graph.CreateAxis("l", BL);
  graph.CreateOptionalAtt("head_num", 1, 1, 10);

  auto bmm1ResAxis = {b.id, n.id, g.id, s1.id, s2.id, d.id, bl.id};
  std::initializer_list<ascir::SizeExpr> bmm1ResRepeat = {B, N, G, S1, S2, ONE, ONE};
  std::initializer_list<ascir::SizeExpr> bmm1ResStride = {N*G*S1*S2, G*S1*S2, S1*S2, S2, ONE, ZERO, ZERO};

  std::initializer_list<ascir::SizeExpr> vec1ResRepeat = {B, N, G, S1, S2, ONE, ONE};
  std::initializer_list<ascir::SizeExpr> vec1ResStride = {N*G*S1*S2, G*S1*S2, S1*S2, S2, ONE, ZERO, ZERO};

  auto bmm2ResAxis = {b.id, n.id, g.id, s1.id, s2.id, d.id, bl.id};
  std::initializer_list<ascir::SizeExpr> bmm2ResRepeat = {B, N, G, S1, ONE, D, ONE};
  std::initializer_list<ascir::SizeExpr> bmm2ResStride = {N*G*S1*D, G*S1*D, S1*D, D, ZERO, ONE, ZERO};

  std::initializer_list<ascir::SizeExpr> vec2ResRepeat = {B, N, G, S1, ONE, D, ONE};
  std::initializer_list<ascir::SizeExpr> vec2ResStride = {N*G*S1*D, G*S1*D, S1*D, D, ZERO, ONE, ZERO};

  std::initializer_list<ascir::SizeExpr> reduceResRepeat = {ONE, ONE, ONE, S1, ONE, ONE, BL};
  std::initializer_list<ascir::SizeExpr> reduceResStride = {ZERO, ZERO, ZERO, BL, ZERO, ZERO, ONE};

  int32_t exec_order = 0;
  Data query("query");
  query.attr.sched.exec_order = exec_order++;
  query.attr.sched.axis = bmm1ResAxis;
  query.y.dtype = ge::DT_FLOAT16;
  query.y.axis = bmm1ResAxis;
  query.y.repeats = {B, N, G, S1, ONE, D, ONE};
  query.y.strides = {N*G*S1*D, G*S1*D, S1*D, D, ZERO, ONE, ZERO};

  Data key("key");
  key.attr.sched.exec_order = exec_order++;
  key.attr.sched.axis = bmm1ResAxis;
  key.y.dtype = ge::DT_FLOAT16;
  key.y.axis = bmm1ResAxis;
  key.y.repeats = {B, N, G, ONE, S2, D, ONE};
  key.y.strides = {N*S1*D, S2*D, S2*D, ZERO, D, ONE, ZERO};

  MatMul bmm1("bmm1");
  bmm1.x1 = query.y;
  bmm1.x2 = key.y;
  bmm1.attr.sched.exec_order = exec_order++;
  bmm1.attr.sched.axis = bmm1ResAxis;
  bmm1.y.dtype = ge::DT_FLOAT;
  bmm1.y.axis = bmm1ResAxis;
  bmm1.y.repeats = bmm1ResRepeat;
  bmm1.y.strides = bmm1ResStride;

  Load load1("load1");
  load1.x = bmm1.y;
  load1.attr.sched.exec_order = exec_order++;
  load1.attr.sched.axis = bmm1ResAxis;
  load1.y.dtype = ge::DT_FLOAT;
  load1.y.axis = bmm1ResAxis;
  load1.y.repeats = vec1ResRepeat;
  load1.y.strides = vec1ResStride;

  Data pse("pse");
  pse.attr.sched.exec_order = exec_order++;
  pse.y.dtype = ge::DT_FLOAT16;
  pse.y.axis = bmm1ResAxis;
  pse.y.repeats = vec1ResRepeat;
  pse.y.strides = vec1ResStride;

  Load loadPse("loadPse");
  loadPse.x = pse.y;
  loadPse.attr.sched.exec_order = exec_order++;
  loadPse.attr.sched.axis = bmm1ResAxis;
  loadPse.y.dtype = ge::DT_FLOAT16;
  loadPse.y.axis = bmm1ResAxis;
  loadPse.y.repeats = vec1ResRepeat;
  loadPse.y.strides = vec1ResStride;

  Cast castPse("castPse");
  castPse.x = loadPse.y;
  castPse.attr.sched.exec_order = exec_order++;
  castPse.attr.sched.axis = bmm1ResAxis;
  castPse.y.dtype = ge::DT_FLOAT;
  castPse.y.axis = bmm1ResAxis;
  castPse.y.repeats = vec1ResRepeat;
  castPse.y.strides = vec1ResStride;

  ascir::ops::Add add1("add1");
  add1.x1 = load1.y;
  add1.x2 = castPse.y;
  add1.attr.sched.exec_order = exec_order++;
  add1.attr.sched.axis = bmm1ResAxis;
  add1.y.dtype = ge::DT_FLOAT;
  add1.y.axis = bmm1ResAxis;
  add1.y.repeats = vec1ResRepeat;
  add1.y.strides = vec1ResStride;

  Data scaleValue("scaleValue");
  scaleValue.attr.sched.exec_order = exec_order++;
  scaleValue.y.dtype = ge::DT_FLOAT;

  ascir::ops::Muls mul1("mul1");
  mul1.x1 = add1.y;
  mul1.x2 = scaleValue.y;
  mul1.attr.sched.exec_order = exec_order++;
  mul1.attr.sched.axis = bmm1ResAxis;
  mul1.y.dtype = ge::DT_FLOAT;
  mul1.y.axis = bmm1ResAxis;
  mul1.y.repeats = vec1ResRepeat;
  mul1.y.strides = vec1ResStride;

  Data attenMask("attenMask");
  attenMask.attr.sched.exec_order = exec_order++;
  attenMask.y.dtype = ge::DT_UINT8;
  attenMask.y.axis = bmm1ResAxis;
  attenMask.y.repeats = {B, ONE, ONE, S1, S2, ONE, ONE};
  attenMask.y.strides = {S1*S2, S1*S2, S1*S2, S2, ONE, ZERO, ZERO};

  Load loadAttenMask("loadAttenMask");
  loadAttenMask.x = attenMask.y;
  loadAttenMask.attr.sched.exec_order = exec_order++;
  loadAttenMask.attr.sched.axis = bmm1ResAxis;
  loadAttenMask.y.dtype = ge::DT_UINT8;
  loadAttenMask.y.axis = bmm1ResAxis;
  loadAttenMask.y.repeats = {B, ONE, ONE, S1, S2, ONE, ONE};
  loadAttenMask.y.strides = {S1*S2, S1*S2, S1*S2, S2, ONE, ZERO, ZERO};

  Select select("select");
  select.x1 = mul1.y;
  select.x2 = loadAttenMask.y;
  select.attr.sched.exec_order = exec_order++;
  select.attr.sched.axis = bmm1ResAxis;
  select.y.dtype = ge::DT_FLOAT;
  select.y.axis = bmm1ResAxis;
  select.y.repeats = vec1ResRepeat;
  select.y.strides = vec1ResStride;

  TbufData softmaxExp("softmaxExp");
  softmaxExp.attr.sched.exec_order = exec_order++;
  softmaxExp.attr.sched.axis = bmm1ResAxis;
  softmaxExp.y.dtype = ge::DT_FLOAT;
  softmaxExp.y.axis = bmm1ResAxis;
  softmaxExp.y.repeats = reduceResRepeat;
  softmaxExp.y.strides = reduceResStride;

  TbufData softmaxApiTmpBuf("softmaxApiTmpBuf");
  softmaxApiTmpBuf.attr.sched.exec_order = exec_order++;
  softmaxApiTmpBuf.attr.sched.axis = bmm1ResAxis;
  softmaxApiTmpBuf.y.dtype = ge::DT_FLOAT;
  softmaxApiTmpBuf.y.axis = bmm1ResAxis;
  softmaxApiTmpBuf.y.repeats = {ONE, ONE, ONE, S1, S2, ONE, ONE};
  softmaxApiTmpBuf.y.strides = {ZERO, ZERO, ZERO, S2, ONE, ZERO, ZERO};

  FlashSoftmax flashSoftmax("flashSoftmax");
  flashSoftmax.x1 = select.y;
  flashSoftmax.x2 = softmaxExp.y;
  flashSoftmax.x3 = softmaxApiTmpBuf.y;
  flashSoftmax.attr.sched.exec_order = exec_order++;
  flashSoftmax.attr.sched.axis = bmm1ResAxis;
  flashSoftmax.y1.dtype = ge::DT_FLOAT;
  flashSoftmax.y1.axis = bmm1ResAxis;
  flashSoftmax.y1.repeats = vec1ResRepeat;
  flashSoftmax.y1.strides = vec1ResStride;

  flashSoftmax.y2.dtype = ge::DT_FLOAT;
  flashSoftmax.y2.axis = bmm1ResAxis;
  flashSoftmax.y2.repeats = {B, N, G, S1, S2, ONE, BL};
  flashSoftmax.y2.strides = {N*G*S1*BL, G*S1*BL, S1*BL, BL, ZERO, ZERO, ONE};

  flashSoftmax.y3.dtype = ge::DT_FLOAT;
  flashSoftmax.y3.axis = bmm1ResAxis;
  flashSoftmax.y3.repeats = {B, N, G, S1, S2, ONE, BL};
  flashSoftmax.y3.strides = {N*G*S1*BL, G*S1*BL, S1*BL, BL, ZERO, ZERO, ONE};

  Store storeSoftmaxMax("storeSoftmaxMax");
  storeSoftmaxMax.x = flashSoftmax.y3;
  storeSoftmaxMax.attr.sched.exec_order = exec_order++;
  storeSoftmaxMax.attr.sched.axis = bmm1ResAxis;
  storeSoftmaxMax.y.dtype = ge::DT_FLOAT;
  storeSoftmaxMax.y.axis = bmm1ResAxis;
  storeSoftmaxMax.y.repeats = {B, N, G, S1, S2, ONE, BL};
  storeSoftmaxMax.y.strides = {N*G*S1*BL, G*S1*BL, S1*BL, BL, ZERO, ZERO, ONE};

  Output softmaxMax("softmaxMax");
  softmaxMax.x = storeSoftmaxMax.y;
  softmaxMax.attr.sched.exec_order = exec_order++;
  
  Data dropMask("dropMask");
  dropMask.attr.sched.exec_order = exec_order++;
  dropMask.y.dtype = ge::DT_UINT8;
  dropMask.y.axis = bmm1ResAxis;
  dropMask.y.repeats = vec1ResRepeat;
  dropMask.y.strides = vec1ResStride;

  Load loadDropMask("loadDropMask");
  loadDropMask.x = dropMask.y;
  loadDropMask.attr.sched.exec_order = exec_order++;
  loadDropMask.attr.sched.axis = bmm1ResAxis;
  loadDropMask.y.dtype = ge::DT_UINT8;
  loadDropMask.y.axis = bmm1ResAxis;
  loadDropMask.y.repeats = vec1ResRepeat;
  loadDropMask.y.strides = vec1ResStride;

  Dropout dropout("dropout");
  dropout.x1 = flashSoftmax.y1;
  dropout.x2 = loadDropMask.y;
  dropout.attr.sched.exec_order = exec_order++;
  dropout.attr.sched.axis = bmm1ResAxis;
  dropout.y.dtype = ge::DT_FLOAT;
  dropout.y.axis = bmm1ResAxis;
  dropout.y.repeats = vec1ResRepeat;
  dropout.y.strides = vec1ResStride;

  Cast castVec1Res("castVec1Res");
  castVec1Res.x = dropout.y;
  castVec1Res.attr.sched.exec_order = exec_order++;
  castVec1Res.attr.sched.axis = bmm1ResAxis;
  castVec1Res.y.dtype = ge::DT_FLOAT16;
  castVec1Res.y.axis = bmm1ResAxis;
  castVec1Res.y.repeats = vec1ResRepeat;
  castVec1Res.y.strides = vec1ResStride;

  Store storeVec1Res("storeVec1Res");
  storeVec1Res.x = castVec1Res.y;
  storeVec1Res.attr.sched.exec_order = exec_order++;
  storeVec1Res.attr.sched.axis = bmm1ResAxis;
  storeVec1Res.y.dtype = ge::DT_FLOAT16;
  storeVec1Res.y.axis = bmm1ResAxis;
  storeVec1Res.y.repeats = vec1ResRepeat;
  storeVec1Res.y.strides = vec1ResStride;

  Data value("value");
  value.attr.sched.exec_order = exec_order++;
  value.attr.sched.axis = bmm2ResAxis;
  value.y.dtype = ge::DT_FLOAT16;
  value.y.axis = bmm2ResAxis;
  value.y.repeats = {B, N, G, ONE, S2, D, ONE};
  value.y.strides = {N*S2*D, S2*D, S2*D, ZERO, D, ONE, ZERO};

  MatMul bmm2("bmm2");
  bmm2.x1 = storeVec1Res.y;
  bmm2.x2 = value.y;
  bmm2.attr.sched.exec_order = exec_order++;
  bmm2.attr.sched.axis = bmm2ResAxis;
  bmm2.y.dtype = ge::DT_FLOAT;
  bmm2.y.axis = bmm2ResAxis;
  bmm2.y.repeats = {B, N, G, S1, ONE, D, ONE};
  bmm2.y.strides = {N*G*S1*D, G*S1*D, S1*D, D, ZERO, ONE, ZERO};

  Load load2("load2");
  load2.x = bmm2.y;
  load2.attr.sched.exec_order = exec_order++;
  load2.attr.sched.axis = bmm2ResAxis;
  load2.y.dtype = ge::DT_FLOAT;
  load2.y.axis = bmm2ResAxis;
  load2.y.repeats = vec2ResRepeat;
  load2.y.strides = vec2ResStride;

  Workspace addResOut("addResOut");
  addResOut.attr.sched.exec_order = exec_order++;
  addResOut.attr.sched.axis = bmm2ResAxis;
  addResOut.y.dtype = ge::DT_FLOAT;
  addResOut.y.axis = bmm2ResAxis;
  addResOut.y.repeats = vec2ResRepeat;
  addResOut.y.strides = vec2ResStride;

  Load loadAddResOut("loadAddResOut");
  loadAddResOut.x = addResOut.y;
  loadAddResOut.attr.sched.exec_order = exec_order++;
  loadAddResOut.attr.sched.axis = bmm2ResAxis;
  loadAddResOut.y.dtype = ge::DT_FLOAT;
  loadAddResOut.y.axis = bmm2ResAxis;
  loadAddResOut.y.repeats = vec2ResRepeat;
  loadAddResOut.y.strides = vec2ResStride;

  ascir::ops::Mul mulRes("mulRes");
  mulRes.x1 = loadAddResOut.y;
  mulRes.x2 = softmaxExp.y;
  mulRes.attr.sched.exec_order = exec_order++;
  mulRes.attr.sched.axis = bmm2ResAxis;
  mulRes.y.dtype = ge::DT_FLOAT;
  mulRes.y.axis = bmm2ResAxis;
  mulRes.y.repeats = vec2ResRepeat;
  mulRes.y.strides = vec2ResStride;

  ascir::ops::Add addRes("addRes");
  addRes.x1 = load2.y;
  addRes.x2 = mulRes.y;
  addRes.attr.sched.exec_order = exec_order++;
  addRes.attr.sched.axis = bmm2ResAxis;
  addRes.y.dtype = ge::DT_FLOAT;
  addRes.y.axis = bmm2ResAxis;
  addRes.y.repeats = vec2ResRepeat;
  addRes.y.strides = vec2ResStride;

  ascir::ops::Div div("div");
  div.x1 = addRes.y;
  div.x2 = flashSoftmax.y3;
  div.attr.sched.exec_order = exec_order++;
  div.attr.sched.axis = bmm2ResAxis;
  div.y.dtype = ge::DT_FLOAT;
  div.y.axis = bmm2ResAxis;
  div.y.repeats = vec2ResRepeat;
  div.y.strides = vec2ResStride;

  Cast castBmm2Res("castBmm2Res");
  castBmm2Res.x = div.y;
  castBmm2Res.attr.sched.exec_order = exec_order++;
  castBmm2Res.attr.sched.axis = bmm2ResAxis;
  castBmm2Res.y.dtype = ge::DT_FLOAT16;
  castBmm2Res.y.axis = bmm2ResAxis;
  castBmm2Res.y.repeats = vec2ResRepeat;
  castBmm2Res.y.strides = vec2ResStride;

  Store store("store");
  store.x = castBmm2Res.y;
  store.attr.sched.exec_order = exec_order++;
  store.attr.sched.axis = bmm2ResAxis;
  store.y.dtype = ge::DT_FLOAT16;
  store.y.axis = bmm2ResAxis;
  store.y.repeats = vec2ResRepeat;
  store.y.strides = vec2ResStride;

  Output buf("buf");
  buf.x = store.y;
  buf.attr.sched.exec_order = exec_order++;
  buf.y.dtype = ge::DT_FLOAT16;
  buf.y.axis = bmm2ResAxis;
  buf.y.repeats = vec2ResRepeat;
  buf.y.strides = vec2ResStride;

  graph.SetInputs({query, key, value, pse, scaleValue, attenMask, dropMask});
  graph.SetOutputs({buf, softmaxMax});
}

void FaAfterSchedulerSplitBlockFirst(ascir::Graph &graph) {
  auto b = graph.axis[0].id;
  auto n = graph.axis[1].id;
  auto g = graph.axis[2].id;
  auto s1 = graph.axis[3].id;
  auto s2 = graph.axis[4].id;
  auto d = graph.axis[5].id;
  auto bl = graph.axis[6].id;

  std::tuple<ascir::Axis, ascir::Axis> split = graph.TileSplit(s1);
  auto s1T = std::get<0>(split);
  auto s1t = std::get<1>(split);
  graph.UpdateAxisAlign(s1t.id, 128);
  auto mcAxis = graph.MergeAxis({b, n, g, s1T.id});
  split = graph.BlockSplit(mcAxis.id);
  auto mcAxisB = std::get<0>(split);
  auto mcAxisb = std::get<1>(split);

  split = graph.TileSplit(mcAxisb.id);
  auto mcAxisbT = std::get<0>(split);
  auto mcAxisbt = std::get<1>(split);

  split = graph.TileSplit(s2);
  auto s2T = std::get<0>(split);
  auto s2t = std::get<1>(split);
  graph.UpdateAxisAlign(s2t.id, 256);

  split = graph.TileSplit(s1t.id);
  auto s1tT = std::get<0>(split);
  auto s1tt = std::get<1>(split);
  graph.UpdateAxisAlign(s1tt.id, 8);
  graph.UpdateAxisAllowUnalignedTail(s2t.id, false);
  vector<ascir::AxisId> bmm1VectorizedAxis{s1t.id, s2t.id, d};
  vector<ascir::AxisId> vec1VectorizedAxis{s1tt.id, s2t.id, d};
  vector<ascir::AxisId> bmm2VectorizedAxis{s1t.id, d, s2t.id};

  auto query = graph.Find("query");
  graph.ApplySplit(query, s1T.id, s1t.id, s1);
  graph.ApplyMerge(query, mcAxis.id);
  graph.ApplySplit(query, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(query, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(query, s2T.id, s2t.id, s2);
  graph.ApplyReorder(query, {mcAxisB.id, mcAxisbT.id, mcAxisbt.id, s2T.id, s1t.id, s2t.id, d, bl});
  query.attr.sched.loop_axis = s2T.id;
  query.outputs[0].vectorized_axis = {s1t.id, s2t.id, d};

  auto key = graph.Find("key");
  graph.ApplySplit(key, s1T.id, s1t.id, s1);
  graph.ApplyMerge(key, mcAxis.id);
  graph.ApplySplit(key, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(key, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(key, s2T.id, s2t.id, s2);
  graph.ApplyReorder(key, {mcAxisB.id, mcAxisbT.id, mcAxisbt.id, s2T.id, s1t.id, d, s2t.id, bl});
  key.attr.sched.loop_axis = s2T.id;
  key.outputs[0].vectorized_axis = {s1t.id, d, s2t.id};

  auto bmmReorderedAxis = {mcAxisB.id, mcAxisbT.id, mcAxisbt.id, s2T.id, s1t.id, s2t.id, d, bl};
  auto vecReorderedAxis = {mcAxisB.id, mcAxisbT.id, mcAxisbt.id, s2T.id, s1tT.id, s1tt.id, s2t.id, d, bl};

  auto bmm1 = graph.Find("bmm1");
  graph.ApplySplit(bmm1, s1T.id, s1t.id, s1);
  graph.ApplyMerge(bmm1, mcAxis.id);
  graph.ApplySplit(bmm1, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(bmm1, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(bmm1, s2T.id, s2t.id, s2);
  graph.ApplyReorder(bmm1, bmmReorderedAxis);
  bmm1.attr.sched.loop_axis = s2T.id;
  bmm1.outputs[0].vectorized_axis = bmm1VectorizedAxis;

  auto load1 = graph.Find("load1");
  graph.ApplySplit(load1, s1T.id, s1t.id, s1);
  graph.ApplyMerge(load1, mcAxis.id);
  graph.ApplySplit(load1, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(load1, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(load1, s2T.id, s2t.id, s2);
  graph.ApplySplit(load1, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(load1, vecReorderedAxis);
  load1.attr.sched.loop_axis = s1tT.id;
  load1.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto loadPse = graph.Find("loadPse");
  graph.ApplySplit(loadPse, s1T.id, s1t.id, s1);
  graph.ApplyMerge(loadPse, mcAxis.id);
  graph.ApplySplit(loadPse, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(loadPse, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(loadPse, s2T.id, s2t.id, s2);
  graph.ApplySplit(loadPse, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(loadPse, vecReorderedAxis);
  loadPse.attr.sched.loop_axis = s1tT.id;
  loadPse.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto castPse = graph.Find("castPse");
  graph.ApplySplit(castPse, s1T.id, s1t.id, s1);
  graph.ApplyMerge(castPse, mcAxis.id);
  graph.ApplySplit(castPse, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(castPse, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(castPse, s2T.id, s2t.id, s2);
  graph.ApplySplit(castPse, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(castPse, vecReorderedAxis);
  castPse.attr.sched.loop_axis = s1tT.id;
  castPse.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto add1 = graph.Find("add1");
  graph.ApplySplit(add1, s1T.id, s1t.id, s1);
  graph.ApplyMerge(add1, mcAxis.id);
  graph.ApplySplit(add1, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(add1, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(add1, s2T.id, s2t.id, s2);
  graph.ApplySplit(add1, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(add1, vecReorderedAxis);
  add1.attr.sched.loop_axis = s1tT.id;
  add1.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto mul1 = graph.Find("mul1");
  graph.ApplySplit(mul1, s1T.id, s1t.id, s1);
  graph.ApplyMerge(mul1, mcAxis.id);
  graph.ApplySplit(mul1, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(mul1, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(mul1, s2T.id, s2t.id, s2);
  graph.ApplySplit(mul1, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(mul1, vecReorderedAxis);
  mul1.attr.sched.loop_axis = s1tT.id;
  mul1.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto loadAttenMask = graph.Find("loadAttenMask");
  graph.ApplySplit(loadAttenMask, s1T.id, s1t.id, s1);
  graph.ApplyMerge(loadAttenMask, mcAxis.id);
  graph.ApplySplit(loadAttenMask, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(loadAttenMask, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(loadAttenMask, s2T.id, s2t.id, s2);
  graph.ApplySplit(loadAttenMask, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(loadAttenMask, vecReorderedAxis);
  loadAttenMask.attr.sched.loop_axis = s1tT.id;
  loadAttenMask.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto select = graph.Find("select");
  graph.ApplySplit(select, s1T.id, s1t.id, s1);
  graph.ApplyMerge(select, mcAxis.id);
  graph.ApplySplit(select, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(select, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(select, s2T.id, s2t.id, s2);
  graph.ApplySplit(select, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(select, vecReorderedAxis);
  select.attr.sched.loop_axis = s1tT.id;
  select.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto loadDropMask = graph.Find("loadDropMask");
  graph.ApplySplit(loadDropMask, s1T.id, s1t.id, s1);
  graph.ApplyMerge(loadDropMask, mcAxis.id);
  graph.ApplySplit(loadDropMask, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(loadDropMask, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(loadDropMask, s2T.id, s2t.id, s2);
  graph.ApplySplit(loadDropMask, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(loadDropMask, vecReorderedAxis);
  loadDropMask.attr.sched.loop_axis = s1tT.id;
  loadDropMask.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto dropout = graph.Find("dropout");
  graph.ApplySplit(dropout, s1T.id, s1t.id, s1);
  graph.ApplyMerge(dropout, mcAxis.id);
  graph.ApplySplit(dropout, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(dropout, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(dropout, s2T.id, s2t.id, s2);
  graph.ApplySplit(dropout, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(dropout, vecReorderedAxis);
  dropout.attr.sched.loop_axis = s1tT.id;
  dropout.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto castVec1Res = graph.Find("castVec1Res");
  graph.ApplySplit(castVec1Res, s1T.id, s1t.id, s1);
  graph.ApplyMerge(castVec1Res, mcAxis.id);
  graph.ApplySplit(castVec1Res, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(castVec1Res, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(castVec1Res, s2T.id, s2t.id, s2);
  graph.ApplySplit(castVec1Res, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(castVec1Res, vecReorderedAxis);
  castVec1Res.attr.sched.loop_axis = s1tT.id;
  castVec1Res.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto storeVec1Res = graph.Find("storeVec1Res");
  graph.ApplySplit(storeVec1Res, s1T.id, s1t.id, s1);
  graph.ApplyMerge(storeVec1Res, mcAxis.id);
  graph.ApplySplit(storeVec1Res, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(storeVec1Res, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(storeVec1Res, s2T.id, s2t.id, s2);
  graph.ApplySplit(storeVec1Res, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(storeVec1Res, vecReorderedAxis);
  storeVec1Res.attr.sched.loop_axis = s1tT.id;
  storeVec1Res.outputs[0].vectorized_axis = {s1tT.id, s1tt.id, s2t.id, d};

  auto softmaxExp = graph.Find("softmaxExp");
  graph.ApplySplit(softmaxExp, s1T.id, s1t.id, s1);
  graph.ApplyMerge(softmaxExp, mcAxis.id);
  graph.ApplySplit(softmaxExp, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(softmaxExp, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(softmaxExp, s2T.id, s2t.id, s2);
  graph.ApplySplit(softmaxExp, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(softmaxExp, vecReorderedAxis);
  softmaxExp.attr.sched.loop_axis = s1tT.id;
  softmaxExp.outputs[0].vectorized_axis = {s1tT.id, s1tt.id, s2t.id, d, bl};

  auto softmaxApiTmpBuf = graph.Find("softmaxApiTmpBuf");
  graph.ApplySplit(softmaxApiTmpBuf, s1T.id, s1t.id, s1);
  graph.ApplyMerge(softmaxApiTmpBuf, mcAxis.id);
  graph.ApplySplit(softmaxApiTmpBuf, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(softmaxApiTmpBuf, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(softmaxApiTmpBuf, s2T.id, s2t.id, s2);
  graph.ApplySplit(softmaxApiTmpBuf, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(softmaxApiTmpBuf, vecReorderedAxis);
  softmaxApiTmpBuf.attr.sched.loop_axis = s1tT.id;
  softmaxApiTmpBuf.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto flashSoftmax = graph.Find("flashSoftmax");
  graph.ApplySplit(flashSoftmax, s1T.id, s1t.id, s1);
  graph.ApplyMerge(flashSoftmax, mcAxis.id);
  graph.ApplySplit(flashSoftmax, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(flashSoftmax, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(flashSoftmax, s2T.id, s2t.id, s2);
  graph.ApplySplit(flashSoftmax, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(flashSoftmax, vecReorderedAxis);
  flashSoftmax.attr.sched.loop_axis = s1tT.id;
  flashSoftmax.outputs[0].vectorized_axis = vec1VectorizedAxis;
  flashSoftmax.outputs[1].vectorized_axis = {s1tT.id, s1tt.id, s2t.id, d, bl};
  flashSoftmax.outputs[2].vectorized_axis = {s1tT.id, s1tt.id, s2t.id, d, bl};

  auto storeSoftmaxMax = graph.Find("storeSoftmaxMax");
  graph.ApplySplit(storeSoftmaxMax, s1T.id, s1t.id, s1);
  graph.ApplyMerge(storeSoftmaxMax, mcAxis.id);
  graph.ApplySplit(storeSoftmaxMax, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(storeSoftmaxMax, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(storeSoftmaxMax, s2T.id, s2t.id, s2);
  graph.ApplySplit(storeSoftmaxMax, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(storeSoftmaxMax, vecReorderedAxis);
  storeSoftmaxMax.attr.sched.loop_axis = s1tT.id;
  storeSoftmaxMax.outputs[0].vectorized_axis = {s1tT.id, s1tt.id, s2t.id, d, bl};

  auto value = graph.Find("value");
  graph.ApplySplit(value, s1T.id, s1t.id, s1);
  graph.ApplyMerge(value, mcAxis.id);
  graph.ApplySplit(value, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(value, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(value, s2T.id, s2t.id, s2);
  graph.ApplyReorder(value, bmmReorderedAxis);
  value.attr.sched.loop_axis = s2T.id;
  value.outputs[0].vectorized_axis = {s1t.id, s2t.id, d};

  auto bmm2 = graph.Find("bmm2");
  graph.ApplySplit(bmm2, s1T.id, s1t.id, s1);
  graph.ApplyMerge(bmm2, mcAxis.id);
  graph.ApplySplit(bmm2, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(bmm2, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(bmm2, s2T.id, s2t.id, s2);
  graph.ApplyReorder(bmm2, bmmReorderedAxis);
  bmm2.attr.sched.loop_axis = s2T.id;
  bmm2.outputs[0].vectorized_axis = {s1t.id, s2t.id, d};

  split = graph.TileSplit(s1t.id, "s1tt2", "s1tT2");
  auto s1Vec2tT = std::get<0>(split);
  auto s1Vec2tt = std::get<1>(split);
  vector<ascir::AxisId> vec2VectorizedAxis{s1Vec2tt.id, d, s2t.id};
  auto vec2ReorderedAxis = {mcAxisB.id, mcAxisbT.id, mcAxisbt.id, s2T.id, s1Vec2tT.id, s1Vec2tt.id, s2t.id, d, bl};

  auto load2 = graph.Find("load2");
  graph.ApplySplit(load2, s1T.id, s1t.id, s1);
  graph.ApplyMerge(load2, mcAxis.id);
  graph.ApplySplit(load2, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(load2, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(load2, s2T.id, s2t.id, s2);
  graph.ApplySplit(load2, s1Vec2tT.id, s1Vec2tt.id, s1t.id);
  graph.ApplyReorder(load2, vec2ReorderedAxis);
  load2.attr.sched.loop_axis = s1Vec2tT.id;
  load2.outputs[0].vectorized_axis = vec2VectorizedAxis;

  auto addResOut = graph.Find("addResOut");
  graph.ApplySplit(addResOut, s1T.id, s1t.id, s1);
  graph.ApplyMerge(addResOut, mcAxis.id);
  graph.ApplySplit(addResOut, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(addResOut, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(addResOut, s2T.id, s2t.id, s2);
  graph.ApplySplit(addResOut, s1Vec2tT.id, s1Vec2tt.id, s1t.id);
  graph.ApplyReorder(addResOut, vec2ReorderedAxis);
  addResOut.attr.sched.loop_axis = s1Vec2tT.id;
  addResOut.outputs[0].vectorized_axis = vec2VectorizedAxis;

  auto loadAddResOut = graph.Find("loadAddResOut");
  graph.ApplySplit(loadAddResOut, s1T.id, s1t.id, s1);
  graph.ApplyMerge(loadAddResOut, mcAxis.id);
  graph.ApplySplit(loadAddResOut, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(loadAddResOut, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(loadAddResOut, s2T.id, s2t.id, s2);
  graph.ApplySplit(loadAddResOut, s1Vec2tT.id, s1Vec2tt.id, s1t.id);
  graph.ApplyReorder(loadAddResOut, vec2ReorderedAxis);
  loadAddResOut.attr.sched.loop_axis = s1Vec2tT.id;
  loadAddResOut.outputs[0].vectorized_axis = vec2VectorizedAxis;

  auto mulRes = graph.Find("mulRes");
  graph.ApplySplit(mulRes, s1T.id, s1t.id, s1);
  graph.ApplyMerge(mulRes, mcAxis.id);
  graph.ApplySplit(mulRes, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(mulRes, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(mulRes, s2T.id, s2t.id, s2);
  graph.ApplySplit(mulRes, s1Vec2tT.id, s1Vec2tt.id, s1t.id);
  graph.ApplyReorder(mulRes, vec2ReorderedAxis);
  mulRes.attr.sched.loop_axis = s1Vec2tT.id;
  mulRes.outputs[0].vectorized_axis = vec2VectorizedAxis;

  auto addRes = graph.Find("addRes");
  graph.ApplySplit(addRes, s1T.id, s1t.id, s1);
  graph.ApplyMerge(addRes, mcAxis.id);
  graph.ApplySplit(addRes, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(addRes, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(addRes, s2T.id, s2t.id, s2);
  graph.ApplySplit(addRes, s1Vec2tT.id, s1Vec2tt.id, s1t.id);
  graph.ApplyReorder(addRes, vec2ReorderedAxis);
  addRes.attr.sched.loop_axis = s1Vec2tT.id;
  addRes.outputs[0].vectorized_axis = vec2VectorizedAxis;

  auto div = graph.Find("div");
  graph.ApplySplit(div, s1T.id, s1t.id, s1);
  graph.ApplyMerge(div, mcAxis.id);
  graph.ApplySplit(div, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(div, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(div, s2T.id, s2t.id, s2);
  graph.ApplySplit(div, s1Vec2tT.id, s1Vec2tt.id, s1t.id);
  graph.ApplyReorder(div, vec2ReorderedAxis);
  div.attr.sched.loop_axis = s1Vec2tT.id;
  div.outputs[0].vectorized_axis = vec2VectorizedAxis;

  auto castBmm2Res = graph.Find("castBmm2Res");
  graph.ApplySplit(castBmm2Res, s1T.id, s1t.id, s1);
  graph.ApplyMerge(castBmm2Res, mcAxis.id);
  graph.ApplySplit(castBmm2Res, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(castBmm2Res, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(castBmm2Res, s2T.id, s2t.id, s2);
  graph.ApplySplit(castBmm2Res, s1Vec2tT.id, s1Vec2tt.id, s1t.id);
  graph.ApplyReorder(castBmm2Res, vec2ReorderedAxis);
  castBmm2Res.attr.sched.loop_axis = s1Vec2tT.id;
  castBmm2Res.outputs[0].vectorized_axis = vec2VectorizedAxis;

  auto store = graph.Find("store");
  graph.ApplySplit(store, s1T.id, s1t.id, s1);
  graph.ApplyMerge(store, mcAxis.id);
  graph.ApplySplit(store, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(store, mcAxisbT.id, mcAxisbt.id, mcAxisb.id);
  graph.ApplySplit(store, s2T.id, s2t.id, s2);
  graph.ApplySplit(store, s1Vec2tT.id, s1Vec2tt.id, s1t.id);
  graph.ApplyReorder(store, vec2ReorderedAxis);
  store.attr.sched.loop_axis = s1Vec2tT.id;
  store.outputs[0].vectorized_axis = vec2VectorizedAxis;
}

void FaAfterScheduler(ascir::Graph &graph) {
  auto b = graph.axis[0].id;
  auto n = graph.axis[1].id;
  auto g = graph.axis[2].id;
  auto s1 = graph.axis[3].id;
  auto s2 = graph.axis[4].id;
  auto d = graph.axis[5].id;
  auto bl = graph.axis[6].id;

  std::tuple<ascir::Axis, ascir::Axis> split = graph.TileSplit(s1);
  auto s1T = std::get<0>(split);
  auto s1t = std::get<1>(split);
  graph.UpdateAxisAlign(s1t.id, 128);
  auto mcAxis = graph.MergeAxis({b, n, g, s1T.id});
  split = graph.BlockSplit(mcAxis.id);
  auto mcAxisB = std::get<0>(split);
  auto mcAxisb = std::get<1>(split);

  split = graph.TileSplit(s2);
  auto s2T = std::get<0>(split);
  auto s2t = std::get<1>(split);
  graph.UpdateAxisAlign(s2t.id, 256);

  split = graph.TileSplit(s1t.id);
  auto s1tT = std::get<0>(split);
  auto s1tt = std::get<1>(split);
  graph.UpdateAxisAlign(s1tt.id, 8);
  graph.UpdateAxisAllowUnalignedTail(s2t.id, false);
  vector<ascir::AxisId> bmm1VectorizedAxis{s1t.id, s2t.id, d};
  vector<ascir::AxisId> vec1VectorizedAxis{s1tt.id, s2t.id, d};
  vector<ascir::AxisId> bmm2VectorizedAxis{s1t.id, d, s2t.id};

  auto query = graph.Find("query");
  graph.ApplySplit(query, s1T.id, s1t.id, s1);
  graph.ApplyMerge(query, mcAxis.id);
  graph.ApplySplit(query, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(query, s2T.id, s2t.id, s2);
  graph.ApplyReorder(query, {mcAxisB.id, mcAxisb.id, s2T.id, s1t.id, s2t.id, d, bl});
  query.attr.sched.loop_axis = s2T.id;
  query.outputs[0].vectorized_axis = {s1t.id, s2t.id, d};

  auto key = graph.Find("key");
  graph.ApplySplit(key, s1T.id, s1t.id, s1);
  graph.ApplyMerge(key, mcAxis.id);
  graph.ApplySplit(key, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(key, s2T.id, s2t.id, s2);
  graph.ApplyReorder(key, {mcAxisB.id, mcAxisb.id, s2T.id, s1t.id, d, s2t.id, bl});
  key.attr.sched.loop_axis = s2T.id;
  key.outputs[0].vectorized_axis = {s1t.id, d, s2t.id};

  auto bmmReorderedAxis = {mcAxisB.id, mcAxisb.id, s2T.id, s1t.id, s2t.id, d, bl};
  auto vecReorderedAxis = {mcAxisB.id, mcAxisb.id, s2T.id, s1tT.id, s1tt.id, s2t.id, d, bl};

  auto bmm1 = graph.Find("bmm1");
  graph.ApplySplit(bmm1, s1T.id, s1t.id, s1);
  graph.ApplyMerge(bmm1, mcAxis.id);
  graph.ApplySplit(bmm1, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(bmm1, s2T.id, s2t.id, s2);
  graph.ApplyReorder(bmm1, bmmReorderedAxis);
  bmm1.attr.sched.loop_axis = s2T.id;
  bmm1.outputs[0].vectorized_axis = bmm1VectorizedAxis;

  auto load1 = graph.Find("load1");
  graph.ApplySplit(load1, s1T.id, s1t.id, s1);
  graph.ApplyMerge(load1, mcAxis.id);
  graph.ApplySplit(load1, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(load1, s2T.id, s2t.id, s2);
  graph.ApplySplit(load1, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(load1, vecReorderedAxis);
  load1.attr.sched.loop_axis = s1tT.id;
  load1.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto loadPse = graph.Find("loadPse");
  graph.ApplySplit(loadPse, s1T.id, s1t.id, s1);
  graph.ApplyMerge(loadPse, mcAxis.id);
  graph.ApplySplit(loadPse, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(loadPse, s2T.id, s2t.id, s2);
  graph.ApplySplit(loadPse, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(loadPse, vecReorderedAxis);
  loadPse.attr.sched.loop_axis = s1tT.id;
  loadPse.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto castPse = graph.Find("castPse");
  graph.ApplySplit(castPse, s1T.id, s1t.id, s1);
  graph.ApplyMerge(castPse, mcAxis.id);
  graph.ApplySplit(castPse, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(castPse, s2T.id, s2t.id, s2);
  graph.ApplySplit(castPse, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(castPse, vecReorderedAxis);
  castPse.attr.sched.loop_axis = s1tT.id;
  castPse.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto add1 = graph.Find("add1");
  graph.ApplySplit(add1, s1T.id, s1t.id, s1);
  graph.ApplyMerge(add1, mcAxis.id);
  graph.ApplySplit(add1, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(add1, s2T.id, s2t.id, s2);
  graph.ApplySplit(add1, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(add1, vecReorderedAxis);
  add1.attr.sched.loop_axis = s1tT.id;
  add1.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto mul1 = graph.Find("mul1");
  graph.ApplySplit(mul1, s1T.id, s1t.id, s1);
  graph.ApplyMerge(mul1, mcAxis.id);
  graph.ApplySplit(mul1, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(mul1, s2T.id, s2t.id, s2);
  graph.ApplySplit(mul1, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(mul1, vecReorderedAxis);
  mul1.attr.sched.loop_axis = s1tT.id;
  mul1.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto loadAttenMask = graph.Find("loadAttenMask");
  graph.ApplySplit(loadAttenMask, s1T.id, s1t.id, s1);
  graph.ApplyMerge(loadAttenMask, mcAxis.id);
  graph.ApplySplit(loadAttenMask, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(loadAttenMask, s2T.id, s2t.id, s2);
  graph.ApplySplit(loadAttenMask, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(loadAttenMask, vecReorderedAxis);
  loadAttenMask.attr.sched.loop_axis = s1tT.id;
  loadAttenMask.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto select = graph.Find("select");
  graph.ApplySplit(select, s1T.id, s1t.id, s1);
  graph.ApplyMerge(select, mcAxis.id);
  graph.ApplySplit(select, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(select, s2T.id, s2t.id, s2);
  graph.ApplySplit(select, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(select, vecReorderedAxis);
  select.attr.sched.loop_axis = s1tT.id;
  select.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto loadDropMask = graph.Find("loadDropMask");
  graph.ApplySplit(loadDropMask, s1T.id, s1t.id, s1);
  graph.ApplyMerge(loadDropMask, mcAxis.id);
  graph.ApplySplit(loadDropMask, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(loadDropMask, s2T.id, s2t.id, s2);
  graph.ApplySplit(loadDropMask, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(loadDropMask, vecReorderedAxis);
  loadDropMask.attr.sched.loop_axis = s1tT.id;
  loadDropMask.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto dropout = graph.Find("dropout");
  graph.ApplySplit(dropout, s1T.id, s1t.id, s1);
  graph.ApplyMerge(dropout, mcAxis.id);
  graph.ApplySplit(dropout, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(dropout, s2T.id, s2t.id, s2);
  graph.ApplySplit(dropout, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(dropout, vecReorderedAxis);
  dropout.attr.sched.loop_axis = s1tT.id;
  dropout.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto castVec1Res = graph.Find("castVec1Res");
  graph.ApplySplit(castVec1Res, s1T.id, s1t.id, s1);
  graph.ApplyMerge(castVec1Res, mcAxis.id);
  graph.ApplySplit(castVec1Res, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(castVec1Res, s2T.id, s2t.id, s2);
  graph.ApplySplit(castVec1Res, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(castVec1Res, vecReorderedAxis);
  castVec1Res.attr.sched.loop_axis = s1tT.id;
  castVec1Res.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto storeVec1Res = graph.Find("storeVec1Res");
  graph.ApplySplit(storeVec1Res, s1T.id, s1t.id, s1);
  graph.ApplyMerge(storeVec1Res, mcAxis.id);
  graph.ApplySplit(storeVec1Res, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(storeVec1Res, s2T.id, s2t.id, s2);
  graph.ApplySplit(storeVec1Res, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(storeVec1Res, vecReorderedAxis);
  storeVec1Res.attr.sched.loop_axis = s1tT.id;
  storeVec1Res.outputs[0].vectorized_axis = {s1tT.id, s1tt.id, s2t.id, d};

  auto softmaxExp = graph.Find("softmaxExp");
  graph.ApplySplit(softmaxExp, s1T.id, s1t.id, s1);
  graph.ApplyMerge(softmaxExp, mcAxis.id);
  graph.ApplySplit(softmaxExp, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(softmaxExp, s2T.id, s2t.id, s2);
  graph.ApplySplit(softmaxExp, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(softmaxExp, vecReorderedAxis);
  softmaxExp.attr.sched.loop_axis = s1tT.id;
  softmaxExp.outputs[0].vectorized_axis = {s1tT.id, s1tt.id, s2t.id, d, bl};

  auto softmaxApiTmpBuf = graph.Find("softmaxApiTmpBuf");
  graph.ApplySplit(softmaxApiTmpBuf, s1T.id, s1t.id, s1);
  graph.ApplyMerge(softmaxApiTmpBuf, mcAxis.id);
  graph.ApplySplit(softmaxApiTmpBuf, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(softmaxApiTmpBuf, s2T.id, s2t.id, s2);
  graph.ApplySplit(softmaxApiTmpBuf, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(softmaxApiTmpBuf, vecReorderedAxis);
  softmaxApiTmpBuf.attr.sched.loop_axis = s1tT.id;
  softmaxApiTmpBuf.outputs[0].vectorized_axis = vec1VectorizedAxis;

  auto flashSoftmax = graph.Find("flashSoftmax");
  graph.ApplySplit(flashSoftmax, s1T.id, s1t.id, s1);
  graph.ApplyMerge(flashSoftmax, mcAxis.id);
  graph.ApplySplit(flashSoftmax, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(flashSoftmax, s2T.id, s2t.id, s2);
  graph.ApplySplit(flashSoftmax, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(flashSoftmax, vecReorderedAxis);
  flashSoftmax.attr.sched.loop_axis = s1tT.id;
  flashSoftmax.outputs[0].vectorized_axis = vec1VectorizedAxis;
  flashSoftmax.outputs[1].vectorized_axis = {s1tT.id, s1tt.id, s2t.id, d, bl};
  flashSoftmax.outputs[2].vectorized_axis = {s1tT.id, s1tt.id, s2t.id, d, bl};

  auto storeSoftmaxMax = graph.Find("storeSoftmaxMax");
  graph.ApplySplit(storeSoftmaxMax, s1T.id, s1t.id, s1);
  graph.ApplyMerge(storeSoftmaxMax, mcAxis.id);
  graph.ApplySplit(storeSoftmaxMax, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(storeSoftmaxMax, s2T.id, s2t.id, s2);
  graph.ApplySplit(storeSoftmaxMax, s1tT.id, s1tt.id, s1t.id);
  graph.ApplyReorder(storeSoftmaxMax, vecReorderedAxis);
  storeSoftmaxMax.attr.sched.loop_axis = s1tT.id;
  storeSoftmaxMax.outputs[0].vectorized_axis = {s1tT.id, s1tt.id, s2t.id, d, bl};

  auto value = graph.Find("value");
  graph.ApplySplit(value, s1T.id, s1t.id, s1);
  graph.ApplyMerge(value, mcAxis.id);
  graph.ApplySplit(value, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(value, s2T.id, s2t.id, s2);
  graph.ApplyReorder(value, bmmReorderedAxis);
  value.attr.sched.loop_axis = s2T.id;
  value.outputs[0].vectorized_axis = {s1t.id, s2t.id, d};

  auto bmm2 = graph.Find("bmm2");
  graph.ApplySplit(bmm2, s1T.id, s1t.id, s1);
  graph.ApplyMerge(bmm2, mcAxis.id);
  graph.ApplySplit(bmm2, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(bmm2, s2T.id, s2t.id, s2);
  graph.ApplyReorder(bmm2, bmmReorderedAxis);
  bmm2.attr.sched.loop_axis = s2T.id;
  bmm2.outputs[0].vectorized_axis = {s1t.id, s2t.id, d};

  split = graph.TileSplit(s1t.id, "s1tt2", "s1tT2");
  auto s1Vec2tT = std::get<0>(split);
  auto s1Vec2tt = std::get<1>(split);
  vector<ascir::AxisId> vec2VectorizedAxis{s1Vec2tt.id, d, s2t.id};
  auto vec2ReorderedAxis = {mcAxisB.id, mcAxisb.id, s2T.id, s1Vec2tT.id, s1Vec2tt.id, s2t.id, d, bl};

  auto load2 = graph.Find("load2");
  graph.ApplySplit(load2, s1T.id, s1t.id, s1);
  graph.ApplyMerge(load2, mcAxis.id);
  graph.ApplySplit(load2, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(load2, s2T.id, s2t.id, s2);
  graph.ApplySplit(load2, s1Vec2tT.id, s1Vec2tt.id, s1t.id);
  graph.ApplyReorder(load2, vec2ReorderedAxis);
  load2.attr.sched.loop_axis = s1Vec2tT.id;
  load2.outputs[0].vectorized_axis = vec2VectorizedAxis;

  auto addResOut = graph.Find("addResOut");
  graph.ApplySplit(addResOut, s1T.id, s1t.id, s1);
  graph.ApplyMerge(addResOut, mcAxis.id);
  graph.ApplySplit(addResOut, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(addResOut, s2T.id, s2t.id, s2);
  graph.ApplySplit(addResOut, s1Vec2tT.id, s1Vec2tt.id, s1t.id);
  graph.ApplyReorder(addResOut, vec2ReorderedAxis);
  addResOut.attr.sched.loop_axis = s1Vec2tT.id;
  addResOut.outputs[0].vectorized_axis = vec2VectorizedAxis;

  auto loadAddResOut = graph.Find("loadAddResOut");
  graph.ApplySplit(loadAddResOut, s1T.id, s1t.id, s1);
  graph.ApplyMerge(loadAddResOut, mcAxis.id);
  graph.ApplySplit(loadAddResOut, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(loadAddResOut, s2T.id, s2t.id, s2);
  graph.ApplySplit(loadAddResOut, s1Vec2tT.id, s1Vec2tt.id, s1t.id);
  graph.ApplyReorder(loadAddResOut, vec2ReorderedAxis);
  loadAddResOut.attr.sched.loop_axis = s1Vec2tT.id;
  loadAddResOut.outputs[0].vectorized_axis = vec2VectorizedAxis;

  auto mulRes = graph.Find("mulRes");
  graph.ApplySplit(mulRes, s1T.id, s1t.id, s1);
  graph.ApplyMerge(mulRes, mcAxis.id);
  graph.ApplySplit(mulRes, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(mulRes, s2T.id, s2t.id, s2);
  graph.ApplySplit(mulRes, s1Vec2tT.id, s1Vec2tt.id, s1t.id);
  graph.ApplyReorder(mulRes, vec2ReorderedAxis);
  mulRes.attr.sched.loop_axis = s1Vec2tT.id;
  mulRes.outputs[0].vectorized_axis = vec2VectorizedAxis;

  auto addRes = graph.Find("addRes");
  graph.ApplySplit(addRes, s1T.id, s1t.id, s1);
  graph.ApplyMerge(addRes, mcAxis.id);
  graph.ApplySplit(addRes, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(addRes, s2T.id, s2t.id, s2);
  graph.ApplySplit(addRes, s1Vec2tT.id, s1Vec2tt.id, s1t.id);
  graph.ApplyReorder(addRes, vec2ReorderedAxis);
  addRes.attr.sched.loop_axis = s1Vec2tT.id;
  addRes.outputs[0].vectorized_axis = vec2VectorizedAxis;

  auto div = graph.Find("div");
  graph.ApplySplit(div, s1T.id, s1t.id, s1);
  graph.ApplyMerge(div, mcAxis.id);
  graph.ApplySplit(div, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(div, s2T.id, s2t.id, s2);
  graph.ApplySplit(div, s1Vec2tT.id, s1Vec2tt.id, s1t.id);
  graph.ApplyReorder(div, vec2ReorderedAxis);
  div.attr.sched.loop_axis = s1Vec2tT.id;
  div.outputs[0].vectorized_axis = vec2VectorizedAxis;

  auto castBmm2Res = graph.Find("castBmm2Res");
  graph.ApplySplit(castBmm2Res, s1T.id, s1t.id, s1);
  graph.ApplyMerge(castBmm2Res, mcAxis.id);
  graph.ApplySplit(castBmm2Res, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(castBmm2Res, s2T.id, s2t.id, s2);
  graph.ApplySplit(castBmm2Res, s1Vec2tT.id, s1Vec2tt.id, s1t.id);
  graph.ApplyReorder(castBmm2Res, vec2ReorderedAxis);
  castBmm2Res.attr.sched.loop_axis = s1Vec2tT.id;
  castBmm2Res.outputs[0].vectorized_axis = vec2VectorizedAxis;

  auto store = graph.Find("store");
  graph.ApplySplit(store, s1T.id, s1t.id, s1);
  graph.ApplyMerge(store, mcAxis.id);
  graph.ApplySplit(store, mcAxisB.id, mcAxisb.id, mcAxis.id);
  graph.ApplySplit(store, s2T.id, s2t.id, s2);
  graph.ApplySplit(store, s1Vec2tT.id, s1Vec2tt.id, s1t.id);
  graph.ApplyReorder(store, vec2ReorderedAxis);
  store.attr.sched.loop_axis = s1Vec2tT.id;
  store.outputs[0].vectorized_axis = vec2VectorizedAxis;
}

void FaAfterQueBufAlloc(ascir::Graph &graph) {
  int32_t tensorID = 0;
  int32_t queID = 0;
  int32_t bufID = 0;
  int32_t mmRes1Que = queID++;
  int32_t stage1Que = queID++;
  int32_t pseTBuf = bufID++;
  int32_t commonTBuf = bufID++;
  int32_t maskTbufPing = bufID++;
  int32_t maskTbufPong = bufID++;
  int32_t softmaxMaxBuf = bufID++;
  int32_t softmaxSumQueue = queID++;
  int32_t softmaxExpQueue = queID++;
  int32_t stage2Buf = bufID++;
  int32_t stage1ResQueue = queID++;
  int32_t mm2ResQueue = queID++;
  int32_t vec2ResQueue = queID++;

  auto query = graph.Find("query");
  query.outputs[0].mem.hardware = ascir::MEM_HARDWARE_GM;
  query.outputs[0].mem.position = ascir::POSITION_GM;

  auto key = graph.Find("key");
  key.outputs[0].mem.hardware = ascir::MEM_HARDWARE_GM;
  key.outputs[0].mem.position = ascir::POSITION_GM;

  auto value = graph.Find("value");
  value.outputs[0].mem.hardware = ascir::MEM_HARDWARE_GM;
  value.outputs[0].mem.position = ascir::POSITION_GM;

  auto bmm1 = graph.Find("bmm1");
  bmm1.outputs[0].mem.tensor_id = tensorID++;
  bmm1.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_QUEUE;
  bmm1.outputs[0].mem.hardware = ascir::MEM_HARDWARE_GM;
  bmm1.outputs[0].mem.position = ascir::POSITION_GM;
  bmm1.outputs[0].buf.id = ascir::ID_NONE;
  bmm1.outputs[0].que.id = mmRes1Que;
  bmm1.outputs[0].que.depth = 2;
  bmm1.outputs[0].que.buf_num = 2;
  bmm1.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  bmm1.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto load1 = graph.Find("load1");
  load1.outputs[0].mem.tensor_id = tensorID++;
  load1.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_QUEUE;
  load1.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  load1.outputs[0].mem.position = ascir::POSITION_VECIN;
  load1.outputs[0].buf.id = ascir::ID_NONE;
  load1.outputs[0].que.id = stage1Que;
  load1.outputs[0].que.depth = 2;
  load1.outputs[0].que.buf_num = 2;
  load1.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  load1.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto loadPse = graph.Find("loadPse");
  loadPse.outputs[0].mem.tensor_id = tensorID++;
  loadPse.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_BUFFER;
  loadPse.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  loadPse.outputs[0].mem.position = ascir::POSITION_VECIN;
  loadPse.outputs[0].buf.id = pseTBuf;
  loadPse.outputs[0].que.id = ascir::ID_NONE;
  loadPse.outputs[0].que.depth = ascir::ID_NONE;
  loadPse.outputs[0].que.buf_num = ascir::ID_NONE;
  loadPse.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  loadPse.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto castPse = graph.Find("castPse");
  castPse.outputs[0].mem.tensor_id = tensorID++;
  castPse.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_BUFFER;
  castPse.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  castPse.outputs[0].mem.position = ascir::POSITION_VECOUT;
  castPse.outputs[0].buf.id = commonTBuf;
  castPse.outputs[0].que.id = ascir::ID_NONE;
  castPse.outputs[0].que.depth = ascir::ID_NONE;
  castPse.outputs[0].que.buf_num = ascir::ID_NONE;
  castPse.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  castPse.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto add1 = graph.Find("add1");
  add1.outputs[0].mem.tensor_id = tensorID++;
  add1.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_QUEUE;
  add1.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  add1.outputs[0].mem.position = ascir::POSITION_VECOUT;
  add1.outputs[0].buf.id = ascir::ID_NONE;
  add1.outputs[0].que.id = stage1Que;
  add1.outputs[0].que.depth = 2;
  add1.outputs[0].que.buf_num = 2;
  add1.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  add1.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto mul1 = graph.Find("mul1");
  mul1.outputs[0].mem.tensor_id = tensorID++;
  mul1.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_QUEUE;
  mul1.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  mul1.outputs[0].mem.position = ascir::POSITION_VECOUT;
  mul1.outputs[0].buf.id = ascir::ID_NONE;
  mul1.outputs[0].que.id = stage1Que;
  mul1.outputs[0].que.depth = 2;
  mul1.outputs[0].que.buf_num = 2;
  mul1.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  mul1.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto select = graph.Find("select");
  select.outputs[0].mem.tensor_id = tensorID++;
  select.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_QUEUE;
  select.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  select.outputs[0].mem.position = ascir::POSITION_VECOUT;
  select.outputs[0].buf.id = ascir::ID_NONE;
  select.outputs[0].que.id = stage1Que;
  select.outputs[0].que.depth = 2;
  select.outputs[0].que.buf_num = 2;
  select.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  select.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto softmaxExp = graph.Find("softmaxExp");
  softmaxExp.outputs[0].mem.tensor_id = tensorID++;
  softmaxExp.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_QUEUE;
  softmaxExp.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  softmaxExp.outputs[0].mem.position = ascir::POSITION_VECIN;
  softmaxExp.outputs[0].buf.id = ascir::ID_NONE;
  softmaxExp.outputs[0].que.id = softmaxExpQueue;
  softmaxExp.outputs[0].que.depth = 2;
  softmaxExp.outputs[0].que.buf_num = 2;
  softmaxExp.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  softmaxExp.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto softmaxApiTmpBuf = graph.Find("softmaxApiTmpBuf");
  softmaxApiTmpBuf.outputs[0].mem.tensor_id = tensorID++;
  softmaxApiTmpBuf.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_BUFFER;
  softmaxApiTmpBuf.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  softmaxApiTmpBuf.outputs[0].mem.position = ascir::POSITION_VECIN;
  softmaxApiTmpBuf.outputs[0].buf.id = commonTBuf;
  softmaxApiTmpBuf.outputs[0].que.id = ascir::ID_NONE;
  softmaxApiTmpBuf.outputs[0].que.depth = ascir::ID_NONE;
  softmaxApiTmpBuf.outputs[0].que.buf_num = ascir::ID_NONE;
  softmaxApiTmpBuf.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  softmaxApiTmpBuf.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto flashSoftmax = graph.Find("flashSoftmax");
  flashSoftmax.outputs[0].mem.tensor_id = tensorID++;
  flashSoftmax.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_QUEUE;
  flashSoftmax.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  flashSoftmax.outputs[0].mem.position = ascir::POSITION_VECOUT;
  flashSoftmax.outputs[0].buf.id = ascir::ID_NONE;
  flashSoftmax.outputs[0].que.id = stage1Que;
  flashSoftmax.outputs[0].que.depth = 2;
  flashSoftmax.outputs[0].que.buf_num = 2;
  flashSoftmax.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  flashSoftmax.outputs[0].opt.merge_scope = ascir::ID_NONE;

  flashSoftmax.outputs[1].mem.tensor_id = tensorID++;
  flashSoftmax.outputs[1].mem.alloc_type = ascir::ALLOC_TYPE_BUFFER;
  flashSoftmax.outputs[1].mem.hardware = ascir::MEM_HARDWARE_UB;
  flashSoftmax.outputs[1].mem.position = ascir::POSITION_VECOUT;
  flashSoftmax.outputs[1].buf.id = softmaxMaxBuf;
  flashSoftmax.outputs[1].que.id = ascir::ID_NONE;
  flashSoftmax.outputs[1].que.depth = ascir::ID_NONE;
  flashSoftmax.outputs[1].que.buf_num = ascir::ID_NONE;
  flashSoftmax.outputs[1].opt.ref_tensor = ascir::ID_NONE;
  flashSoftmax.outputs[1].opt.merge_scope = ascir::ID_NONE;

  flashSoftmax.outputs[2].mem.tensor_id = tensorID++;
  flashSoftmax.outputs[2].mem.alloc_type = ascir::ALLOC_TYPE_QUEUE;
  flashSoftmax.outputs[2].mem.hardware = ascir::MEM_HARDWARE_UB;
  flashSoftmax.outputs[2].mem.position = ascir::POSITION_VECOUT;
  flashSoftmax.outputs[2].buf.id = ascir::ID_NONE;
  flashSoftmax.outputs[2].que.id = softmaxSumQueue;
  flashSoftmax.outputs[2].que.depth = 2;
  flashSoftmax.outputs[2].que.buf_num = 2;
  flashSoftmax.outputs[2].opt.ref_tensor = ascir::ID_NONE;
  flashSoftmax.outputs[2].opt.merge_scope = ascir::ID_NONE;

  auto loadAttenMask = graph.Find("loadAttenMask");
  loadAttenMask.outputs[0].mem.tensor_id = tensorID++;
  loadAttenMask.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_BUFFER;
  loadAttenMask.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  loadAttenMask.outputs[0].mem.position = ascir::POSITION_VECIN;
  loadAttenMask.outputs[0].buf.id = maskTbufPing;
  loadAttenMask.outputs[0].que.id = ascir::ID_NONE;
  loadAttenMask.outputs[0].que.depth = ascir::ID_NONE;
  loadAttenMask.outputs[0].que.buf_num = ascir::ID_NONE;
  loadAttenMask.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  loadAttenMask.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto loadDropMask = graph.Find("loadDropMask");
  loadDropMask.outputs[0].mem.tensor_id = tensorID++;
  loadDropMask.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_BUFFER;
  loadDropMask.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  loadDropMask.outputs[0].mem.position = ascir::POSITION_VECIN;
  loadDropMask.outputs[0].buf.id = maskTbufPong;
  loadDropMask.outputs[0].que.id = ascir::ID_NONE;
  loadDropMask.outputs[0].que.depth = ascir::ID_NONE;
  loadDropMask.outputs[0].que.buf_num = ascir::ID_NONE;
  loadDropMask.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  loadDropMask.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto dropout = graph.Find("dropout");
  dropout.outputs[0].mem.tensor_id = tensorID++;
  dropout.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_QUEUE;
  dropout.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  dropout.outputs[0].mem.position = ascir::POSITION_VECOUT;
  dropout.outputs[0].buf.id = ascir::ID_NONE;
  dropout.outputs[0].que.id = stage1Que;
  dropout.outputs[0].que.depth = 2;
  dropout.outputs[0].que.buf_num = 2;
  dropout.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  dropout.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto castVec1Res = graph.Find("castVec1Res");
  castVec1Res.outputs[0].mem.tensor_id = tensorID++;
  castVec1Res.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_BUFFER;
  castVec1Res.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  castVec1Res.outputs[0].mem.position = ascir::POSITION_VECOUT;
  castVec1Res.outputs[0].buf.id = pseTBuf;
  castVec1Res.outputs[0].que.id = ascir::ID_NONE;
  castVec1Res.outputs[0].que.depth = ascir::ID_NONE;
  castVec1Res.outputs[0].que.buf_num = ascir::ID_NONE;
  castVec1Res.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  castVec1Res.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto storeVec1Res = graph.Find("storeVec1Res");
  storeVec1Res.outputs[0].mem.tensor_id = tensorID++;
  storeVec1Res.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_QUEUE;
  storeVec1Res.outputs[0].mem.hardware = ascir::MEM_HARDWARE_GM;
  storeVec1Res.outputs[0].mem.position = ascir::POSITION_GM;
  storeVec1Res.outputs[0].buf.id = ascir::ID_NONE;
  storeVec1Res.outputs[0].que.id = stage1ResQueue;
  storeVec1Res.outputs[0].que.depth = 2;
  storeVec1Res.outputs[0].que.buf_num = 2;
  storeVec1Res.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  storeVec1Res.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto bmm2 = graph.Find("bmm2");
  bmm2.outputs[0].mem.tensor_id = tensorID++;
  bmm2.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_QUEUE;
  bmm2.outputs[0].mem.hardware = ascir::MEM_HARDWARE_GM;
  bmm2.outputs[0].mem.position = ascir::POSITION_GM;
  bmm2.outputs[0].buf.id = ascir::ID_NONE;
  bmm2.outputs[0].que.id = mm2ResQueue;
  bmm2.outputs[0].que.depth = 2;
  bmm2.outputs[0].que.buf_num = 2;
  bmm2.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  bmm2.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto load2 = graph.Find("load2");
  load2.outputs[0].mem.tensor_id = tensorID++;
  load2.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_BUFFER;
  load2.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  load2.outputs[0].mem.position = ascir::POSITION_VECIN;
  load2.outputs[0].buf.id = commonTBuf;
  load2.outputs[0].que.id = ascir::ID_NONE;
  load2.outputs[0].que.depth = ascir::ID_NONE;
  load2.outputs[0].que.buf_num = ascir::ID_NONE;
  load2.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  load2.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto addResOut = graph.Find("addResOut");
  addResOut.outputs[0].mem.tensor_id = tensorID++;
  addResOut.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_QUEUE;
  addResOut.outputs[0].mem.hardware = ascir::MEM_HARDWARE_GM;
  addResOut.outputs[0].mem.position = ascir::POSITION_GM;
  addResOut.outputs[0].buf.id = ascir::ID_NONE;
  addResOut.outputs[0].que.id = vec2ResQueue;
  addResOut.outputs[0].que.depth = 2;
  addResOut.outputs[0].que.buf_num = 2;
  addResOut.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  addResOut.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto loadAddResOut = graph.Find("loadAddResOut");
  loadAddResOut.outputs[0].mem.tensor_id = tensorID++;
  loadAddResOut.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_BUFFER;
  loadAddResOut.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  loadAddResOut.outputs[0].mem.position = ascir::POSITION_VECIN;
  loadAddResOut.outputs[0].buf.id = stage2Buf;
  loadAddResOut.outputs[0].que.id = ascir::ID_NONE;
  loadAddResOut.outputs[0].que.depth = ascir::ID_NONE;
  loadAddResOut.outputs[0].que.buf_num = ascir::ID_NONE;
  loadAddResOut.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  loadAddResOut.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto mulRes = graph.Find("mulRes");
  mulRes.outputs[0].mem.tensor_id = tensorID++;
  mulRes.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_BUFFER;
  mulRes.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  mulRes.outputs[0].mem.position = ascir::POSITION_VECOUT;
  mulRes.outputs[0].buf.id = stage2Buf;
  mulRes.outputs[0].que.id = ascir::ID_NONE;
  mulRes.outputs[0].que.depth = ascir::ID_NONE;
  mulRes.outputs[0].que.buf_num = ascir::ID_NONE;
  mulRes.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  mulRes.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto addRes = graph.Find("addRes");
  addRes.outputs[0].mem.tensor_id = tensorID++;
  addRes.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_BUFFER;
  addRes.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  addRes.outputs[0].mem.position = ascir::POSITION_VECOUT;
  addRes.outputs[0].buf.id = stage2Buf;
  addRes.outputs[0].que.id = ascir::ID_NONE;
  addRes.outputs[0].que.depth = ascir::ID_NONE;
  addRes.outputs[0].que.buf_num = ascir::ID_NONE;
  addRes.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  addRes.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto div = graph.Find("div");
  div.outputs[0].mem.tensor_id = tensorID++;
  div.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_BUFFER;
  div.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  div.outputs[0].mem.position = ascir::POSITION_VECOUT;
  div.outputs[0].buf.id = stage2Buf;
  div.outputs[0].que.id = ascir::ID_NONE;
  div.outputs[0].que.depth = ascir::ID_NONE;
  div.outputs[0].que.buf_num = ascir::ID_NONE;
  div.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  div.outputs[0].opt.merge_scope = ascir::ID_NONE;

  auto castBmm2Res = graph.Find("castBmm2Res");
  castBmm2Res.outputs[0].mem.tensor_id = tensorID++;
  castBmm2Res.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_BUFFER;
  castBmm2Res.outputs[0].mem.hardware = ascir::MEM_HARDWARE_UB;
  castBmm2Res.outputs[0].mem.position = ascir::POSITION_VECOUT;
  castBmm2Res.outputs[0].buf.id = stage2Buf;
  castBmm2Res.outputs[0].que.id = ascir::ID_NONE;
  castBmm2Res.outputs[0].que.depth = ascir::ID_NONE;
  castBmm2Res.outputs[0].que.buf_num = ascir::ID_NONE;
  castBmm2Res.outputs[0].opt.ref_tensor = ascir::ID_NONE;
  castBmm2Res.outputs[0].opt.merge_scope = castBmm2Res.outputs[0].mem.tensor_id;

  auto store = graph.Find("store");
  store.outputs[0].mem.tensor_id = tensorID++;
  store.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_GLOBAL;
  store.outputs[0].mem.hardware = ascir::MEM_HARDWARE_GM;
  store.outputs[0].mem.position = ascir::POSITION_GM;
  store.outputs[0].opt.ref_tensor = 0;
  store.outputs[0].opt.merge_scope = 0;

  auto storeSoftmaxMax = graph.Find("storeSoftmaxMax");
  storeSoftmaxMax.outputs[0].mem.tensor_id = tensorID++;
  storeSoftmaxMax.outputs[0].mem.alloc_type = ascir::ALLOC_TYPE_GLOBAL;
  storeSoftmaxMax.outputs[0].mem.hardware = ascir::MEM_HARDWARE_GM;
  storeSoftmaxMax.outputs[0].mem.position = ascir::POSITION_GM;
  storeSoftmaxMax.outputs[0].opt.ref_tensor = 0;
  storeSoftmaxMax.outputs[0].opt.merge_scope = 0;
}

TEST_F(TestGenModelInfo, case0)
{
  std::vector<ascir::Graph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;

  ascir::Graph graph("graph");
  FaBeforeAutoFuse(graph);
  FaAfterScheduler(graph);
  FaAfterQueBufAlloc(graph);

  graphs.emplace_back(graph);
  att::GeneralModelInfo(graphs, model_info_list);
  att::MakeJson(model_info_list, json_info);
  std::cout << json_info << std::endl;

  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.gen_extra_infos = true;
  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode(model_info_list, config), SUCCESS);

  auto ret = std::system("cp ../test/st/testcase/tiling_func_main_fa.cpp ./ -f");
  ret = std::system("cp -r ../test/st/testcase/stub/tiling ./ -f");
  ret = std::system("cp -r ../test/st/testcase/stub/register ./ -f");
  EXPECT_EQ(ret, 0);

  ret = std::system("g++ tiling_func_main_fa.cpp tiling_func.cpp -I ./ -o tiling_func_main_fa");
  EXPECT_EQ(ret, 0);

  ret = std::system("./tiling_func_main_fa");
}

TEST_F(TestGenModelInfo, case1)
{
  std::vector<ascir::Graph> graphs;

  ascir::Graph graph("graph");
  FaBeforeAutoFuse(graph);
  FaAfterScheduler(graph);
  FaAfterQueBufAlloc(graph);
  GetApiTilingInfo(graph, "TilingData");
  for (auto node_tiling : ApiTilingMgr::Instance().GetApiTilingFunc(0u)) {
    std::cout  << node_tiling.first << " " << node_tiling.second << std::endl;
  }
  for (auto node_tiling : ApiTilingMgr::Instance().GetApiTilingDataType(0u)) {
    std::cout  << node_tiling.first << " " << node_tiling.second.first << " " << node_tiling.second.second << std::endl;
  }
}

TEST_F(TestGenModelInfo, case2_axes_tiling_data_gen)
{
  std::vector<ascir::Graph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ascir::Graph graph("graph");
  FaBeforeAutoFuse(graph);
  FaAfterSchedulerSplitBlockFirst(graph);
  FaAfterQueBufAlloc(graph);

  graphs.emplace_back(graph);
  att::GeneralModelInfo(graphs, model_info_list);
  att::MakeJson(model_info_list, json_info);
  std::cout << json_info << std::endl;

  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.gen_extra_infos = true;
  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode(model_info_list, config), SUCCESS);
  auto ret = std::system("cp ../test/st/testcase/tiling_func_main_fa.cpp ./ -f");
  EXPECT_EQ(ret, 0);
  ret = std::system("g++ tiling_func_main_fa.cpp tiling_func.cpp -I ./ -o tiling_func_main_fa");
  EXPECT_EQ(ret, 0);
  ret = std::system("./tiling_func_main_fa");
}

TEST_F(TestGenModelInfo, test_sketch_gen)
{
  std::vector<ascir::Graph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ascir::Graph graph("graph");
  FaBeforeAutoFuse(graph);
  FaAfterScheduler(graph);
  FaAfterQueBufAlloc(graph);

  graphs.emplace_back(graph);
  std::map<std::string, std::string> options;
  options[kDumpDebugInfo] = "./";
  EXPECT_EQ(att::GeneralModelInfo(graphs, model_info_list, options), SUCCESS);
}
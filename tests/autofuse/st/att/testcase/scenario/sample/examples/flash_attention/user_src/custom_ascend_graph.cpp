/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "custom_ascend_graph.h"
#include "graph/ascendc_ir/ascendc_ir_core/ascendc_ir.h"
#include "ascir_ops.h"
using namespace ge::ascir_op;

namespace {
template <typename NodeT>
void InitNode(NodeT &node, int32_t &exec_order, std::initializer_list<int64_t> axis, ge::DataType dtype,
              std::initializer_list<ge::Expression> repeats, std::initializer_list<ge::Expression> strides) {
  node.attr.sched.exec_order = exec_order++;
  node.attr.sched.axis = axis;
  node.y.dtype = dtype;
  *node.y.axis = axis;
  *node.y.repeats = repeats;
  *node.y.strides = strides;
}

void BuildQueryKeyBmm1(ge::AscGraph &graph, int32_t &exec_order, std::initializer_list<int64_t> bmm1ResAxis,
                       std::initializer_list<ge::Expression> bmm1ResRepeat,
                       std::initializer_list<ge::Expression> bmm1ResStride, const ge::Expression &B,
                       const ge::Expression &N, const ge::Expression &G, const ge::Expression &S1,
                       const ge::Expression &S2, const ge::Expression &D, const ge::Expression &ONE,
                       const ge::Expression &ZERO) {
  Data query("query", graph);
  query.format = ge::FORMAT_ND;
  query.attr.sched.exec_order = exec_order++;
  query.attr.sched.axis = bmm1ResAxis;
  query.y.dtype = ge::DT_FLOAT16;
  *query.y.axis = bmm1ResAxis;
  *query.y.repeats = {B, N, G, S1, ONE, D, ONE};
  *query.y.strides = {N*G*S1*D, G*S1*D, S1*D, D, ZERO, ONE, ZERO};
  query.index = 0;
  query.axis_continuous_map = {{0, 1}, {2}, {3}, {4}, {INT64_MAX}, {5}, {INT64_MAX}};

  Data key("key", graph);
  key.format = ge::FORMAT_ND;
  key.attr.sched.exec_order = exec_order++;
  key.attr.sched.axis = bmm1ResAxis;
  key.y.dtype = ge::DT_FLOAT16;
  *key.y.axis = bmm1ResAxis;
  *key.y.repeats = {B, N, G, ONE, S2, D, ONE};
  *key.y.strides = {N*S1*D, S2*D, S2*D, ZERO, D, ONE, ZERO};
  key.index = 1;
  key.axis_continuous_map = {{0, 1}, {2}, {3}, {INT64_MAX}, {4}, {5}, {INT64_MAX}};

  MatMul bmm1("bmm1");
  bmm1.x1 = query.y;
  bmm1.x2 = key.y;
  InitNode(bmm1, exec_order, bmm1ResAxis, ge::DT_FLOAT, bmm1ResRepeat, bmm1ResStride);
}

void BuildPseAndScaleNodes(ge::AscGraph &graph, int32_t &exec_order, std::initializer_list<int64_t> bmm1ResAxis,
                           std::initializer_list<ge::Expression> vec1ResRepeat,
                           std::initializer_list<ge::Expression> vec1ResStride) {
  Load load1("load1");
  load1.x = graph.FindNode("bmm1")->outputs[0];
  InitNode(load1, exec_order, bmm1ResAxis, ge::DT_FLOAT, vec1ResRepeat, vec1ResStride);

  Data pse("pse", graph);
  pse.format = ge::FORMAT_ND;
  pse.attr.sched.exec_order = exec_order++;
  pse.y.dtype = ge::DT_FLOAT16;
  *pse.y.axis = bmm1ResAxis;
  *pse.y.repeats = vec1ResRepeat;
  *pse.y.strides = vec1ResStride;

  Load loadPse("loadPse");
  loadPse.x = pse.y;
  InitNode(loadPse, exec_order, bmm1ResAxis, ge::DT_FLOAT16, vec1ResRepeat, vec1ResStride);

  Cast castPse("castPse");
  castPse.x = loadPse.y;
  InitNode(castPse, exec_order, bmm1ResAxis, ge::DT_FLOAT, vec1ResRepeat, vec1ResStride);

  ge::ascir_op::Add add1("add1");
  add1.x1 = load1.y;
  add1.x2 = castPse.y;
  InitNode(add1, exec_order, bmm1ResAxis, ge::DT_FLOAT, vec1ResRepeat, vec1ResStride);

  Data scaleValue("scaleValue", graph);
  scaleValue.format = ge::FORMAT_ND;
  scaleValue.attr.sched.exec_order = exec_order++;
  scaleValue.y.dtype = ge::DT_FLOAT;

  ge::ascir_op::Muls mul1("mul1");
  mul1.x1 = add1.y;
  mul1.x2 = scaleValue.y;
  InitNode(mul1, exec_order, bmm1ResAxis, ge::DT_FLOAT, vec1ResRepeat, vec1ResStride);
}

void BuildAttnAndSoftmaxNodes(ge::AscGraph &graph, int32_t &exec_order, std::initializer_list<int64_t> bmm1ResAxis,
                              std::initializer_list<ge::Expression> vec1ResRepeat,
                              std::initializer_list<ge::Expression> vec1ResStride,
                              std::initializer_list<ge::Expression> reduceResRepeat,
                              std::initializer_list<ge::Expression> reduceResStride,
                              const ge::Expression &B, const ge::Expression &N, const ge::Expression &G,
                              const ge::Expression &S1, const ge::Expression &S2, const ge::Expression &D,
                              const ge::Expression &BL, const ge::Expression &ONE, const ge::Expression &ZERO) {
  Data attenMask("attenMask", graph);
  attenMask.format = ge::FORMAT_ND;
  attenMask.attr.sched.exec_order = exec_order++;
  attenMask.y.dtype = ge::DT_UINT8;
  *attenMask.y.axis = bmm1ResAxis;
  *attenMask.y.repeats = {B, ONE, ONE, S1, S2, ONE, ONE};
  *attenMask.y.strides = {S1*S2, S1*S2, S1*S2, S2, ONE, ZERO, ZERO};

  Load loadAttenMask("loadAttenMask");
  loadAttenMask.x = attenMask.y;
  InitNode(loadAttenMask, exec_order, bmm1ResAxis, ge::DT_UINT8,
           {B, ONE, ONE, S1, S2, ONE, ONE}, {S1*S2, S1*S2, S1*S2, S2, ONE, ZERO, ZERO});

  Select select("select");
  select.x1 = graph.FindNode("mul1")->outputs[0];
  select.x2 = loadAttenMask.y;
  InitNode(select, exec_order, bmm1ResAxis, ge::DT_FLOAT, vec1ResRepeat, vec1ResStride);

  TbufData softmaxExp("softmaxExp", graph);
  InitNode(softmaxExp, exec_order, bmm1ResAxis, ge::DT_FLOAT, reduceResRepeat, reduceResStride);

  TbufData softmaxApiTmpBuf("softmaxApiTmpBuf", graph);
  InitNode(softmaxApiTmpBuf, exec_order, bmm1ResAxis, ge::DT_FLOAT,
           {ONE, ONE, ONE, S1, S2, ONE, ONE}, {ZERO, ZERO, ZERO, S2, ONE, ZERO, ZERO});

  FlashSoftmax flashSoftmax("flashSoftmax");
  flashSoftmax.x1 = select.y;
  flashSoftmax.x2 = softmaxExp.y;
  flashSoftmax.x3 = softmaxApiTmpBuf.y;
  flashSoftmax.attr.sched.exec_order = exec_order++;
  flashSoftmax.attr.sched.axis = bmm1ResAxis;
  flashSoftmax.y1.dtype = ge::DT_FLOAT;
  *flashSoftmax.y1.axis = bmm1ResAxis;
  *flashSoftmax.y1.repeats = vec1ResRepeat;
  *flashSoftmax.y1.strides = vec1ResStride;
  flashSoftmax.y2.dtype = ge::DT_FLOAT;
  *flashSoftmax.y2.axis = bmm1ResAxis;
  *flashSoftmax.y2.repeats = {B, N, G, S1, S2, ONE, BL};
  *flashSoftmax.y2.strides = {N*G*S1*BL, G*S1*BL, S1*BL, BL, ZERO, ZERO, ONE};
  flashSoftmax.y3.dtype = ge::DT_FLOAT;
  *flashSoftmax.y3.axis = bmm1ResAxis;
  *flashSoftmax.y3.repeats = {B, N, G, S1, S2, ONE, BL};
  *flashSoftmax.y3.strides = {N*G*S1*BL, G*S1*BL, S1*BL, BL, ZERO, ZERO, ONE};

  Store storeSoftmaxMax("storeSoftmaxMax");
  storeSoftmaxMax.x = flashSoftmax.y3;
  InitNode(storeSoftmaxMax, exec_order, bmm1ResAxis, ge::DT_FLOAT,
           {B, N, G, S1, S2, ONE, BL}, {N*G*S1*BL, G*S1*BL, S1*BL, BL, ZERO, ZERO, ONE});

  Output softmaxMax("softmaxMax");
  softmaxMax.x = storeSoftmaxMax.y;
  softmaxMax.attr.sched.exec_order = exec_order++;
}

void BuildDropoutNodes(ge::AscGraph &graph, int32_t &exec_order, std::initializer_list<int64_t> bmm1ResAxis,
                       std::initializer_list<ge::Expression> vec1ResRepeat,
                       std::initializer_list<ge::Expression> vec1ResStride) {
  Data dropMask("dropMask", graph);
  dropMask.format = ge::FORMAT_ND;
  dropMask.attr.sched.exec_order = exec_order++;
  dropMask.y.dtype = ge::DT_UINT8;
  *dropMask.y.axis = bmm1ResAxis;
  *dropMask.y.repeats = vec1ResRepeat;
  *dropMask.y.strides = vec1ResStride;

  Load loadDropMask("loadDropMask");
  loadDropMask.x = dropMask.y;
  InitNode(loadDropMask, exec_order, bmm1ResAxis, ge::DT_UINT8, vec1ResRepeat, vec1ResStride);

  Dropout dropout("dropout");
  dropout.x1 = graph.FindNode("flashSoftmax")->outputs[0];
  dropout.x2 = loadDropMask.y;
  InitNode(dropout, exec_order, bmm1ResAxis, ge::DT_FLOAT, vec1ResRepeat, vec1ResStride);

  Cast castVec1Res("castVec1Res");
  castVec1Res.x = dropout.y;
  InitNode(castVec1Res, exec_order, bmm1ResAxis, ge::DT_FLOAT16, vec1ResRepeat, vec1ResStride);

  Store storeVec1Res("storeVec1Res");
  storeVec1Res.x = castVec1Res.y;
  InitNode(storeVec1Res, exec_order, bmm1ResAxis, ge::DT_FLOAT16, vec1ResRepeat, vec1ResStride);
}

AscOpOutput CreateBmm2ValueNode(ge::AscGraph &graph, int32_t &exec_order,
                                std::initializer_list<int64_t> bmm2ResAxis,
                                const ge::Expression &B, const ge::Expression &N, const ge::Expression &G,
                                const ge::Expression &S1, const ge::Expression &S2, const ge::Expression &D,
                                const ge::Expression &ONE, const ge::Expression &ZERO) {
  Data value("value", graph);
  value.format = ge::FORMAT_ND;
  value.attr.sched.exec_order = exec_order++;
  value.attr.sched.axis = bmm2ResAxis;
  value.y.dtype = ge::DT_FLOAT16;
  *value.y.axis = bmm2ResAxis;
  *value.y.repeats = {B, N, G, ONE, S2, D, ONE};
  *value.y.strides = {N*S2*D, S2*D, S2*D, ZERO, D, ONE, ZERO};

  MatMul bmm2("bmm2");
  bmm2.x1 = graph.FindNode("storeVec1Res")->outputs[0];
  bmm2.x2 = value.y;
  bmm2.attr.sched.exec_order = exec_order++;
  bmm2.attr.sched.axis = bmm2ResAxis;
  bmm2.y.dtype = ge::DT_FLOAT;
  *bmm2.y.axis = bmm2ResAxis;
  *bmm2.y.repeats = {B, N, G, S1, ONE, D, ONE};
  *bmm2.y.strides = {N*G*S1*D, G*S1*D, S1*D, D, ZERO, ONE, ZERO};
  return bmm2.y;
}

void BuildVec2Nodes(ge::AscGraph &graph, int32_t &exec_order, std::initializer_list<int64_t> bmm2ResAxis,
                    std::initializer_list<ge::Expression> vec2ResRepeat,
                    std::initializer_list<ge::Expression> vec2ResStride, const ge::Expression &B,
                    const ge::Expression &N, const ge::Expression &G, const ge::Expression &S1,
                    const ge::Expression &S2, const ge::Expression &D, const ge::Expression &ONE,
                    const ge::Expression &ZERO) {
  auto bmm2_out = CreateBmm2ValueNode(graph, exec_order, bmm2ResAxis, B, N, G, S1, S2, D, ONE, ZERO);
  Load load2("load2");
  load2.x = bmm2_out;
  InitNode(load2, exec_order, bmm2ResAxis, ge::DT_FLOAT, vec2ResRepeat, vec2ResStride);

  Workspace addResOut("addResOut", graph);
  addResOut.attr.sched.exec_order = exec_order++;
  addResOut.attr.sched.axis = bmm2ResAxis;
  addResOut.y.dtype = ge::DT_FLOAT;
  *addResOut.y.axis = bmm2ResAxis;
  *addResOut.y.repeats = vec2ResRepeat;
  *addResOut.y.strides = vec2ResStride;

  Load loadAddResOut("loadAddResOut");
  loadAddResOut.x = addResOut.y;
  InitNode(loadAddResOut, exec_order, bmm2ResAxis, ge::DT_FLOAT, vec2ResRepeat, vec2ResStride);

  ge::ascir_op::Mul mulRes("mulRes");
  mulRes.x1 = loadAddResOut.y;
  mulRes.x2 = graph.FindNode("softmaxExp")->outputs[0];
  InitNode(mulRes, exec_order, bmm2ResAxis, ge::DT_FLOAT, vec2ResRepeat, vec2ResStride);

  ge::ascir_op::Add addRes("addRes");
  addRes.x1 = load2.y;
  addRes.x2 = mulRes.y;
  InitNode(addRes, exec_order, bmm2ResAxis, ge::DT_FLOAT, vec2ResRepeat, vec2ResStride);

  ge::ascir_op::Div div("div");
  div.x1 = addRes.y;
  div.x2 = graph.FindNode("flashSoftmax")->outputs[2];
  InitNode(div, exec_order, bmm2ResAxis, ge::DT_FLOAT, vec2ResRepeat, vec2ResStride);

  Cast castBmm2Res("castBmm2Res");
  castBmm2Res.x = div.y;
  InitNode(castBmm2Res, exec_order, bmm2ResAxis, ge::DT_FLOAT16, vec2ResRepeat, vec2ResStride);

  Store store("store");
  store.x = castBmm2Res.y;
  InitNode(store, exec_order, bmm2ResAxis, ge::DT_FLOAT16, vec2ResRepeat, vec2ResStride);

  Output buf("buf");
  buf.x = store.y;
  buf.attr.sched.exec_order = exec_order++;
  buf.y.dtype = ge::DT_FLOAT16;
  *buf.y.axis = bmm2ResAxis;
  *buf.y.repeats = vec2ResRepeat;
  *buf.y.strides = vec2ResStride;
}

// ============== AddScheInfoToGraph helpers ==============

void ApplyScheTransform(ge::AscGraph &graph, const char *name, int64_t s1T, int64_t s1t, int64_t mcAxis,
                        int64_t mcAxisB, int64_t mcAxisb, int64_t s2T, int64_t s2t, int64_t loopAxis,
                        const std::vector<int64_t> &reorderAxis, const std::vector<int64_t> &vecAxis,
                        int64_t s1tT = 0, int64_t s1tt = 0, bool doSplitS1t = false) {
  auto node = graph.FindNode(name);
  graph.ApplySplit(node, s1T, s1t);
  graph.ApplyMerge(node, mcAxis);
  graph.ApplySplit(node, mcAxisB, mcAxisb);
  graph.ApplySplit(node, s2T, s2t);
  if (doSplitS1t) {
    graph.ApplySplit(node, s1tT, s1tt);
  }
  graph.ApplyReorder(node, reorderAxis);
  node->attr.sched.loop_axis = loopAxis;
  node->outputs[0].vectorized_axis = vecAxis;
}

struct ScheAxes {
  ge::Axis s1T, s1t, mcAxis, mcAxisB, mcAxisb, s2T, s2t, s1tT, s1tt;
  int64_t b, n, g, s1, s2, d, bl;
};

ScheAxes CreateScheAxes(ge::AscGraph &graph) {
  ScheAxes ax;
  ax.b = graph.GetAllAxis()[0]->id;
  ax.n = graph.GetAllAxis()[1]->id;
  ax.g = graph.GetAllAxis()[2]->id;
  ax.s1 = graph.GetAllAxis()[3]->id;
  ax.s2 = graph.GetAllAxis()[4]->id;
  ax.d = graph.GetAllAxis()[5]->id;
  ax.bl = graph.GetAllAxis()[6]->id;
  auto split = graph.TileSplit(ax.s1);
  ax.s1T = *(std::get<0>(split));
  ax.s1t = *(std::get<1>(split));
  graph.FindAxis(ax.s1t.id)->align = ge::Symbol(128);
  ax.mcAxis = *graph.MergeAxis({ax.b, ax.n, ax.g, ax.s1T.id});
  split = graph.BlockSplit(ax.mcAxis.id);
  ax.mcAxisB = *(std::get<0>(split));
  ax.mcAxisb = *(std::get<1>(split));
  split = graph.TileSplit(ax.s2);
  ax.s2T = *(std::get<0>(split));
  ax.s2t = *(std::get<1>(split));
  graph.FindAxis(ax.s2t.id)->align = ge::Symbol(256);
  split = graph.TileSplit(ax.s1t.id);
  ax.s1tT = *(std::get<0>(split));
  ax.s1tt = *(std::get<1>(split));
  graph.FindAxis(ax.s1tt.id)->align = ge::Symbol(8);
  graph.FindAxis(ax.s2t.id)->allow_unaligned_tail = false;
  return ax;
}

struct BuffIds {
  int32_t tensor_id, que_id, buf_id;
  int32_t mm_res1_que, stage1_que, pse_t_buf, common_t_buf;
  int32_t mask_tbuf_ping, mask_tbuf_pong, softmax_max_buf;
  int32_t softmax_sum_queue, softmax_exp_queue, stage2_buf;
  int32_t stage1_res_queue, mm2_res_queue, vec2_res_queue;
};

BuffIds CreateBuffIds() {
  BuffIds id{0, 0, 0};
  id.mm_res1_que = id.que_id++;
  id.stage1_que = id.que_id++;
  id.pse_t_buf = id.buf_id++;
  id.common_t_buf = id.buf_id++;
  id.mask_tbuf_ping = id.buf_id++;
  id.mask_tbuf_pong = id.buf_id++;
  id.softmax_max_buf = id.buf_id++;
  id.softmax_sum_queue = id.que_id++;
  id.softmax_exp_queue = id.que_id++;
  id.stage2_buf = id.buf_id++;
  id.stage1_res_queue = id.que_id++;
  id.mm2_res_queue = id.que_id++;
  id.vec2_res_queue = id.que_id++;
  return id;
}

void ApplyScheForBmmNodes(ge::AscGraph &graph, const char *name, int64_t s1T, int64_t s1t, int64_t mcAxis,
                          int64_t mcAxisB, int64_t mcAxisb, int64_t s2T, int64_t s2t,
                          const std::vector<int64_t> &bmmReorderAxis,
                          const std::vector<int64_t> &vecAxis) {
  auto node = graph.FindNode(name);
  graph.ApplySplit(node, s1T, s1t);
  graph.ApplyMerge(node, mcAxis);
  graph.ApplySplit(node, mcAxisB, mcAxisb);
  graph.ApplySplit(node, s2T, s2t);
  graph.ApplyReorder(node, bmmReorderAxis);
  node->attr.sched.loop_axis = s2T;
  node->outputs[0].vectorized_axis = vecAxis;
}

void ApplyVec1SpecialSche(ge::AscGraph &graph, const char *name, int64_t s1T, int64_t s1t, int64_t mcAxis,
                          int64_t mcAxisB, int64_t mcAxisb, int64_t s2T, int64_t s2t, int64_t s1tT, int64_t s1tt,
                          const std::vector<int64_t> &reorderAxis, int64_t loopAxis,
                          const std::vector<int64_t> &vecAxis) {
  auto node = graph.FindNode(name);
  graph.ApplySplit(node, s1T, s1t);
  graph.ApplyMerge(node, mcAxis);
  graph.ApplySplit(node, mcAxisB, mcAxisb);
  graph.ApplySplit(node, s2T, s2t);
  graph.ApplySplit(node, s1tT, s1tt);
  graph.ApplyReorder(node, reorderAxis);
  node->attr.sched.loop_axis = loopAxis;
  node->outputs[0].vectorized_axis = vecAxis;
}

void ApplyVec2SpecialSche(ge::AscGraph &graph, const char *name, int64_t s1T, int64_t s1t, int64_t mcAxis,
                          int64_t mcAxisB, int64_t mcAxisb, int64_t s2T, int64_t s2t, int64_t s1tT, int64_t s1tt,
                          const std::vector<int64_t> &reorderAxis, int64_t loopAxis,
                          const std::vector<int64_t> &vecAxis) {
  auto node = graph.FindNode(name);
  graph.ApplySplit(node, s1T, s1t);
  graph.ApplyMerge(node, mcAxis);
  graph.ApplySplit(node, mcAxisB, mcAxisb);
  graph.ApplySplit(node, s2T, s2t);
  graph.ApplySplit(node, s1tT, s1tt);
  graph.ApplyReorder(node, reorderAxis);
  node->attr.sched.loop_axis = loopAxis;
  node->outputs[0].vectorized_axis = vecAxis;
}

void SetupVec1ScheInfo(ge::AscGraph &graph, int64_t s1T, int64_t s1t, int64_t mcAxis, int64_t mcAxisB,
                       int64_t mcAxisb, int64_t s2T, int64_t s2t, int64_t s1tT, int64_t s1tt,
                       const std::vector<int64_t> &vecReorderAxis,
                       const std::vector<int64_t> &vec1VectorizedAxis) {
  const char *vec1Nodes[] = {"load1",    "loadPse", "castPse",   "add1",    "mul1", "loadAttenMask",
                             "select",   "softmaxExp",          "softmaxApiTmpBuf",  "loadDropMask",
                             "dropout",  "castVec1Res"};
  for (auto name : vec1Nodes) {
    ApplyScheTransform(graph, name, s1T, s1t, mcAxis, mcAxisB, mcAxisb, s2T, s2t, s1tT, vecReorderAxis,
                       vec1VectorizedAxis, s1tT, s1tt, true);
  }
}

void SetupVec2ScheInfo(ge::AscGraph &graph, int64_t s1T, int64_t s1t, int64_t mcAxis, int64_t mcAxisB,
                       int64_t mcAxisb, int64_t s2T, int64_t s2t, int64_t s1Vec2tT, int64_t s1Vec2tt,
                       const std::vector<int64_t> &vec2ReorderedAxis,
                       const std::vector<int64_t> &vec2VectorizedAxis) {
  const char *vec2Nodes[] = {"load2", "addResOut", "loadAddResOut", "mulRes", "addRes", "div", "castBmm2Res"};
  for (auto name : vec2Nodes) {
    ApplyScheTransform(graph, name, s1T, s1t, mcAxis, mcAxisB, mcAxisb, s2T, s2t, s1Vec2tT, vec2ReorderedAxis,
                       vec2VectorizedAxis, s1Vec2tT, s1Vec2tt, true);
  }
}

// ============== AddBuffInfoToGraph helpers ==============

void SetGmNode(ge::AscGraph &graph, const char *name) {
  auto node = graph.FindNode(name);
  node->outputs[0].attr.mem.hardware = ge::MemHardware::MEM_HARDWARE_GM;
  node->outputs[0].attr.mem.position = ge::Position::POSITION_GM;
}

void SetQueueNode(ge::AscGraph &graph, const char *name, int32_t &tensor_id, int32_t que_id,
                  ge::MemHardware hardware, ge::Position position) {
  auto node = graph.FindNode(name);
  node->outputs[0].attr.mem.tensor_id = tensor_id++;
  node->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  node->outputs[0].attr.mem.hardware = hardware;
  node->outputs[0].attr.mem.position = position;
  node->outputs[0].attr.mem.reuse_id = ge::kIdNone;
  node->outputs[0].attr.buf.id = ge::kIdNone;
  node->outputs[0].attr.que.id = que_id;
  node->outputs[0].attr.que.depth = 2;
  node->outputs[0].attr.que.buf_num = 2;
  node->outputs[0].attr.opt.ref_tensor = ge::kIdNone;
}

void SetBufNode(ge::AscGraph &graph, const char *name, int32_t &tensor_id, int32_t buf_id,
                ge::Position position) {
  auto node = graph.FindNode(name);
  node->outputs[0].attr.mem.tensor_id = tensor_id++;
  node->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeBuffer;
  node->outputs[0].attr.mem.hardware = ge::MemHardware::kMemHardwareUB;
  node->outputs[0].attr.mem.position = position;
  node->outputs[0].attr.mem.reuse_id = ge::kIdNone;
  node->outputs[0].attr.buf.id = buf_id;
  node->outputs[0].attr.que.id = ge::kIdNone;
  node->outputs[0].attr.que.depth = ge::kIdNone;
  node->outputs[0].attr.que.buf_num = ge::kIdNone;
  node->outputs[0].attr.opt.ref_tensor = ge::kIdNone;
}

void SetOutputQueue(ge::AscGraph &graph, const char *name, int32_t &tensor_id, int32_t que_id,
                    int32_t out_idx, ge::MemHardware hardware, ge::Position position) {
  auto node = graph.FindNode(name);
  node->outputs[out_idx].attr.mem.tensor_id = tensor_id++;
  node->outputs[out_idx].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  node->outputs[out_idx].attr.mem.hardware = hardware;
  node->outputs[out_idx].attr.mem.position = position;
  node->outputs[out_idx].attr.mem.reuse_id = ge::kIdNone;
  node->outputs[out_idx].attr.buf.id = ge::kIdNone;
  node->outputs[out_idx].attr.que.id = que_id;
  node->outputs[out_idx].attr.que.depth = 2;
  node->outputs[out_idx].attr.que.buf_num = 2;
  node->outputs[out_idx].attr.opt.ref_tensor = ge::kIdNone;
}

void SetOutputBuf(ge::AscGraph &graph, const char *name, int32_t &tensor_id, int32_t out_idx, int32_t buf_id,
                  ge::Position position) {
  auto node = graph.FindNode(name);
  node->outputs[out_idx].attr.mem.tensor_id = tensor_id++;
  node->outputs[out_idx].attr.mem.alloc_type = ge::AllocType::kAllocTypeBuffer;
  node->outputs[out_idx].attr.mem.hardware = ge::MemHardware::kMemHardwareUB;
  node->outputs[out_idx].attr.mem.position = position;
  node->outputs[out_idx].attr.mem.reuse_id = ge::kIdNone;
  node->outputs[out_idx].attr.buf.id = buf_id;
  node->outputs[out_idx].attr.que.id = ge::kIdNone;
  node->outputs[out_idx].attr.que.depth = ge::kIdNone;
  node->outputs[out_idx].attr.que.buf_num = ge::kIdNone;
  node->outputs[out_idx].attr.opt.ref_tensor = ge::kIdNone;
}

void SetGlobalStoreNode(ge::AscGraph &graph, const char *name, int32_t &tensor_id) {
  auto node = graph.FindNode(name);
  node->outputs[0].attr.mem.tensor_id = tensor_id++;
  node->outputs[0].attr.mem.alloc_type = ge::AllocType::ALLOC_TYPE_GLOBAL;
  node->outputs[0].attr.mem.hardware = ge::MemHardware::MEM_HARDWARE_GM;
  node->outputs[0].attr.mem.position = ge::Position::POSITION_GM;
  node->outputs[0].attr.mem.reuse_id = 0;
  node->outputs[0].attr.opt.ref_tensor = 0;
}
}  // namespace

void BuildOriginGraph(ge::AscGraph &graph) {
  auto ONE = ge::sym::kSymbolOne;
  auto ZERO = ge::sym::kSymbolZero;
  auto B = ge::Symbol("B");
  auto N = ge::Symbol("N");
  auto G = ge::Symbol("G");
  auto S1 = ge::Symbol("S1");
  auto S2 = ge::Symbol("S2");
  auto D = ge::Symbol("D");
  auto BL = ge::Symbol(8, "BL");

  auto b = graph.CreateAxis("b", B, 1, 100000);
  auto n = graph.CreateAxis("n", N, 1, 100000);
  auto g = graph.CreateAxis("g", G, 1, 100000);
  auto s1 = graph.CreateAxis("s1", S1, 1, 100000);
  auto s2 = graph.CreateAxis("s2", S2, 1, 100000);
  auto d = graph.CreateAxis("d", D, 1, 100000);
  auto bl = graph.CreateAxis("l", BL, 1, 100000);
  graph.CreateOptionalAtt("head_num", 1, 1, 10);

  auto bmm1ResAxis = {b.id, n.id, g.id, s1.id, s2.id, d.id, bl.id};
  std::initializer_list<ge::Expression> bmm1ResRepeat = {B, N, G, S1, S2, ONE, ONE};
  std::initializer_list<ge::Expression> bmm1ResStride = {N*G*S1*S2, G*S1*S2, S1*S2, S2, ONE, ZERO, ZERO};
  std::initializer_list<ge::Expression> vec1ResRepeat = {B, N, G, S1, S2, ONE, ONE};
  std::initializer_list<ge::Expression> vec1ResStride = {N*G*S1*S2, G*S1*S2, S1*S2, S2, ONE, ZERO, ZERO};
  auto bmm2ResAxis = {b.id, n.id, g.id, s1.id, s2.id, d.id, bl.id};
  std::initializer_list<ge::Expression> vec2ResRepeat = {B, N, G, S1, ONE, D, ONE};
  std::initializer_list<ge::Expression> vec2ResStride = {N*G*S1*D, G*S1*D, S1*D, D, ZERO, ONE, ZERO};
  std::initializer_list<ge::Expression> reduceResRepeat = {ONE, ONE, ONE, S1, ONE, ONE, BL};
  std::initializer_list<ge::Expression> reduceResStride = {ZERO, ZERO, ZERO, BL, ZERO, ZERO, ONE};

  int32_t exec_order = 0;
  BuildQueryKeyBmm1(graph, exec_order, bmm1ResAxis, bmm1ResRepeat, bmm1ResStride, B, N, G, S1, S2, D, ONE, ZERO);
  BuildPseAndScaleNodes(graph, exec_order, bmm1ResAxis, vec1ResRepeat, vec1ResStride);
  BuildAttnAndSoftmaxNodes(graph, exec_order, bmm1ResAxis, vec1ResRepeat, vec1ResStride, reduceResRepeat,
                           reduceResStride, B, N, G, S1, S2, D, BL, ONE, ZERO);
  BuildDropoutNodes(graph, exec_order, bmm1ResAxis, vec1ResRepeat, vec1ResStride);
  BuildVec2Nodes(graph, exec_order, bmm2ResAxis, vec2ResRepeat, vec2ResStride, B, N, G, S1, S2, D, ONE, ZERO);
}

void AddScheInfoToGraph(ge::AscGraph &graph) {
  auto ax = CreateScheAxes(graph);
  auto bmmR = std::vector<int64_t>{ax.mcAxisB.id, ax.mcAxisb.id, ax.s2T.id, ax.s1t.id, ax.s2t.id, ax.d, ax.bl};
  auto vec1R = std::vector<int64_t>{ax.mcAxisB.id, ax.mcAxisb.id, ax.s2T.id, ax.s1tT.id, ax.s1tt.id, ax.s2t.id, ax.d, ax.bl};
  std::vector<int64_t> bmmV{ax.s1t.id, ax.s2t.id, ax.d};
  std::vector<int64_t> vec1V{ax.s1tt.id, ax.s2t.id, ax.d};
  std::vector<int64_t> expV{ax.s1tT.id, ax.s1tt.id, ax.s2t.id, ax.d, ax.bl};

  ApplyScheForBmmNodes(graph, "query", ax.s1T.id, ax.s1t.id, ax.mcAxis.id, ax.mcAxisB.id, ax.mcAxisb.id, ax.s2T.id,
                       ax.s2t.id, {ax.mcAxisB.id, ax.mcAxisb.id, ax.s2T.id, ax.s1t.id, ax.s2t.id, ax.d, ax.bl}, bmmV);
  ApplyScheForBmmNodes(graph, "key", ax.s1T.id, ax.s1t.id, ax.mcAxis.id, ax.mcAxisB.id, ax.mcAxisb.id, ax.s2T.id,
                       ax.s2t.id, {ax.mcAxisB.id, ax.mcAxisb.id, ax.s2T.id, ax.s1t.id, ax.d, ax.s2t.id, ax.bl},
                       {ax.s1t.id, ax.d, ax.s2t.id});
  ApplyScheForBmmNodes(graph, "bmm1", ax.s1T.id, ax.s1t.id, ax.mcAxis.id, ax.mcAxisB.id, ax.mcAxisb.id, ax.s2T.id,
                       ax.s2t.id, bmmR, bmmV);
  SetupVec1ScheInfo(graph, ax.s1T.id, ax.s1t.id, ax.mcAxis.id, ax.mcAxisB.id, ax.mcAxisb.id, ax.s2T.id, ax.s2t.id,
                    ax.s1tT.id, ax.s1tt.id, vec1R, vec1V);
  ApplyVec1SpecialSche(graph, "flashSoftmax", ax.s1T.id, ax.s1t.id, ax.mcAxis.id, ax.mcAxisB.id, ax.mcAxisb.id,
                       ax.s2T.id, ax.s2t.id, ax.s1tT.id, ax.s1tt.id, vec1R, ax.s1tT.id, vec1V);
  auto fsNode = graph.FindNode("flashSoftmax");
  fsNode->outputs[1].vectorized_axis = expV;
  fsNode->outputs[2].vectorized_axis = expV;
  ApplyVec1SpecialSche(graph, "storeSoftmaxMax", ax.s1T.id, ax.s1t.id, ax.mcAxis.id, ax.mcAxisB.id, ax.mcAxisb.id,
                       ax.s2T.id, ax.s2t.id, ax.s1tT.id, ax.s1tt.id, vec1R, ax.s1tT.id, expV);
  ApplyVec1SpecialSche(graph, "storeVec1Res", ax.s1T.id, ax.s1t.id, ax.mcAxis.id, ax.mcAxisB.id, ax.mcAxisb.id,
                       ax.s2T.id, ax.s2t.id, ax.s1tT.id, ax.s1tt.id, vec1R, ax.s1tT.id,
                       {ax.s1tT.id, ax.s1tt.id, ax.s2t.id, ax.d});
  ApplyVec1SpecialSche(graph, "softmaxExp", ax.s1T.id, ax.s1t.id, ax.mcAxis.id, ax.mcAxisB.id, ax.mcAxisb.id,
                       ax.s2T.id, ax.s2t.id, ax.s1tT.id, ax.s1tt.id, vec1R, ax.s1tT.id, expV);
  ApplyScheForBmmNodes(graph, "value", ax.s1T.id, ax.s1t.id, ax.mcAxis.id, ax.mcAxisB.id, ax.mcAxisb.id, ax.s2T.id,
                       ax.s2t.id, bmmR, bmmV);
  ApplyScheForBmmNodes(graph, "bmm2", ax.s1T.id, ax.s1t.id, ax.mcAxis.id, ax.mcAxisB.id, ax.mcAxisb.id, ax.s2T.id,
                       ax.s2t.id, bmmR, bmmV);
  auto split = graph.TileSplit(ax.s1t.id, "s1tT2", "s1tt2");
  auto s1V2tT = *(std::get<0>(split));
  auto s1V2tt = *(std::get<1>(split));
  std::vector<int64_t> vec2V{s1V2tt.id, ax.d, ax.s2t.id};
  auto vec2R = std::vector<int64_t>{ax.mcAxisB.id, ax.mcAxisb.id, ax.s2T.id, s1V2tT.id, s1V2tt.id, ax.s2t.id, ax.d, ax.bl};
  SetupVec2ScheInfo(graph, ax.s1T.id, ax.s1t.id, ax.mcAxis.id, ax.mcAxisB.id, ax.mcAxisb.id, ax.s2T.id, ax.s2t.id,
                    s1V2tT.id, s1V2tt.id, vec2R, vec2V);
  ApplyVec2SpecialSche(graph, "store", ax.s1T.id, ax.s1t.id, ax.mcAxis.id, ax.mcAxisB.id, ax.mcAxisb.id, ax.s2T.id,
                       ax.s2t.id, s1V2tT.id, s1V2tt.id, vec2R, s1V2tT.id, vec2V);
}

void AddBuffInfoToGraph(ge::AscGraph &graph) {
  auto id = CreateBuffIds();
  SetGmNode(graph, "query");
  SetGmNode(graph, "key");
  SetGmNode(graph, "value");
  SetQueueNode(graph, "bmm1", id.tensor_id, id.mm_res1_que, ge::MemHardware::MEM_HARDWARE_GM, ge::Position::POSITION_GM);
  SetQueueNode(graph, "load1", id.tensor_id, id.stage1_que, ge::MemHardware::kMemHardwareUB, ge::Position::kPositionVecIn);
  SetBufNode(graph, "loadPse", id.tensor_id, id.pse_t_buf, ge::Position::kPositionVecIn);
  SetBufNode(graph, "castPse", id.tensor_id, id.common_t_buf, ge::Position::kPositionVecOut);
  SetQueueNode(graph, "add1", id.tensor_id, id.stage1_que, ge::MemHardware::kMemHardwareUB, ge::Position::kPositionVecOut);
  SetQueueNode(graph, "mul1", id.tensor_id, id.stage1_que, ge::MemHardware::kMemHardwareUB, ge::Position::kPositionVecOut);
  SetQueueNode(graph, "select", id.tensor_id, id.stage1_que, ge::MemHardware::kMemHardwareUB, ge::Position::kPositionVecOut);
  SetQueueNode(graph, "softmaxExp", id.tensor_id, id.softmax_exp_queue, ge::MemHardware::kMemHardwareUB,
               ge::Position::kPositionVecIn);
  SetBufNode(graph, "softmaxApiTmpBuf", id.tensor_id, id.common_t_buf, ge::Position::kPositionVecIn);
  SetOutputQueue(graph, "flashSoftmax", id.tensor_id, id.stage1_que, 0, ge::MemHardware::kMemHardwareUB,
                 ge::Position::kPositionVecOut);
  SetOutputBuf(graph, "flashSoftmax", id.tensor_id, 1, id.softmax_max_buf, ge::Position::kPositionVecOut);
  SetOutputQueue(graph, "flashSoftmax", id.tensor_id, id.softmax_sum_queue, 2, ge::MemHardware::kMemHardwareUB,
                 ge::Position::kPositionVecOut);
  SetBufNode(graph, "loadAttenMask", id.tensor_id, id.mask_tbuf_ping, ge::Position::kPositionVecIn);
  SetBufNode(graph, "loadDropMask", id.tensor_id, id.mask_tbuf_pong, ge::Position::kPositionVecIn);
  SetQueueNode(graph, "dropout", id.tensor_id, id.stage1_que, ge::MemHardware::kMemHardwareUB,
               ge::Position::kPositionVecOut);
  SetBufNode(graph, "castVec1Res", id.tensor_id, id.pse_t_buf, ge::Position::kPositionVecOut);
  SetQueueNode(graph, "storeVec1Res", id.tensor_id, id.stage1_res_queue, ge::MemHardware::MEM_HARDWARE_GM,
               ge::Position::POSITION_GM);
  SetQueueNode(graph, "bmm2", id.tensor_id, id.mm2_res_queue, ge::MemHardware::MEM_HARDWARE_GM, ge::Position::POSITION_GM);
  SetBufNode(graph, "load2", id.tensor_id, id.common_t_buf, ge::Position::kPositionVecIn);
  SetQueueNode(graph, "addResOut", id.tensor_id, id.vec2_res_queue, ge::MemHardware::MEM_HARDWARE_GM,
               ge::Position::POSITION_GM);
  SetBufNode(graph, "loadAddResOut", id.tensor_id, id.stage2_buf, ge::Position::kPositionVecIn);
  SetBufNode(graph, "mulRes", id.tensor_id, id.stage2_buf, ge::Position::kPositionVecOut);
  SetBufNode(graph, "addRes", id.tensor_id, id.stage2_buf, ge::Position::kPositionVecOut);
  SetBufNode(graph, "div", id.tensor_id, id.stage2_buf, ge::Position::kPositionVecOut);
  SetBufNode(graph, "castBmm2Res", id.tensor_id, id.stage2_buf, ge::Position::kPositionVecOut);
  auto cbNode = graph.FindNode("castBmm2Res");
  cbNode->outputs[0].attr.mem.reuse_id = cbNode->outputs[0].attr.mem.tensor_id;
  SetGlobalStoreNode(graph, "store", id.tensor_id);
  SetGlobalStoreNode(graph, "storeSoftmaxMax", id.tensor_id);
}

ge::Status GenerateAscGraphs(std::vector<ge::AscGraph> &graphs) {
  ge::AscGraph graph("graph");
  BuildOriginGraph(graph);
  AddScheInfoToGraph(graph);
  AddBuffInfoToGraph(graph);
  graph.SetTilingKey(0);
  graphs.emplace_back(graph);
  return ge::SUCCESS;
}

void GeneratorAttOptions(std::map<std::string, std::string> &options) {
  (void)options;
}

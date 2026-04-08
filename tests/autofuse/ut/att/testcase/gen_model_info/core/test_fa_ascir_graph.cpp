/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "test_fa_ascir_graph.h"
#include "base/base_types.h"

namespace att {
using namespace att;
using namespace ge::ascir_op;
namespace {
void InitDataNode(Data &node, int32_t &exec_order, std::initializer_list<int64_t> axis, ge::DataType dtype,
                  std::initializer_list<Expr> repeats, std::initializer_list<Expr> strides) {
  node.attr.sched.exec_order = exec_order++;
  node.attr.sched.axis = axis;
  node.y.dtype = dtype;
  *node.y.axis = axis;
  *node.y.repeats = repeats;
  *node.y.strides = strides;
}

void InitLoadNode(Load &node, int32_t &exec_order, std::initializer_list<int64_t> axis, ge::DataType dtype,
                  std::initializer_list<Expr> repeats, std::initializer_list<Expr> strides) {
  node.attr.sched.exec_order = exec_order++;
  node.attr.sched.axis = axis;
  node.y.dtype = dtype;
  *node.y.axis = axis;
  *node.y.repeats = repeats;
  *node.y.strides = strides;
}

void InitStoreNode(Store &node, int32_t &exec_order, std::initializer_list<int64_t> axis, ge::DataType dtype,
                   std::initializer_list<Expr> repeats, std::initializer_list<Expr> strides) {
  node.attr.sched.exec_order = exec_order++;
  node.attr.sched.axis = axis;
  node.y.dtype = dtype;
  *node.y.axis = axis;
  *node.y.repeats = repeats;
  *node.y.strides = strides;
}

void InitOutputNode(Output &node, int32_t &exec_order, std::initializer_list<int64_t> axis, ge::DataType dtype,
                    std::initializer_list<Expr> repeats, std::initializer_list<Expr> strides) {
  node.attr.sched.exec_order = exec_order++;
  node.y.dtype = dtype;
  *node.y.axis = axis;
  *node.y.repeats = repeats;
  *node.y.strides = strides;
}

void InitUnaryNode(auto &node, int32_t &exec_order, std::initializer_list<int64_t> axis, ge::DataType dtype,
                   std::initializer_list<Expr> repeats, std::initializer_list<Expr> strides) {
  node.attr.sched.exec_order = exec_order++;
  node.attr.sched.axis = axis;
  node.y.dtype = dtype;
  *node.y.axis = axis;
  *node.y.repeats = repeats;
  *node.y.strides = strides;
}

struct SchedAxis {
  int64_t s1T, s1t, mc, mcB, mcb, s2T, s2t, d, bl;
};

struct SchedConfig {
  std::initializer_list<int64_t> reorder;
  int64_t loop_axis;
  std::vector<int64_t> vec_axis;
};

void ApplyBmmSched(ge::AscGraph &g, const SchedAxis &a, const char *name, const SchedConfig &cfg) {
  auto node = g.FindNode(name);
  g.ApplySplit(node, a.s1T, a.s1t);
  g.ApplyMerge(node, a.mc);
  g.ApplySplit(node, a.mcB, a.mcb);
  g.ApplySplit(node, a.s2T, a.s2t);
  g.ApplyReorder(node, cfg.reorder);
  node->attr.sched.loop_axis = cfg.loop_axis;
  node->outputs[0].attr.vectorized_axis = cfg.vec_axis;
}

void ApplyVecSched(ge::AscGraph &g, const SchedAxis &a, int64_t s1tT, int64_t s1tt,
                   const char *name, const SchedConfig &cfg) {
  auto node = g.FindNode(name);
  g.ApplySplit(node, a.s1T, a.s1t);
  g.ApplyMerge(node, a.mc);
  g.ApplySplit(node, a.mcB, a.mcb);
  g.ApplySplit(node, a.s2T, a.s2t);
  g.ApplySplit(node, s1tT, s1tt);
  g.ApplyReorder(node, cfg.reorder);
  node->attr.sched.loop_axis = cfg.loop_axis;
  node->outputs[0].attr.vectorized_axis = cfg.vec_axis;
}

struct QueBufInfo {
  const char *name;
  int32_t alloc_type;
  int32_t hardware;
  int32_t position;
  int32_t res_id;
  int32_t que_depth;
  bool reuse_as_tensor;
  bool zero_reuse;
};

void SetNodeMemAttr(ge::Node *node, int32_t &tensor_id, const QueBufInfo &info) {
  auto &out = node->outputs[0];
  if (info.alloc_type == 0) {
    out.attr.mem.hardware = ge::MemHardware::kMemHardwareGM;
    out.attr.mem.position = ge::Position::kPositionGM;
    return;
  }
  out.attr.mem.tensor_id = tensor_id++;
  ge::MemHardware hw = (info.hardware == 0) ? ge::MemHardware::kMemHardwareGM : ge::MemHardware::kMemHardwareUB;
  ge::Position pos;
  if (info.position == 0) {
    pos = ge::Position::kPositionGM;
  } else if (info.position == 1) {
    pos = ge::Position::kPositionVecIn;
  } else {
    pos = ge::Position::kPositionVecOut;
  }
  out.attr.mem.hardware = hw;
  out.attr.mem.position = pos;
  out.attr.mem.reuse_id = info.reuse_as_tensor ? out.attr.mem.tensor_id : (info.zero_reuse ? 0 : ge::kIdNone);
  out.attr.opt.ref_tensor = info.zero_reuse ? 0 : ge::kIdNone;
  if (info.alloc_type == 1) {
    out.attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
    out.attr.buf.id = ge::kIdNone;
    out.attr.que.id = info.res_id;
    out.attr.que.depth = info.que_depth;
    out.attr.que.buf_num = info.que_depth;
  } else if (info.alloc_type == 2) {
    out.attr.mem.alloc_type = ge::AllocType::kAllocTypeBuffer;
    out.attr.buf.id = info.res_id;
    out.attr.que.id = ge::kIdNone;
    out.attr.que.depth = ge::kIdNone;
    out.attr.que.buf_num = ge::kIdNone;
  } else {
    out.attr.mem.alloc_type = ge::AllocType::kAllocTypeGlobal;
    out.attr.buf.id = ge::kIdNone;
    out.attr.que.id = info.res_id;
    out.attr.que.depth = info.que_depth;
    out.attr.que.buf_num = info.que_depth;
  }
}

void SetApiAttr(ge::Node *node, ge::ApiType apiType, ge::ComputeUnit unit) {
  node->attr.api.type = apiType;
  node->attr.api.unit = unit;
}

void InitQueBufIds(int32_t &queID, int32_t &bufID, int32_t ids[8]) {
  ids[0] = queID++;
  ids[1] = queID++;
  ids[2] = bufID++;
  ids[3] = bufID++;
  ids[4] = bufID++;
  ids[5] = bufID++;
  ids[6] = queID++;
  ids[7] = queID++;
}

struct ApiInfo {
  const char *name;
  ge::ApiType type;
  ge::ComputeUnit unit;
};

void ApplyBmmNodesSched(ge::AscGraph &graph, const SchedAxis &a) {
  auto bmmReorder = {a.mcB, a.mcb, a.s2T, a.s1t, a.s2t, a.d, a.bl};
  ApplyBmmSched(graph, a, "query", {{a.mcB, a.mcb, a.s2T, a.s1t, a.s2t, a.d, a.bl}, a.s2T, {a.s1t, a.s2t, a.d}});
  ApplyBmmSched(graph, a, "key", {{a.mcB, a.mcb, a.s2T, a.s1t, a.d, a.s2t, a.bl}, a.s2T, {a.s1t, a.d, a.s2t}});
  SchedConfig bmmCfg{bmmReorder, a.s2T, {a.s1t, a.s2t, a.d}};
  ApplyBmmSched(graph, a, "bmm1", bmmCfg);
  ApplyBmmSched(graph, a, "value", bmmCfg);
  ApplyBmmSched(graph, a, "bmm2", bmmCfg);
}

void ApplyVec1NodesSched(ge::AscGraph &graph, const SchedAxis &a, int64_t s1tT, int64_t s1tt) {
  auto vec1Reorder = {a.mcB, a.mcb, a.s2T, s1tT, s1tt, a.s2t, a.d, a.bl};
  vector<int64_t> vec1{s1tt, a.s2t, a.d};
  SchedConfig vec1Cfg{vec1Reorder, s1tT, vec1};
  const char *vec1Nodes[] = {"load1", "loadPse", "castPse", "add1", "mul1", "loadAttenMask",
                             "select", "loadDropMask", "dropout", "castVec1Res",
                             "softmaxApiTmpBuf", "flashSoftmax"};
  for (auto name : vec1Nodes) {
    ApplyVecSched(graph, a, s1tT, s1tt, name, vec1Cfg);
  }
  ApplyVecSched(graph, a, s1tT, s1tt, "storeVec1Res", {vec1Reorder, s1tT, {s1tT, s1tt, a.s2t, a.d}});
  SchedConfig expCfg{vec1Reorder, s1tT, {s1tT, s1tt, a.s2t, a.d, a.bl}};
  ApplyVecSched(graph, a, s1tT, s1tt, "softmaxExp", expCfg);
  ApplyVecSched(graph, a, s1tT, s1tt, "storeSoftmaxMax", expCfg);
}

void ApplyVec2NodesSched(ge::AscGraph &graph, const SchedAxis &a) {
  auto split = graph.TileSplit(a.s1t, "s1tT2", "s1tt2");
  auto s1Vec2tT = *(std::get<0>(split));
  auto s1Vec2tt = *(std::get<1>(split));
  auto vec2Reorder = {a.mcB, a.mcb, a.s2T, s1Vec2tT.id, s1Vec2tt.id, a.s2t, a.d, a.bl};
  SchedConfig vec2Cfg{vec2Reorder, s1Vec2tT.id, {s1Vec2tt.id, a.d, a.s2t}};
  const char *vec2Nodes[] = {"load2", "addResOut", "loadAddResOut", "mulRes", "addRes", "div",
                             "castBmm2Res", "store"};
  for (auto name : vec2Nodes) {
    ApplyVecSched(graph, a, s1Vec2tT.id, s1Vec2tt.id, name, vec2Cfg);
  }
}
struct FaCtx {
  Expr B, N, G, S1, S2, D, BL, ONE, ZERO;
  std::initializer_list<int64_t> bmmAxis, vec2Axis;
  std::initializer_list<Expr> vec1R, vec1S, vec2R, vec2S, reduceR, reduceS;
  Expr mul1Out, softmaxExpOut, flashSoftmaxOut, storeVec1ResOut;
  int32_t exec_order = 0;
};

void BuildBmm1Stage(ge::AscGraph &graph, FaCtx &c) {
  Data query("query", graph);
  InitDataNode(query, c.exec_order, c.bmmAxis, ge::DT_FLOAT16, {c.B, c.N, c.G, c.S1, c.ONE, c.D, c.ONE},
               {c.N * c.G * c.S1 * c.D, c.G * c.S1 * c.D, c.S1 * c.D, c.D, c.ZERO, c.ONE, c.ZERO});
  Data key("key", graph);
  InitDataNode(key, c.exec_order, c.bmmAxis, ge::DT_FLOAT16, {c.B, c.N, c.G, c.ONE, c.S2, c.D, c.ONE},
               {c.N * c.S1 * c.D, c.S2 * c.D, c.S2 * c.D, c.ZERO, c.D, c.ONE, c.ZERO});
  Add bmm1("bmm1");
  bmm1.x1 = query.y;
  bmm1.x2 = key.y;
  InitUnaryNode(bmm1, c.exec_order, c.bmmAxis, ge::DT_FLOAT, c.vec1R, c.vec1S);
  Load load1("load1");
  load1.x = bmm1.y;
  InitLoadNode(load1, c.exec_order, c.bmmAxis, ge::DT_FLOAT, c.vec1R, c.vec1S);
  Data pse("pse", graph);
  InitDataNode(pse, c.exec_order, c.bmmAxis, ge::DT_FLOAT16, c.vec1R, c.vec1S);
  Load loadPse("loadPse");
  loadPse.x = pse.y;
  InitLoadNode(loadPse, c.exec_order, c.bmmAxis, ge::DT_FLOAT16, c.vec1R, c.vec1S);
  Cast castPse("castPse");
  castPse.x = loadPse.y;
  InitUnaryNode(castPse, c.exec_order, c.bmmAxis, ge::DT_FLOAT, c.vec1R, c.vec1S);
  Add add1("add1");
  add1.x1 = load1.y;
  add1.x2 = castPse.y;
  InitUnaryNode(add1, c.exec_order, c.bmmAxis, ge::DT_FLOAT, c.vec1R, c.vec1S);
  Data scaleValue("scaleValue", graph);
  scaleValue.attr.sched.exec_order = c.exec_order++;
  scaleValue.y.dtype = ge::DT_FLOAT;
  Add mul1("mul1");
  mul1.x1 = add1.y;
  mul1.x2 = scaleValue.y;
  InitUnaryNode(mul1, c.exec_order, c.bmmAxis, ge::DT_FLOAT, c.vec1R, c.vec1S);
  c.mul1Out = mul1.y;
}

void BuildVec1Stage(ge::AscGraph &graph, FaCtx &c) {
  auto maskR = std::initializer_list<Expr>{c.B, c.ONE, c.ONE, c.S1, c.S2, c.ONE, c.ONE};
  auto maskS = std::initializer_list<Expr>{c.S1 * c.S2, c.S1 * c.S2, c.S1 * c.S2, c.S2, c.ONE, c.ZERO, c.ZERO};
  Data attenMask("attenMask", graph);
  InitDataNode(attenMask, c.exec_order, c.bmmAxis, ge::DT_UINT8, maskR, maskS);
  Load loadAttenMask("loadAttenMask");
  loadAttenMask.x = attenMask.y;
  InitLoadNode(loadAttenMask, c.exec_order, c.bmmAxis, ge::DT_UINT8, maskR, maskS);
  Select select("select");
  select.x1 = c.mul1Out;
  select.x2 = loadAttenMask.y;
  InitUnaryNode(select, c.exec_order, c.bmmAxis, ge::DT_FLOAT, c.vec1R, c.vec1S);
  Data softmaxExp("softmaxExp", graph);
  InitDataNode(softmaxExp, c.exec_order, c.bmmAxis, ge::DT_FLOAT, c.reduceR, c.reduceS);
  c.softmaxExpOut = softmaxExp.y;
  Data softmaxApiTmpBuf("softmaxApiTmpBuf", graph);
  InitDataNode(softmaxApiTmpBuf, c.exec_order, c.bmmAxis, ge::DT_FLOAT,
               {c.ONE, c.ONE, c.ONE, c.S1, c.S2, c.ONE, c.ONE},
               {c.ZERO, c.ZERO, c.ZERO, c.S2, c.ONE, c.ZERO, c.ZERO});
  Concat flashSoftmax("flashSoftmax");
  flashSoftmax.x = {select.y, softmaxExp.y, softmaxApiTmpBuf.y};
  InitUnaryNode(flashSoftmax, c.exec_order, c.bmmAxis, ge::DT_FLOAT, c.vec1R, c.vec1S);
  c.flashSoftmaxOut = flashSoftmax.y;
  Store storeSoftmaxMax("storeSoftmaxMax");
  storeSoftmaxMax.x = flashSoftmax.y;
  InitStoreNode(storeSoftmaxMax, c.exec_order, c.bmmAxis, ge::DT_FLOAT,
                {c.B, c.N, c.G, c.S1, c.S2, c.ONE, c.BL},
                {c.N * c.G * c.S1 * c.BL, c.G * c.S1 * c.BL, c.S1 * c.BL, c.BL, c.ZERO, c.ZERO, c.ONE});
  Output softmaxMax("softmaxMax");
  softmaxMax.x = storeSoftmaxMax.y;
  softmaxMax.attr.sched.exec_order = c.exec_order++;
  Data dropMask("dropMask", graph);
  InitDataNode(dropMask, c.exec_order, c.bmmAxis, ge::DT_UINT8, c.vec1R, c.vec1S);
  Load loadDropMask("loadDropMask");
  loadDropMask.x = dropMask.y;
  InitLoadNode(loadDropMask, c.exec_order, c.bmmAxis, ge::DT_UINT8, c.vec1R, c.vec1S);
  Add dropout("dropout");
  dropout.x1 = flashSoftmax.y;
  dropout.x2 = loadDropMask.y;
  InitUnaryNode(dropout, c.exec_order, c.bmmAxis, ge::DT_FLOAT, c.vec1R, c.vec1S);
  Cast castVec1Res("castVec1Res");
  castVec1Res.x = dropout.y;
  InitUnaryNode(castVec1Res, c.exec_order, c.bmmAxis, ge::DT_FLOAT16, c.vec1R, c.vec1S);
  Store storeVec1Res("storeVec1Res");
  storeVec1Res.x = castVec1Res.y;
  InitStoreNode(storeVec1Res, c.exec_order, c.bmmAxis, ge::DT_FLOAT16, c.vec1R, c.vec1R);
  c.storeVec1ResOut = storeVec1Res.y;
}

void BuildBmm2Stage(ge::AscGraph &graph, FaCtx &c) {
  Data value("value", graph);
  InitDataNode(value, c.exec_order, c.vec2Axis, ge::DT_FLOAT16, {c.B, c.N, c.G, c.ONE, c.S2, c.D, c.ONE},
               {c.N * c.S2 * c.D, c.S2 * c.D, c.S2 * c.D, c.ZERO, c.D, c.ONE, c.ZERO});
  Add bmm2("bmm2");
  bmm2.x1 = c.storeVec1ResOut;
  bmm2.x2 = value.y;
  InitUnaryNode(bmm2, c.exec_order, c.vec2Axis, ge::DT_FLOAT, c.vec2R, c.vec2S);
  Load load2("load2");
  load2.x = bmm2.y;
  InitLoadNode(load2, c.exec_order, c.vec2Axis, ge::DT_FLOAT, c.vec2R, c.vec2S);
  Workspace addResOut("addResOut");
  addResOut.attr.sched.exec_order = c.exec_order++;
  addResOut.attr.sched.axis = c.vec2Axis;
  addResOut.x = load2.y;
  addResOut.y.dtype = ge::DT_FLOAT;
  *addResOut.y.axis = c.vec2Axis;
  *addResOut.y.repeats = c.vec2R;
  *addResOut.y.strides = c.vec2S;
  Load loadAddResOut("loadAddResOut");
  loadAddResOut.x = addResOut.y;
  InitLoadNode(loadAddResOut, c.exec_order, c.vec2Axis, ge::DT_FLOAT, c.vec2R, c.vec2S);
  Mul mulRes("mulRes");
  mulRes.x1 = loadAddResOut.y;
  mulRes.x2 = c.softmaxExpOut;
  InitUnaryNode(mulRes, c.exec_order, c.vec2Axis, ge::DT_FLOAT, c.vec2R, c.vec2S);
  Add addRes("addRes");
  addRes.x1 = load2.y;
  addRes.x2 = mulRes.y;
  InitUnaryNode(addRes, c.exec_order, c.vec2Axis, ge::DT_FLOAT, c.vec2R, c.vec2S);
  Div div("div");
  div.x1 = addRes.y;
  div.x2 = c.flashSoftmaxOut;
  InitUnaryNode(div, c.exec_order, c.vec2Axis, ge::DT_FLOAT, c.vec2R, c.vec2S);
  Cast castBmm2Res("castBmm2Res");
  castBmm2Res.x = div.y;
  InitUnaryNode(castBmm2Res, c.exec_order, c.vec2Axis, ge::DT_FLOAT16, c.vec2R, c.vec2S);
  Store store("store");
  store.x = castBmm2Res.y;
  InitStoreNode(store, c.exec_order, c.vec2Axis, ge::DT_FLOAT16, c.vec2R, c.vec2S);
  Output buf("buf");
  buf.x = store.y;
  InitOutputNode(buf, c.exec_order, c.vec2Axis, ge::DT_FLOAT16, c.vec2R, c.vec2S);
}
}  // namespace

void FaBeforeAutoFuse(ge::AscGraph &graph) {
  FaCtx c;
  c.ONE = ge::sym::kSymbolOne;
  c.ZERO = ge::sym::kSymbolZero;
  c.B = ge::Symbol("B");
  c.N = ge::Symbol("N");
  c.G = ge::Symbol("G");
  c.S1 = ge::Symbol("S1");
  c.S2 = ge::Symbol("S2");
  c.D = ge::Symbol("D");
  c.BL = ge::Symbol(8, "BL");

  auto b = graph.CreateAxis("b", c.B);
  auto n = graph.CreateAxis("n", c.N);
  auto g = graph.CreateAxis("g", c.G);
  auto s1 = graph.CreateAxis("s1", c.S1);
  auto s2 = graph.CreateAxis("s2", c.S2);
  auto d = graph.CreateAxis("d", c.D);
  auto bl = graph.CreateAxis("l", c.BL);

  c.bmmAxis = {b.id, n.id, g.id, s1.id, s2.id, d.id, bl.id};
  c.vec2Axis = {b.id, n.id, g.id, s1.id, s2.id, d.id, bl.id};
  c.vec1R = {c.B, c.N, c.G, c.S1, c.S2, c.ONE, c.ONE};
  c.vec1S = {c.N * c.G * c.S1 * c.S2, c.G * c.S1 * c.S2, c.S1 * c.S2, c.S2, c.ONE, c.ZERO, c.ZERO};
  c.vec2R = {c.B, c.N, c.G, c.S1, c.ONE, c.D, c.ONE};
  c.vec2S = {c.N * c.G * c.S1 * c.D, c.G * c.S1 * c.D, c.S1 * c.D, c.D, c.ZERO, c.ONE, c.ZERO};
  c.reduceR = {c.ONE, c.ONE, c.ONE, c.S1, c.ONE, c.ONE, c.BL};
  c.reduceS = {c.ZERO, c.ZERO, c.ZERO, c.BL, c.ZERO, c.ZERO, c.ONE};

  BuildBmm1Stage(graph, c);
  BuildVec1Stage(graph, c);
  BuildBmm2Stage(graph, c);
}

void FaAfterApiInfo(ge::AscGraph &graph) {
  ApiInfo infos[] = {
    {"query", ge::ApiType::kAPITypeBuffer, ge::ComputeUnit::kUnitNone},
    {"key", ge::ApiType::kAPITypeBuffer, ge::ComputeUnit::kUnitNone},
    {"bmm1", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitCube},
    {"load1", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitNone},
    {"pse", ge::ApiType::kAPITypeBuffer, ge::ComputeUnit::kUnitNone},
    {"loadPse", ge::ApiType::kAPITypeBuffer, ge::ComputeUnit::kUnitNone},
    {"castPse", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitVector},
    {"add1", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitVector},
    {"scaleValue", ge::ApiType::kAPITypeBuffer, ge::ComputeUnit::kUnitNone},
    {"mul1", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitVector},
    {"attenMask", ge::ApiType::kAPITypeBuffer, ge::ComputeUnit::kUnitNone},
    {"loadAttenMask", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitNone},
    {"select", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitVector},
    {"softmaxExp", ge::ApiType::kAPITypeBuffer, ge::ComputeUnit::kUnitNone},
    {"flashSoftmax", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitVector},
    {"softmaxSum", ge::ApiType::kAPITypeBuffer, ge::ComputeUnit::kUnitNone},
    {"storeSoftmaxMax", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitNone},
    {"softmaxMax", ge::ApiType::kAPITypeBuffer, ge::ComputeUnit::kUnitNone},
    {"dropMask", ge::ApiType::kAPITypeBuffer, ge::ComputeUnit::kUnitNone},
    {"loadDropMask", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitNone},
    {"dropout", ge::ApiType::kAPITypeBuffer, ge::ComputeUnit::kUnitNone},
    {"castVec1Res", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitVector},
    {"storeVec1Res", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitNone},
    {"value", ge::ApiType::kAPITypeBuffer, ge::ComputeUnit::kUnitNone},
    {"bmm2", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitCube},
    {"load2", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitNone},
    {"addResOut", ge::ApiType::kAPITypeBuffer, ge::ComputeUnit::kUnitNone},
    {"loadAddResOut", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitNone},
    {"mulRes", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitVector},
    {"addRes", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitVector},
    {"div", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitVector},
    {"castBmm2Res", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitVector},
    {"store", ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitNone},
    {"buf", ge::ApiType::kAPITypeBuffer, ge::ComputeUnit::kUnitNone},
  };
  for (const auto &info : infos) {
    auto node = graph.FindNode(info.name);
    node->attr.api.type = info.type;
    node->attr.api.unit = info.unit;
  }
}

void FaAfterScheduler(ge::AscGraph &graph) {
  auto b = graph.GetAllAxis()[0]->id;
  auto n = graph.GetAllAxis()[1]->id;
  auto g = graph.GetAllAxis()[2]->id;
  auto s1 = graph.GetAllAxis()[3]->id;
  auto s2 = graph.GetAllAxis()[4]->id;
  auto d = graph.GetAllAxis()[5]->id;
  auto bl = graph.GetAllAxis()[6]->id;

  std::tuple<ge::AxisPtr, ge::AxisPtr> split = graph.TileSplit(s1);
  auto s1T = *(std::get<0>(split));
  auto s1t = *(std::get<1>(split));
  graph.FindAxis(s1t.id)->align = ge::Symbol(128);
  auto mcAxis = *graph.MergeAxis({b, n, g, s1T.id});
  split = graph.BlockSplit(mcAxis.id);
  auto mcAxisB = *(std::get<0>(split));
  auto mcAxisb = *(std::get<1>(split));

  split = graph.TileSplit(s2);
  auto s2T = *(std::get<0>(split));
  auto s2t = *(std::get<1>(split));
  graph.FindAxis(s2t.id)->align = ge::Symbol(256);

  split = graph.TileSplit(s1t.id);
  auto s1tT = *(std::get<0>(split));
  auto s1tt = *(std::get<1>(split));
  graph.FindAxis(s1tt.id)->align = ge::Symbol(8);
  graph.FindAxis(s2t.id)->allow_unaligned_tail = false;
  graph.FindAxis(s1tt.id)->allow_unaligned_tail = false;

  SchedAxis a{s1T.id, s1t.id, mcAxis.id, mcAxisB.id, mcAxisb.id, s2T.id, s2t.id, d, bl};
  ApplyBmmNodesSched(graph, a);
  ApplyVec1NodesSched(graph, a, s1tT.id, s1tt.id);
  ApplyVec2NodesSched(graph, a);
}

void FaAfterQueBufAlloc(ge::AscGraph &graph) {
  int32_t tensorID = 0, queID = 0, bufID = 0;
  int32_t ids[8];
  InitQueBufIds(queID, bufID, ids);
  int32_t stage2Buf = bufID++;
  int32_t mm2ResQueue = queID++;
  int32_t vec2ResQueue = queID++;

  QueBufInfo nodes[] = {
    {"query", 0, 0, 0, -1, -1, false, false},
    {"key", 0, 0, 0, -1, -1, false, false},
    {"value", 0, 0, 0, -1, -1, false, false},
    {"bmm1", 1, 0, 0, ids[0], 2, false, false},
    {"load1", 1, 1, 1, ids[1], 2, false, false},
    {"loadPse", 2, 1, 1, ids[2], -1, false, false},
    {"castPse", 2, 1, 2, ids[3], -1, false, false},
    {"add1", 1, 1, 2, ids[1], 2, false, false},
    {"mul1", 1, 1, 2, ids[1], 2, false, false},
    {"select", 1, 1, 2, ids[1], 2, false, false},
    {"softmaxExp", 1, 1, 1, ids[6], 2, false, false},
    {"softmaxApiTmpBuf", 2, 1, 1, ids[3], -1, false, false},
    {"flashSoftmax", 1, 1, 2, ids[1], 2, false, false},
    {"loadAttenMask", 2, 1, 1, ids[4], -1, false, false},
    {"loadDropMask", 2, 1, 1, ids[5], -1, false, false},
    {"dropout", 1, 1, 2, ids[1], 2, false, false},
    {"castVec1Res", 2, 1, 2, ids[2], -1, false, false},
    {"storeVec1Res", 1, 0, 0, ids[7], 2, false, false},
    {"bmm2", 1, 0, 0, mm2ResQueue, 2, false, false},
    {"load2", 2, 1, 1, ids[3], -1, false, false},
    {"addResOut", 3, 0, 0, vec2ResQueue, 2, false, false},
    {"loadAddResOut", 2, 1, 1, stage2Buf, -1, false, false},
    {"mulRes", 2, 1, 2, stage2Buf, -1, false, false},
    {"addRes", 2, 1, 2, stage2Buf, -1, false, false},
    {"div", 2, 1, 2, stage2Buf, -1, false, false},
    {"castBmm2Res", 2, 1, 2, stage2Buf, -1, true, false},
    {"store", 3, 0, 0, -1, -1, false, true},
    {"storeSoftmaxMax", 3, 0, 0, -1, -1, false, true},
  };
  for (const auto &info : nodes) {
    SetNodeMemAttr(graph.FindNode(info.name), tensorID, info);
  }
}

void UnknownGraph(ge::AscGraph &graph) {
  int32_t tensorID = 0;
  auto ONE = ge::sym::kSymbolOne;
  auto X = ge::Symbol("X");
  auto Y = ge::Symbol("Y");
  auto x = graph.CreateAxis("x", X);
  auto y = graph.CreateAxis("y", Y);
  auto resAxis = {x.id, y.id};
  auto resRepeat = std::initializer_list<Expr>{X, Y};
  auto resStride = std::initializer_list<Expr>{Y, ONE};
  int32_t exec_order = 0;

  Data input("input", graph);
  InitDataNode(input, exec_order, resAxis, ge::DT_UINT32, resRepeat, resStride);
  SetApiAttr(graph.FindNode("input"), ge::ApiType::kAPITypeBuffer, ge::ComputeUnit::kUnitNone);
  SetNodeMemAttr(graph.FindNode("input"), tensorID, {"input", 0, 0, 0, -1, -1, false, false});

  Load load("load");
  load.x = input.y;
  InitLoadNode(load, exec_order, resAxis, ge::DT_UINT32, resRepeat, resStride);
  auto load_node = graph.FindNode("load");
  SetApiAttr(load_node, ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitNone);
  load_node->attr.sched.loop_axis = x.id;
  SetNodeMemAttr(load_node, tensorID, {"load", 2, 1, 1, 0, -1, false, false});
  load_node->outputs[0].attr.vectorized_axis = {y.id};

  Nop unknown("unknown");
  unknown.x = load.y;
  InitUnaryNode(unknown, exec_order, resAxis, ge::DT_UINT32, resRepeat, resStride);
  auto unknown_node = graph.FindNode("unknown");
  SetApiAttr(unknown_node, ge::ApiType::kAPITypeBuffer, ge::ComputeUnit::kUnitVector);
  unknown_node->attr.sched.loop_axis = x.id;
  SetNodeMemAttr(unknown_node, tensorID, {"unknown", 2, 1, 2, 0, -1, false, false});
  unknown_node->outputs[0].attr.vectorized_axis = {y.id};

  Store store("store");
  store.x = unknown.y;
  InitStoreNode(store, exec_order, resAxis, ge::DT_UINT32, resRepeat, resStride);
  auto store_node = graph.FindNode("store");
  SetApiAttr(store_node, ge::ApiType::kAPITypeCompute, ge::ComputeUnit::kUnitNone);
  store_node->attr.sched.loop_axis = x.id;
  store_node->outputs[0].attr.vectorized_axis = {y.id};
  SetNodeMemAttr(store_node, tensorID, {"store", 3, 0, 0, -1, -1, false, true});

  Output output("output");
  output.x = store.y;
  InitOutputNode(output, exec_order, resAxis, ge::DT_UINT32, resRepeat, resStride);
  SetApiAttr(graph.FindNode("output"), ge::ApiType::kAPITypeBuffer, ge::ComputeUnit::kUnitNone);
  SetNodeMemAttr(graph.FindNode("output"), tensorID, {"output", 0, 0, 0, -1, -1, false, false});
}
}  // namespace att

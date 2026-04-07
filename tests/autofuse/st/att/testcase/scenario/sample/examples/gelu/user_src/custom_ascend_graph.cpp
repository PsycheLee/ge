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

template <typename NodeT, typename InputT>
void InitInputNode(NodeT &node, const InputT &input, int32_t &exec_order, std::initializer_list<int64_t> axis,
                   ge::DataType dtype, std::initializer_list<ge::Expression> repeats,
                   std::initializer_list<ge::Expression> strides) {
  node.x = input;
  InitNode(node, exec_order, axis, dtype, repeats, strides);
}

void ApplySplitAndVectorize(ge::AscGraph &graph, const char *name, int64_t core_num, int64_t core_element_size,
                             int64_t ub_loop_num, int64_t ub_element_size,
                             const std::vector<ge::AxisId> &vectorized_axis) {
  auto node = graph.FindNode(name);
  graph.ApplySplit(node, core_num, core_element_size);
  graph.ApplySplit(node, ub_loop_num, ub_element_size);
  node->attr.sched.loop_axis = ub_loop_num;
  node->outputs[0].attr.vectorized_axis = vectorized_axis;
}

void SetBufNode(ge::AscGraph &graph, const char *name, int32_t &tensor_id, int32_t buf_id,
                ge::MemHardware hardware, ge::Position position, int32_t ref_tensor = ge::kIdNone) {
  auto node = graph.FindNode(name);
  node->outputs[0].attr.mem.tensor_id = tensor_id++;
  node->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeBuffer;
  node->outputs[0].attr.mem.hardware = hardware;
  node->outputs[0].attr.mem.position = position;
  node->outputs[0].attr.mem.reuse_id = ge::kIdNone;
  node->outputs[0].attr.buf.id = buf_id;
  node->outputs[0].attr.que.id = ge::kIdNone;
  node->outputs[0].attr.opt.ref_tensor = ref_tensor;
}
}  // namespace

void BuildOriginGraph(ge::AscGraph &graph) {
  auto ONE = ge::sym::kSymbolOne;
  auto ZERO = ge::sym::kSymbolZero;
  auto ND = ge::Symbol("ND");
  auto nd = graph.CreateAxis("nd", ND);
  auto axis = {nd.id};
  auto repeat = std::initializer_list<ge::Expression>{ND};
  auto stride = std::initializer_list<ge::Expression>{ONE};

  int32_t exec_order = 0;
  Data input("input", graph);
  InitNode(input, exec_order, axis, ge::DT_FLOAT, repeat, stride);
  input.ir_attr.SetIndex(0);

  Load load1("load1");
  InitInputNode(load1, input.y, exec_order, axis, ge::DT_FLOAT, repeat, stride);

  Data mul_tmp_value("mul_tmp_value", graph);
  InitNode(mul_tmp_value, exec_order, axis, ge::DT_FLOAT, repeat, stride);

  Data div_tmp_value("div_tmp_value", graph);
  InitNode(div_tmp_value, exec_order, axis, ge::DT_FLOAT, repeat, stride);

  Data exp_tmp_value("exp_tmp_value", graph);
  InitNode(exp_tmp_value, exec_order, axis, ge::DT_FLOAT, repeat, stride);

  Add add1("add1");
  add1.x1 = input.y;
  add1.x2 = mul_tmp_value.y;
  InitNode(add1, exec_order, axis, ge::DT_FLOAT, repeat, stride);

  Add add2("add2");
  add2.x1 = add1.y;
  add2.x2 = add1.y;
  InitNode(add2, exec_order, axis, ge::DT_FLOAT, repeat, stride);

  Store store_vf_call("store_vf_call");
  InitInputNode(store_vf_call, add2.y, exec_order, axis, ge::DT_FLOAT, repeat, stride);

  Output vf_call_output("vf_call_output");
  InitInputNode(vf_call_output, store_vf_call.y, exec_order, axis, ge::DT_FLOAT, repeat, stride);
}

void AddScheInfoToGraph(ge::AscGraph &graph) {
  auto nd_axis = graph.GetAllAxis()[0]->id;
  auto [core_num, core_element_size] = graph.BlockSplit(nd_axis);
  auto [UB_loop_num, UB_element_size] = graph.TileSplit(core_element_size->id);
  vector<ge::AxisId> vectorized_axis{UB_element_size->id};

  for (const auto *name : {"input", "load1", "mul_tmp_value", "div_tmp_value", "exp_tmp_value", "add1", "add2",
                            "store_vf_call"}) {
    ApplySplitAndVectorize(graph, name, core_num->id, core_element_size->id, UB_loop_num->id, UB_element_size->id,
                           vectorized_axis);
  }
}

void AddBuffInfoToGraph(ge::AscGraph &graph) {
  int32_t tensor_id = 0;
  int32_t buf_id = 0;
  int32_t load1_buffer_id = buf_id++;
  int32_t mul_tmp_buffer_id = buf_id++;
  int32_t div_tmp_buffer_id = buf_id++;
  int32_t exp_tmp_buffer_id = buf_id++;
  int32_t store_buffer_id = buf_id++;

  auto input = graph.FindNode("input");
  input->outputs[0].attr.mem.hardware = ge::MemHardware::kMemHardwareGM;
  input->outputs[0].attr.mem.position = ge::Position::kPositionGM;

  SetBufNode(graph, "load1", tensor_id, load1_buffer_id, ge::MemHardware::kMemHardwareUB, ge::Position::kPositionVecIn);
  SetBufNode(graph, "mul_tmp_value", tensor_id, mul_tmp_buffer_id, ge::MemHardware::kMemHardwareUB,
             ge::Position::kPositionVecIn);
  SetBufNode(graph, "div_tmp_value", tensor_id, div_tmp_buffer_id, ge::MemHardware::kMemHardwareUB,
             ge::Position::kPositionVecIn);
  SetBufNode(graph, "exp_tmp_value", tensor_id, exp_tmp_buffer_id, ge::MemHardware::kMemHardwareUB,
             ge::Position::kPositionVecIn);
  SetBufNode(graph, "add1", tensor_id, mul_tmp_buffer_id, ge::MemHardware::kMemHardwareUB,
             ge::Position::kPositionVecOut, mul_tmp_buffer_id);
  SetBufNode(graph, "add2", tensor_id, load1_buffer_id, ge::MemHardware::kMemHardwareUB,
             ge::Position::kPositionVecOut, load1_buffer_id);
  SetBufNode(graph, "store_vf_call", tensor_id, store_buffer_id, ge::MemHardware::kMemHardwareGM,
             ge::Position::kPositionGM);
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

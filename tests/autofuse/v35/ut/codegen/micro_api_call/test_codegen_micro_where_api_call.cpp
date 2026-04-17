/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "node_utils_ex.h"
#include "graph_utils.h"
#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "codegen_kernel.h"
#include "micro_api_call_factory.h"
#include "micro_where_api_call.h"

using namespace std;
using namespace ascir;
using namespace ge;
using namespace ge::ops;
using namespace ge::ascir_op;
using namespace codegen;

// ==================== MicroWhereApiCall 测试用例 ====================

TEST(CodegenKernel, WhereMicroApiCall_LoadToWhere_T2Int8_MaskReg) {
  ge::AscGraph graph("test_graph");

  ge::Expression Two = ge::Symbol(2);
  ge::Expression Three = ge::Symbol(3);
  ge::Expression Four = ge::Symbol(4);

  auto s0 = ge::Symbol(16);
  auto s1 = ge::Symbol(8);
  auto s2 = ge::Symbol(4);
  auto s3 = ge::Symbol(2);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);

  Data x_op("x", graph);
  Data y_op("y", graph);
  Data z_op("z", graph);
  Load load_op("load");
  ge::ascir_op::Where where_op("where");
  graph.AddNode(load_op);
  graph.AddNode(where_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *load_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *load_op.y.repeats = {s0, s1, s2, s3};
  *load_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};
  where_op.x1 = load_op.y;
  where_op.x2 = y_op.y;
  where_op.x3 = z_op.y;
  where_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *where_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *where_op.y.repeats = {s0, s1, s2, s3};
  *where_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  load->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  load->outputs[0].attr.dtype = ge::DT_BOOL;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto where = graph.FindNode("where");
  where->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  where->attr.api.type = ge::ApiType::kAPITypeCompute;
  where->attr.api.unit = ge::ComputeUnit::kUnitVector;
  where->attr.sched.loop_axis = z0.id;
  where->inputs[1].attr.dtype = ge::DT_INT8;
  where->inputs[1].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[1].attr.mem.tensor_id = 2;
  where->inputs[1].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->inputs[2].attr.dtype = ge::DT_INT8;
  where->inputs[2].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[2].attr.mem.tensor_id = 3;
  where->inputs[2].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  where->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  where->outputs[0].attr.dtype = ge::DT_INT8;
  where->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  where->outputs[0].attr.mem.tensor_id = 1;
  where->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.que.id = 2;
  where->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(where->inputs[1]);
  tpipe.AddTensor(where->inputs[2]);
  tpipe.AddTensor(where->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  tiler.AddAxis(z3);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));
  tiler.AddSizeVar(ge::SizeVar(s2));
  tiler.AddSizeVar(ge::SizeVar(s3));

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor x2;
  x2.id = where->inputs[1].attr.mem.tensor_id;
  codegen::ApiTensor x3;
  x3.id = where->inputs[2].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = where->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  auto tensor_load = load->GetName() + "_" + load->GetOpDesc()->GetOutputNameByIndex(0);
  std::string bool_dtype = "bool";
  std::string int8_dtype = "int8_t";
  MicroApiTensor tensor(load->outputs[0], bool_dtype, true);
  MicroApiTensor tensor2(where->inputs[1], int8_dtype);
  MicroApiTensor tensor3(where->inputs[2], int8_dtype);
  auto tensor_where = where->GetName() + "_" + where->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor1(where->outputs[0], int8_dtype);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor2);
  tensor_mng.AddTensor(tensor3);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroWhereApiCall call_0("Where");
  EXPECT_EQ(call_0.Init(where), 0);
  call_0.AddInput(x1.id);
  call_0.AddInput(x2.id);
  call_0.AddInput(x3.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  // 从Load来源，T2=INT8(1字节)，与BOOL位宽相同，不需要MaskUnPack
  EXPECT_EQ(result, std::string{"AscendC::MicroAPI::Where(vreg_1, vreg_2, vreg_3, mask_reg_0);\n"});
}

TEST(CodegenKernel, WhereMicroApiCall_LoadToWhere_T2Int16_MaskReg) {
  ge::AscGraph graph("test_graph");

  ge::Expression Two = ge::Symbol(2);
  ge::Expression Three = ge::Symbol(3);
  ge::Expression Four = ge::Symbol(4);

  auto s0 = ge::Symbol(16);
  auto s1 = ge::Symbol(8);
  auto s2 = ge::Symbol(4);
  auto s3 = ge::Symbol(2);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);

  Data x_op("x", graph);
  Data y_op("y", graph);
  Data z_op("z", graph);
  Load load_op("load");
  ge::ascir_op::Where where_op("where");
  graph.AddNode(load_op);
  graph.AddNode(where_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *load_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *load_op.y.repeats = {s0, s1, s2, s3};
  *load_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};
  where_op.x1 = load_op.y;
  where_op.x2 = y_op.y;
  where_op.x3 = z_op.y;
  where_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *where_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *where_op.y.repeats = {s0, s1, s2, s3};
  *where_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  load->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  load->outputs[0].attr.dtype = ge::DT_BOOL;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto where = graph.FindNode("where");
  where->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  where->attr.api.type = ge::ApiType::kAPITypeCompute;
  where->attr.api.unit = ge::ComputeUnit::kUnitVector;
  where->attr.sched.loop_axis = z0.id;
  where->inputs[1].attr.dtype = ge::DT_INT16;
  where->inputs[1].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[1].attr.mem.tensor_id = 2;
  where->inputs[1].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->inputs[2].attr.dtype = ge::DT_INT16;
  where->inputs[2].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[2].attr.mem.tensor_id = 3;
  where->inputs[2].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  where->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  where->outputs[0].attr.dtype = ge::DT_INT16;
  where->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  where->outputs[0].attr.mem.tensor_id = 1;
  where->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.que.id = 2;
  where->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(where->inputs[1]);
  tpipe.AddTensor(where->inputs[2]);
  tpipe.AddTensor(where->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  tiler.AddAxis(z3);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));
  tiler.AddSizeVar(ge::SizeVar(s2));
  tiler.AddSizeVar(ge::SizeVar(s3));

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor x2;
  x2.id = where->inputs[1].attr.mem.tensor_id;
  codegen::ApiTensor x3;
  x3.id = where->inputs[2].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = where->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  auto tensor_load = load->GetName() + "_" + load->GetOpDesc()->GetOutputNameByIndex(0);
  std::string bool_dtype = "bool";
  std::string int16_dtype = "int16_t";
  MicroApiTensor tensor(load->outputs[0], bool_dtype, true);
  MicroApiTensor tensor2(where->inputs[1], int16_dtype);
  MicroApiTensor tensor3(where->inputs[2], int16_dtype);
  auto tensor_where = where->GetName() + "_" + where->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor1(where->outputs[0], int16_dtype);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor2);
  tensor_mng.AddTensor(tensor3);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroWhereApiCall call_0("Where");
  EXPECT_EQ(call_0.Init(where), 0);
  call_0.AddInput(x1.id);
  call_0.AddInput(x2.id);
  call_0.AddInput(x3.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  // 从Load来源，T2=INT16(2字节)，BOOL->INT16比例=2，需要1次MaskUnPack
  EXPECT_EQ(result, std::string{"  AscendC::MicroAPI::MaskUnPack(mask_reg_0, mask_reg_0);\n"
                                "AscendC::MicroAPI::Where(vreg_1, vreg_2, vreg_3, mask_reg_0);\n"});
}

TEST(CodegenKernel, WhereMicroApiCall_LoadToWhere_T2Int32_MaskReg) {
  ge::AscGraph graph("test_graph");

  ge::Expression Two = ge::Symbol(2);
  ge::Expression Three = ge::Symbol(3);
  ge::Expression Four = ge::Symbol(4);

  auto s0 = ge::Symbol(16);
  auto s1 = ge::Symbol(8);
  auto s2 = ge::Symbol(4);
  auto s3 = ge::Symbol(2);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);

  Data x_op("x", graph);
  Data y_op("y", graph);
  Data z_op("z", graph);
  Load load_op("load");
  ge::ascir_op::Where where_op("where");
  graph.AddNode(load_op);
  graph.AddNode(where_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *load_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *load_op.y.repeats = {s0, s1, s2, s3};
  *load_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};
  where_op.x1 = load_op.y;
  where_op.x2 = y_op.y;
  where_op.x3 = z_op.y;
  where_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *where_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *where_op.y.repeats = {s0, s1, s2, s3};
  *where_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  load->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  load->outputs[0].attr.dtype = ge::DT_BOOL;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto where = graph.FindNode("where");
  where->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  where->attr.api.type = ge::ApiType::kAPITypeCompute;
  where->attr.api.unit = ge::ComputeUnit::kUnitVector;
  where->attr.sched.loop_axis = z0.id;
  where->inputs[1].attr.dtype = ge::DT_INT32;
  where->inputs[1].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[1].attr.mem.tensor_id = 2;
  where->inputs[1].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->inputs[2].attr.dtype = ge::DT_INT32;
  where->inputs[2].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[2].attr.mem.tensor_id = 3;
  where->inputs[2].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  where->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  where->outputs[0].attr.dtype = ge::DT_INT32;
  where->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  where->outputs[0].attr.mem.tensor_id = 1;
  where->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.que.id = 2;
  where->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(where->inputs[1]);
  tpipe.AddTensor(where->inputs[2]);
  tpipe.AddTensor(where->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  tiler.AddAxis(z3);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));
  tiler.AddSizeVar(ge::SizeVar(s2));
  tiler.AddSizeVar(ge::SizeVar(s3));

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor x2;
  x2.id = where->inputs[1].attr.mem.tensor_id;
  codegen::ApiTensor x3;
  x3.id = where->inputs[2].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = where->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  auto tensor_load = load->GetName() + "_" + load->GetOpDesc()->GetOutputNameByIndex(0);
  std::string bool_dtype = "bool";
  std::string int32_dtype = "int32_t";
  MicroApiTensor tensor(load->outputs[0], bool_dtype, true);
  MicroApiTensor tensor2(where->inputs[1], int32_dtype);
  MicroApiTensor tensor3(where->inputs[2], int32_dtype);
  auto tensor_where = where->GetName() + "_" + where->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor1(where->outputs[0], int32_dtype);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor2);
  tensor_mng.AddTensor(tensor3);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroWhereApiCall call_0("Where");
  EXPECT_EQ(call_0.Init(where), 0);
  call_0.AddInput(x1.id);
  call_0.AddInput(x2.id);
  call_0.AddInput(x3.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  // 从Load来源，T2=INT32(4字节)，BOOL->INT32比例=4，需要2次MaskUnPack
  EXPECT_EQ(result, std::string{"  AscendC::MicroAPI::MaskUnPack(mask_reg_0, mask_reg_0);\n"
                                "  AscendC::MicroAPI::MaskUnPack(mask_reg_0, mask_reg_0);\n"
                                "AscendC::MicroAPI::Where(vreg_1, vreg_2, vreg_3, mask_reg_0);\n"});
}

TEST(CodegenKernel, WhereMicroApiCall_CompareInt32ToWhere_T2Int16_MaskReg) {
  ge::AscGraph graph("test_graph");

  ge::Expression Two = ge::Symbol(2);
  ge::Expression Three = ge::Symbol(3);
  ge::Expression Four = ge::Symbol(4);

  auto s0 = ge::Symbol(16);
  auto s1 = ge::Symbol(8);
  auto s2 = ge::Symbol(4);
  auto s3 = ge::Symbol(2);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);

  Data x_op("x", graph);
  Data y_op("y", graph);
  Data z_op("z", graph);
  Data w_op("w", graph);
  ge::ascir_op::Le le_op("le");
  ge::ascir_op::Where where_op("where");
  graph.AddNode(le_op);
  graph.AddNode(where_op);

  le_op.x1 = x_op.y;
  le_op.x2 = y_op.y;
  le_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *le_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *le_op.y.repeats = {s0, s1, s2, s3};
  *le_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};
  where_op.x1 = le_op.y;
  where_op.x2 = z_op.y;
  where_op.x3 = w_op.y;
  where_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *where_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *where_op.y.repeats = {s0, s1, s2, s3};
  *where_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};

  auto le_node = graph.FindNode("le");
  le_node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  le_node->attr.api.type = ge::ApiType::kAPITypeCompute;
  le_node->attr.api.unit = ge::ComputeUnit::kUnitVector;
  le_node->attr.sched.loop_axis = z0.id;
  le_node->inputs[0].attr.dtype = ge::DT_INT32;
  le_node->inputs[1].attr.dtype = ge::DT_INT32;
  le_node->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  le_node->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  le_node->outputs[0].attr.dtype = ge::DT_BOOL;
  le_node->outputs[0].attr.mem.position = ge::Position::kPositionVecCalc;
  le_node->outputs[0].attr.mem.tensor_id = 0;
  le_node->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  le_node->outputs[0].attr.que.id = 1;
  le_node->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto where = graph.FindNode("where");
  where->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  where->attr.api.type = ge::ApiType::kAPITypeCompute;
  where->attr.api.unit = ge::ComputeUnit::kUnitVector;
  where->attr.sched.loop_axis = z0.id;
  where->inputs[1].attr.dtype = ge::DT_INT16;
  where->inputs[1].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[1].attr.mem.tensor_id = 2;
  where->inputs[1].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->inputs[2].attr.dtype = ge::DT_INT16;
  where->inputs[2].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[2].attr.mem.tensor_id = 3;
  where->inputs[2].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  where->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  where->outputs[0].attr.dtype = ge::DT_INT16;
  where->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  where->outputs[0].attr.mem.tensor_id = 1;
  where->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.que.id = 2;
  where->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(le_node->outputs[0]);
  tpipe.AddTensor(where->inputs[1]);
  tpipe.AddTensor(where->inputs[2]);
  tpipe.AddTensor(where->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  tiler.AddAxis(z3);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));
  tiler.AddSizeVar(ge::SizeVar(s2));
  tiler.AddSizeVar(ge::SizeVar(s3));

  codegen::ApiTensor x1;
  x1.id = le_node->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor x2;
  x2.id = where->inputs[1].attr.mem.tensor_id;
  codegen::ApiTensor x3;
  x3.id = where->inputs[2].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = where->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  auto tensor_le = le_node->GetName() + "_" + le_node->GetOpDesc()->GetOutputNameByIndex(0);
  std::string bool_dtype = "bool";
  std::string int16_dtype = "int16_t";
  MicroApiTensor tensor(le_node->outputs[0], bool_dtype, true);
  MicroApiTensor tensor2(where->inputs[1], int16_dtype);
  MicroApiTensor tensor3(where->inputs[2], int16_dtype);
  auto tensor_where = where->GetName() + "_" + where->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor1(where->outputs[0], int16_dtype);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor2);
  tensor_mng.AddTensor(tensor3);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroWhereApiCall call_0("Where");
  EXPECT_EQ(call_0.Init(where), 0);
  call_0.AddInput(x1.id);
  call_0.AddInput(x2.id);
  call_0.AddInput(x3.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  EXPECT_EQ(result, std::string{"  AscendC::MicroAPI::MaskPack(mask_reg_0, mask_reg_0);\n"
                                "AscendC::MicroAPI::Where(vreg_1, vreg_2, vreg_3, mask_reg_0);\n"});
}

TEST(CodegenKernel, WhereMicroApiCall_CompareInt16ToWhere_T2Int32_MaskReg) {
  ge::AscGraph graph("test_graph");

  ge::Expression Two = ge::Symbol(2);
  ge::Expression Three = ge::Symbol(3);
  ge::Expression Four = ge::Symbol(4);

  auto s0 = ge::Symbol(16);
  auto s1 = ge::Symbol(8);
  auto s2 = ge::Symbol(4);
  auto s3 = ge::Symbol(2);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);

  Data x_op("x", graph);
  Data y_op("y", graph);
  Data z_op("z", graph);
  Data w_op("w", graph);
  ge::ascir_op::Lt lt_op("lt");
  ge::ascir_op::Where where_op("where");
  graph.AddNode(lt_op);
  graph.AddNode(where_op);

  lt_op.x1 = x_op.y;
  lt_op.x2 = y_op.y;
  lt_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *lt_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *lt_op.y.repeats = {s0, s1, s2, s3};
  *lt_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};
  where_op.x1 = lt_op.y;
  where_op.x2 = z_op.y;
  where_op.x3 = w_op.y;
  where_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *where_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *where_op.y.repeats = {s0, s1, s2, s3};
  *where_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};

  auto lt_node = graph.FindNode("lt");
  lt_node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  lt_node->attr.api.type = ge::ApiType::kAPITypeCompute;
  lt_node->attr.api.unit = ge::ComputeUnit::kUnitVector;
  lt_node->attr.sched.loop_axis = z0.id;
  lt_node->inputs[0].attr.dtype = ge::DT_INT16;
  lt_node->inputs[1].attr.dtype = ge::DT_INT16;
  lt_node->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  lt_node->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  lt_node->outputs[0].attr.dtype = ge::DT_BOOL;
  lt_node->outputs[0].attr.mem.position = ge::Position::kPositionVecCalc;
  lt_node->outputs[0].attr.mem.tensor_id = 0;
  lt_node->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  lt_node->outputs[0].attr.que.id = 1;
  lt_node->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto where = graph.FindNode("where");
  where->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  where->attr.api.type = ge::ApiType::kAPITypeCompute;
  where->attr.api.unit = ge::ComputeUnit::kUnitVector;
  where->attr.sched.loop_axis = z0.id;
  where->inputs[1].attr.dtype = ge::DT_INT32;
  where->inputs[1].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[1].attr.mem.tensor_id = 2;
  where->inputs[1].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->inputs[2].attr.dtype = ge::DT_INT32;
  where->inputs[2].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[2].attr.mem.tensor_id = 3;
  where->inputs[2].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  where->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  where->outputs[0].attr.dtype = ge::DT_INT32;
  where->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  where->outputs[0].attr.mem.tensor_id = 1;
  where->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.que.id = 2;
  where->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(lt_node->outputs[0]);
  tpipe.AddTensor(where->inputs[1]);
  tpipe.AddTensor(where->inputs[2]);
  tpipe.AddTensor(where->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  tiler.AddAxis(z3);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));
  tiler.AddSizeVar(ge::SizeVar(s2));
  tiler.AddSizeVar(ge::SizeVar(s3));

  codegen::ApiTensor x1;
  x1.id = lt_node->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor x2;
  x2.id = where->inputs[1].attr.mem.tensor_id;
  codegen::ApiTensor x3;
  x3.id = where->inputs[2].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = where->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  auto tensor_lt = lt_node->GetName() + "_" + lt_node->GetOpDesc()->GetOutputNameByIndex(0);
  std::string bool_dtype = "bool";
  std::string int32_dtype = "int32_t";
  MicroApiTensor tensor(lt_node->outputs[0], bool_dtype, true);
  MicroApiTensor tensor2(where->inputs[1], int32_dtype);
  MicroApiTensor tensor3(where->inputs[2], int32_dtype);
  auto tensor_where = where->GetName() + "_" + where->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor1(where->outputs[0], int32_dtype);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor2);
  tensor_mng.AddTensor(tensor3);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroWhereApiCall call_0("Where");
  EXPECT_EQ(call_0.Init(where), 0);
  call_0.AddInput(x1.id);
  call_0.AddInput(x2.id);
  call_0.AddInput(x3.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  EXPECT_EQ(result, std::string{"  AscendC::MicroAPI::MaskUnPack(mask_reg_0, mask_reg_0);\n"
                                "AscendC::MicroAPI::Where(vreg_1, vreg_2, vreg_3, mask_reg_0);\n"});
}

TEST(CodegenKernel, WhereMicroApiCall_CompareSameDtype_NoPackUnpack) {
  ge::AscGraph graph("test_graph");

  ge::Expression Two = ge::Symbol(2);
  ge::Expression Three = ge::Symbol(3);
  ge::Expression Four = ge::Symbol(4);

  auto s0 = ge::Symbol(16);
  auto s1 = ge::Symbol(8);
  auto s2 = ge::Symbol(4);
  auto s3 = ge::Symbol(2);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);

  Data x_op("x", graph);
  Data y_op("y", graph);
  Data z_op("z", graph);
  Data w_op("w", graph);
  ge::ascir_op::Ne ne_op("ne");
  ge::ascir_op::Where where_op("where");
  graph.AddNode(ne_op);
  graph.AddNode(where_op);

  ne_op.x1 = x_op.y;
  ne_op.x2 = y_op.y;
  ne_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *ne_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *ne_op.y.repeats = {s0, s1, s2, s3};
  *ne_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};
  where_op.x1 = ne_op.y;
  where_op.x2 = z_op.y;
  where_op.x3 = w_op.y;
  where_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *where_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *where_op.y.repeats = {s0, s1, s2, s3};
  *where_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};

  auto ne_node = graph.FindNode("ne");
  ne_node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  ne_node->attr.api.type = ge::ApiType::kAPITypeCompute;
  ne_node->attr.api.unit = ge::ComputeUnit::kUnitVector;
  ne_node->attr.sched.loop_axis = z0.id;
  ne_node->inputs[0].attr.dtype = ge::DT_INT32;
  ne_node->inputs[1].attr.dtype = ge::DT_INT32;
  ne_node->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  ne_node->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  ne_node->outputs[0].attr.dtype = ge::DT_BOOL;
  ne_node->outputs[0].attr.mem.position = ge::Position::kPositionVecCalc;
  ne_node->outputs[0].attr.mem.tensor_id = 0;
  ne_node->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  ne_node->outputs[0].attr.que.id = 1;
  ne_node->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto where = graph.FindNode("where");
  where->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  where->attr.api.type = ge::ApiType::kAPITypeCompute;
  where->attr.api.unit = ge::ComputeUnit::kUnitVector;
  where->attr.sched.loop_axis = z0.id;
  where->inputs[1].attr.dtype = ge::DT_INT32;
  where->inputs[1].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[1].attr.mem.tensor_id = 2;
  where->inputs[1].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->inputs[2].attr.dtype = ge::DT_INT32;
  where->inputs[2].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[2].attr.mem.tensor_id = 3;
  where->inputs[2].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  where->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  where->outputs[0].attr.dtype = ge::DT_INT32;
  where->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  where->outputs[0].attr.mem.tensor_id = 1;
  where->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.que.id = 2;
  where->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(ne_node->outputs[0]);
  tpipe.AddTensor(where->inputs[1]);
  tpipe.AddTensor(where->inputs[2]);
  tpipe.AddTensor(where->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  tiler.AddAxis(z3);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));
  tiler.AddSizeVar(ge::SizeVar(s2));
  tiler.AddSizeVar(ge::SizeVar(s3));

  codegen::ApiTensor x1;
  x1.id = ne_node->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor x2;
  x2.id = where->inputs[1].attr.mem.tensor_id;
  codegen::ApiTensor x3;
  x3.id = where->inputs[2].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = where->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  auto tensor_ne = ne_node->GetName() + "_" + ne_node->GetOpDesc()->GetOutputNameByIndex(0);
  std::string bool_dtype = "bool";
  std::string int32_dtype = "int32_t";
  MicroApiTensor tensor(ne_node->outputs[0], bool_dtype, true);
  MicroApiTensor tensor2(where->inputs[1], int32_dtype);
  MicroApiTensor tensor3(where->inputs[2], int32_dtype);
  auto tensor_where = where->GetName() + "_" + where->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor1(where->outputs[0], int32_dtype);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor2);
  tensor_mng.AddTensor(tensor3);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroWhereApiCall call_0("Where");
  EXPECT_EQ(call_0.Init(where), 0);
  call_0.AddInput(x1.id);
  call_0.AddInput(x2.id);
  call_0.AddInput(x3.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  // T1和T2位宽相同，不需要Pack/UnPack
  EXPECT_EQ(result, std::string{"AscendC::MicroAPI::Where(vreg_1, vreg_2, vreg_3, mask_reg_0);\n"});
}

// ==================== 补充测试用例：覆盖缺失场景 ====================

// 补充测试：Compare T1=INT64（最大位宽），T2=INT32
TEST(CodegenKernel, WhereMicroApiCall_CompareInt64ToWhere_T2Int32_MaskReg) {
  ge::AscGraph graph("test_graph");

  auto s0 = ge::Symbol(16);
  auto s1 = ge::Symbol(8);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Data y_op("y", graph);
  Data z_op("z", graph);
  Data w_op("w", graph);
  ge::ascir_op::Gt gt_op("gt");
  ge::ascir_op::Where where_op("where");
  graph.AddNode(gt_op);
  graph.AddNode(where_op);

  gt_op.x1 = x_op.y;
  gt_op.x2 = y_op.y;
  gt_op.attr.sched.axis = {z0.id, z1.id};
  *gt_op.y.axis = {z0.id, z1.id};
  *gt_op.y.repeats = {s0, s1};
  *gt_op.y.strides = {s1, One};
  where_op.x1 = gt_op.y;
  where_op.x2 = z_op.y;
  where_op.x3 = w_op.y;
  where_op.attr.sched.axis = {z0.id, z1.id};
  *where_op.y.axis = {z0.id, z1.id};
  *where_op.y.repeats = {s0, s1};
  *where_op.y.strides = {s1, One};

  auto gt_node = graph.FindNode("gt");
  gt_node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  gt_node->attr.api.type = ge::ApiType::kAPITypeCompute;
  gt_node->attr.api.unit = ge::ComputeUnit::kUnitVector;
  gt_node->attr.sched.loop_axis = z0.id;
  gt_node->inputs[0].attr.dtype = ge::DT_INT64;
  gt_node->inputs[1].attr.dtype = ge::DT_INT64;
  gt_node->outputs[0].attr.vectorized_axis = {z1.id};
  gt_node->outputs[0].attr.vectorized_strides = {One};
  gt_node->outputs[0].attr.dtype = ge::DT_BOOL;
  gt_node->outputs[0].attr.mem.position = ge::Position::kPositionVecCalc;
  gt_node->outputs[0].attr.mem.tensor_id = 0;
  gt_node->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  gt_node->outputs[0].attr.que.id = 1;
  gt_node->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto where = graph.FindNode("where");
  where->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  where->attr.api.type = ge::ApiType::kAPITypeCompute;
  where->attr.api.unit = ge::ComputeUnit::kUnitVector;
  where->attr.sched.loop_axis = z0.id;
  where->inputs[1].attr.dtype = ge::DT_INT32;
  where->inputs[1].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[1].attr.mem.tensor_id = 2;
  where->inputs[1].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->inputs[2].attr.dtype = ge::DT_INT32;
  where->inputs[2].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[2].attr.mem.tensor_id = 3;
  where->inputs[2].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.vectorized_axis = {z1.id};
  where->outputs[0].attr.vectorized_strides = {One};
  where->outputs[0].attr.dtype = ge::DT_INT32;
  where->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  where->outputs[0].attr.mem.tensor_id = 1;
  where->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.que.id = 2;
  where->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(gt_node->outputs[0]);
  tpipe.AddTensor(where->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));

  codegen::ApiTensor x1;
  x1.id = gt_node->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor x2;
  x2.id = 2;
  codegen::ApiTensor x3;
  x3.id = 3;
  codegen::ApiTensor y1;
  y1.id = where->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  std::string bool_dtype = "bool";
  std::string int32_dtype = "int32_t";
  MicroApiTensor tensor(gt_node->outputs[0], bool_dtype, true);
  MicroApiTensor tensor2(where->inputs[1], int32_dtype);
  MicroApiTensor tensor3(where->inputs[2], int32_dtype);
  MicroApiTensor tensor1(where->outputs[0], int32_dtype);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor2);
  tensor_mng.AddTensor(tensor3);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroWhereApiCall call_0("Where");
  EXPECT_EQ(call_0.Init(where), 0);
  call_0.AddInput(x1.id);
  call_0.AddInput(x2.id);
  call_0.AddInput(x3.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  // T1=INT64(8字节) > T2=INT32(4字节)，ratio=2，需要MaskPack
  EXPECT_EQ(result, std::string{"  AscendC::MicroAPI::MaskPack(mask_reg_0, mask_reg_0);\n"
                                "AscendC::MicroAPI::Where(vreg_1, vreg_2, vreg_3, mask_reg_0);\n"});
}

// 补充测试：Compare T1=INT8（最小位宽），T2=INT16
TEST(CodegenKernel, WhereMicroApiCall_CompareInt8ToWhere_T2Int16_MaskReg) {
  ge::AscGraph graph("test_graph");

  auto s0 = ge::Symbol(16);
  auto s1 = ge::Symbol(8);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Data y_op("y", graph);
  Data z_op("z", graph);
  Data w_op("w", graph);
  ge::ascir_op::Lt lt_op("lt");
  ge::ascir_op::Where where_op("where");
  graph.AddNode(lt_op);
  graph.AddNode(where_op);

  lt_op.x1 = x_op.y;
  lt_op.x2 = y_op.y;
  lt_op.attr.sched.axis = {z0.id, z1.id};
  *lt_op.y.axis = {z0.id, z1.id};
  *lt_op.y.repeats = {s0, s1};
  *lt_op.y.strides = {s1, One};
  where_op.x1 = lt_op.y;
  where_op.x2 = z_op.y;
  where_op.x3 = w_op.y;
  where_op.attr.sched.axis = {z0.id, z1.id};
  *where_op.y.axis = {z0.id, z1.id};
  *where_op.y.repeats = {s0, s1};
  *where_op.y.strides = {s1, One};

  auto lt_node = graph.FindNode("lt");
  lt_node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  lt_node->attr.api.type = ge::ApiType::kAPITypeCompute;
  lt_node->attr.api.unit = ge::ComputeUnit::kUnitVector;
  lt_node->attr.sched.loop_axis = z0.id;
  lt_node->inputs[0].attr.dtype = ge::DT_INT8;
  lt_node->inputs[1].attr.dtype = ge::DT_INT8;
  lt_node->outputs[0].attr.vectorized_axis = {z1.id};
  lt_node->outputs[0].attr.vectorized_strides = {One};
  lt_node->outputs[0].attr.dtype = ge::DT_BOOL;
  lt_node->outputs[0].attr.mem.position = ge::Position::kPositionVecCalc;
  lt_node->outputs[0].attr.mem.tensor_id = 0;
  lt_node->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  lt_node->outputs[0].attr.que.id = 1;
  lt_node->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto where = graph.FindNode("where");
  where->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  where->attr.api.type = ge::ApiType::kAPITypeCompute;
  where->attr.api.unit = ge::ComputeUnit::kUnitVector;
  where->attr.sched.loop_axis = z0.id;
  where->inputs[1].attr.dtype = ge::DT_INT16;
  where->inputs[1].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[1].attr.mem.tensor_id = 2;
  where->inputs[1].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->inputs[2].attr.dtype = ge::DT_INT16;
  where->inputs[2].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[2].attr.mem.tensor_id = 3;
  where->inputs[2].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.vectorized_axis = {z1.id};
  where->outputs[0].attr.vectorized_strides = {One};
  where->outputs[0].attr.dtype = ge::DT_INT16;
  where->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  where->outputs[0].attr.mem.tensor_id = 1;
  where->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.que.id = 2;
  where->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(lt_node->outputs[0]);
  tpipe.AddTensor(where->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));

  codegen::ApiTensor x1;
  x1.id = lt_node->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor x2;
  x2.id = 2;
  codegen::ApiTensor x3;
  x3.id = 3;
  codegen::ApiTensor y1;
  y1.id = where->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  std::string bool_dtype = "bool";
  std::string int16_dtype = "int16_t";
  MicroApiTensor tensor(lt_node->outputs[0], bool_dtype, true);
  MicroApiTensor tensor2(where->inputs[1], int16_dtype);
  MicroApiTensor tensor3(where->inputs[2], int16_dtype);
  MicroApiTensor tensor1(where->outputs[0], int16_dtype);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor2);
  tensor_mng.AddTensor(tensor3);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroWhereApiCall call_0("Where");
  EXPECT_EQ(call_0.Init(where), 0);
  call_0.AddInput(x1.id);
  call_0.AddInput(x2.id);
  call_0.AddInput(x3.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  // T1=INT8(1字节) < T2=INT16(2字节)，ratio=2，需要MaskUnPack
  EXPECT_EQ(result, std::string{"  AscendC::MicroAPI::MaskUnPack(mask_reg_0, mask_reg_0);\n"
                                "AscendC::MicroAPI::Where(vreg_1, vreg_2, vreg_3, mask_reg_0);\n"});
}

// 补充测试：从Load来源，T2=INT64（最大位宽）
TEST(CodegenKernel, WhereMicroApiCall_LoadToWhere_T2Int64_MaskReg) {
  ge::AscGraph graph("test_graph");

  auto s0 = ge::Symbol(16);
  auto s1 = ge::Symbol(8);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Data y_op("y", graph);
  Data z_op("z", graph);
  Load load_op("load");
  ge::ascir_op::Where where_op("where");
  graph.AddNode(load_op);
  graph.AddNode(where_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id};
  *load_op.y.axis = {z0.id, z1.id};
  *load_op.y.repeats = {s0, s1};
  *load_op.y.strides = {s1, One};
  where_op.x1 = load_op.y;
  where_op.x2 = y_op.y;
  where_op.x3 = z_op.y;
  where_op.attr.sched.axis = {z0.id, z1.id};
  *where_op.y.axis = {z0.id, z1.id};
  *where_op.y.repeats = {s0, s1};
  *where_op.y.strides = {s1, One};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z1.id};
  load->outputs[0].attr.vectorized_strides = {One};
  load->outputs[0].attr.dtype = ge::DT_BOOL;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto where = graph.FindNode("where");
  where->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  where->attr.api.type = ge::ApiType::kAPITypeCompute;
  where->attr.api.unit = ge::ComputeUnit::kUnitVector;
  where->attr.sched.loop_axis = z0.id;
  where->inputs[1].attr.dtype = ge::DT_INT64;
  where->inputs[1].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[1].attr.mem.tensor_id = 2;
  where->inputs[1].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->inputs[2].attr.dtype = ge::DT_INT64;
  where->inputs[2].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[2].attr.mem.tensor_id = 3;
  where->inputs[2].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.vectorized_axis = {z1.id};
  where->outputs[0].attr.vectorized_strides = {One};
  where->outputs[0].attr.dtype = ge::DT_INT64;
  where->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  where->outputs[0].attr.mem.tensor_id = 1;
  where->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.que.id = 2;
  where->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(where->inputs[1]);
  tpipe.AddTensor(where->inputs[2]);
  tpipe.AddTensor(where->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor x2;
  x2.id = where->inputs[1].attr.mem.tensor_id;
  codegen::ApiTensor x3;
  x3.id = where->inputs[2].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = where->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  std::string bool_dtype = "bool";
  std::string int64_dtype = "int64_t";
  MicroApiTensor tensor(load->outputs[0], bool_dtype, true);
  MicroApiTensor tensor2(where->inputs[1], int64_dtype);
  MicroApiTensor tensor3(where->inputs[2], int64_dtype);
  MicroApiTensor tensor1(where->outputs[0], int64_dtype);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor2);
  tensor_mng.AddTensor(tensor3);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroWhereApiCall call_0("Where");
  EXPECT_EQ(call_0.Init(where), 0);
  call_0.AddInput(x1.id);
  call_0.AddInput(x2.id);
  call_0.AddInput(x3.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  // 从Load来源，T2=INT64(8字节)，BOOL->INT64比例=8，需要3次MaskUnPack
  EXPECT_EQ(result, std::string{"  AscendC::MicroAPI::MaskUnPack(mask_reg_0, mask_reg_0);\n"
                                "  AscendC::MicroAPI::MaskUnPack(mask_reg_0, mask_reg_0);\n"
                                "  AscendC::MicroAPI::MaskUnPack(mask_reg_0, mask_reg_0);\n"
                                "AscendC::MicroAPI::Where(vreg_1, vreg_2, vreg_3, mask_reg_0);\n"});
}

// 补充测试：Compare T1=FLOAT（4字节），T2=INT16
TEST(CodegenKernel, WhereMicroApiCall_CompareFloatToWhere_T2Int16_MaskReg) {
  ge::AscGraph graph("test_graph");

  auto s0 = ge::Symbol(16);
  auto s1 = ge::Symbol(8);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Data y_op("y", graph);
  Data z_op("z", graph);
  Data w_op("w", graph);
  ge::ascir_op::Le le_op("le");
  ge::ascir_op::Where where_op("where");
  graph.AddNode(le_op);
  graph.AddNode(where_op);

  le_op.x1 = x_op.y;
  le_op.x2 = y_op.y;
  le_op.attr.sched.axis = {z0.id, z1.id};
  *le_op.y.axis = {z0.id, z1.id};
  *le_op.y.repeats = {s0, s1};
  *le_op.y.strides = {s1, One};
  where_op.x1 = le_op.y;
  where_op.x2 = z_op.y;
  where_op.x3 = w_op.y;
  where_op.attr.sched.axis = {z0.id, z1.id};
  *where_op.y.axis = {z0.id, z1.id};
  *where_op.y.repeats = {s0, s1};
  *where_op.y.strides = {s1, One};

  auto le_node = graph.FindNode("le");
  le_node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  le_node->attr.api.type = ge::ApiType::kAPITypeCompute;
  le_node->attr.api.unit = ge::ComputeUnit::kUnitVector;
  le_node->attr.sched.loop_axis = z0.id;
  le_node->inputs[0].attr.dtype = ge::DT_FLOAT;
  le_node->inputs[1].attr.dtype = ge::DT_FLOAT;
  le_node->outputs[0].attr.vectorized_axis = {z1.id};
  le_node->outputs[0].attr.vectorized_strides = {One};
  le_node->outputs[0].attr.dtype = ge::DT_BOOL;
  le_node->outputs[0].attr.mem.position = ge::Position::kPositionVecCalc;
  le_node->outputs[0].attr.mem.tensor_id = 0;
  le_node->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  le_node->outputs[0].attr.que.id = 1;
  le_node->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto where = graph.FindNode("where");
  where->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  where->attr.api.type = ge::ApiType::kAPITypeCompute;
  where->attr.api.unit = ge::ComputeUnit::kUnitVector;
  where->attr.sched.loop_axis = z0.id;
  where->inputs[1].attr.dtype = ge::DT_INT16;
  where->inputs[1].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[1].attr.mem.tensor_id = 2;
  where->inputs[1].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->inputs[2].attr.dtype = ge::DT_INT16;
  where->inputs[2].attr.mem.position = ge::Position::kPositionVecIn;
  where->inputs[2].attr.mem.tensor_id = 3;
  where->inputs[2].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.vectorized_axis = {z1.id};
  where->outputs[0].attr.vectorized_strides = {One};
  where->outputs[0].attr.dtype = ge::DT_INT16;
  where->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  where->outputs[0].attr.mem.tensor_id = 1;
  where->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  where->outputs[0].attr.que.id = 2;
  where->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(le_node->outputs[0]);
  tpipe.AddTensor(where->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));

  codegen::ApiTensor x1;
  x1.id = le_node->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor x2;
  x2.id = 2;
  codegen::ApiTensor x3;
  x3.id = 3;
  codegen::ApiTensor y1;
  y1.id = where->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  std::string bool_dtype = "bool";
  std::string int16_dtype = "int16_t";
  MicroApiTensor tensor(le_node->outputs[0], bool_dtype, true);
  MicroApiTensor tensor2(where->inputs[1], int16_dtype);
  MicroApiTensor tensor3(where->inputs[2], int16_dtype);
  MicroApiTensor tensor1(where->outputs[0], int16_dtype);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor2);
  tensor_mng.AddTensor(tensor3);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroWhereApiCall call_0("Where");
  EXPECT_EQ(call_0.Init(where), 0);
  call_0.AddInput(x1.id);
  call_0.AddInput(x2.id);
  call_0.AddInput(x3.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  // T1=FLOAT(4字节) > T2=INT16(2字节)，ratio=2，需要MaskPack
  EXPECT_EQ(result, std::string{"  AscendC::MicroAPI::MaskPack(mask_reg_0, mask_reg_0);\n"
                                "AscendC::MicroAPI::Where(vreg_1, vreg_2, vreg_3, mask_reg_0);\n"});
}

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include "micro_store_api_call.h"

using namespace std;
using namespace ascir;
using namespace ge;
using namespace ge::ops;
using namespace ge::ascir_op;
using namespace codegen;

TEST(CodegenKernel, StoreMicroApiCall_Store) {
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
  Load load_op("load");
  ge::ascir_op::Store store_op("store");
  graph.AddNode(load_op);
  graph.AddNode(store_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *load_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *load_op.y.repeats = {s0, s1, s2, s3};
  *load_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};
  store_op.x = load_op.y;
  store_op.ir_attr.SetOffset(ge::Symbol(0));
  *store_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *store_op.y.repeats = {s0, s1, s2, s3};
  *store_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  load->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  load->outputs[0].attr.dtype = ge::DT_FLOAT;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  store->attr.api.type = ge::ApiType::kAPITypeCompute;
  store->attr.api.unit = ge::ComputeUnit::kUnitVector;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  store->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  store->outputs[0].attr.dtype = ge::DT_INT16;
  store->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 1;
  store->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 2;
  store->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(store->outputs[0]);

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
  codegen::ApiTensor y1;
  y1.id = store->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  auto tensor_load = load->GetName() + "_" + load->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor(load->outputs[0], tensor_load);
  auto tensor_store = store->GetName() + "_" + store->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor1(store->outputs[0], tensor_store);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroStoreApiCall call_0("Store");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.AddInput(x1.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  printf("res: %s\n", result.c_str());
  EXPECT_EQ(result, std::string{"AscendC::MicroAPI::StoreAlign(local_1 + offset, vreg_0, p_reg);\n"});
}

TEST(CodegenKernel, LoadMicroApiCall_Store_Cast_in16_out8) {
  ge::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Load load_op("load");
  Abs abs_op("abs");
  ge::ascir_op::Cast cast_op("cast");
  ge::ascir_op::Store store_op("store");
  graph.AddNode(load_op);
  graph.AddNode(abs_op);
  graph.AddNode(cast_op);
  graph.AddNode(store_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id};
  *load_op.y.axis = {z0.id, z1.id};
  *load_op.y.repeats = {s0, s1};
  *load_op.y.strides = {s1, One};

  abs_op.x = load_op.y;
  abs_op.attr.sched.axis = {z0.id, z1.id};
  *abs_op.y.axis = {z0.id, z1.id};
  *abs_op.y.repeats = {s0, s1};
  *abs_op.y.strides = {s1, One};

  cast_op.x = abs_op.y;
  *cast_op.y.axis = {z0.id, z1.id};
  *cast_op.y.repeats = {s0, s1};
  *cast_op.y.strides = {s1, One};

  store_op.x = cast_op.y;
  store_op.ir_attr.SetOffset(ge::Symbol(0));
  *store_op.y.axis = {z0.id, z1.id};
  *store_op.y.repeats = {s0, s1};
  *store_op.y.strides = {s1, One};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z1.id};
  load->outputs[0].attr.vectorized_strides = {One};
  load->outputs[0].attr.dtype = ge::DT_INT16;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto abs = graph.FindNode("abs");
  abs->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  abs->attr.api.type = ge::ApiType::kAPITypeCompute;
  abs->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  abs->attr.sched.loop_axis = z0.id;
  abs->outputs[0].attr.vectorized_axis = {z1.id};
  abs->outputs[0].attr.vectorized_strides = {One};
  abs->outputs[0].attr.dtype = ge::DT_INT16;
  abs->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  abs->outputs[0].attr.mem.tensor_id = 1;
  abs->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  abs->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  abs->outputs[0].attr.que.id = 2;
  abs->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto cast = graph.FindNode("cast");
  cast->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  cast->attr.api.type = ge::ApiType::kAPITypeCompute;
  cast->attr.api.unit = ge::ComputeUnit::kUnitVector;
  cast->attr.sched.loop_axis = z0.id;
  cast->outputs[0].attr.vectorized_axis = {z1.id};
  cast->outputs[0].attr.vectorized_strides = {One};
  cast->outputs[0].attr.dtype = ge::DT_INT8;
  cast->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  cast->outputs[0].attr.mem.tensor_id = 2;
  cast->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  cast->outputs[0].attr.que.id = 3;
  cast->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  store->attr.api.type = ge::ApiType::kAPITypeCompute;
  store->attr.api.unit = ge::ComputeUnit::kUnitVector;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.vectorized_axis = {z1.id};
  store->outputs[0].attr.vectorized_strides = {One};
  store->outputs[0].attr.dtype = ge::DT_INT8;
  store->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 3;
  store->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 4;
  store->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(cast->outputs[0]);
  tpipe.AddTensor(store->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));
  std::vector<ge::AxisId> current_axis;
  current_axis.push_back(z0.id);

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = store->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  auto tensor_load = load->GetName() + "_" + load->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor(load->outputs[0], tensor_load);
  auto tensor_store = store->GetName() + "_" + store->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor1(store->outputs[0], tensor_store);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroStoreApiCall call_0("Store");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.AddInput(x1.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  EXPECT_EQ(result, std::string{
    "AscendC::MicroAPI::StoreAlign<int16_t, AscendC::MicroAPI::StoreDist::DIST_PACK_B16>(local_3 + offset, "
    "vreg_0, p_reg);\n"
  });
}

TEST(CodegenKernel, LoadMicroApiCall_Store_Cast_in32_out16) {
  ge::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Load load_op("load");
  Abs abs_op("abs");
  ge::ascir_op::Cast cast_op("cast");
  ge::ascir_op::Store store_op("store");
  graph.AddNode(load_op);
  graph.AddNode(abs_op);
  graph.AddNode(cast_op);
  graph.AddNode(store_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id};
  *load_op.y.axis = {z0.id, z1.id};
  *load_op.y.repeats = {s0, s1};
  *load_op.y.strides = {s1, One};

  abs_op.x = load_op.y;
  abs_op.attr.sched.axis = {z0.id, z1.id};
  *abs_op.y.axis = {z0.id, z1.id};
  *abs_op.y.repeats = {s0, s1};
  *abs_op.y.strides = {s1, One};

  cast_op.x = abs_op.y;
  *cast_op.y.axis = {z0.id, z1.id};
  *cast_op.y.repeats = {s0, s1};
  *cast_op.y.strides = {s1, One};

  store_op.x = cast_op.y;
  store_op.ir_attr.SetOffset(ge::Symbol(0));
  *store_op.y.axis = {z0.id, z1.id};
  *store_op.y.repeats = {s0, s1};
  *store_op.y.strides = {s1, One};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z1.id};
  load->outputs[0].attr.vectorized_strides = {One};
  load->outputs[0].attr.dtype = ge::DT_INT32;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto abs = graph.FindNode("abs");
  abs->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  abs->attr.api.type = ge::ApiType::kAPITypeCompute;
  abs->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  abs->attr.sched.loop_axis = z0.id;
  abs->outputs[0].attr.vectorized_axis = {z1.id};
  abs->outputs[0].attr.vectorized_strides = {One};
  abs->outputs[0].attr.dtype = ge::DT_INT32;
  abs->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  abs->outputs[0].attr.mem.tensor_id = 1;
  abs->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  abs->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  abs->outputs[0].attr.que.id = 2;
  abs->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto cast = graph.FindNode("cast");
  cast->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  cast->attr.api.type = ge::ApiType::kAPITypeCompute;
  cast->attr.api.unit = ge::ComputeUnit::kUnitVector;
  cast->attr.sched.loop_axis = z0.id;
  cast->outputs[0].attr.vectorized_axis = {z1.id};
  cast->outputs[0].attr.vectorized_strides = {One};
  cast->outputs[0].attr.dtype = ge::DT_INT16;
  cast->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  cast->outputs[0].attr.mem.tensor_id = 2;
  cast->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  cast->outputs[0].attr.que.id = 3;
  cast->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  store->attr.api.type = ge::ApiType::kAPITypeCompute;
  store->attr.api.unit = ge::ComputeUnit::kUnitVector;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.vectorized_axis = {z1.id};
  store->outputs[0].attr.vectorized_strides = {One};
  store->outputs[0].attr.dtype = ge::DT_INT16;
  store->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 3;
  store->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 4;
  store->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(cast->outputs[0]);
  tpipe.AddTensor(store->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));
  std::vector<ge::AxisId> current_axis;
  current_axis.push_back(z0.id);

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = store->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  auto tensor_load = load->GetName() + "_" + load->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor(load->outputs[0], tensor_load);
  auto tensor_store = store->GetName() + "_" + store->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor1(store->outputs[0], tensor_store);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroStoreApiCall call_0("Store");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.AddInput(x1.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  EXPECT_EQ(result, std::string{
    "AscendC::MicroAPI::StoreAlign<int32_t, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(local_3 + offset, "
    "vreg_0, p_reg);\n"
  });
}

TEST(CodegenKernel, LoadMicroApiCall_Store_Cast_in64_out32) {
  ge::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Load load_op("load");
  Abs abs_op("abs");
  ge::ascir_op::Cast cast_op("cast");
  ge::ascir_op::Store store_op("store");
  graph.AddNode(load_op);
  graph.AddNode(abs_op);
  graph.AddNode(cast_op);
  graph.AddNode(store_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id};
  *load_op.y.axis = {z0.id, z1.id};
  *load_op.y.repeats = {s0, s1};
  *load_op.y.strides = {s1, One};

  abs_op.x = load_op.y;
  abs_op.attr.sched.axis = {z0.id, z1.id};
  *abs_op.y.axis = {z0.id, z1.id};
  *abs_op.y.repeats = {s0, s1};
  *abs_op.y.strides = {s1, One};

  cast_op.x = abs_op.y;
  *cast_op.y.axis = {z0.id, z1.id};
  *cast_op.y.repeats = {s0, s1};
  *cast_op.y.strides = {s1, One};

  store_op.x = cast_op.y;
  store_op.ir_attr.SetOffset(ge::Symbol(0));
  *store_op.y.axis = {z0.id, z1.id};
  *store_op.y.repeats = {s0, s1};
  *store_op.y.strides = {s1, One};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z1.id};
  load->outputs[0].attr.vectorized_strides = {One};
  load->outputs[0].attr.dtype = ge::DT_INT64;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto abs = graph.FindNode("abs");
  abs->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  abs->attr.api.type = ge::ApiType::kAPITypeCompute;
  abs->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  abs->attr.sched.loop_axis = z0.id;
  abs->outputs[0].attr.vectorized_axis = {z1.id};
  abs->outputs[0].attr.vectorized_strides = {One};
  abs->outputs[0].attr.dtype = ge::DT_INT64;
  abs->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  abs->outputs[0].attr.mem.tensor_id = 1;
  abs->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  abs->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  abs->outputs[0].attr.que.id = 2;
  abs->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto cast = graph.FindNode("cast");
  cast->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  cast->attr.api.type = ge::ApiType::kAPITypeCompute;
  cast->attr.api.unit = ge::ComputeUnit::kUnitVector;
  cast->attr.sched.loop_axis = z0.id;
  cast->outputs[0].attr.vectorized_axis = {z1.id};
  cast->outputs[0].attr.vectorized_strides = {One};
  cast->outputs[0].attr.dtype = ge::DT_INT32;
  cast->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  cast->outputs[0].attr.mem.tensor_id = 2;
  cast->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  cast->outputs[0].attr.que.id = 3;
  cast->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  store->attr.api.type = ge::ApiType::kAPITypeCompute;
  store->attr.api.unit = ge::ComputeUnit::kUnitVector;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.vectorized_axis = {z1.id};
  store->outputs[0].attr.vectorized_strides = {One};
  store->outputs[0].attr.dtype = ge::DT_INT32;
  store->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 3;
  store->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 4;
  store->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(cast->outputs[0]);
  tpipe.AddTensor(store->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));
  std::vector<ge::AxisId> current_axis;
  current_axis.push_back(z0.id);

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = store->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  auto tensor_load = load->GetName() + "_" + load->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor(load->outputs[0], tensor_load);
  auto tensor_store = store->GetName() + "_" + store->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor1(store->outputs[0], tensor_store);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroStoreApiCall call_0("Store");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.AddInput(x1.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  EXPECT_EQ(result, std::string{
    "AscendC::MicroAPI::StoreAlign<int64_t, AscendC::MicroAPI::StoreDist::DIST_PACK_B64>(local_3 + offset, "
    "vreg_0, p_reg);\n"
  });
}

TEST(CodegenKernel, LoadMicroApiCall_Store_Cast_in32_out8) {
  ge::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Load load_op("load");
  Abs abs_op("abs");
  ge::ascir_op::Cast cast_op("cast");
  ge::ascir_op::Store store_op("store");
  graph.AddNode(load_op);
  graph.AddNode(abs_op);
  graph.AddNode(cast_op);
  graph.AddNode(store_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id};
  *load_op.y.axis = {z0.id, z1.id};
  *load_op.y.repeats = {s0, s1};
  *load_op.y.strides = {s1, One};

  abs_op.x = load_op.y;
  abs_op.attr.sched.axis = {z0.id, z1.id};
  *abs_op.y.axis = {z0.id, z1.id};
  *abs_op.y.repeats = {s0, s1};
  *abs_op.y.strides = {s1, One};

  cast_op.x = abs_op.y;
  *cast_op.y.axis = {z0.id, z1.id};
  *cast_op.y.repeats = {s0, s1};
  *cast_op.y.strides = {s1, One};

  store_op.x = cast_op.y;
  store_op.ir_attr.SetOffset(ge::Symbol(0));
  *store_op.y.axis = {z0.id, z1.id};
  *store_op.y.repeats = {s0, s1};
  *store_op.y.strides = {s1, One};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z1.id};
  load->outputs[0].attr.vectorized_strides = {One};
  load->outputs[0].attr.dtype = ge::DT_INT32;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto abs = graph.FindNode("abs");
  abs->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  abs->attr.api.type = ge::ApiType::kAPITypeCompute;
  abs->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  abs->attr.sched.loop_axis = z0.id;
  abs->outputs[0].attr.vectorized_axis = {z1.id};
  abs->outputs[0].attr.vectorized_strides = {One};
  abs->outputs[0].attr.dtype = ge::DT_INT32;
  abs->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  abs->outputs[0].attr.mem.tensor_id = 1;
  abs->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  abs->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  abs->outputs[0].attr.que.id = 2;
  abs->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto cast = graph.FindNode("cast");
  cast->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  cast->attr.api.type = ge::ApiType::kAPITypeCompute;
  cast->attr.api.unit = ge::ComputeUnit::kUnitVector;
  cast->attr.sched.loop_axis = z0.id;
  cast->outputs[0].attr.vectorized_axis = {z1.id};
  cast->outputs[0].attr.vectorized_strides = {One};
  cast->outputs[0].attr.dtype = ge::DT_INT8;
  cast->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  cast->outputs[0].attr.mem.tensor_id = 2;
  cast->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  cast->outputs[0].attr.que.id = 3;
  cast->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  store->attr.api.type = ge::ApiType::kAPITypeCompute;
  store->attr.api.unit = ge::ComputeUnit::kUnitVector;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.vectorized_axis = {z1.id};
  store->outputs[0].attr.vectorized_strides = {One};
  store->outputs[0].attr.dtype = ge::DT_INT8;
  store->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 3;
  store->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 4;
  store->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(cast->outputs[0]);
  tpipe.AddTensor(store->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));
  std::vector<ge::AxisId> current_axis;
  current_axis.push_back(z0.id);

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = store->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  auto tensor_load = load->GetName() + "_" + load->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor(load->outputs[0], tensor_load);
  auto tensor_store = store->GetName() + "_" + store->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor1(store->outputs[0], tensor_store);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroStoreApiCall call_0("Store");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.AddInput(x1.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  EXPECT_EQ(result, std::string{
    "AscendC::MicroAPI::StoreAlign<int32_t, AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(local_3 + offset, "
    "vreg_0, p_reg);\n"
  });
}

TEST(CodegenKernel, LoadMicroApiCall_Store_Out_Int8) {
  ge::AscGraph graph("test_graph");

  auto z0 = graph.CreateAxis("z0", One);

  Data x_op("x", graph);
  Load load_op("load");
  Abs abs_op("abs");
  ge::ascir_op::Store store_op("store");
  graph.AddNode(load_op);
  graph.AddNode(abs_op);
  graph.AddNode(store_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id};
  *load_op.y.axis = {z0.id};
  *load_op.y.repeats = {One};
  *load_op.y.strides = {Zero};

  abs_op.x = load_op.y;
  abs_op.attr.sched.axis = {z0.id};
  *abs_op.y.axis = {z0.id};
  *abs_op.y.repeats = {One};
  *abs_op.y.strides = {Zero};

  store_op.x = abs_op.y;
  store_op.ir_attr.SetOffset(ge::Symbol(0));
  *store_op.y.axis = {z0.id};
  *store_op.y.repeats = {One};
  *store_op.y.strides = {Zero};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z0.id};
  load->outputs[0].attr.vectorized_strides = {Zero};
  load->outputs[0].attr.dtype = ge::DT_INT8;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto abs = graph.FindNode("abs");
  abs->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  abs->attr.api.type = ge::ApiType::kAPITypeCompute;
  abs->attr.api.unit = ge::ComputeUnit::kUnitVector;
  abs->attr.sched.loop_axis = z0.id;
  abs->outputs[0].attr.vectorized_axis = {z0.id};
  abs->outputs[0].attr.vectorized_strides = {Zero};
  abs->outputs[0].attr.dtype = ge::DT_INT8;
  abs->outputs[0].attr.mem.position = ge::Position::kPositionVecCalc;
  abs->outputs[0].attr.mem.tensor_id = 1;
  abs->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  abs->outputs[0].attr.que.id = 2;
  abs->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = ge::ComputeType::kComputeStore;
  store->attr.api.type = ge::ApiType::kAPITypeCompute;
  store->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.vectorized_axis = {z0.id};
  store->outputs[0].attr.vectorized_strides = {Zero};
  store->outputs[0].attr.dtype = ge::DT_INT8;
  store->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 2;
  store->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 3;
  store->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->inputs[0]);
  tpipe.AddTensor(store->outputs[0]);

  tiler.AddAxis(z0);
  std::vector<ge::AxisId> current_axis;

  codegen::ApiTensor x1;
  x1.id = abs->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = store->outputs[0].attr.mem.tensor_id;

  codegen::CallParam cp = {"p_reg", "offset"};
  auto tensor_load = load->GetName() + "_" + load->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor(load->outputs[0], tensor_load);
  auto tensor_abs = abs->GetName() + "_" + abs->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor1(abs->outputs[0], tensor_abs);

  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroStoreApiCall call_0("Store");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.AddInput(x1.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  EXPECT_EQ(result, std::string{
    "AscendC::MicroAPI::StoreAlign<int8_t, AscendC::MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B8>(local_2 + offset, vreg_1,"
    " p_reg);\n"
  });
}

TEST(CodegenKernel, LoadMicroApiCall_Store_Out_Half) {
  ge::AscGraph graph("test_graph");

  auto z0 = graph.CreateAxis("z0", One);

  Data x_op("x", graph);
  Load load_op("load");
  Abs abs_op("abs");
  ge::ascir_op::Store store_op("store");
  graph.AddNode(load_op);
  graph.AddNode(abs_op);
  graph.AddNode(store_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id};
  *load_op.y.axis = {z0.id};
  *load_op.y.repeats = {One};
  *load_op.y.strides = {Zero};

  abs_op.x = load_op.y;
  abs_op.attr.sched.axis = {z0.id};
  *abs_op.y.axis = {z0.id};
  *abs_op.y.repeats = {One};
  *abs_op.y.strides = {Zero};

  store_op.x = abs_op.y;
  store_op.ir_attr.SetOffset(ge::Symbol(0));
  *store_op.y.axis = {z0.id};
  *store_op.y.repeats = {One};
  *store_op.y.strides = {Zero};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z0.id};
  load->outputs[0].attr.vectorized_strides = {Zero};
  load->outputs[0].attr.dtype = ge::DT_FLOAT16;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto abs = graph.FindNode("abs");
  abs->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  abs->attr.api.type = ge::ApiType::kAPITypeCompute;
  abs->attr.api.unit = ge::ComputeUnit::kUnitVector;
  abs->attr.sched.loop_axis = z0.id;
  abs->outputs[0].attr.vectorized_axis = {z0.id};
  abs->outputs[0].attr.vectorized_strides = {Zero};
  abs->outputs[0].attr.dtype = ge::DT_FLOAT16;
  abs->outputs[0].attr.mem.position = ge::Position::kPositionVecCalc;
  abs->outputs[0].attr.mem.tensor_id = 1;
  abs->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  abs->outputs[0].attr.que.id = 2;
  abs->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = ge::ComputeType::kComputeStore;
  store->attr.api.type = ge::ApiType::kAPITypeCompute;
  store->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.vectorized_axis = {z0.id};
  store->outputs[0].attr.vectorized_strides = {Zero};
  store->outputs[0].attr.dtype = ge::DT_FLOAT16;
  store->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 2;
  store->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 3;
  store->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->inputs[0]);
  tpipe.AddTensor(store->outputs[0]);

  tiler.AddAxis(z0);
  std::vector<ge::AxisId> current_axis;

  codegen::ApiTensor x1;
  x1.id = abs->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = store->outputs[0].attr.mem.tensor_id;

  codegen::CallParam cp = {"p_reg", "offset"};
  auto tensor_load = load->GetName() + "_" + load->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor(load->outputs[0], tensor_load);
  auto tensor_abs = abs->GetName() + "_" + abs->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor1(abs->outputs[0], tensor_abs);

  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroStoreApiCall call_0("Store");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.AddInput(x1.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  EXPECT_EQ(result, std::string{
    "AscendC::MicroAPI::StoreAlign<half, AscendC::MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>(local_2 + offset, vreg_1,"
    " p_reg);\n"
  });
}

TEST(CodegenKernel, LoadMicroApiCall_Store_Out_Float) {
  ge::AscGraph graph("test_graph");

  auto z0 = graph.CreateAxis("z0", One);

  Data x_op("x", graph);
  Load load_op("load");
  Abs abs_op("abs");
  ge::ascir_op::Store store_op("store");
  graph.AddNode(load_op);
  graph.AddNode(abs_op);
  graph.AddNode(store_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id};
  *load_op.y.axis = {z0.id};
  *load_op.y.repeats = {One};
  *load_op.y.strides = {Zero};

  abs_op.x = load_op.y;
  abs_op.attr.sched.axis = {z0.id};
  *abs_op.y.axis = {z0.id};
  *abs_op.y.repeats = {One};
  *abs_op.y.strides = {Zero};

  store_op.x = abs_op.y;
  store_op.ir_attr.SetOffset(ge::Symbol(0));
  *store_op.y.axis = {z0.id};
  *store_op.y.repeats = {One};
  *store_op.y.strides = {Zero};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z0.id};
  load->outputs[0].attr.vectorized_strides = {Zero};
  load->outputs[0].attr.dtype = ge::DT_FLOAT;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto abs = graph.FindNode("abs");
  abs->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  abs->attr.api.type = ge::ApiType::kAPITypeCompute;
  abs->attr.api.unit = ge::ComputeUnit::kUnitVector;
  abs->attr.sched.loop_axis = z0.id;
  abs->outputs[0].attr.vectorized_axis = {z0.id};
  abs->outputs[0].attr.vectorized_strides = {Zero};
  abs->outputs[0].attr.dtype = ge::DT_FLOAT;
  abs->outputs[0].attr.mem.position = ge::Position::kPositionVecCalc;
  abs->outputs[0].attr.mem.tensor_id = 1;
  abs->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  abs->outputs[0].attr.que.id = 2;
  abs->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = ge::ComputeType::kComputeStore;
  store->attr.api.type = ge::ApiType::kAPITypeCompute;
  store->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.vectorized_axis = {z0.id};
  store->outputs[0].attr.vectorized_strides = {Zero};
  store->outputs[0].attr.dtype = ge::DT_FLOAT;
  store->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 2;
  store->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 3;
  store->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->inputs[0]);
  tpipe.AddTensor(store->outputs[0]);

  tiler.AddAxis(z0);
  std::vector<ge::AxisId> current_axis;

  codegen::ApiTensor x1;
  x1.id = abs->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = store->outputs[0].attr.mem.tensor_id;

  codegen::CallParam cp = {"p_reg", "offset"};
  auto tensor_load = load->GetName() + "_" + load->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor(load->outputs[0], tensor_load);
  auto tensor_abs = abs->GetName() + "_" + abs->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor1(abs->outputs[0], tensor_abs);

  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroStoreApiCall call_0("Store");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.AddInput(x1.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  EXPECT_EQ(result, std::string{
    "AscendC::MicroAPI::StoreAlign<float, AscendC::MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(local_2 + offset, vreg_1,"
    " p_reg);\n"
  });
}

// ==================== MicroStoreApiCall MaskReg 测试用例 ====================

TEST(CodegenKernel, StoreMicroApiCall_CompareInt16ToStore_MaskReg) {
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
  ge::ascir_op::Ge ge_op("ge");
  ge::ascir_op::Store store_op("store");
  graph.AddNode(ge_op);
  graph.AddNode(store_op);

  ge_op.x1 = x_op.y;
  ge_op.x2 = y_op.y;
  ge_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *ge_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *ge_op.y.repeats = {s0, s1, s2, s3};
  *ge_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};
  store_op.x = ge_op.y;
  store_op.ir_attr.SetOffset(ge::Symbol(0));
  *store_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *store_op.y.repeats = {s0, s1, s2, s3};
  *store_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};

  auto ge_node = graph.FindNode("ge");
  ge_node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  ge_node->attr.api.type = ge::ApiType::kAPITypeCompute;
  ge_node->attr.api.unit = ge::ComputeUnit::kUnitVector;
  ge_node->attr.sched.loop_axis = z0.id;
  ge_node->inputs[0].attr.dtype = ge::DT_INT16;
  ge_node->inputs[1].attr.dtype = ge::DT_INT16;
  ge_node->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  ge_node->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  ge_node->outputs[0].attr.dtype = ge::DT_BOOL;
  ge_node->outputs[0].attr.mem.position = ge::Position::kPositionVecCalc;
  ge_node->outputs[0].attr.mem.tensor_id = 0;
  ge_node->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  ge_node->outputs[0].attr.que.id = 1;
  ge_node->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  store->attr.api.type = ge::ApiType::kAPITypeCompute;
  store->attr.api.unit = ge::ComputeUnit::kUnitVector;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  store->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  store->outputs[0].attr.dtype = ge::DT_BOOL;
  store->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 1;
  store->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 2;
  store->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(ge_node->outputs[0]);
  tpipe.AddTensor(store->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  tiler.AddAxis(z3);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));
  tiler.AddSizeVar(ge::SizeVar(s2));
  tiler.AddSizeVar(ge::SizeVar(s3));

  codegen::ApiTensor x1;
  x1.id = ge_node->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = store->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  auto tensor_ge = ge_node->GetName() + "_" + ge_node->GetOpDesc()->GetOutputNameByIndex(0);
  std::string dtype_name = "bool";
  MicroApiTensor tensor(ge_node->outputs[0], dtype_name, true);
  auto tensor_store = store->GetName() + "_" + store->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor1(store->outputs[0], dtype_name);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroStoreApiCall call_0("Store");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.AddInput(x1.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  EXPECT_EQ(result, std::string{"  AscendC::MicroAPI::MaskPack(mask_reg_0, mask_reg_0);\n"
                                "AscendC::MicroAPI::StoreAlign(local_1 + offset, mask_reg_0);\n"});
}

TEST(CodegenKernel, StoreMicroApiCall_CompareInt32ToStore_MaskReg) {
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
  ge::ascir_op::Eq eq_op("eq");
  ge::ascir_op::Store store_op("store");
  graph.AddNode(eq_op);
  graph.AddNode(store_op);

  eq_op.x1 = x_op.y;
  eq_op.x2 = y_op.y;
  eq_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *eq_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *eq_op.y.repeats = {s0, s1, s2, s3};
  *eq_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};
  store_op.x = eq_op.y;
  store_op.ir_attr.SetOffset(ge::Symbol(0));
  *store_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *store_op.y.repeats = {s0, s1, s2, s3};
  *store_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};

  auto eq_node = graph.FindNode("eq");
  eq_node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  eq_node->attr.api.type = ge::ApiType::kAPITypeCompute;
  eq_node->attr.api.unit = ge::ComputeUnit::kUnitVector;
  eq_node->attr.sched.loop_axis = z0.id;
  eq_node->inputs[0].attr.dtype = ge::DT_INT32;
  eq_node->inputs[1].attr.dtype = ge::DT_INT32;
  eq_node->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  eq_node->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  eq_node->outputs[0].attr.dtype = ge::DT_BOOL;
  eq_node->outputs[0].attr.mem.position = ge::Position::kPositionVecCalc;
  eq_node->outputs[0].attr.mem.tensor_id = 0;
  eq_node->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  eq_node->outputs[0].attr.que.id = 1;
  eq_node->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  store->attr.api.type = ge::ApiType::kAPITypeCompute;
  store->attr.api.unit = ge::ComputeUnit::kUnitVector;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  store->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  store->outputs[0].attr.dtype = ge::DT_BOOL;
  store->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 1;
  store->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 2;
  store->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(eq_node->outputs[0]);
  tpipe.AddTensor(store->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  tiler.AddAxis(z3);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));
  tiler.AddSizeVar(ge::SizeVar(s2));
  tiler.AddSizeVar(ge::SizeVar(s3));

  codegen::ApiTensor x1;
  x1.id = eq_node->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = store->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  auto tensor_eq = eq_node->GetName() + "_" + eq_node->GetOpDesc()->GetOutputNameByIndex(0);
  std::string dtype_name = "bool";
  MicroApiTensor tensor(eq_node->outputs[0], dtype_name, true);
  auto tensor_store = store->GetName() + "_" + store->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor1(store->outputs[0], dtype_name);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroStoreApiCall call_0("Store");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.AddInput(x1.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  EXPECT_EQ(result, std::string{"  AscendC::MicroAPI::MaskPack(mask_reg_0, mask_reg_0);\n"
                                "  AscendC::MicroAPI::MaskPack(mask_reg_0, mask_reg_0);\n"
                                "AscendC::MicroAPI::StoreAlign(local_1 + offset, mask_reg_0);\n"});
}

TEST(CodegenKernel, StoreMicroApiCall_CompareInt64ToStore_MaskReg) {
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
  ge::ascir_op::Gt gt_op("gt");
  ge::ascir_op::Store store_op("store");
  graph.AddNode(gt_op);
  graph.AddNode(store_op);

  gt_op.x1 = x_op.y;
  gt_op.x2 = y_op.y;
  gt_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *gt_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *gt_op.y.repeats = {s0, s1, s2, s3};
  *gt_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};
  store_op.x = gt_op.y;
  store_op.ir_attr.SetOffset(ge::Symbol(0));
  *store_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *store_op.y.repeats = {s0, s1, s2, s3};
  *store_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};

  auto gt_node = graph.FindNode("gt");
  gt_node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  gt_node->attr.api.type = ge::ApiType::kAPITypeCompute;
  gt_node->attr.api.unit = ge::ComputeUnit::kUnitVector;
  gt_node->attr.sched.loop_axis = z0.id;
  gt_node->inputs[0].attr.dtype = ge::DT_INT64;
  gt_node->inputs[1].attr.dtype = ge::DT_INT64;
  gt_node->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  gt_node->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  gt_node->outputs[0].attr.dtype = ge::DT_BOOL;
  gt_node->outputs[0].attr.mem.position = ge::Position::kPositionVecCalc;
  gt_node->outputs[0].attr.mem.tensor_id = 0;
  gt_node->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  gt_node->outputs[0].attr.que.id = 1;
  gt_node->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  store->attr.api.type = ge::ApiType::kAPITypeCompute;
  store->attr.api.unit = ge::ComputeUnit::kUnitVector;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  store->outputs[0].attr.vectorized_strides = {ge::Symbol(8), ge::Symbol(2), One};
  store->outputs[0].attr.dtype = ge::DT_BOOL;
  store->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 1;
  store->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 2;
  store->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(gt_node->outputs[0]);
  tpipe.AddTensor(store->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  tiler.AddAxis(z3);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));
  tiler.AddSizeVar(ge::SizeVar(s2));
  tiler.AddSizeVar(ge::SizeVar(s3));

  codegen::ApiTensor x1;
  x1.id = gt_node->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = store->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  auto tensor_gt = gt_node->GetName() + "_" + gt_node->GetOpDesc()->GetOutputNameByIndex(0);
  std::string dtype_name = "bool";
  MicroApiTensor tensor(gt_node->outputs[0], dtype_name, true);
  auto tensor_store = store->GetName() + "_" + store->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor1(store->outputs[0], dtype_name);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroStoreApiCall call_0("Store");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.AddInput(x1.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  EXPECT_EQ(result, std::string{"  AscendC::MicroAPI::MaskPack(mask_reg_0, mask_reg_0);\n"
                                "  AscendC::MicroAPI::MaskPack(mask_reg_0, mask_reg_0);\n"
                                "  AscendC::MicroAPI::MaskPack(mask_reg_0, mask_reg_0);\n"
                                "AscendC::MicroAPI::StoreAlign(local_1 + offset, mask_reg_0);\n"});
}

TEST(CodegenKernel, StoreMicroApiCall_MaskRegNotFromCompare_ReturnError) {
  ge::AscGraph graph("test_graph");

  auto s0 = ge::Symbol(16);
  auto s1 = ge::Symbol(8);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Load load_op("load");
  ge::ascir_op::Store store_op("store");
  graph.AddNode(load_op);
  graph.AddNode(store_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id};
  *load_op.y.axis = {z0.id, z1.id};
  *load_op.y.repeats = {s0, s1};
  *load_op.y.strides = {s1, One};
  store_op.x = load_op.y;
  store_op.ir_attr.SetOffset(ge::Symbol(0));
  *store_op.y.axis = {z0.id, z1.id};
  *store_op.y.repeats = {s0, s1};
  *store_op.y.strides = {s1, One};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.dtype = ge::DT_INT32;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  store->attr.api.type = ge::ApiType::kAPITypeCompute;
  store->attr.api.unit = ge::ComputeUnit::kUnitVector;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.dtype = ge::DT_INT32;
  store->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 1;
  store->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 2;
  store->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(store->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = store->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  auto tensor_load = load->GetName() + "_" + load->GetOpDesc()->GetOutputNameByIndex(0);
  std::string dtype_name = "int32_t";
  MicroApiTensor tensor(load->outputs[0], dtype_name, true);
  auto tensor_store = store->GetName() + "_" + store->GetOpDesc()->GetOutputNameByIndex(0);
  MicroApiTensor tensor1(store->outputs[0], dtype_name);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroStoreApiCall call_0("Store");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.AddInput(x1.id);
  call_0.AddOutput(y1.id);

  std::string result;
  // 预期返回错误，因为Store的输入是MaskReg但不是来自compare
  // GE_ASSERT_TRUE在失败时返回ErrorResult，不会终止进程
  EXPECT_NE(call_0.Generate(tensor_mng, tpipe, cp, result), ge::SUCCESS);
}

// ==================== 补充测试用例：覆盖缺失场景 ====================

// 补充测试：Compare输入为INT8类型（最小位宽，无MaskPack）
TEST(CodegenKernel, StoreMicroApiCall_CompareInt8ToStore_MaskReg) {
  ge::AscGraph graph("test_graph");

  auto s0 = ge::Symbol(16);
  auto s1 = ge::Symbol(8);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Data y_op("y", graph);
  ge::ascir_op::Lt lt_op("lt");
  ge::ascir_op::Store store_op("store");
  graph.AddNode(lt_op);
  graph.AddNode(store_op);

  lt_op.x1 = x_op.y;
  lt_op.x2 = y_op.y;
  lt_op.attr.sched.axis = {z0.id, z1.id};
  *lt_op.y.axis = {z0.id, z1.id};
  *lt_op.y.repeats = {s0, s1};
  *lt_op.y.strides = {s1, One};
  store_op.x = lt_op.y;
  store_op.ir_attr.SetOffset(ge::Symbol(0));
  *store_op.y.axis = {z0.id, z1.id};
  *store_op.y.repeats = {s0, s1};
  *store_op.y.strides = {s1, One};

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

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  store->attr.api.type = ge::ApiType::kAPITypeCompute;
  store->attr.api.unit = ge::ComputeUnit::kUnitVector;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.vectorized_axis = {z1.id};
  store->outputs[0].attr.vectorized_strides = {One};
  store->outputs[0].attr.dtype = ge::DT_BOOL;
  store->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 1;
  store->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 2;
  store->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(lt_node->outputs[0]);
  tpipe.AddTensor(store->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));

  codegen::ApiTensor x1;
  x1.id = lt_node->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = store->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  std::string dtype_name = "bool";
  MicroApiTensor tensor(lt_node->outputs[0], dtype_name, true);
  MicroApiTensor tensor1(store->outputs[0], dtype_name);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroStoreApiCall call_0("Store");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.AddInput(x1.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  // INT8类型(1字节)，compare_dtype_size_=1，pack_times=0次，不需要MaskPack
  EXPECT_EQ(result, std::string{"AscendC::MicroAPI::StoreAlign(local_1 + offset, mask_reg_0);\n"});
}

// 补充测试：Compare输入为FLOAT类型（4字节，2次MaskPack）
TEST(CodegenKernel, StoreMicroApiCall_CompareFloatToStore_MaskReg) {
  ge::AscGraph graph("test_graph");

  auto s0 = ge::Symbol(16);
  auto s1 = ge::Symbol(8);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Data y_op("y", graph);
  ge::ascir_op::Le le_op("le");
  ge::ascir_op::Store store_op("store");
  graph.AddNode(le_op);
  graph.AddNode(store_op);

  le_op.x1 = x_op.y;
  le_op.x2 = y_op.y;
  le_op.attr.sched.axis = {z0.id, z1.id};
  *le_op.y.axis = {z0.id, z1.id};
  *le_op.y.repeats = {s0, s1};
  *le_op.y.strides = {s1, One};
  store_op.x = le_op.y;
  store_op.ir_attr.SetOffset(ge::Symbol(0));
  *store_op.y.axis = {z0.id, z1.id};
  *store_op.y.repeats = {s0, s1};
  *store_op.y.strides = {s1, One};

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

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  store->attr.api.type = ge::ApiType::kAPITypeCompute;
  store->attr.api.unit = ge::ComputeUnit::kUnitVector;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.vectorized_axis = {z1.id};
  store->outputs[0].attr.vectorized_strides = {One};
  store->outputs[0].attr.dtype = ge::DT_BOOL;
  store->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 1;
  store->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 2;
  store->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(le_node->outputs[0]);
  tpipe.AddTensor(store->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));

  codegen::ApiTensor x1;
  x1.id = le_node->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = store->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  std::string dtype_name = "bool";
  MicroApiTensor tensor(le_node->outputs[0], dtype_name, true);
  MicroApiTensor tensor1(store->outputs[0], dtype_name);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroStoreApiCall call_0("Store");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.AddInput(x1.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  // FLOAT类型(4字节)，compare_dtype_size_=4，pack_times=2次
  EXPECT_EQ(result, std::string{"  AscendC::MicroAPI::MaskPack(mask_reg_0, mask_reg_0);\n"
                                "  AscendC::MicroAPI::MaskPack(mask_reg_0, mask_reg_0);\n"
                                "AscendC::MicroAPI::StoreAlign(local_1 + offset, mask_reg_0);\n"});
}

// 补充测试：Ne算子类型覆盖
TEST(CodegenKernel, StoreMicroApiCall_CompareNeToStore_MaskReg) {
  ge::AscGraph graph("test_graph");

  auto s0 = ge::Symbol(16);
  auto s1 = ge::Symbol(8);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Data y_op("y", graph);
  ge::ascir_op::Ne ne_op("ne");
  ge::ascir_op::Store store_op("store");
  graph.AddNode(ne_op);
  graph.AddNode(store_op);

  ne_op.x1 = x_op.y;
  ne_op.x2 = y_op.y;
  ne_op.attr.sched.axis = {z0.id, z1.id};
  *ne_op.y.axis = {z0.id, z1.id};
  *ne_op.y.repeats = {s0, s1};
  *ne_op.y.strides = {s1, One};
  store_op.x = ne_op.y;
  store_op.ir_attr.SetOffset(ge::Symbol(0));
  *store_op.y.axis = {z0.id, z1.id};
  *store_op.y.repeats = {s0, s1};
  *store_op.y.strides = {s1, One};

  auto ne_node = graph.FindNode("ne");
  ne_node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  ne_node->attr.api.type = ge::ApiType::kAPITypeCompute;
  ne_node->attr.api.unit = ge::ComputeUnit::kUnitVector;
  ne_node->attr.sched.loop_axis = z0.id;
  ne_node->inputs[0].attr.dtype = ge::DT_INT32;
  ne_node->inputs[1].attr.dtype = ge::DT_INT32;
  ne_node->outputs[0].attr.vectorized_axis = {z1.id};
  ne_node->outputs[0].attr.vectorized_strides = {One};
  ne_node->outputs[0].attr.dtype = ge::DT_BOOL;
  ne_node->outputs[0].attr.mem.position = ge::Position::kPositionVecCalc;
  ne_node->outputs[0].attr.mem.tensor_id = 0;
  ne_node->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  ne_node->outputs[0].attr.que.id = 1;
  ne_node->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  store->attr.api.type = ge::ApiType::kAPITypeCompute;
  store->attr.api.unit = ge::ComputeUnit::kUnitVector;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.vectorized_axis = {z1.id};
  store->outputs[0].attr.vectorized_strides = {One};
  store->outputs[0].attr.dtype = ge::DT_BOOL;
  store->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 1;
  store->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 2;
  store->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(ne_node->outputs[0]);
  tpipe.AddTensor(store->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));

  codegen::ApiTensor x1;
  x1.id = ne_node->outputs[0].attr.mem.tensor_id;
  codegen::ApiTensor y1;
  y1.id = store->outputs[0].attr.mem.tensor_id;
  codegen::CallParam cp = {"p_reg", "offset"};
  std::string dtype_name = "bool";
  MicroApiTensor tensor(ne_node->outputs[0], dtype_name, true);
  MicroApiTensor tensor1(store->outputs[0], dtype_name);
  TensorManager tensor_mng;
  tensor_mng.AddTensor(tensor);
  tensor_mng.AddTensor(tensor1);
  codegen::MicroStoreApiCall call_0("Store");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.AddInput(x1.id);
  call_0.AddOutput(y1.id);

  std::string result;
  call_0.Generate(tensor_mng, tpipe, cp, result);
  // 验证Ne算子也被正确识别为compare类算子
  EXPECT_EQ(result, std::string{"  AscendC::MicroAPI::MaskPack(mask_reg_0, mask_reg_0);\n"
                                "  AscendC::MicroAPI::MaskPack(mask_reg_0, mask_reg_0);\n"
                                "AscendC::MicroAPI::StoreAlign(local_1 + offset, mask_reg_0);\n"});
}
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
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "common_utils.h"
#include "utils/api_call_factory.h"
#include "elewise/truediv_api_call.h"

using namespace std;
using namespace ascir;
using namespace ge;
using namespace ge::ops;
using namespace ge::ascir_op;
using namespace codegen;

TEST(CodegenKernel, TrueDivExtendWhenInputIsFLOAT) {
  ge::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Data x_op2("x2", graph);
  Load load_op("load");
  Load load_op2("load2");
  ge::ascir_op::TrueDiv true_div_op("true_div");
  graph.AddNode(load_op);
  graph.AddNode(true_div_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id};
  *load_op.y.axis = {z0.id, z1.id};
  *load_op.y.repeats = {s0, s1};
  *load_op.y.strides = {s1, One};

  load_op2.x = x_op2.y;
  load_op2.attr.sched.axis = {z0.id, z1.id};
  *load_op2.y.axis = {z0.id, z1.id};
  *load_op2.y.repeats = {s0, s1};
  *load_op2.y.strides = {s1, One};

  true_div_op.x1 = load_op.y;
  true_div_op.x2 = load_op2.y;

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
  load->outputs[0].attr.dtype = ge::DT_FLOAT;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto load2 = graph.FindNode("load2");
  load2->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load2->attr.api.type = ge::ApiType::kAPITypeCompute;
  load2->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load2->attr.sched.loop_axis = z0.id;
  load2->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
  load2->outputs[0].attr.dtype = ge::DT_FLOAT;
  load2->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load2->outputs[0].attr.mem.tensor_id = 1;
  load2->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load2->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load2->outputs[0].attr.que.id = 1;
  load2->outputs[0].attr.opt.merge_scope = ge::kIdNone;


  auto true_div = graph.FindNode("true_div");
  true_div->attr.api.unit = ge::ComputeUnit::kUnitVector;
  true_div->attr.tmp_buffers = {{{ge::Symbol(8192), -1}, MemAttr(), 0}};
  true_div->outputs[0].attr.dtype = ge::DT_FLOAT;
  true_div->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  true_div->outputs[0].attr.mem.tensor_id = 2;
  true_div->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  true_div->outputs[0].attr.que.id = 2;
  true_div->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(graph);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(load2->outputs[0]);
  tpipe.AddTensor(true_div->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));

  codegen::ApiTensor x1, x2;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  x2.id = load2->outputs[0].attr.mem.tensor_id;

  codegen::TrueDivApiCall call("TrueDivExtend");
  EXPECT_EQ(call.Init(true_div), 0);
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);

  std::string result;
  call.Generate(tpipe, vector<ge::AxisId>{}, result);
  EXPECT_EQ(result, std::string{
    "TrueDivExtend<float, float>(local_2[0], local_0[0], local_1[0], local_0_actual_size, tmp_buf_0);\n"
  });
}

TEST(CodegenKernel, TrueDivExtendWhenInputIsINT32) {
  ge::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Data x_op2("x2", graph);
  Load load_op("load");
  Load load_op2("load2");
  ge::ascir_op::TrueDiv true_div_op("true_div");
  graph.AddNode(load_op);
  graph.AddNode(true_div_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id};
  *load_op.y.axis = {z0.id, z1.id};
  *load_op.y.repeats = {s0, s1};
  *load_op.y.strides = {s1, One};

  load_op2.x = x_op2.y;
  load_op2.attr.sched.axis = {z0.id, z1.id};
  *load_op2.y.axis = {z0.id, z1.id};
  *load_op2.y.repeats = {s0, s1};
  *load_op2.y.strides = {s1, One};

  true_div_op.x1 = load_op.y;
  true_div_op.x2 = load_op2.y;

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
  load->outputs[0].attr.dtype = ge::DT_INT32;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto load2 = graph.FindNode("load2");
  load2->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load2->attr.api.type = ge::ApiType::kAPITypeCompute;
  load2->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load2->attr.sched.loop_axis = z0.id;
  load2->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
  load2->outputs[0].attr.dtype = ge::DT_INT32;
  load2->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load2->outputs[0].attr.mem.tensor_id = 1;
  load2->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load2->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load2->outputs[0].attr.que.id = 1;
  load2->outputs[0].attr.opt.merge_scope = ge::kIdNone;


  auto true_div = graph.FindNode("true_div");
  true_div->attr.api.unit = ge::ComputeUnit::kUnitVector;
  true_div->attr.tmp_buffers = {{{ge::Symbol(8192), -1}, MemAttr(), 0}};
  true_div->outputs[0].attr.dtype = ge::DT_FLOAT;
  true_div->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  true_div->outputs[0].attr.mem.tensor_id = 2;
  true_div->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  true_div->outputs[0].attr.que.id = 2;
  true_div->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(graph);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(load2->outputs[0]);
  tpipe.AddTensor(true_div->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));

  codegen::ApiTensor x1, x2;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  x2.id = load2->outputs[0].attr.mem.tensor_id;

  codegen::TrueDivApiCall call("TrueDivExtend");
  EXPECT_EQ(call.Init(true_div), 0);
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);

  std::string result;
  call.Generate(tpipe, vector<ge::AxisId>{}, result);
  EXPECT_EQ(result, std::string{
    "TrueDivExtend<int32_t, float>(local_2[0], local_0[0], local_1[0], local_0_actual_size, tmp_buf_0);\n"
  });
}

TEST(CodegenKernel, TrueDivExtendsWhenInputIsFLOAT) {
  ge::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Load load_op("load");
  ge::ascir_op::TrueDiv true_div_op("true_div");
  Scalar constant_op("constant");
  constant_op.ir_attr.SetValue("1.0");
  graph.AddNode(load_op);
  graph.AddNode(true_div_op);
  graph.AddNode(constant_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id};
  *load_op.y.axis = {z0.id, z1.id};
  *load_op.y.repeats = {s0, s1};
  *load_op.y.strides = {s1, One};
  true_div_op.x2 = load_op.y;
  true_div_op.x1 = constant_op.y;

  //graph.SetInputs({x_op});

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
  load->outputs[0].attr.dtype = ge::DT_FLOAT;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;


  auto constant_node = graph.FindNode("constant");
  constant_node->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeInvalid;
  constant_node->outputs[0].attr.mem.tensor_id = 1;
  constant_node->outputs[0].attr.mem.position = ge::Position::kPositionInvalid;


  auto true_div = graph.FindNode("true_div");
  true_div->attr.api.unit = ge::ComputeUnit::kUnitVector;
  true_div->attr.tmp_buffers = {{{ge::Symbol(8192), -1}, MemAttr(), 0}};
  true_div->outputs[0].attr.dtype = ge::DT_FLOAT;
  true_div->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  true_div->outputs[0].attr.mem.tensor_id = 2;
  true_div->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  true_div->outputs[0].attr.que.id = 2;
  true_div->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(graph);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(true_div->outputs[0]);
  tpipe.AddTensor("1.0", constant_node->outputs[0], "const_y");

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));

  codegen::ApiTensor x1, x2;
  x2.id = constant_node->outputs[0].attr.mem.tensor_id;
  x1.id = load->outputs[0].attr.mem.tensor_id;

  codegen::TrueDivApiCall call("TrueDivExtend");
  EXPECT_EQ(call.Init(true_div), 0);
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);

  std::string result;
  call.Generate(tpipe, vector<ge::AxisId>{}, result);
  EXPECT_EQ(result, std::string{
    "TrueDivExtends<float, float, true>(local_2[0], local_0[0], (float)1.0, local_0_actual_size, tmp_buf_0);\n"
  });
}

TEST(CodegenKernel, TrueDivExtendsWhenInputIsINT32) {
  ge::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Load load_op("load");
  ge::ascir_op::TrueDiv true_div_op("true_div");
  Scalar constant_op("constant");
  constant_op.ir_attr.SetValue("1");
  graph.AddNode(load_op);
  graph.AddNode(true_div_op);
  graph.AddNode(constant_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id};
  *load_op.y.axis = {z0.id, z1.id};
  *load_op.y.repeats = {s0, s1};
  *load_op.y.strides = {s1, One};
  true_div_op.x2 = load_op.y;
  true_div_op.x1 = constant_op.y;

  //graph.SetInputs({x_op});

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
  load->outputs[0].attr.dtype = ge::DT_INT32;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;


  auto constant_node = graph.FindNode("constant");
  constant_node->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeInvalid;
  constant_node->outputs[0].attr.mem.tensor_id = 1;
  constant_node->outputs[0].attr.mem.position = ge::Position::kPositionInvalid;
  constant_node->outputs[0].attr.dtype = ge::DT_INT32;


  auto true_div = graph.FindNode("true_div");
  true_div->attr.api.unit = ge::ComputeUnit::kUnitVector;
  true_div->attr.tmp_buffers = {{{ge::Symbol(8192), -1}, MemAttr(), 0}};
  true_div->outputs[0].attr.dtype = ge::DT_FLOAT;
  true_div->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  true_div->outputs[0].attr.mem.tensor_id = 2;
  true_div->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  true_div->outputs[0].attr.que.id = 2;
  true_div->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(graph);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(true_div->outputs[0]);
  tpipe.AddTensor("1", constant_node->outputs[0], "const_y");

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));

  codegen::ApiTensor x1, x2;
  x2.id = constant_node->outputs[0].attr.mem.tensor_id;
  x1.id = load->outputs[0].attr.mem.tensor_id;

  codegen::TrueDivApiCall call("TrueDivExtend");
  EXPECT_EQ(call.Init(true_div), 0);
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);

  std::string result;
  call.Generate(tpipe, vector<ge::AxisId>{}, result);
  EXPECT_EQ(result, std::string{
    "TrueDivExtends<int32_t, float, true>(local_2[0], local_0[0], (int32_t)1, local_0_actual_size, tmp_buf_0);\n"
  });
}

TEST(CodegenKernel, TrueDivExtendsTESTTEST) {
  ge::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Load load_op("load");
  ge::ascir_op::TrueDiv true_div_op("true_div");
  Scalar constant_op("constant");
  constant_op.ir_attr.SetValue("1");
  graph.AddNode(load_op);
  graph.AddNode(true_div_op);
  graph.AddNode(constant_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id};
  *load_op.y.axis = {z0.id, z1.id};
  *load_op.y.repeats = {s0, s1};
  *load_op.y.strides = {s1, One};
  true_div_op.x2 = constant_op.y;
  true_div_op.x1 = constant_op.y;

  //graph.SetInputs({x_op});

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
  load->outputs[0].attr.dtype = ge::DT_INT32;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;


  auto constant_node = graph.FindNode("constant");
  constant_node->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeInvalid;
  constant_node->outputs[0].attr.mem.tensor_id = 1;
  constant_node->outputs[0].attr.mem.position = ge::Position::kPositionInvalid;
  constant_node->outputs[0].attr.dtype = ge::DT_INT32;


  auto true_div = graph.FindNode("true_div");
  true_div->attr.api.unit = ge::ComputeUnit::kUnitVector;
  true_div->attr.tmp_buffers = {{{ge::Symbol(8192), -1}, MemAttr(), 0}};
  true_div->outputs[0].attr.dtype = ge::DT_FLOAT;
  true_div->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  true_div->outputs[0].attr.mem.tensor_id = 2;
  true_div->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  true_div->outputs[0].attr.que.id = 2;
  true_div->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(graph);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(true_div->outputs[0]);
  tpipe.AddTensor("1", constant_node->outputs[0], "const_y");

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));

  codegen::ApiTensor x1, x2;
  x2.id = constant_node->outputs[0].attr.mem.tensor_id;
  x1.id = constant_node->outputs[0].attr.mem.tensor_id;

  codegen::TrueDivApiCall call("TrueDivExtend");
  EXPECT_EQ(call.Init(true_div), 0);
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);

  std::string result;
  call.Generate(tpipe, vector<ge::AxisId>{}, result);
  EXPECT_EQ(result, std::string{
    "TrueDivExtends<int32_t, float>(local_2[0], (int32_t)1, (int32_t)1);\n"
  });
}

TEST(CodegenKernel, TrueDivExtendsWithDoubleInputIsScalar) {
  ge::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Scalar constant_op_0("constant_0");
  constant_op_0.ir_attr.SetValue("1.0");
  ge::ascir_op::TrueDiv true_div_op("true_div");
  Scalar constant_op_1("constant_1");
  constant_op_1.ir_attr.SetValue("1.0");
  graph.AddNode(constant_op_0);
  graph.AddNode(true_div_op);
  graph.AddNode(constant_op_1);
  true_div_op.x2 = constant_op_0.y;
  true_div_op.x1 = constant_op_1.y;

  //graph.SetInputs({x_op});
  auto constant_node_0 = graph.FindNode("constant_0");
  constant_node_0->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeInvalid;
  constant_node_0->outputs[0].attr.mem.tensor_id = 0;
  constant_node_0->outputs[0].attr.mem.position = ge::Position::kPositionInvalid;
  constant_node_0->outputs[0].attr.dtype = ge::DT_FLOAT;


  auto constant_node_1 = graph.FindNode("constant_1");
  constant_node_1->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeInvalid;
  constant_node_1->outputs[0].attr.mem.tensor_id = 1;
  constant_node_1->outputs[0].attr.mem.position = ge::Position::kPositionInvalid;
  constant_node_1->outputs[0].attr.dtype = ge::DT_FLOAT;

  auto true_div = graph.FindNode("true_div");
  true_div->attr.api.unit = ge::ComputeUnit::kUnitVector;
  true_div->outputs[0].attr.dtype = ge::DT_FLOAT;
  true_div->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  true_div->outputs[0].attr.mem.tensor_id = 2;
  true_div->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  true_div->outputs[0].attr.que.id = 2;
  true_div->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor("1.0", constant_node_0->outputs[0], "const_x");
  tpipe.AddTensor(true_div->outputs[0]);
  tpipe.AddTensor("1.0", constant_node_1->outputs[0], "const_y");

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));

  codegen::ApiTensor x1, x2;
  x1.id = constant_node_0->outputs[0].attr.mem.tensor_id;
  x2.id = constant_node_1->outputs[0].attr.mem.tensor_id;

  codegen::TrueDivApiCall call("TrueDivExtend");
  EXPECT_EQ(call.Init(true_div), 0);
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);

  std::string result;
  call.Generate(tpipe, vector<ge::AxisId>{}, result);
  EXPECT_EQ(result, std::string{
      "TrueDivExtends<float, float>(local_2[0], (float)1.0, (float)1.0);\n"
  });
}

TEST(CodegenKernel, TrueDivBrcInlineTest) {
  ge::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x1_op("x1", graph);
  Data x2_op("x2", graph);
  Load load_op1("load1");
  Load load_op2("load2");
  ge::ascir_op::TrueDiv true_div_op("true_div");

  graph.AddNode(load_op1);
  graph.AddNode(load_op2);
  graph.AddNode(true_div_op);


  load_op1.x = x1_op.y;
  load_op1.attr.sched.axis = {z0.id, z1.id};
  *load_op1.y.axis = {z0.id, z1.id};
  *load_op1.y.repeats = {s0, s1};
  *load_op1.y.strides = {s1, One};

  load_op2.x = x2_op.y;
  load_op2.attr.sched.axis = {z0.id, z1.id};
  *load_op2.y.axis = {z0.id, z1.id};
  *load_op2.y.repeats = {One, s1};
  *load_op2.y.strides = {One};

  true_div_op.x1 = load_op1.y;
  true_div_op.x2 = load_op2.y;
  true_div_op.attr.sched.axis = {z0.id, z1.id};
  *true_div_op.y.axis = {z0.id, z1.id};
  *true_div_op.y.repeats = {s0, s1};
  *true_div_op.y.strides = {s1, One};

  auto load1 = graph.FindNode("load1");
  load1->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load1->attr.api.type = ge::ApiType::kAPITypeCompute;
  load1->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load1->attr.sched.loop_axis = z0.id;
  load1->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
  load1->outputs[0].attr.vectorized_strides = {s1, One};
  load1->outputs[0].attr.dtype = ge::DT_FLOAT;
  load1->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load1->outputs[0].attr.mem.tensor_id = 0;
  load1->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load1->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load1->outputs[0].attr.que.id = 1;
  load1->outputs[0].attr.opt.merge_scope = ge::kIdNone;


  auto load2 = graph.FindNode("load2");
  load2->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load2->attr.api.type = ge::ApiType::kAPITypeCompute;
  load2->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load2->attr.sched.loop_axis = z0.id;
  load2->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
  load2->outputs[0].attr.vectorized_strides = {One};
  load2->outputs[0].attr.dtype = ge::DT_FLOAT;
  load2->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load2->outputs[0].attr.mem.tensor_id = 2;
  load2->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load2->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load2->outputs[0].attr.que.id = 2;
  load2->outputs[0].attr.opt.merge_scope = ge::kIdNone;


  auto true_div = graph.FindNode("true_div");
  true_div->attr.api.unit = ge::ComputeUnit::kUnitVector;
  true_div->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
  true_div->outputs[0].attr.vectorized_strides = {s1, One};
  true_div->outputs[0].attr.dtype = ge::DT_FLOAT;
  true_div->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  true_div->outputs[0].attr.mem.tensor_id = 3;
  true_div->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  true_div->outputs[0].attr.que.id = 3;
  true_div->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(graph);

  EXPECT_EQ(tpipe.AddTensor(load1->outputs[0]), 0);
  EXPECT_EQ(tpipe.AddTensor(load2->outputs[0]), 0);
  EXPECT_EQ(tpipe.AddTensor(true_div->outputs[0]), 0);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));

  codegen::ApiTensor x1, x2;
  x1.id = load1->outputs[0].attr.mem.tensor_id;
  x2.id = load2->outputs[0].attr.mem.tensor_id;

  codegen::TrueDivApiCall call("TrueDiv");
  EXPECT_EQ(call.Init(true_div), 0);
  call.inputs.push_back(&x1);
  call.inputs.push_back(&x2);

  std::string result;
  EXPECT_EQ(call.Generate(tpipe, vector<ge::AxisId>{}, result), 0);
  EXPECT_EQ(result, std::string{
      "BinaryBrcInlineApiWithTwoVectorizedAxis<float>(local_3[0], local_0[0], local_2[0], t->s0, t->s1, 1, 0, t->s1, 4, &AscendC::TrueDiv, &AscendC::TrueDiv);\n"
  });
}

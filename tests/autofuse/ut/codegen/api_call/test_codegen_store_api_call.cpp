/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "gtest/gtest.h"
#include "node_utils_ex.h"
#include "graph_utils.h"
#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "codegen_kernel.h"
#include "api_call_factory.h"
#include "store_api_call.h"

using namespace std;
using namespace ascir;
using namespace ge;
using namespace ge::ops;
using namespace ge::ascir_op;
using namespace codegen;

TEST(CodegenKernel, StoreApiCall_TwoStoreOneOutput) {
  ge::AscGraph graph("test_graph");

  auto s0 = ge::Symbol(16);
  auto s1 = ge::Symbol(3);
  auto s1_0 = ge::Symbol(1);
  auto s1_1 = graph.CreateSizeVar("z0_t_size");
  auto s2 = ge::Symbol(1);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x_op("x", graph);
  Load load_op("load");
  ge::ascir_op::Store store_op("store");
  ge::ascir_op::Store store_op_1("store_1");
  graph.AddNode(load_op);
  graph.AddNode(store_op);
  graph.AddNode(store_op_1);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  *load_op.y.axis = {z0.id, z1.id, z2.id};
  *load_op.y.repeats = {s0, s1, s2};
  *load_op.y.strides = {s1, s2, One};
  store_op.x = load_op.y;
  store_op.ir_attr.SetOffset(ge::Symbol(0));
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  *store_op.y.repeats = {s0, s1_0, s2};
  *store_op.y.strides = {s2, s2, One};

  store_op_1.x = load_op.y;
  store_op_1.ir_attr.SetOffset(ge::Symbol(1));
  *store_op_1.y.axis = {z0.id, z1.id, z2.id};
  *store_op_1.y.repeats = {s0, s1_1, s2};
  *store_op_1.y.strides = {s1_1 * s2, s2, One};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  load->attr.api.type = ge::ApiType::kAPITypeCompute;
  load->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z1.id, z2.id};
  load->outputs[0].attr.vectorized_strides = {ge::Symbol(8), One};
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
  store->outputs[0].attr.vectorized_axis = {z1.id, z2.id};
  store->outputs[0].attr.vectorized_strides = {ge::Symbol(16), One};
  store->outputs[0].attr.dtype = ge::DT_INT16;
  store->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 1;
  store->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 2;
  store->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  auto store_1 = graph.FindNode("store_1");
  store_1->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  store_1->attr.api.type = ge::ApiType::kAPITypeCompute;
  store_1->attr.api.unit = ge::ComputeUnit::kUnitVector;
  store_1->attr.sched.loop_axis = z0.id;
  store_1->outputs[0].attr.vectorized_axis = {z1.id, z2.id};
  store_1->outputs[0].attr.vectorized_strides = {ge::Symbol(16), One};
  store_1->outputs[0].attr.dtype = ge::DT_INT16;
  store_1->outputs[0].attr.mem.position = ge::Position::kPositionVecOut;
  store_1->outputs[0].attr.mem.tensor_id = 1;
  store_1->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  store_1->outputs[0].attr.que.id = 2;
  store_1->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(store_1->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(ge::SizeVar(s0));
  tiler.AddSizeVar(ge::SizeVar(s1));

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;

  codegen::StoreApiCall call_0("Store");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.inputs.push_back(&x1);

  std::string result;
  call_0.Generate(tpipe, vector<ge::AxisId>{}, result);
  EXPECT_EQ(result, std::string{
      "DataCopyPadExtend(local_1[0 + 0], local_0, 1, 1, 16 - 1, 0);\n"
  });

  codegen::StoreApiCall call_1("Store");
  EXPECT_EQ(call_1.Init(store_1), 0);
  call_1.inputs.push_back(&x1);
  call_1.Generate(tpipe, vector<ge::AxisId>{}, result);
  EXPECT_EQ(result, std::string{
      "DataCopyPadExtend(local_1[0 + 1], local_0, z0_t_size, 1, 16 - 1, 0);\n"
  });
}

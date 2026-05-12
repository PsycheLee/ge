/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "codegen_kernel.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"

using namespace ge;
using namespace ge::ops;
using namespace codegen;
using namespace ge::ascir_op;

// 测试 BlkTensorDefine：need_gen_blk_tensors 为空时返回空字符串
TEST(CodegenKernel, BlkTensorDefine_EmptyList) {
  codegen::Kernel kernel("test_kernel");
  std::string result;
  auto ret = kernel.tpipe.BlkTensorDefine(result);
  EXPECT_EQ(ret, ge::SUCCESS);
  // 没有 blk tensor 时，输出不应包含 TBuf 或 LocalTensor
  EXPECT_EQ(result.find("TBuf"), std::string::npos);
  EXPECT_EQ(result.find("LocalTensor"), std::string::npos);
}

// 测试 BlkTensorDefine：单个 const scalar tensor 生成正确的 TBuf 和 LocalTensor 定义
TEST(CodegenKernel, BlkTensorDefine_SingleConstScalar) {
  codegen::Kernel kernel("test_kernel");

  // 构造一个 const scalar tensor（使用 const_value 版本的 AddTensor）
  ge::AscGraph graph("test_graph");
  const Expression s0 = graph.CreateSizeVar(1);
  auto z0 = graph.CreateAxis("z0", s0);

  ge::ascir_op::Scalar scalar("scalar", graph);
  scalar.ir_attr.SetIndex(0);
  scalar.ir_attr.SetValue("2.0");
  scalar.y.dtype = ge::DT_FLOAT;

  auto scalar_node = graph.FindNode("scalar");
  ASSERT_NE(scalar_node, nullptr);

  // 设置 tensor 属性
  auto &tensor_attr = scalar_node->outputs[0].attr;
  tensor_attr.axis = {z0.id};
  tensor_attr.vectorized_axis = {z0.id};
  tensor_attr.vectorized_strides = {One};
  tensor_attr.repeats = {One};
  tensor_attr.strides = {One};
  tensor_attr.mem.position = ge::Position::kPositionVecIn;
  tensor_attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  tensor_attr.mem.tensor_id = 0;
  tensor_attr.que.id = 0;
  tensor_attr.mem.reuse_id = 0;
  tensor_attr.que.depth = 1;
  tensor_attr.que.buf_num = 1;
  tensor_attr.opt.merge_scope = ge::kIdNone;

  // 添加 tensor 到 tpipe
  auto ret = kernel.tpipe.AddTensor("2.0", tensor_attr, "scalar");
  ASSERT_EQ(ret, ge::SUCCESS);

  // 标记该 tensor 为需要 blk tensor
  kernel.tpipe.AddBlkTensor(tensor_attr.mem.tensor_id);

  // 调用 BlkTensorDefine
  std::string result;
  ret = kernel.tpipe.BlkTensorDefine(result);
  EXPECT_EQ(ret, ge::SUCCESS);

  // 验证输出包含 TBuf<TPosition::VECCALC> 定义
  EXPECT_NE(result.find("TBuf<TPosition::VECCALC>"), std::string::npos);
  // 验证输出包含 LocalTensor<dtype> 定义
  EXPECT_NE(result.find("LocalTensor<float>"), std::string::npos);
  // 验证 tbuf 名字包含 tensor id
  EXPECT_NE(result.find("scalar_0_tbuf"), std::string::npos);
  // 验证 local_blk_tensor 名字
  EXPECT_NE(result.find("local_blk_tensor_of_scalar_0"), std::string::npos);
}

// 测试 BlkTensorDefine：多个 blk tensor 时均生成定义
TEST(CodegenKernel, BlkTensorDefine_MultipleBlkTensors) {
  codegen::Kernel kernel("test_kernel");

  ge::AscGraph graph("test_graph");
  const Expression s0 = graph.CreateSizeVar(1);
  auto z0 = graph.CreateAxis("z0", s0);

  // 第一个 scalar：float 类型
  ge::ascir_op::Scalar scalar1("scalar1", graph);
  scalar1.ir_attr.SetIndex(0);
  scalar1.ir_attr.SetValue("1.5");
  scalar1.y.dtype = ge::DT_FLOAT;

  // 第二个 scalar：half 类型
  ge::ascir_op::Scalar scalar2("scalar2", graph);
  scalar2.ir_attr.SetIndex(1);
  scalar2.ir_attr.SetValue("2.0");
  scalar2.y.dtype = ge::DT_FLOAT16;

  auto scalar1_node = graph.FindNode("scalar1");
  auto scalar2_node = graph.FindNode("scalar2");
  ASSERT_NE(scalar1_node, nullptr);
  ASSERT_NE(scalar2_node, nullptr);

  // 设置 scalar1 tensor 属性
  auto &attr1 = scalar1_node->outputs[0].attr;
  attr1.axis = {z0.id};
  attr1.vectorized_axis = {z0.id};
  attr1.vectorized_strides = {One};
  attr1.repeats = {One};
  attr1.strides = {One};
  attr1.mem.position = ge::Position::kPositionVecIn;
  attr1.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  attr1.mem.tensor_id = 0;
  attr1.que.id = 0;
  attr1.mem.reuse_id = 0;
  attr1.que.depth = 1;
  attr1.que.buf_num = 1;
  attr1.opt.merge_scope = ge::kIdNone;

  // 设置 scalar2 tensor 属性
  auto &attr2 = scalar2_node->outputs[0].attr;
  attr2.axis = {z0.id};
  attr2.vectorized_axis = {z0.id};
  attr2.vectorized_strides = {One};
  attr2.repeats = {One};
  attr2.strides = {One};
  attr2.mem.position = ge::Position::kPositionVecIn;
  attr2.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  attr2.mem.tensor_id = 1;
  attr2.que.id = 1;
  attr2.mem.reuse_id = 0;
  attr2.que.depth = 1;
  attr2.que.buf_num = 1;
  attr2.opt.merge_scope = ge::kIdNone;

  // 添加 tensor 到 tpipe
  auto ret = kernel.tpipe.AddTensor("1.5", attr1, "scalar1");
  ASSERT_EQ(ret, ge::SUCCESS);
  ret = kernel.tpipe.AddTensor("2.0", attr2, "scalar2");
  ASSERT_EQ(ret, ge::SUCCESS);

  // 标记两个 tensor 为 blk tensor
  kernel.tpipe.AddBlkTensor(attr1.mem.tensor_id);
  kernel.tpipe.AddBlkTensor(attr2.mem.tensor_id);

  // 调用 BlkTensorDefine
  std::string result;
  ret = kernel.tpipe.BlkTensorDefine(result);
  EXPECT_EQ(ret, ge::SUCCESS);

  // 验证两个 tensor 的定义都出现
  EXPECT_NE(result.find("LocalTensor<float>"), std::string::npos);
  EXPECT_NE(result.find("LocalTensor<half>"), std::string::npos);
  EXPECT_NE(result.find("scalar1_0_tbuf"), std::string::npos);
  EXPECT_NE(result.find("scalar2_1_tbuf"), std::string::npos);
  // 验证有两个 TBuf 定义
  size_t pos = 0;
  int count = 0;
  while ((pos = result.find("TBuf<TPosition::VECCALC>", pos)) != std::string::npos) {
    count++;
    pos++;
  }
  EXPECT_EQ(count, 2);
}

// 测试 BlkTensorDefine：tensor id 不在 tpipe 中时返回失败
TEST(CodegenKernel, BlkTensorDefine_InvalidTensorId) {
  codegen::Kernel kernel("test_kernel");

  // 添加一个不存在于 tpipe 中的 tensor id
  kernel.tpipe.AddBlkTensor(9999);

  std::string result;
  auto ret = kernel.tpipe.BlkTensorDefine(result);
  EXPECT_NE(ret, ge::SUCCESS);
}

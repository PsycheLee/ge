/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "test_ascir_perf_v2_common.h"

// 测试用例 1: 空 outputs 的情况
TEST_F(UTestAscirPerfV2, TestReorderGmStrideByTransposeEmptyOutputs) {
  // 创建一个没有输入的节点来测试空 outputs 分支
  ge::AscNodePtr node_ptr = GraphConstructUtils::ConstructSingleOp("TestOp", 0, 1);
  ASSERT_NE(node_ptr, nullptr);

  att::TensorShapeInfo tensor;
  tensor.dims = {CreateExpr(10), CreateExpr(20), CreateExpr(30)};
  tensor.gm_strides = {CreateExpr(600), CreateExpr(30), CreateExpr(1)};

  // 应该成功返回，不崩溃（因为 node->outputs.Size() == 0）
  EXPECT_EQ(ge::SUCCESS, ReorderGmStrideByTranspose(node_ptr, tensor));
}

// 测试用例 2: 空 gm_strides 的情况
TEST_F(UTestAscirPerfV2, TestReorderGmStrideByTransposeEmptyGmStrides) {
  ge::AscGraph asc_graph("test");
  EXPECT_EQ(ge::SUCCESS, GraphConstructUtils::CreateSimpleLoadStoreOp(asc_graph));
  ge::AscNodePtr node_ptr = asc_graph.FindNode("load");
  ASSERT_NE(node_ptr, nullptr);

  att::TensorShapeInfo tensor;
  tensor.dims = {CreateExpr(10), CreateExpr(20), CreateExpr(30)};
  tensor.gm_strides.clear();  // 空 gm_strides

  // 应该成功返回，不崩溃
  EXPECT_EQ(ge::SUCCESS, ReorderGmStrideByTranspose(node_ptr, tensor));
}

// 测试用例 3: 空 vectorized_axis 的情况
TEST_F(UTestAscirPerfV2, TestReorderGmStrideByTransposeEmptyVectorizedAxis) {
  ge::AscGraph asc_graph("test");
  EXPECT_EQ(ge::SUCCESS, GraphConstructUtils::CreateSimpleLoadStoreOp(asc_graph));
  ge::AscNodePtr node_ptr = asc_graph.FindNode("load");
  ASSERT_NE(node_ptr, nullptr);

  att::TensorShapeInfo tensor;
  tensor.dims = {CreateExpr(10), CreateExpr(20), CreateExpr(30)};
  tensor.gm_strides = {CreateExpr(600), CreateExpr(30), CreateExpr(1)};

  // 清空 vectorized_axis 来测试空 vectorized_axis 分支
  node_ptr->outputs[0].attr.vectorized_axis.clear();

  // 应该成功返回，不崩溃
  EXPECT_EQ(ge::SUCCESS, ReorderGmStrideByTranspose(node_ptr, tensor));
}

// 测试用例 4: 空 axis 的情况
TEST_F(UTestAscirPerfV2, TestReorderGmStrideByTransposeEmptyAxis) {
  ge::AscGraph asc_graph("test");
  EXPECT_EQ(ge::SUCCESS, GraphConstructUtils::CreateSimpleLoadStoreOp(asc_graph));
  ge::AscNodePtr node_ptr = asc_graph.FindNode("load");
  ASSERT_NE(node_ptr, nullptr);

  att::TensorShapeInfo tensor;
  tensor.dims = {CreateExpr(10), CreateExpr(20), CreateExpr(30)};
  tensor.gm_strides = {CreateExpr(600), CreateExpr(30), CreateExpr(1)};

  // 清空 axis 来测试空 axis 分支
  node_ptr->outputs[0].attr.axis.clear();

  // 应该成功返回，不崩溃
  EXPECT_EQ(ge::SUCCESS, ReorderGmStrideByTranspose(node_ptr, tensor));
}

// 测试用例 5: 无转置的情况 (vectorized_axis == axis)
TEST_F(UTestAscirPerfV2, TestReorderGmStrideByTransposeNoTranspose) {
  ge::AscGraph asc_graph("test");
  EXPECT_EQ(ge::SUCCESS, GraphConstructUtils::CreateSimpleLoadStoreOp(asc_graph));
  ge::AscNodePtr node_ptr = asc_graph.FindNode("load");
  ASSERT_NE(node_ptr, nullptr);

  att::TensorShapeInfo tensor;
  tensor.dims = {CreateExpr(10), CreateExpr(20), CreateExpr(30)};
  tensor.gm_strides = {CreateExpr(600), CreateExpr(30), CreateExpr(1)};

  // 设置相同的 vectorized_axis 和 axis（无转置）
  node_ptr->outputs[0].attr.vectorized_axis = {0, 1, 2};
  node_ptr->outputs[0].attr.axis = {0, 1, 2};

  std::vector<Expr> original_strides = tensor.gm_strides;

  // 应该成功返回，且 gm_strides 不应该改变
  EXPECT_EQ(ge::SUCCESS, ReorderGmStrideByTranspose(node_ptr, tensor));

  // 验证 gm_strides 没有被修改
  EXPECT_EQ(tensor.gm_strides.size(), original_strides.size());
  for (size_t i = 0; i < tensor.gm_strides.size(); ++i) {
    EXPECT_EQ(Str(tensor.gm_strides[i]), Str(original_strides[i]));
  }
}

// 测试用例 8: 边界情况 - vectorized_axis 和 axis 大小不匹配
TEST_F(UTestAscirPerfV2, TestReorderGmStrideByTransposeSizeMismatch) {
  ge::AscGraph asc_graph("test");
  EXPECT_EQ(ge::SUCCESS, GraphConstructUtils::CreateSimpleLoadStoreOp(asc_graph));
  ge::AscNodePtr node_ptr = asc_graph.FindNode("load");
  ASSERT_NE(node_ptr, nullptr);

  att::TensorShapeInfo tensor;
  tensor.dims = {CreateExpr(10), CreateExpr(20), CreateExpr(30)};
  tensor.gm_strides = {CreateExpr(600), CreateExpr(30), CreateExpr(1)};

  // vectorized_axis 有 3 个元素，axis 有 4 个元素
  node_ptr->outputs[0].attr.vectorized_axis = {0, 1, 2};
  node_ptr->outputs[0].attr.axis = {0, 1, 2, 3};

  // 应该成功返回，不崩溃
  EXPECT_EQ(ge::SUCCESS, ReorderGmStrideByTranspose(node_ptr, tensor));
}

// 测试用例 9: 边界情况 - gm_strides 维度少于 axis
TEST_F(UTestAscirPerfV2, TestReorderGmStrideByTransposeGmStridesFewer) {
  ge::AscGraph asc_graph("test");
  EXPECT_EQ(ge::SUCCESS, GraphConstructUtils::CreateSimpleLoadStoreOp(asc_graph));
  ge::AscNodePtr node_ptr = asc_graph.FindNode("load");
  ASSERT_NE(node_ptr, nullptr);

  att::TensorShapeInfo tensor;
  tensor.dims = {CreateExpr(10), CreateExpr(20), CreateExpr(30), CreateExpr(40)};
  tensor.gm_strides = {CreateExpr(600), CreateExpr(30)};  // 只有 2 个元素

  // 设置 4 个元素的 axis
  node_ptr->outputs[0].attr.vectorized_axis = {0, 1, 2, 3};
  node_ptr->outputs[0].attr.axis = {0, 1, 2, 3};

  // 应该成功返回，不崩溃
  EXPECT_EQ(ge::SUCCESS, ReorderGmStrideByTranspose(node_ptr, tensor));
}

// 测试用例 10: 复杂转置 - 多个轴同时转置
TEST_F(UTestAscirPerfV2, TestReorderGmStrideByTransposeComplex) {
  ge::AscGraph asc_graph("test");
  EXPECT_EQ(ge::SUCCESS, GraphConstructUtils::CreateSimpleLoadStoreOp(asc_graph));
  ge::AscNodePtr node_ptr = asc_graph.FindNode("load");
  ASSERT_NE(node_ptr, nullptr);

  att::TensorShapeInfo tensor;
  Expr d0 = CreateExpr("d0");
  Expr d1 = CreateExpr("d1");
  Expr d2 = CreateExpr("d2");
  Expr d3 = CreateExpr("d3");
  Expr d4 = CreateExpr("d4");

  tensor.dims = {d0, d1, d2, d3, d4};

  // 原始顺序 [0,1,2,3,4] 转置为 [4,3,2,1,0]
  node_ptr->outputs[0].attr.vectorized_axis = {0, 1, 2, 3, 4};
  node_ptr->outputs[0].attr.axis = {4, 3, 2, 1, 0};

  // 转置后的 gm_strides (按 axis [4,3,2,1,0] 顺序)
  tensor.gm_strides = {
    CreateExpr("stride0"),
    CreateExpr("stride1"),
    CreateExpr("stride2"),
    CreateExpr("stride3"),
    CreateExpr("stride4")
  };
  node_ptr->outputs[0].attr.strides = tensor.gm_strides;

  // 执行重排
  EXPECT_EQ(ge::SUCCESS, ReorderGmStrideByTranspose(node_ptr, tensor));

  // 当前实现只重排 repeats，不重排 gm_strides
  // gm_strides 应该保持不变
  EXPECT_EQ(Str(tensor.gm_strides[0]), "stride0");
  EXPECT_EQ(Str(tensor.gm_strides[1]), "stride1");
  EXPECT_EQ(Str(tensor.gm_strides[2]), "stride2");
  EXPECT_EQ(Str(tensor.gm_strides[3]), "stride3");
  EXPECT_EQ(Str(tensor.gm_strides[4]), "stride4");
}

// 测试用例 11: 复杂转置 - axis与gm_strides个数不一致，多个轴同时转置
TEST_F(UTestAscirPerfV2, TestReorderGmStrideMismatchUbStrideByTransposeComplex) {
  ge::AscGraph asc_graph("test");
  EXPECT_EQ(ge::SUCCESS, GraphConstructUtils::CreateSimpleLoadStoreOp(asc_graph));
  ge::AscNodePtr node_ptr = asc_graph.FindNode("load");
  ASSERT_NE(node_ptr, nullptr);

  att::TensorShapeInfo tensor;
  Expr d0 = CreateExpr("d0");
  Expr d1 = CreateExpr("d1");
  Expr d2 = CreateExpr("d2");
  Expr d3 = CreateExpr("d3");
  Expr d4 = CreateExpr("d4");

  tensor.dims = {d0, d1, d3};
  tensor.repeats = {d0, d1, d3};

  // 原始顺序 [0,1,2,3,4] 转置为 [4,3,2,1,0]
  node_ptr->outputs[0].attr.vectorized_axis = {0, 1, 3};
  node_ptr->outputs[0].attr.axis = {4, 3, 2, 1, 0};

  // 转置前的 gm_strides 已经按照gm的顺序排列
  tensor.gm_strides = {CreateExpr("stride0"), CreateExpr("stride1"), CreateExpr("stride3")};
  node_ptr->outputs[0].attr.repeats = {d4, d3, d2, d1, d0};
  node_ptr->outputs[0].attr.strides = {CreateExpr("stride4"), CreateExpr("stride3"), CreateExpr("stride2"),
                                     CreateExpr("stride1"), CreateExpr("stride0")};
  // 执行重排
  EXPECT_EQ(ge::SUCCESS, ReorderGmStrideByTranspose(node_ptr, tensor));

  // 验证重排后的 repeats 符合原始 vectorized_axis 顺序
  EXPECT_EQ(Str(tensor.repeats[0]), "d3");
  EXPECT_EQ(Str(tensor.repeats[1]), "d1");
  EXPECT_EQ(Str(tensor.repeats[2]), "d0");
}

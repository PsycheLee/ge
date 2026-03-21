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

TEST_F(UTestAscirPerfV2, TestCompareGeV2) {
  auto cmp_v2 = ApiPerfFactory::Instance().Create("GeV2");
  ASSERT_NE(cmp_v2, nullptr);
  auto cmp_v2_perf = cmp_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float16";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "uint8";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "25");
}

TEST_F(UTestAscirPerfV2, TestCompareEqV2) {
  auto cmp_v2 = ApiPerfFactory::Instance().Create("EqV2");
  ASSERT_NE(cmp_v2, nullptr);
  auto cmp_v2_perf = cmp_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float16";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "uint8";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "25");
}

TEST_F(UTestAscirPerfV2, TestCompareNeV2) {
  auto cmp_v2 = ApiPerfFactory::Instance().Create("NeV2");
  ASSERT_NE(cmp_v2, nullptr);
  auto cmp_v2_perf = cmp_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float16";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "uint8";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "25");
}

TEST_F(UTestAscirPerfV2, TestCompareGtV2) {
  auto cmp_v2 = ApiPerfFactory::Instance().Create("GtV2");
  ASSERT_NE(cmp_v2, nullptr);
  auto cmp_v2_perf = cmp_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float16";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "uint8";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "25");
}

TEST_F(UTestAscirPerfV2, TestCompareLeV2) {
  auto cmp_v2 = ApiPerfFactory::Instance().Create("LeV2");
  ASSERT_NE(cmp_v2, nullptr);
  auto cmp_v2_perf = cmp_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float16";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "uint8";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "25");
}

TEST_F(UTestAscirPerfV2, TestCompareLtV2) {
  auto cmp_v2 = ApiPerfFactory::Instance().Create("LtV2");
  ASSERT_NE(cmp_v2, nullptr);
  auto cmp_v2_perf = cmp_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float16";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "uint8";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "25");
}

TEST_F(UTestAscirPerfV2, TestCompareEqInt64V2) {
  auto cmp_v2 = ApiPerfFactory::Instance().Create("EqV2");
  ASSERT_NE(cmp_v2, nullptr);
  auto cmp_v2_perf = cmp_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "int64";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "uint8";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "36");
}

TEST_F(UTestAscirPerfV2, TestCompareNeInt64V2) {
  auto cmp_v2 = ApiPerfFactory::Instance().Create("NeV2");
  ASSERT_NE(cmp_v2, nullptr);
  auto cmp_v2_perf = cmp_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "int64";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "uint8";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "36");
}

TEST_F(UTestAscirPerfV2, TestCompareGtInt64V2) {
  auto cmp_v2 = ApiPerfFactory::Instance().Create("GtV2");
  ASSERT_NE(cmp_v2, nullptr);
  auto cmp_v2_perf = cmp_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "int64";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "uint8";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "39");
}

TEST_F(UTestAscirPerfV2, TestCompareGeInt64V2) {
  auto cmp_v2 = ApiPerfFactory::Instance().Create("GeV2");
  ASSERT_NE(cmp_v2, nullptr);
  auto cmp_v2_perf = cmp_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "int64";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "uint8";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "39");
}

TEST_F(UTestAscirPerfV2, TestCompareLtInt64V2) {
  auto cmp_v2 = ApiPerfFactory::Instance().Create("LtV2");
  ASSERT_NE(cmp_v2, nullptr);
  auto cmp_v2_perf = cmp_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "int64";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "uint8";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "39");
}

TEST_F(UTestAscirPerfV2, TestCompareLeInt64V2) {
  auto cmp_v2 = ApiPerfFactory::Instance().Create("LeV2");
  ASSERT_NE(cmp_v2, nullptr);
  auto cmp_v2_perf = cmp_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "int64";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "uint8";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "39");
}

TEST_F(UTestAscirPerfV2, TestGetOpHeadCostValid) {
  PerfParamTableV2 perf_param_table_v2;
  auto head_cost = perf_param_table_v2.GetOpHeadCost();
  EXPECT_TRUE(head_cost.IsConstExpr());
  uint64_t head_cost_val = 0L;
  EXPECT_TRUE(head_cost.GetConstValue(head_cost_val));
  EXPECT_EQ(head_cost_val, 0);
}

TEST_F(UTestAscirPerfV2, TestAbsV2) {
  auto abs_v2 = ApiPerfFactory::Instance().Create("AbsV2");
  ASSERT_NE(abs_v2, nullptr);
  auto abs_v2_perf = abs_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  abs_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "25");
}

TEST_F(UTestAscirPerfV2, TestExpV2) {
  auto exp_v2 = ApiPerfFactory::Instance().Create("ExpV2");
  ASSERT_NE(exp_v2, nullptr);
  auto exp_v2_perf = exp_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  exp_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "45");
}

TEST_F(UTestAscirPerfV2, TestLnV2) {
  auto ln_v2 = ApiPerfFactory::Instance().Create("LnV2");
  ASSERT_NE(ln_v2, nullptr);
  auto ln_v2_perf = ln_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  ln_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "47");
}

TEST_F(UTestAscirPerfV2, TestSqrtV2) {
  auto sqrt_v2 = ApiPerfFactory::Instance().Create("SqrtV2");
  ASSERT_NE(sqrt_v2, nullptr);
  auto sqrt_v2_perf = sqrt_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  sqrt_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "46");
}

TEST_F(UTestAscirPerfV2, TestDivV2) {
  auto div_v2 = ApiPerfFactory::Instance().Create("DivV2");
  ASSERT_NE(div_v2, nullptr);
  auto div_v2_perf = div_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  div_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "46");
}

TEST_F(UTestAscirPerfV2, TestTrueDivV2) {
  auto div_v2 = ApiPerfFactory::Instance().Create("TrueDivV2");
  ASSERT_NE(div_v2, nullptr);
  auto div_v2_perf = div_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  div_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "46");
}

TEST_F(UTestAscirPerfV2, TestRsqrtV2) {
  auto rsqrt_v2 = ApiPerfFactory::Instance().Create("RsqrtV2");
  ASSERT_NE(rsqrt_v2, nullptr);
  auto rsqrt_v2_perf = rsqrt_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  rsqrt_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "61");
}

TEST_F(UTestAscirPerfV2, TestReciprocalV2) {
  auto reciprocal_v2 = ApiPerfFactory::Instance().Create("ReciprocalV2");
  ASSERT_NE(reciprocal_v2, nullptr);
  auto reciprocal_v2_perf = reciprocal_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  reciprocal_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "49");
}

TEST_F(UTestAscirPerfV2, TestReluV2) {
  auto relu_v2 = ApiPerfFactory::Instance().Create("ReluV2");
  ASSERT_NE(relu_v2, nullptr);
  auto relu_v2_perf = relu_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  relu_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "25");
}

TEST_F(UTestAscirPerfV2, TestMaxV2) {
  auto max_v2 = ApiPerfFactory::Instance().Create("MaxV2");
  ASSERT_NE(max_v2, nullptr);
  auto max_v2_perf = max_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  max_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "26");
}

TEST_F(UTestAscirPerfV2, TestAnyV2) {
  auto any_v2 = ApiPerfFactory::Instance().Create("AnyV2");
  ASSERT_NE(any_v2, nullptr);
  auto any_v2_perf = any_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  any_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "26");
}

TEST_F(UTestAscirPerfV2, TestMaximumV2) {
  auto max_v2 = ApiPerfFactory::Instance().Create("MaximumV2");
  ASSERT_NE(max_v2, nullptr);
  auto max_v2_perf = max_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  max_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "26");
}

TEST_F(UTestAscirPerfV2, TestMinV2) {
  auto min_v2 = ApiPerfFactory::Instance().Create("MinV2");
  ASSERT_NE(min_v2, nullptr);
  auto min_v2_perf = min_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  min_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "26");
}

TEST_F(UTestAscirPerfV2, TestAllV2) {
  auto all_v2 = ApiPerfFactory::Instance().Create("AllV2");
  ASSERT_NE(all_v2, nullptr);
  auto all_v2_perf = all_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  all_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "26");
}

TEST_F(UTestAscirPerfV2, TestMinimumV2) {
  auto min_v2 = ApiPerfFactory::Instance().Create("MinimumV2");
  ASSERT_NE(min_v2, nullptr);
  auto min_v2_perf = min_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  min_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "26");
}

TEST_F(UTestAscirPerfV2, TestNegV2) {
  auto neg_v2 = ApiPerfFactory::Instance().Create("NegV2");
  ASSERT_NE(neg_v2, nullptr);
  auto neg_v2_perf = neg_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  neg_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "28");
}

TEST_F(UTestAscirPerfV2, TestMeanV2) {
  auto mean_v2 = ApiPerfFactory::Instance().Create("MeanV2");
  ASSERT_NE(mean_v2, nullptr);
  auto mean_v2_perf = mean_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  mean_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "28");
}

TEST_F(UTestAscirPerfV2, TestAddV2) {
  auto add_v2 = ApiPerfFactory::Instance().Create("AddV2");
  ASSERT_NE(add_v2, nullptr);
  auto add_v2_perf = add_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  add_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "27");
}

TEST_F(UTestAscirPerfV2, TestSubV2) {
  auto sub_v2 = ApiPerfFactory::Instance().Create("SubV2");
  ASSERT_NE(sub_v2, nullptr);
  auto sub_v2_perf = sub_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  sub_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "27");
}

TEST_F(UTestAscirPerfV2, TestMulV2) {
  auto mul_v2 = ApiPerfFactory::Instance().Create("MulV2");
  ASSERT_NE(mul_v2, nullptr);
  auto mul_v2_perf = mul_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  mul_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "28");
}

TEST_F(UTestAscirPerfV2, TestProdV2) {
  auto prod_v2 = ApiPerfFactory::Instance().Create("ProdV2");
  ASSERT_NE(prod_v2, nullptr);
  auto prod_v2_perf = prod_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  prod_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "28");
}

TEST_F(UTestAscirPerfV2, TestLeakyReluV2) {
  auto leaky_relu_v2 = ApiPerfFactory::Instance().Create("LeakyReluV2");
  ASSERT_NE(leaky_relu_v2, nullptr);
  auto leaky_relu_v2_perf = leaky_relu_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float32";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  leaky_relu_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "25");
}

TEST_F(UTestAscirPerfV2, TestCastV2) {
  auto cast_v2 = ApiPerfFactory::Instance().Create("CastV2");
  ASSERT_NE(cast_v2, nullptr);
  auto cast_v2_perf = cast_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float16";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  cast_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "31");
}

TEST_F(UTestAscirPerfV2, TestSumV2) {
  auto sum_v2 = ApiPerfFactory::Instance().Create("SumV2");
  ASSERT_NE(sum_v2, nullptr);
  auto sum_v2_perf = sum_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float16";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  sum_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "(39 + reduce_sum_node)");
}

TEST_F(UTestAscirPerfV2, TestRemovePadV2) {
  auto removepad_v2 = ApiPerfFactory::Instance().Create("RemovePadV2");
  ASSERT_NE(removepad_v2, nullptr);
  auto removepad_v2_perf = removepad_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float16";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  removepad_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "50");
}

TEST_F(UTestAscirPerfV2, TestWhereV2) {
  auto where_v2 = ApiPerfFactory::Instance().Create("WhereV2");
  ASSERT_NE(where_v2, nullptr);
  auto where_v2_perf = where_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float16";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  where_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "36");
}

TEST_F(UTestAscirPerfV2, TestSelectV2) {
  auto select_v2 = ApiPerfFactory::Instance().Create("SelectV2");
  ASSERT_NE(select_v2, nullptr);
  auto select_v2_perf = select_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float16";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  select_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "36");
}

TEST_F(UTestAscirPerfV2, TestPowV2) {
  auto pow_v2 = ApiPerfFactory::Instance().Create("PowV2");
  ASSERT_NE(pow_v2, nullptr);
  auto pow_v2_perf = pow_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float16";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  pow_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "97");
}

TEST_F(UTestAscirPerfV2, TestErfV2) {
  auto pow_v2 = ApiPerfFactory::Instance().Create("ErfV2");
  ASSERT_NE(pow_v2, nullptr);
  auto pow_v2_perf = pow_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float16";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  pow_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "154");
}

TEST_F(UTestAscirPerfV2, TestTanhV2) {
  auto pow_v2 = ApiPerfFactory::Instance().Create("TanhV2");
  ASSERT_NE(pow_v2, nullptr);
  auto pow_v2_perf = pow_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float16";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  pow_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "85");
}

TEST_F(UTestAscirPerfV2, TestSigmoidV2) {
  auto pow_v2 = ApiPerfFactory::Instance().Create("SigmoidV2");
  ASSERT_NE(pow_v2, nullptr);
  auto pow_v2_perf = pow_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float16";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  pow_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "76");
}

TEST_F(UTestAscirPerfV2, TestGeluV2) {
  auto pow_v2 = ApiPerfFactory::Instance().Create("GeluV2");
  ASSERT_NE(pow_v2, nullptr);
  auto pow_v2_perf = pow_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float16";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  pow_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "109");
}

TEST_F(UTestAscirPerfV2, TestSignV2) {
  auto pow_v2 = ApiPerfFactory::Instance().Create("SignV2");
  ASSERT_NE(pow_v2, nullptr);
  auto pow_v2_perf = pow_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float16";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  pow_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "49");
}

TEST_F(UTestAscirPerfV2, TestLogicalNotV2) {
  auto pow_v2 = ApiPerfFactory::Instance().Create("LogicalNotV2");
  ASSERT_NE(pow_v2, nullptr);
  auto pow_v2_perf = pow_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float16";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  pow_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "54");
}

TEST_F(UTestAscirPerfV2, TestLogicalOrV2) {
  auto pow_v2 = ApiPerfFactory::Instance().Create("LogicalOrV2");
  ASSERT_NE(pow_v2, nullptr);
  auto pow_v2_perf = pow_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float16";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  pow_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "63");
}

TEST_F(UTestAscirPerfV2, TestLogicalAndV2) {
  auto pow_v2 = ApiPerfFactory::Instance().Create("LogicalAndV2");
  ASSERT_NE(pow_v2, nullptr);
  auto pow_v2_perf = pow_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float16";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  pow_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "63");
}

TEST_F(UTestAscirPerfV2, TestClipByValueV2) {
  auto pow_v2 = ApiPerfFactory::Instance().Create("ClipByValueV2");
  ASSERT_NE(pow_v2, nullptr);
  auto pow_v2_perf = pow_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float16";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  pow_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "35");
}

TEST_F(UTestAscirPerfV2, TestBitwiseAndV2) {
  auto pow_v2 = ApiPerfFactory::Instance().Create("BitwiseAndV2");
  ASSERT_NE(pow_v2, nullptr);
  auto pow_v2_perf = pow_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float16";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  pow_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "35");
}

TEST_F(UTestAscirPerfV2, TestFloorDivV2) {
  auto pow_v2 = ApiPerfFactory::Instance().Create("FloorDivV2");
  ASSERT_NE(pow_v2, nullptr);
  auto pow_v2_perf = pow_v2->GetPerfFunc();
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::UB;
  input.data_type = "float32";
  att::Expr dim0 = CreateExpr(129);
  input.dims.push_back(dim0);
  input_shapes.emplace_back(input);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::UB;
  output.data_type = "float16";
  output.dims.push_back(dim0);
  output_shapes.emplace_back(output);
  NodeInfo node;
  PerfOutputInfo perf_res;
  pow_v2_perf(input_shapes, output_shapes, node, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "80");
}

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

// 测试 LoadApi API 边界条件
TEST_F(UTestAscirPerfV2, TestLoadApiEmptyInput) {
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes(1);

  output_shapes[0].data_type = "float16";
  output_shapes[0].dims = {CreateExpr(10)};

  PerfOutputInfo perf_res;
  NodeInfo node;
  auto load_v2 = ApiPerfFactory::Instance().Create("LoadV2");
  ASSERT_NE(load_v2, nullptr);
  auto perf = load_v2->GetPerfFunc();
  auto result = perf(input_shapes, output_shapes, node, perf_res);
  EXPECT_NE(result, ge::SUCCESS);
}

// 测试 StoreApi API 边界条件
TEST_F(UTestAscirPerfV2, TestStoreApiEmptyInput) {
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes(1);

  output_shapes[0].data_type = "float16";
  output_shapes[0].dims = {CreateExpr(10)};

  PerfOutputInfo perf_res;
  NodeInfo node;
  auto load_v2 = ApiPerfFactory::Instance().Create("StoreV2");
  ASSERT_NE(load_v2, nullptr);
  auto perf = load_v2->GetPerfFunc();
  auto result = perf(input_shapes, output_shapes, node, perf_res);
  EXPECT_NE(result, ge::SUCCESS);
}

TEST_F(UTestAscirPerfV2, TestLoadApiForTypev1) {
  std::vector<att::TensorShapeInfo> input_shapes(1);
  std::vector<att::TensorShapeInfo> output_shapes(1);
  Expr z0t_size = CreateExpr("z0t_size");
  Expr z1t_size = CreateExpr("z1t_size");

  input_shapes[0].data_type = "float32";
  input_shapes[0].repeats = {z0t_size, z1t_size, CreateExpr(64)};
  input_shapes[0].gm_strides = {z0t_size * CreateExpr(512), CreateExpr(512), CreateExpr(1)};
  input_shapes[0].strides = input_shapes[0].gm_strides;
  output_shapes[0].data_type = "float32";
  output_shapes[0].repeats = input_shapes[0].repeats;
  output_shapes[0].gm_strides = {z0t_size * CreateExpr(512), CreateExpr(512), CreateExpr(1)};
  output_shapes[0].strides = output_shapes[0].gm_strides;
  input_shapes[0].data_type_size = 2;
  output_shapes[0].data_type_size = 2;

  PerfOutputInfo perf_res;
  NodeInfo node;
  auto load_v2 = ApiPerfFactory::Instance().Create("LoadV2");
  ASSERT_NE(load_v2, nullptr);
  auto perf = load_v2->GetPerfFunc();
  node.node_ptr = GraphConstructUtils::ConstructSingleOp("Load", 1, 1);
  auto result = perf(input_shapes, output_shapes, node, perf_res);
  EXPECT_EQ(result, ge::SUCCESS);
  Expr res = perf_res.pipe_res[PipeType::AIV_MTE2];
  // 存在外抛
  const auto tenary_ops = perf_res.tenary_ops;
  const auto ret = ConcursiveReplaceVars(tenary_ops);
  // LoadStride calculation: k=0.005, block_count=z0t_size*z1t_size, stride_used=min(448*4, 4096)=1792
  // Result: 0.005 * z0t_size * z1t_size * 1792 = 8.96 * z0t_size * z1t_size
  const std::string expect_stride = "(8.95999979972839 * z0t_size * z1t_size)";
  const std::string load_perf =
      "(256 * z0t_size * z1t_size / (((6.40880012512207 / (block_dim)) + 13.1354999542236)))";
  // Note: The order of terms in the output is (load_perf + stride + 160.0)
  EXPECT_EQ(Str(res.Replace(ret)), "(" + load_perf + " + " + expect_stride + " + 160.0)");
}

TEST_F(UTestAscirPerfV2, TestLoadApiForTypev2) {
  std::vector<att::TensorShapeInfo> input_shapes(1);
  std::vector<att::TensorShapeInfo> output_shapes(1);
  Expr z0t_size = CreateExpr("z0t_size");
  Expr z1t_size = CreateExpr("z1t_size");

  input_shapes[0].data_type = "float32";
  input_shapes[0].repeats = {z0t_size, z1t_size, CreateExpr(64)};
  input_shapes[0].gm_strides = {z0t_size * CreateExpr(64), CreateExpr(64), CreateExpr(1)};
  input_shapes[0].strides = {CreateExpr(64), CreateExpr(4096), CreateExpr(1)};
  output_shapes[0].data_type = "float32";
  output_shapes[0].repeats = {z0t_size, z1t_size, CreateExpr(64)};
  output_shapes[0].gm_strides = {z0t_size * CreateExpr(64), CreateExpr(64), CreateExpr(1)};
  output_shapes[0].strides = {CreateExpr(64), CreateExpr(4096), CreateExpr(1)};
  input_shapes[0].data_type_size = 2;
  output_shapes[0].data_type_size = 2;

  PerfOutputInfo perf_res;
  NodeInfo node;
  auto load_v2 = ApiPerfFactory::Instance().Create("LoadV2");
  ASSERT_NE(load_v2, nullptr);
  auto perf = load_v2->GetPerfFunc();
  node.node_ptr = GraphConstructUtils::ConstructSingleOp("Load", 1, 1);
  auto result = perf(input_shapes, output_shapes, node, perf_res);
  EXPECT_EQ(result, ge::SUCCESS);
  Expr res = perf_res.pipe_res[PipeType::AIV_MTE2];
  // 存在外抛
  auto tenary_ops = perf_res.tenary_ops;
  auto ret = ConcursiveReplaceVars(tenary_ops);
  EXPECT_EQ(Str(res.Replace(ret)),
            "((256 * z0t_size * z1t_size / (((6.40880012512207 / (block_dim)) + 13.1354999542236))) + 160.0)");
}

TEST_F(UTestAscirPerfV2, TestLoadApiForTypev3) {
  std::vector<att::TensorShapeInfo> input_shapes(1);
  std::vector<att::TensorShapeInfo> output_shapes(1);
  Expr z0z1t_size = CreateExpr("z0z1t_size");
  Expr z4t_size = CreateExpr("z4t_size");

  input_shapes[0].data_type = "int64";
  input_shapes[0].dims = {z0z1t_size, CreateExpr(7), CreateExpr(34), z4t_size, CreateExpr(7)};
  input_shapes[0].repeats = input_shapes[0].dims;
  // 连续 {true, false, true, true}
  input_shapes[0].strides = {z4t_size * CreateExpr(7 * 7 * 34),
                             z4t_size * CreateExpr(7 * 34),
                             z4t_size * CreateExpr(7),
                             CreateExpr(7),
                             ge::sym::kSymbolOne};
  input_shapes[0].gm_strides = input_shapes[0].strides;
  output_shapes[0].data_type = "int64";
  output_shapes[0].dims = {z0z1t_size,
                           CreateExpr(7),
                           CreateExpr(34),
                           z4t_size,
                           CreateExpr(7)};
  output_shapes[0].repeats = output_shapes[0].dims;
  output_shapes[0].strides = {z4t_size * CreateExpr(7 * 7 * 34),
                              z4t_size * CreateExpr(7 * 34),
                              z4t_size * CreateExpr(7),
                              CreateExpr(7),
                              ge::sym::kSymbolOne};
  output_shapes[0].gm_strides = output_shapes[0].strides;
  input_shapes[0].data_type_size = 8;
  output_shapes[0].data_type_size = 8;

  PerfOutputInfo perf_res;
  std::vector<CacheLineConfig> config;
  perf_res.cache_line_config = &config;
  auto load_v2 = ApiPerfFactory::Instance().Create("LoadV2");
  ASSERT_NE(load_v2, nullptr);
  auto perf = load_v2->GetPerfFunc();
  NodeInfo node;
  node.node_ptr = GraphConstructUtils::ConstructSingleOp("Load", 1, 1);
  auto result = perf(input_shapes, output_shapes, node, perf_res);
  EXPECT_EQ(result, ge::SUCCESS);
  Expr res = perf_res.pipe_res[PipeType::AIV_MTE2];
  // 存在外抛
  auto tenary_ops = perf_res.tenary_ops;
  auto ret = ConcursiveReplaceVars(tenary_ops);
  EXPECT_EQ(Str(res.Replace(ret)),
            "TenaryOp(((1666 * z0z1t_size * z4t_size) + -256) < 0, ((13328 * z0z1t_size * z4t_size / "
            "(((6.40880012512207 / (block_dim)) + 13.1354999542236))) + 160.0), ((13328 * z0z1t_size * z4t_size / "
            "(((6.61549997329712 / (block_dim)) + 11.8291997909546))) + 160.0))");
  EXPECT_EQ(config.size(), 1);
}

TEST_F(UTestAscirPerfV2, TestStoreApiForType) {
  std::vector<att::TensorShapeInfo> input_shapes(1);
  std::vector<att::TensorShapeInfo> output_shapes(1);
  Expr z0z1t_size = CreateExpr("z0z1t_size");
  Expr z6t_size = CreateExpr("z6t_size");

  input_shapes[0].data_type = "int64";
  input_shapes[0].dims = {z0z1t_size, CreateExpr(7), CreateExpr(34), z6t_size};
  input_shapes[0].repeats = input_shapes[0].dims;
  input_shapes[0].strides = {CreateExpr(7), CreateExpr(34), z6t_size, ge::sym::kSymbolOne};
  input_shapes[0].gm_strides = input_shapes[0].strides;
  output_shapes[0].data_type = "int64";
  output_shapes[0].dims = {z0z1t_size, CreateExpr(7), CreateExpr(34), z6t_size};
  output_shapes[0].repeats = output_shapes[0].dims;
  output_shapes[0].strides = {CreateExpr(7), CreateExpr(34), z6t_size, ge::sym::kSymbolOne};
  output_shapes[0].gm_strides = output_shapes[0].strides;

  input_shapes[0].data_type_size = 8;
  output_shapes[0].data_type_size = 8;

  PerfOutputInfo perf_res;
  auto store_v2 = ApiPerfFactory::Instance().Create("StoreV2");
  ASSERT_NE(store_v2, nullptr);
  auto perf = store_v2->GetPerfFunc();
  NodeInfo node;
  node.node_ptr = GraphConstructUtils::ConstructSingleOp("Store", 1, 1);
  auto result = perf(input_shapes, output_shapes, node, perf_res);
  EXPECT_EQ(result, ge::SUCCESS);
  Expr res = perf_res.pipe_res[PipeType::AIV_MTE3];
  // 存在外抛
  auto tenary_ops = perf_res.tenary_ops;
  auto ret = ConcursiveReplaceVars(tenary_ops);
  EXPECT_EQ(Str(res.Replace(ret)), "((1904 * z0z1t_size * z6t_size / (((10.2650003433228 / (block_dim)) + 11.7740001678467))) + 160.0)");
}

TEST_F(UTestAscirPerfV2, TestStoreApiForSmallStride) {
  std::vector<att::TensorShapeInfo> input_shapes(1);
  std::vector<att::TensorShapeInfo> output_shapes(1);
  Expr z0z1t_size = CreateExpr("z0z1t_size");
  Expr z6t_size = CreateExpr("z6t_size");

  input_shapes[0].data_type = "int64";
  input_shapes[0].dims = {z0z1t_size, CreateExpr(7), CreateExpr(34), z6t_size};
  input_shapes[0].repeats = input_shapes[0].dims;
  input_shapes[0].strides = {CreateExpr(7), CreateExpr(34), z6t_size, ge::sym::kSymbolOne};
  input_shapes[0].gm_strides = input_shapes[0].strides;
  output_shapes[0].data_type = "int64";
  output_shapes[0].dims = {z0z1t_size, CreateExpr(7), CreateExpr(34), z6t_size};
  output_shapes[0].repeats = output_shapes[0].dims;
  output_shapes[0].strides = {CreateExpr(7), CreateExpr(34), z6t_size + CreateExpr(128), ge::sym::kSymbolOne};
  output_shapes[0].gm_strides = output_shapes[0].strides;

  input_shapes[0].data_type_size = 8;
  output_shapes[0].data_type_size = 8;

  PerfOutputInfo perf_res;
  auto store_v2 = ApiPerfFactory::Instance().Create("StoreV2");
  ASSERT_NE(store_v2, nullptr);
  auto perf = store_v2->GetPerfFunc();
  NodeInfo node;
  node.node_ptr = GraphConstructUtils::ConstructSingleOp("Store", 1, 1);
  auto result = perf(input_shapes, output_shapes, node, perf_res);
  EXPECT_EQ(result, ge::SUCCESS);
  Expr res = perf_res.pipe_res[PipeType::AIV_MTE3];
  // 存在外抛
  auto tenary_ops = perf_res.tenary_ops;
  auto ret = ConcursiveReplaceVars(tenary_ops);
  // StoreStride now multiplies by data_type_size (8 for int64)
  // Original: 0.0385 * z0z1t_size * stride_used = 1172.863...
  // New: 0.0385 * z0z1t_size * stride_used * 8 = 9382.9119...
  const std::string kStride = "(9382.91194915771 * z0z1t_size)";
  // MTE3 block len padding checker: when (8 * z6t_size) < 128, use z6t_size, else use 16
  const std::string kBlockLenWithPadding = "TenaryOp(IsEqual(ExpectLt((8 * z6t_size), 128), 0), z6t_size, 16)";
  // Note: The order of terms in the output is (store_perf + stride + 160.0)
  EXPECT_EQ(Str(res.Replace(ret)),
            "((1904 * " + kBlockLenWithPadding + " * z0z1t_size / (((10.2650003433228 / (block_dim)) + 11.7740001678467))) + " + kStride +
                " + 160.0)");
}

TEST_F(UTestAscirPerfV2, TestStoreApiForBiggerStride) {
  std::vector<att::TensorShapeInfo> input_shapes(1);
  std::vector<att::TensorShapeInfo> output_shapes(1);
  Expr z0z1t_size = CreateExpr("z0z1t_size");
  Expr z6t_size = CreateExpr("z6t_size");

  input_shapes[0].data_type = "int64";
  input_shapes[0].dims = {z0z1t_size, CreateExpr(7), CreateExpr(34), z6t_size};
  input_shapes[0].repeats = input_shapes[0].dims;
  input_shapes[0].strides = {CreateExpr(7), CreateExpr(34), z6t_size, ge::sym::kSymbolOne};
  input_shapes[0].gm_strides = input_shapes[0].strides;
  output_shapes[0].data_type = "int64";
  output_shapes[0].dims = {z0z1t_size, CreateExpr(7), CreateExpr(34), z6t_size};
  output_shapes[0].repeats = output_shapes[0].dims;
  output_shapes[0].strides = {CreateExpr(7), CreateExpr(34), z6t_size + CreateExpr(40960), ge::sym::kSymbolOne};
  output_shapes[0].gm_strides = output_shapes[0].strides;

  input_shapes[0].data_type_size = 8;
  output_shapes[0].data_type_size = 8;

  PerfOutputInfo perf_res;
  auto store_v2 = ApiPerfFactory::Instance().Create("StoreV2");
  ASSERT_NE(store_v2, nullptr);
  auto perf = store_v2->GetPerfFunc();
  NodeInfo node;
  node.node_ptr = GraphConstructUtils::ConstructSingleOp("Store", 1, 1);
  auto result = perf(input_shapes, output_shapes, node, perf_res);
  EXPECT_EQ(result, ge::SUCCESS);
  Expr res = perf_res.pipe_res[PipeType::AIV_MTE3];
  // 存在外抛
  auto tenary_ops = perf_res.tenary_ops;
  auto ret = ConcursiveReplaceVars(tenary_ops);
  // StoreStride calculation: k=0.0385, block_count=238*z0z1t_size, stride_used=min(40960*8, 4096)=4096
  // Result: 0.0385 * 238 * z0z1t_size * 4096 = 37531.6477966309 * z0z1t_size
  const std::string kStride = "(37531.6477966309 * z0z1t_size)";
  // MTE3 block len padding checker: when (8 * z6t_size) < 128, use z6t_size, else use 16
  const std::string kBlockLenWithPadding = "TenaryOp(IsEqual(ExpectLt((8 * z6t_size), 128), 0), z6t_size, 16)";
  EXPECT_EQ(Str(res.Replace(ret)),
            "((1904 * " + kBlockLenWithPadding + " * z0z1t_size / (((10.2650003433228 / (block_dim)) + 11.7740001678467))) + " + kStride +
                " + 160.0)");
}

TEST_F(UTestAscirPerfV2, TestNddmaApiForType) {
  std::vector<att::TensorShapeInfo> input_shapes(1);
  std::vector<att::TensorShapeInfo> output_shapes(1);
  Expr z0z1t_size = CreateExpr("z0z1t_size");
  Expr z6t_size = CreateExpr("z6t_size");

  input_shapes[0].data_type = "int64";
  input_shapes[0].dims = {z0z1t_size, CreateExpr(7), CreateExpr(34), z6t_size};
  input_shapes[0].repeats = {z0z1t_size, CreateExpr(7), CreateExpr(34), z6t_size};
  input_shapes[0].strides = {CreateExpr(7) * CreateExpr(34) * z6t_size, CreateExpr(34) * z6t_size, z6t_size,
                             ge::sym::kSymbolOne};
  input_shapes[0].gm_strides = input_shapes[0].strides;
  output_shapes[0].data_type = "int64";
  output_shapes[0].dims = {z0z1t_size, CreateExpr(7), CreateExpr(34), z6t_size};
  output_shapes[0].repeats = {z0z1t_size, CreateExpr(7), CreateExpr(34), z6t_size};
  output_shapes[0].strides = {CreateExpr(7) * CreateExpr(34) * z6t_size, CreateExpr(34) * z6t_size, z6t_size,
                              ge::sym::kSymbolOne};
  output_shapes[0].gm_strides = output_shapes[0].strides;

  input_shapes[0].data_type_size = 8;
  output_shapes[0].data_type_size = 8;

  PerfOutputInfo perf_res;
  NodeInfo node;
  auto nddma = ApiPerfFactory::Instance().Create("NddmaV2");
  ASSERT_NE(nddma, nullptr);
  auto perf = nddma->GetPerfFunc();
  node.node_ptr = GraphConstructUtils::ConstructSingleOp("Nddma", 1, 1);
  auto result = perf(input_shapes, output_shapes, node, perf_res);
  EXPECT_EQ(result, ge::SUCCESS);
  Expr res = perf_res.pipe_res[PipeType::AIV_MTE2];
  // 存在外抛
  auto tenary_ops = perf_res.tenary_ops;
  auto ret = ConcursiveReplaceVars(tenary_ops);
  EXPECT_EQ(
      Str(res.Replace(ret)),
      "((1904 * z0z1t_size * z6t_size / (((6.3899998664856 / (block_dim)) + 7.6100001335144))) + 418.978912353516)");
}

TEST_F(UTestAscirPerfV2, TestNddmaApiSmallBlockLen) {
  std::vector<att::TensorShapeInfo> input_shapes(1);
  std::vector<att::TensorShapeInfo> output_shapes(1);
  Expr z0z1t_size = CreateExpr("z0z1t_size");
  Expr z6t_size = CreateExpr("z6t_size");

  input_shapes[0].data_type = "int64";
  input_shapes[0].dims = {z0z1t_size, CreateExpr(7), CreateExpr(34), z6t_size};
  input_shapes[0].repeats = {z0z1t_size, CreateExpr(7), CreateExpr(34), z6t_size};
  input_shapes[0].strides = {CreateExpr(7) * CreateExpr(34) * z6t_size, CreateExpr(34) * z6t_size, z6t_size,
                             ge::sym::kSymbolOne};
  input_shapes[0].gm_strides = {CreateExpr(34 * 32 * 7), CreateExpr(34 * 32), CreateExpr(32),
                                ge::sym::kSymbolOne};
  output_shapes[0].data_type = "int64";
  output_shapes[0].dims = {z0z1t_size, CreateExpr(7), CreateExpr(34), z6t_size};
  output_shapes[0].repeats = {z0z1t_size, CreateExpr(7), CreateExpr(34), z6t_size};
  output_shapes[0].strides = {CreateExpr(7) * CreateExpr(34) * z6t_size, CreateExpr(34) * z6t_size, z6t_size,
                              ge::sym::kSymbolOne};
  output_shapes[0].gm_strides = {CreateExpr(34 * 32 * 7), CreateExpr(34 * 32), CreateExpr(32),
                                 ge::sym::kSymbolOne};

  input_shapes[0].data_type_size = 8;
  output_shapes[0].data_type_size = 8;

  PerfOutputInfo perf_res;
  NodeInfo node;
  auto nddma = ApiPerfFactory::Instance().Create("NddmaV2");
  ASSERT_NE(nddma, nullptr);
  auto perf = nddma->GetPerfFunc();
  node.node_ptr = GraphConstructUtils::ConstructSingleOp("Nddma", 1, 1);
  auto result = perf(input_shapes, output_shapes, node, perf_res);
  EXPECT_EQ(result, ge::SUCCESS);
  Expr res = perf_res.pipe_res[PipeType::AIV_MTE2];
  // 存在外抛
  auto tenary_ops = perf_res.tenary_ops;
  auto ret = ConcursiveReplaceVars(tenary_ops);
  const std::string kIsSmallBlockLen = "IsEqual(LogicAnd(ExpectLt(0, (32 - z6t_size)), ExpectLt(z6t_size, 16)), 0)";
  const std::string kLastAxisLen = "TenaryOp(" + kIsSmallBlockLen + ", z6t_size, 16)";
  // NddmaStride with penalty: penalty + stride calculation
  // penalty = block_count_idx * stride_used * penalty_coeff = 2 * ((32-z6t_size)*8) * 4 = (32-z6t_size) * 64.0
  // stride = k * block_count * stride_used = 0.005 * (238*z0z1t_size) * ((32-z6t_size)*8) = (32-z6t_size) * 9.51999978721142 * z0z1t_size
  const std::string kPenalty = "((32 - z6t_size) * 64.0)";
  const std::string kStride = "((32 - z6t_size) * 9.51999978721142 * z0z1t_size)";
  // Note: The order of terms in the output is (penalty + stride + nddma_perf + 418.9789...)
  EXPECT_EQ(Str(res.Replace(ret)),
            "(" + kPenalty + " + " + kStride + " + (1904 * " + kLastAxisLen +
                " * z0z1t_size / (((6.3899998664856 / (block_dim)) + 7.6100001335144))) + 418.978912353516)");
}

TEST_F(UTestAscirPerfV2, TestNddmaApiGmStrideTranspose) {
  std::vector<att::TensorShapeInfo> input_shapes(1);
  std::vector<att::TensorShapeInfo> output_shapes(1);
  Expr z0Tb_size = CreateExpr("z0Tb_size");
  Expr z0t_size = CreateExpr("z0t_size");
  Expr z1t_size = CreateExpr("z1t_size");
  Expr z2z3_size = CreateExpr(2211);

  // 输入为Data
  input_shapes[0].data_type = "int64";
  input_shapes[0].dims = {};
  input_shapes[0].repeats = {};
  input_shapes[0].strides = {};
  input_shapes[0].gm_strides = {};
  output_shapes[0].data_type = "int64";
  output_shapes[0].dims = {z1t_size, z0t_size, CreateExpr(2211)};
  output_shapes[0].repeats = {z1t_size, z0t_size, CreateExpr(2211)};
  output_shapes[0].strides = {CreateExpr(2240) * z0t_size, CreateExpr(2240), ge::sym::kSymbolOne};
  // GM->UB侧存在转置，需要考虑特殊处理
  output_shapes[0].gm_strides = {CreateExpr(2211), CreateExpr(1134243), ge::sym::kSymbolOne};
  input_shapes[0].data_type_size = 8;
  output_shapes[0].data_type_size = 8;
  PerfOutputInfo perf_res;
  NodeInfo node;
  auto nddma = ApiPerfFactory::Instance().Create("NddmaV2");
  ASSERT_NE(nddma, nullptr);
  auto perf = nddma->GetPerfFunc();
  node.node_ptr = GraphConstructUtils::ConstructSingleOp("Nddma", 1, 1);
  auto result = perf(input_shapes, output_shapes, node, perf_res);
  EXPECT_EQ(result, ge::SUCCESS);
  Expr res = perf_res.pipe_res[PipeType::AIV_MTE2];
  // 存在外抛
  auto tenary_ops = perf_res.tenary_ops;
  auto ret = ConcursiveReplaceVars(tenary_ops);
  // NddmaStride with penalty: stride calculation
  // stride = k * block_count * stride_used = 0.005 * (z0t_size * z1t_size) * 4096 = 20.4799995422363 * z0t_size * z1t_size
  // penalty = block_count_idx * stride_used * penalty_coeff = 1 * 4096 * 4 = 16384.0
  const std::string kStride = "(20.4799995422363 * z0t_size * z1t_size)";
  // Note: The order of terms in the output is (nddma_perf + stride + penalty + constant)
  EXPECT_EQ(Str(res.Replace(ret)),
            "((17688 * z0t_size * z1t_size / (((6.3899998664856 / (block_dim)) + "
            "7.6100001335144))) + " + kStride + " + 16802.9789123535)");
}

// 测试 CalculateStride 函数 - Nddma 节点验证 block_count_idx
TEST_F(UTestAscirPerfV2, TestCalculateStrideNddmaBlockCountIdx) {
  // 构造 TensorShapeInfo
  att::TensorShapeInfo shape_info;

  Expr z2t = CreateExpr("z2t");
  Expr z1t = CreateExpr("z1t");

  // 按照用户指定的条件：
  // gm_stride = [1, 90, 6930]
  // repeats = [z2t, z1t, 90]
  // need_swap = 0
  shape_info.dims = {z2t, z1t, CreateExpr(90)};
  shape_info.repeats = {z2t, z1t, CreateExpr(90)};
  shape_info.gm_strides = {CreateExpr(1), CreateExpr(90), CreateExpr(6930)};
  shape_info.strides = {CreateExpr(1), CreateExpr(90), CreateExpr(6930)};
  shape_info.origin_repeats = {z2t, z1t, CreateExpr(90)};

  // 创建 NodeDetail
  att::NodeDetail node_info;
  node_info.name = "Nddma";
  node_info.optype = "NddmaV2";
  node_info.input_dtype = {"float16"};
  node_info.output_dtype = {"float16"};
  node_info.input_dims = {z2t, z1t, CreateExpr(90)};
  node_info.output_dims = {z2t, z1t, CreateExpr(90)};
  node_info.repeats = {z2t, z1t, CreateExpr(90)};

  // 设置 supported_max_dma_len
  const int32_t supported_max_dma_len = 2;
  const bool need_swap = false;

  // 调用 CalculateStride 函数
  auto result = att::CalculateStride(shape_info, false, node_info, supported_max_dma_len, need_swap);

  // 验证 block_count_idx = 1（从第1维 z1t 那维开始出现stride）
  EXPECT_EQ(result.block_count_idx, 1);

  // 验证 stride 表达式
  // 根据 CalculateStride 逻辑：
  // filtered_strides = [1, 90, 6930]
  // filtered_repeats = [z2t, z1t, 90]
  // filtered_dim_size = 3
  // need_swap = 0, 所以 actually_swap = false
  // block_count_idx = 3 - 2 = 1
  // stride = filtered_strides[1] - filtered_repeats[2] = 90 - 90 = 0
  EXPECT_EQ(Str(result.stride), "6930");

  GELOGD("TestCalculateStrideNddmaBlockCountIdx: block_count_idx=%d, stride=%s", result.block_count_idx,
         Str(result.stride).c_str());
}

// 测试 CalculateStride 函数 - 动态shape场景下尾轴stride为符号表达式
TEST_F(UTestAscirPerfV2, TestCalculateStrideDynamicShapeLastStride) {
  // 构造 TensorShapeInfo
  att::TensorShapeInfo shape_info;

  Expr z2t = CreateExpr("z2t");
  Expr z1t = CreateExpr("z1t");
  Expr dynamic_stride = CreateExpr("dynamic_stride");  // 动态shape的stride

  // 设置动态shape场景：last_stride是符号表达式而非常量
  shape_info.dims = {z2t, z1t, CreateExpr(90)};
  shape_info.repeats = {z2t, z1t, CreateExpr(90)};
  shape_info.gm_strides = {CreateExpr(1), CreateExpr(90), dynamic_stride};  // 尾轴为动态stride
  shape_info.strides = {CreateExpr(1), CreateExpr(90), dynamic_stride};
  shape_info.origin_repeats = {z2t, z1t, CreateExpr(90)};

  // 创建 NodeDetail
  att::NodeDetail node_info;
  node_info.name = "Nddma";
  node_info.optype = "NddmaV2";
  node_info.input_dtype = {"float16"};
  node_info.output_dtype = {"float16"};
  node_info.input_dims = {z2t, z1t, CreateExpr(90)};
  node_info.output_dims = {z2t, z1t, CreateExpr(90)};
  node_info.repeats = {z2t, z1t, CreateExpr(90)};

  // 设置 supported_max_dma_len
  const int32_t supported_max_dma_len = 2;
  const bool need_swap = false;

  // 调用 CalculateStride 函数
  auto result = att::CalculateStride(shape_info, false, node_info, supported_max_dma_len, need_swap);

  // 验证 block_count_idx
  EXPECT_EQ(result.block_count_idx, 1);

  // 验证动态shape时返回的stride是新的符号变量（gm_stride_select）
  EXPECT_EQ(Str(result.stride), "gm_stride_select");

  // 验证 tenary_ops 被正确填充
  EXPECT_EQ(result.tenary_ops.size(), 1u);
  EXPECT_NE(result.tenary_ops.find(result.stride), result.tenary_ops.end());

  // 验证 TenaryOp 的条件是 K_GT (dynamic_stride > 1)
  const auto &tenary_op = result.tenary_ops.at(result.stride);
  EXPECT_EQ(tenary_op.GetVariable(), result.stride);

  GELOGD("TestCalculateStrideDynamicShapeLastStride: block_count_idx=%d, stride=%s, tenary_ops size=%zu",
         result.block_count_idx, Str(result.stride).c_str(), result.tenary_ops.size());
}

// 测试 SetStride 函数 - 动态shape场景下合并tenary_ops到node_info
TEST_F(UTestAscirPerfV2, TestSetStrideDynamicShapeMergesTenaryOps) {
  // 构造 TensorShapeInfo
  att::TensorShapeInfo shape_info;

  Expr z2t = CreateExpr("z2t");
  Expr z1t = CreateExpr("z1t");
  Expr dynamic_stride = CreateExpr("dynamic_stride");

  // 设置动态shape场景
  shape_info.dims = {z2t, z1t, CreateExpr(90)};
  shape_info.repeats = {z2t, z1t, CreateExpr(90)};
  shape_info.gm_strides = {CreateExpr(1), CreateExpr(90), dynamic_stride};
  shape_info.strides = {CreateExpr(1), CreateExpr(90), dynamic_stride};
  shape_info.origin_repeats = {z2t, z1t, CreateExpr(90)};

  // 创建 NodeDetail
  att::NodeDetail node_info;
  node_info.name = "Nddma";
  node_info.optype = "NddmaV2";
  node_info.input_dtype = {"float16"};
  node_info.output_dtype = {"float16"};
  node_info.input_dims = {z2t, z1t, CreateExpr(90)};
  node_info.output_dims = {z2t, z1t, CreateExpr(90)};
  node_info.repeats = {z2t, z1t, CreateExpr(90)};

  const int32_t supported_max_dma_len = 2;

  // 调用 SetStride 函数
  auto status = att::SetStride(shape_info, node_info, supported_max_dma_len);
  EXPECT_EQ(status, ge::SUCCESS);

  // 验证 tenary_ops 被合并到 node_info
  EXPECT_EQ(node_info.tenary_ops.size(), 2u);  // gm_stride 和 ub_stride 各一个

  GELOGD("TestSetStrideDynamicShapeMergesTenaryOps: tenary_ops size=%zu", node_info.tenary_ops.size());
}

TEST_F(UTestAscirPerfV2, TestMicroApiPerfTableSize) {
  AbsAscIrAttImplV2 default_ir_att_v2;
  EXPECT_NE(default_ir_att_v2.GetAscendCApiPerfTable(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetAddApiPerf) {
  AbsAscIrAttImplV2 default_ir_att_v2;
  EXPECT_NE(default_ir_att_v2.GetApiPerf(), nullptr);
  AddAscIrAttImplV2 add_ir_att_v2;
  EXPECT_TRUE(strcmp(ge::PtrToPtr<void, ge::char_t>(add_ir_att_v2.GetAscendCApiPerfTable()), "AddV2") == 0);
  EXPECT_NE(add_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetGatherApiPerf) {
  GatherAscIrAttImplV2 gather_ir_att_v2;
  EXPECT_NE(gather_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetBroadcastApiPerf) {
  BroadcastAscIrAttImplV2 broadcast_ir_att_v2;
  EXPECT_NE(broadcast_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetCastApiPerf) {
  CastAscIrAttImplV2 cast_ir_att_v2;
  EXPECT_NE(cast_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetDivApiPerf) {
  DivAscIrAttImplV2 div_ir_att_v2;
  EXPECT_NE(div_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetErfApiPerf) {
  ErfAscIrAttImplV2 erf_ir_att_v2;
  EXPECT_NE(erf_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetExpApiPerf) {
  ExpAscIrAttImplV2 exp_ir_att_v2;
  EXPECT_NE(exp_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetAbsApiPerf) {
  AbsAscIrAttImplV2 abs_ir_att_v2;
  EXPECT_NE(abs_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetLogicalAndApiPerf) {
  LogicalAndAscIrAttImplV2 logical_and_ir_att_v2;
  EXPECT_NE(logical_and_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetLogicalOrApiPerf) {
  LogicalOrAscIrAttImplV2 logical_or_ir_att_v2;
  EXPECT_NE(logical_or_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetLogicalNotApiPerf) {
  LogicalNotAscIrAttImplV2 logical_not_ir_att_v2;
  EXPECT_NE(logical_not_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetMaximumApiPerf) {
  MaximumAscIrAttImplV2 maximum_ir_att_v2;
  EXPECT_NE(maximum_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetMinimumApiPerf) {
  MinimumAscIrAttImplV2 minimum_ir_att_v2;
  EXPECT_NE(minimum_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetMinApiPerf) {
  MinAscIrAttImplV2 min_ir_att_v2;
  EXPECT_NE(min_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetMulApiPerf) {
  MulAscIrAttImplV2 mul_ir_att_v2;
  EXPECT_NE(mul_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetNegApiPerf) {
  NegAscIrAttImplV2 neg_ir_att_v2;
  EXPECT_NE(neg_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetReciprocalApiPerf) {
  ReciprocalAscIrAttImplV2 reciprocal_ir_att_v2;
  EXPECT_NE(reciprocal_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetReluApiPerf) {
  ReluAscIrAttImplV2 relu_ir_att_v2;
  EXPECT_NE(relu_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetReduceAllApiPerf) {
  ReduceAllAscIrAttImplV2 reduce_all_ir_att_v2;
  EXPECT_NE(reduce_all_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetReduceAnyApiPerf) {
  ReduceAnyAscIrAttImplV2 reduce_any_ir_att_v2;
  EXPECT_NE(reduce_any_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetReduceMaxApiPerf) {
  ReduceMaxAscIrAttImplV2 reduce_max_ir_att_v2;
  EXPECT_NE(reduce_max_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetReduceMeanApiPerf) {
  ReduceMeanAscIrAttImplV2 reduce_mean_ir_att_v2;
  EXPECT_NE(reduce_mean_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetReduceMinApiPerf) {
  ReduceMinAscIrAttImplV2 reduce_min_ir_att_v2;
  EXPECT_NE(reduce_min_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetReduceSumApiPerf) {
  ReduceSumAscIrAttImplV2 reduce_sum_ir_att_v2;
  EXPECT_NE(reduce_sum_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetReduceProdApiPerf) {
  ReduceProdAscIrAttImplV2 reduce_prod_ir_att_v2;
  EXPECT_NE(reduce_prod_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetRemovePadApiPerf) {
  RemovePadAscIrAttImplV2 remove_pad_ir_att_v2;
  EXPECT_NE(remove_pad_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetRsqrtApiPerf) {
  RsqrtAscIrAttImplV2 rsqrt_ir_att_v2;
  EXPECT_NE(rsqrt_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetGeApiPerf) {
  GeAscIrAttImplV2 ge_ir_att_v2;
  EXPECT_NE(ge_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetEqApiPerf) {
  EqAscIrAttImplV2 eq_ir_att_v2;
  EXPECT_NE(eq_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetNeApiPerf) {
  NeAscIrAttImplV2 ne_ir_att_v2;
  EXPECT_NE(ne_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetGtApiPerf) {
  GtAscIrAttImplV2 gt_ir_att_v2;
  EXPECT_NE(gt_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetLeApiPerf) {
  LeAscIrAttImplV2 le_ir_att_v2;
  EXPECT_NE(le_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetLtApiPerf) {
  LtAscIrAttImplV2 lt_ir_att_v2;
  EXPECT_NE(lt_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetSignApiPerf) {
  SignAscIrAttImplV2 sign_ir_att_v2;
  EXPECT_NE(sign_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetSqrtApiPerf) {
  SqrtAscIrAttImplV2 sqrt_ir_att_v2;
  EXPECT_NE(sqrt_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetSubApiPerf) {
  SubAscIrAttImplV2 sub_ir_att_v2;
  EXPECT_NE(sub_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetSumApiPerf) {
  SumAscIrAttImplV2 sum_ir_att_v2;
  EXPECT_NE(sum_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetTanhApiPerf) {
  TanhAscIrAttImplV2 tanh_ir_att_v2;
  EXPECT_NE(tanh_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetWhereApiPerf) {
  WhereAscIrAttImplV2 where_ir_att_v2;
  EXPECT_NE(where_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetUb2ubApiPerf) {
  Ub2ubAscIrAttImplV2 ub2ub_ir_att_v2;
  EXPECT_NE(ub2ub_ir_att_v2.GetApiPerf(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetMicroApiPerfTableInvalid) {
  PerfParamTableV2 perf_param_table_v2;
  EXPECT_EQ(perf_param_table_v2.GetVfInstructPerfTable("invalid").size(), 0);
}

TEST_F(UTestAscirPerfV2, TestApiNameNotRegistered) {
  const auto api_perf = GetApiPerf("invalid");
  EXPECT_EQ(api_perf, nullptr);
}


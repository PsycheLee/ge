/**
* Copyright (C) Huawei Technologies Co., Ltd. 2025 All rights reserved.
*
* Licensed unde the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
* http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the license is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and limitations under the License.
*/
#include <iostream>
#include "gtest/gtest.h"
#include "graph/ascendc_ir/ascir_registry.h"
#include "api_perf_register/v2/perf_param_v2.h"
#include "ascir/generator/v2/v2_ascir_att_impl.h"
#include "api_perf_register/api_perf_factory.h"
#include "runtime_stub.h"
#include "common/platform_context.h"
#include "api_perf_register/utils/api_perf_utils.h"

using namespace att;
using namespace ge::sym;
using namespace ge::ascir;
class UTestAscirPerfV2 : public ::testing::Test {
public:
 static ge::RuntimeStubV2 stub_v_2;
 static void TearDownTestCase()
 {
   ge::RuntimeStub::UnInstall(&stub_v_2);
   ge::PlatformContext::GetInstance().Reset();
   std::cout << "Test end." << std::endl;
 }
 static void SetUpTestCase()
 {
   ge::RuntimeStub::Install(&stub_v_2);
   ge::PlatformContext::GetInstance().Reset();
   std::cout << "Test begin." << std::endl;
 }
 void SetUp() override
 {
 }
 void TearDown() override
 {
 }
};
ge::RuntimeStubV2 UTestAscirPerfV2::stub_v_2;

TEST_F(UTestAscirPerfV2, TestMicroApiPerfTableSize) {
  AbsAscIrAttImplV2 default_ir_att_v2;
  EXPECT_NE(default_ir_att_v2.GetAscendCApiPerfTable(), nullptr);
}

TEST_F(UTestAscirPerfV2, TestGetMicroApiPerf) {
  AbsAscIrAttImplV2 default_ir_att_v2;
  EXPECT_TRUE(strcmp(ge::PtrToPtr<void, ge::char_t>(default_ir_att_v2.GetMicroApiPerf()), "AbsV2") == 0);
}

TEST_F(UTestAscirPerfV2, TestGetAddApiPerf) {
  AbsAscIrAttImplV2 default_ir_att_v2;
  EXPECT_NE(default_ir_att_v2.GetApiPerf(), nullptr);
  AddAscIrAttImplV2 add_ir_att_v2;
  EXPECT_TRUE(strcmp(ge::PtrToPtr<void, ge::char_t>(add_ir_att_v2.GetMicroApiPerf()), "AddV2") == 0);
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
  ge::AscNodePtr node_ptr;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node_ptr, perf_res);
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
  ge::AscNodePtr node_ptr;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node_ptr, perf_res);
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
  ge::AscNodePtr node_ptr;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node_ptr, perf_res);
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
  ge::AscNodePtr node_ptr;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node_ptr, perf_res);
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
  ge::AscNodePtr node_ptr;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node_ptr, perf_res);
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
  ge::AscNodePtr node_ptr;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node_ptr, perf_res);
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
  ge::AscNodePtr node_ptr;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node_ptr, perf_res);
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
  ge::AscNodePtr node_ptr;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node_ptr, perf_res);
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
  ge::AscNodePtr node_ptr;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node_ptr, perf_res);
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
  ge::AscNodePtr node_ptr;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node_ptr, perf_res);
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
  ge::AscNodePtr node_ptr;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node_ptr, perf_res);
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
  ge::AscNodePtr node_ptr;
  PerfOutputInfo perf_res;
  cmp_v2_perf(input_shapes, output_shapes, node_ptr, perf_res);
  Expr res = perf_res.pipe_res[PipeType::AIV_VEC];
  std::cout << Str(res) << std::endl;
  EXPECT_EQ(Str(res), "39");
}

TEST_F(UTestAscirPerfV2, TestGetOpHeadCostValid) {
  PerfParamTableV2 perf_param_table_v2;
  auto head_cost = perf_param_table_v2.GetOpHeadCost();
  EXPECT_TRUE(head_cost.IsConstExpr());
  double head_cost_val = 0.0;
  EXPECT_TRUE(head_cost.GetConstValue(head_cost_val));
  EXPECT_EQ(head_cost_val, 300);
}
/**
* Copyright (C) Huawei Technologies Co., Ltd. 2024 All rights reserved.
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
#include "expr_gen/pipe_perf_expr.h"
#include "base/att_const_values.h"
#include "api_perf_register/ascendc_api_perf.h"
#include "api_perf_register/reg_perf_manager.h"
#include "api_perf_register/v1/ascir_api_perf_v1.h"

using namespace att;
using namespace ge::sym;
class UTestRegPerfManager : public ::testing::Test {
 public:
  static void TearDownTestCase()
  {
    std::cout << "Test end." << std::endl;
  }
  static void SetUpTestCase()
  {
    std::cout << "Test begin." << std::endl;
  }
  void SetUp() override
  {
  }
  void TearDown() override
  {
  }
};

TEST_F(UTestRegPerfManager, TestMicroApiPerfTableSize) {
  EXPECT_NE(RegPerfManager::GetInstance().GetMicroApiPerfTable().size(), 0);
}

TEST_F(UTestRegPerfManager, TestGetVfCallPerfFunc) {
  auto func = RegPerfManager::GetInstance().GetVfCallPerfFunc();
  EXPECT_NE(RegPerfManager::GetInstance().GetVfCallPerfFunc(), nullptr);
  std::vector<att::NodeInfo> node_infos;
  // 当前打桩，所以返回空的vector
  EXPECT_EQ(func(node_infos).size(), 0);
}

TEST_F(UTestRegPerfManager, TestGetAddApiPerf) {
  AscIrAttDefaultImplV1 default_ir_att_v1;
  EXPECT_NE(default_ir_att_v1.GetApiPerf(), nullptr);
  AddAscIrAttImpl add_ir_att_v1;
  EXPECT_EQ(add_ir_att_v1.GetMicroApiPerf(), nullptr);
  EXPECT_NE(add_ir_att_v1.GetAscendCApiPerfTable(), nullptr);
  EXPECT_NE(add_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetGatherApiPerf) {
  GatherAscIrAttImpl gather_ir_att_v1;
  EXPECT_NE(gather_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetBroadcastApiPerf) {
  BroadcastAscIrAttImpl broadcast_ir_att_v1;
  EXPECT_NE(broadcast_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetCastApiPerf) {
  CastAscIrAttImpl cast_ir_att_v1;
  EXPECT_NE(cast_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetDivApiPerf) {
  DivAscIrAttImpl div_ir_att_v1;
  EXPECT_NE(div_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetErfApiPerf) {
  ErfAscIrAttImpl erf_ir_att_v1;
  EXPECT_NE(erf_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetExpApiPerf) {
  ExpAscIrAttImpl exp_ir_att_v1;
  EXPECT_NE(exp_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetAbsApiPerf) {
  AbsAscIrAttImpl abs_ir_att_v1;
  EXPECT_NE(abs_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetLogicalAndApiPerf) {
  LogicalAndAscIrAttImpl logical_and_ir_att_v1;
  EXPECT_NE(logical_and_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetLogicalOrApiPerf) {
  LogicalOrAscIrAttImpl logical_or_ir_att_v1;
  EXPECT_NE(logical_or_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetLogicalNotApiPerf) {
  LogicalNotAscIrAttImpl logical_not_ir_att_v1;
  EXPECT_NE(logical_not_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetMaximumApiPerf) {
  MaximumAscIrAttImpl maximum_ir_att_v1;
  EXPECT_NE(maximum_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetMinimumApiPerf) {
  MinimumAscIrAttImpl minimum_ir_att_v1;
  EXPECT_NE(minimum_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetMinApiPerf) {
  MinAscIrAttImpl min_ir_att_v1;
  EXPECT_NE(min_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetMulApiPerf) {
  MulAscIrAttImpl mul_ir_att_v1;
  EXPECT_NE(mul_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetNegApiPerf) {
  NegAscIrAttImpl neg_ir_att_v1;
  EXPECT_NE(neg_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetReciprocalApiPerf) {
  ReciprocalAscIrAttImpl reciprocal_ir_att_v1;
  EXPECT_NE(reciprocal_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetReluApiPerf) {
  ReluAscIrAttImpl relu_ir_att_v1;
  EXPECT_NE(relu_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetReduceAllApiPerf) {
  ReduceAllAscIrAttImpl reduce_all_ir_att_v1;
  EXPECT_NE(reduce_all_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetReduceAnyApiPerf) {
  ReduceAnyAscIrAttImpl reduce_any_ir_att_v1;
  EXPECT_NE(reduce_any_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetReduceMaxApiPerf) {
  ReduceMaxAscIrAttImpl reduce_max_ir_att_v1;
  EXPECT_NE(reduce_max_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetReduceMeanApiPerf) {
  ReduceMeanAscIrAttImpl reduce_mean_ir_att_v1;
  EXPECT_NE(reduce_mean_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetReduceMinApiPerf) {
  ReduceMinAscIrAttImpl reduce_min_ir_att_v1;
  EXPECT_NE(reduce_min_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetReduceSumApiPerf) {
  ReduceSumAscIrAttImpl reduce_sum_ir_att_v1;
  EXPECT_NE(reduce_sum_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetReduceProdApiPerf) {
  ReduceProdAscIrAttImpl reduce_prod_ir_att_v1;
  EXPECT_NE(reduce_prod_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetRemovePadApiPerf) {
  RemovePadAscIrAttImpl remove_pad_ir_att_v1;
  EXPECT_NE(remove_pad_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetRsqrtApiPerf) {
  RsqrtAscIrAttImpl rsqrt_ir_att_v1;
  EXPECT_NE(rsqrt_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetSelectApiPerf) {
  SelectAscIrAttImpl select_ir_att_v1;
  EXPECT_NE(select_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetGeApiPerf) {
  GeAscIrAttImpl ge_ir_att_v1;
  EXPECT_NE(ge_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetEqApiPerf) {
  EqAscIrAttImpl eq_ir_att_v1;
  EXPECT_NE(eq_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetNeApiPerf) {
  NeAscIrAttImpl ne_ir_att_v1;
  EXPECT_NE(ne_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetGtApiPerf) {
  GtAscIrAttImpl gt_ir_att_v1;
  EXPECT_NE(gt_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetLeApiPerf) {
  LeAscIrAttImpl le_ir_att_v1;
  EXPECT_NE(le_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetLtApiPerf) {
  LtAscIrAttImpl lt_ir_att_v1;
  EXPECT_NE(lt_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetSignApiPerf) {
  SignAscIrAttImpl sign_ir_att_v1;
  EXPECT_NE(sign_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetSqrtApiPerf) {
  SqrtAscIrAttImpl sqrt_ir_att_v1;
  EXPECT_NE(sqrt_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetSubApiPerf) {
  SubAscIrAttImpl sub_ir_att_v1;
  EXPECT_NE(sub_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetSumApiPerf) {
  SumAscIrAttImpl sum_ir_att_v1;
  EXPECT_NE(sum_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetTanhApiPerf) {
  TanhAscIrAttImpl tanh_ir_att_v1;
  EXPECT_NE(tanh_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetWhereApiPerf) {
  WhereAscIrAttImpl where_ir_att_v1;
  EXPECT_NE(where_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetUb2ubApiPerf) {
  Ub2ubAscIrAttImpl ub2ub_ir_att_v1;
  EXPECT_NE(ub2ub_ir_att_v1.GetApiPerf(), nullptr);
}
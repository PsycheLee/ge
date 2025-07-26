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
  AddIrAttV1 add_ir_att_v1;
  EXPECT_EQ(add_ir_att_v1.GetMicroApiPerf(), nullptr);
  EXPECT_NE(add_ir_att_v1.GetAscendCApiPerfTable(), nullptr);
  EXPECT_NE(add_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetGatherApiPerf) {
  GatherIrAttV1 gather_ir_att_v1;
  EXPECT_NE(gather_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetBroadcastApiPerf) {
  BroadcastIrAttV1 broadcast_ir_att_v1;
  EXPECT_NE(broadcast_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetCastApiPerf) {
  CastIrAttV1 cast_ir_att_v1;
  EXPECT_NE(cast_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetDivApiPerf) {
  DivIrAttV1 div_ir_att_v1;
  EXPECT_NE(div_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetErfApiPerf) {
  ErfIrAttV1 erf_ir_att_v1;
  EXPECT_NE(erf_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetExpApiPerf) {
  ExpIrAttV1 exp_ir_att_v1;
  EXPECT_NE(exp_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetAbsApiPerf) {
  AbsIrAttV1 abs_ir_att_v1;
  EXPECT_NE(abs_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetLogicalAndApiPerf) {
  LogicalAndIrAttV1 logical_and_ir_att_v1;
  EXPECT_NE(logical_and_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetLogicalOrApiPerf) {
  LogicalOrIrAttV1 logical_or_ir_att_v1;
  EXPECT_NE(logical_or_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetLogicalNotApiPerf) {
  LogicalNotIrAttV1 logical_not_ir_att_v1;
  EXPECT_NE(logical_not_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetMaximumApiPerf) {
  MaximumIrAttV1 maximum_ir_att_v1;
  EXPECT_NE(maximum_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetMinimumApiPerf) {
  MinimumIrAttV1 minimum_ir_att_v1;
  EXPECT_NE(minimum_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetMinApiPerf) {
  MinIrAttV1 min_ir_att_v1;
  EXPECT_NE(min_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetMulApiPerf) {
  MulIrAttV1 mul_ir_att_v1;
  EXPECT_NE(mul_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetNegApiPerf) {
  NegIrAttV1 neg_ir_att_v1;
  EXPECT_NE(neg_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetReciprocalApiPerf) {
  ReciprocalIrAttV1 reciprocal_ir_att_v1;
  EXPECT_NE(reciprocal_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetReluApiPerf) {
  ReluIrAttV1 relu_ir_att_v1;
  EXPECT_NE(relu_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetReduceAllApiPerf) {
  ReduceAllIrAttV1 reduce_all_ir_att_v1;
  EXPECT_NE(reduce_all_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetReduceAnyApiPerf) {
  ReduceAnyIrAttV1 reduce_any_ir_att_v1;
  EXPECT_NE(reduce_any_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetReduceMaxApiPerf) {
  ReduceMaxIrAttV1 reduce_max_ir_att_v1;
  EXPECT_NE(reduce_max_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetReduceMeanApiPerf) {
  ReduceMeanIrAttV1 reduce_mean_ir_att_v1;
  EXPECT_NE(reduce_mean_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetReduceMinApiPerf) {
  ReduceMinIrAttV1 reduce_min_ir_att_v1;
  EXPECT_NE(reduce_min_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetReduceSumApiPerf) {
  ReduceSumIrAttV1 reduce_sum_ir_att_v1;
  EXPECT_NE(reduce_sum_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetReduceProdApiPerf) {
  ReduceProdIrAttV1 reduce_prod_ir_att_v1;
  EXPECT_NE(reduce_prod_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetRemovePadApiPerf) {
  RemovePadIrAttV1 remove_pad_ir_att_v1;
  EXPECT_NE(remove_pad_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetRsqrtApiPerf) {
  RsqrtIrAttV1 rsqrt_ir_att_v1;
  EXPECT_NE(rsqrt_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetSelectApiPerf) {
  SelectIrAttV1 select_ir_att_v1;
  EXPECT_NE(select_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetSignApiPerf) {
  SignIrAttV1 sign_ir_att_v1;
  EXPECT_NE(sign_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetSqrtApiPerf) {
  SqrtIrAttV1 sqrt_ir_att_v1;
  EXPECT_NE(sqrt_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetSubApiPerf) {
  SubIrAttV1 sub_ir_att_v1;
  EXPECT_NE(sub_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetSumApiPerf) {
  SumIrAttV1 sum_ir_att_v1;
  EXPECT_NE(sum_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetTanhApiPerf) {
  TanhIrAttV1 tanh_ir_att_v1;
  EXPECT_NE(tanh_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetWhereApiPerf) {
  WhereIrAttV1 where_ir_att_v1;
  EXPECT_NE(where_ir_att_v1.GetApiPerf(), nullptr);
}

TEST_F(UTestRegPerfManager, TestGetUb2ubApiPerf) {
  Ub2ubIrAttV1 ub2ub_ir_att_v1;
  EXPECT_NE(ub2ub_ir_att_v1.GetApiPerf(), nullptr);
}
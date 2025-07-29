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
class STestRegPerfManager : public ::testing::Test {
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

TEST_F(STestRegPerfManager, TestMicroApiPerfTableSize) {
  EXPECT_NE(RegPerfManager::GetInstance().GetMicroApiPerfTable().size(), 0);
}

TEST_F(STestRegPerfManager, TestGetVfCallPerfFunc) {
  auto func = RegPerfManager::GetInstance().GetVfCallPerfFunc();
  EXPECT_NE(RegPerfManager::GetInstance().GetVfCallPerfFunc(), nullptr);
  std::vector<att::NodeInfo> node_infos;
  // 当前打桩，所以返回空的vector
  EXPECT_EQ(func(node_infos).size(), 0);
}

TEST_F(STestRegPerfManager, TestGetAddApiPerf) {
  AscIrAttDefaultImplV1 impl_v1;
  EXPECT_NE(impl_v1.GetApiPerf(), nullptr);
  AddAscIrAttImpl add_ir_att_v1;
  EXPECT_EQ(add_ir_att_v1.GetMicroApiPerf(), nullptr);
  EXPECT_NE(add_ir_att_v1.GetAscendCApiPerfTable(), nullptr);
  EXPECT_NE(add_ir_att_v1.GetApiPerf(), nullptr);
}
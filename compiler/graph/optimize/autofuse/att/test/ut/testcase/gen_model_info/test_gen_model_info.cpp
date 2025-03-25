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
#include "gen_model_info.h"
#include "test_fa_ascir_graph.h"
#include "base/att_const_values.h"
#include "util/thread_local_context.h"
#include "gen_tiling_impl.cpp"

using namespace att;
using namespace ge::ascir_op;
class TestGenModelInfo : public ::testing::Test {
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

TEST_F(TestGenModelInfo, GetModelMap) {
  ge::AscGraph graph("graph");
  att::FaBeforeAutoFuse(graph);
  att::FaAfterScheduler(graph);
  att::FaAfterQueBufAlloc(graph);

  std::map<std::string, std::string> options;
  options.emplace(kTilingDataTypeName, "NpuKernel0TilingData");
  options.emplace(kOutputFilePath, kDefaultFilePath);
  options.emplace(kDurationLevelName, "1");
  options.emplace(kGenConfigType, "HighPerf");
  
  std::map<size_t, std::map<size_t, std::vector<ModelInfo>>> all_model_infos;
  GetModelInfoMap({{{graph}}}, options, all_model_infos);
  EXPECT_EQ(all_model_infos.size(), 1);
  EXPECT_EQ(all_model_infos[0].size(), 1);

  ascir::ScheduleGroup schedule_group1;
  ascir::ScheduleGroup schedule_group2;
  ascir::ScheduleGroup schedule_group3;
  ascir::ScheduleResult schedule_result1;
  ascir::ScheduleResult schedule_result2;
  std::vector<ascir::ScheduleResult> schedule_results;
  
  schedule_group1.impl_graphs.emplace_back(graph);
  schedule_group2.impl_graphs.emplace_back(graph);
  schedule_group3.impl_graphs.emplace_back(graph);
  schedule_result1.schedule_groups.emplace_back(schedule_group1);
  schedule_result1.schedule_groups.emplace_back(schedule_group2);
  schedule_result2.schedule_groups.emplace_back(schedule_group3);
  schedule_results.emplace_back(schedule_result1);
  schedule_results.emplace_back(schedule_result2);

  std::string tiling_func;
  std::string op_name = "AddLayerNorm";
  EXPECT_TRUE(GenTilingImplAutoFuseV2(op_name, schedule_results, options, tiling_func));
}

TEST_F(TestGenModelInfo, GetModelMap_set_env_debug) {
  setenv("ASCEND_GLOBAL_LOG_LEVEL", "0", 1);
  ge::AscGraph graph("graph");
  att::FaBeforeAutoFuse(graph);
  att::FaAfterScheduler(graph);
  att::FaAfterQueBufAlloc(graph);

  std::map<std::string, std::string> options;
  options.emplace(kTilingDataTypeName, "NpuKernel0TilingData");
  options.emplace(kOutputFilePath, kDefaultFilePath);
  options.emplace(kDurationLevelName, "1");
  options.emplace(kGenConfigType, "HighPerf");

  std::map<size_t, std::map<size_t, std::vector<ModelInfo>>> all_model_infos;
  GetModelInfoMap({{{graph}}}, options, all_model_infos);
  EXPECT_EQ(all_model_infos.size(), 1);
  EXPECT_EQ(all_model_infos[0].size(), 1);

  ascir::ScheduleGroup schedule_group1;
  ascir::ScheduleGroup schedule_group2;
  ascir::ScheduleGroup schedule_group3;
  ascir::ScheduleResult schedule_result1;
  ascir::ScheduleResult schedule_result2;
  std::vector<ascir::ScheduleResult> schedule_results;

  schedule_group1.impl_graphs.emplace_back(graph);
  schedule_group2.impl_graphs.emplace_back(graph);
  schedule_group3.impl_graphs.emplace_back(graph);
  schedule_result1.schedule_groups.emplace_back(schedule_group1);
  schedule_result1.schedule_groups.emplace_back(schedule_group2);
  schedule_result2.schedule_groups.emplace_back(schedule_group3);
  schedule_results.emplace_back(schedule_result1);
  schedule_results.emplace_back(schedule_result2);

  std::string tiling_func;
  std::string op_name = "AddLayerNorm";
  EXPECT_TRUE(GenTilingImplAutoFuseV2(op_name, schedule_results, options, tiling_func));
  EXPECT_NE(tiling_func.find(R"( GELOGD("[%s]" fmt, name, ##__VA_ARGS__))"), std::string::npos);
  unsetenv("ASCEND_GLOBAL_LOG_LEVEL");
}
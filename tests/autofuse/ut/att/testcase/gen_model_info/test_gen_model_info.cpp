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
#include "graph/types.h"
#include "test_fa_ascir_graph.h"
#include "base/att_const_values.h"
#include "util/thread_local_context.h"
#include "gen_tiling_impl.cpp"

using namespace att;
using namespace ge::ascir_op;
namespace {
ge::Status CreateFaAscGraphWithAllModelInfos(const ge::char_t *tiling_data_name, const ge::char_t *algorithm_type,
                                             ge::AscGraph &graph, map<size_t, ParsedScheduleResult> &all_model_infos,
                                             std::map<std::string, std::string> &options) {
  att::FaBeforeAutoFuse(graph);
  att::FaAfterScheduler(graph);
  att::FaAfterQueBufAlloc(graph);
  if (strlen(tiling_data_name) != 0) {
    options.emplace(kTilingDataTypeName, tiling_data_name);
  }
  options.emplace(kOutputFilePath, kDefaultFilePath);
  options.emplace(kDurationLevelName, "1");
  options.emplace(kGenConfigType, "HighPerf");

  std::vector<ascir::ScheduleResult> schedule_results1;
  ascir::ScheduleResult schedule_result;
  ascir::ScheduleGroup schedule_group;
  schedule_group.impl_graphs.emplace_back(graph);
  schedule_result.schedule_groups.emplace_back(schedule_group);
  schedule_results1.emplace_back(schedule_result);
  return GetModelInfoMap(schedule_results1, options, all_model_infos);
}

std::vector<ascir::ScheduleResult> CreateScheduleResultWithSingleAscGraph(const std::vector<size_t> &schedule_results_group_num,
                                                        const ge::AscGraph &graph,
                                                        const size_t sub_impl_graph_in_group = 1UL) {
  std::vector<ascir::ScheduleResult> schedule_results;
  for (size_t i = 0UL; i < schedule_results_group_num.size(); i++) {
    ascir::ScheduleResult schedule_result;
    for (size_t j = 0UL; j < schedule_results_group_num[i]; j++) {
      ascir::ScheduleGroup schedule_group;
      for (size_t k = 0UL; k < sub_impl_graph_in_group; k++) {
        schedule_group.impl_graphs.emplace_back(graph);
      }
      schedule_result.schedule_groups.emplace_back(schedule_group);
    }
    schedule_results.emplace_back(schedule_result);
  }
  return schedule_results;
}

}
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
  map<size_t, ParsedScheduleResult> all_model_infos;
  std::map<std::string, std::string> options;
  ASSERT_EQ(CreateFaAscGraphWithAllModelInfos("NpuKernel0TilingData", "HighPerf", graph,
                                              all_model_infos, options), ge::SUCCESS);
  EXPECT_EQ(all_model_infos.size(), 1);
  EXPECT_EQ(all_model_infos[0].groups_tiling_model_info.size(), 1);
  auto schedule_results = CreateScheduleResultWithSingleAscGraph({2, 1}, graph);
  EXPECT_EQ(schedule_results.size(), 2UL);
  std::string tiling_func;
  EXPECT_TRUE(GenTilingImplAutoFuseV2("AddLayerNorm", schedule_results, options, tiling_func));
}

TEST_F(TestGenModelInfo, GetModelMap_set_env_debug) {
  setenv("ASCEND_GLOBAL_LOG_LEVEL", "0", 1);
  ge::AscGraph graph("graph");
  map<size_t, ParsedScheduleResult> all_model_infos;
  std::map<std::string, std::string> options;
  ASSERT_EQ(CreateFaAscGraphWithAllModelInfos("NpuKernel0TilingData", "HighPerf", graph,
                                              all_model_infos, options), ge::SUCCESS);
  EXPECT_EQ(all_model_infos.size(), 1);
  EXPECT_EQ(all_model_infos[0].groups_tiling_model_info.size(), 1);
  auto schedule_results = CreateScheduleResultWithSingleAscGraph({2, 1}, graph);
  EXPECT_EQ(schedule_results.size(), 2UL);
  std::string tiling_func;
  EXPECT_TRUE(GenTilingImplAutoFuseV2("AddLayerNorm", schedule_results, options, tiling_func));
  EXPECT_NE(tiling_func.find(R"( GELOGD("[%s]" fmt, name, ##__VA_ARGS__))"), std::string::npos);
  unsetenv("ASCEND_GLOBAL_LOG_LEVEL");
}

TEST_F(TestGenModelInfo, GenTilingImplAutoFuseV2EmptyTilingDataName) {
  ge::AscGraph graph("graph");
  map<size_t, ParsedScheduleResult> all_model_infos;
  std::map<std::string, std::string> options;
  ASSERT_EQ(CreateFaAscGraphWithAllModelInfos("", "HighPerf", graph,
                                              all_model_infos, options), ge::SUCCESS);
  EXPECT_EQ(all_model_infos.size(), 1);
  EXPECT_EQ(all_model_infos[0].groups_tiling_model_info.size(), 1);
  auto schedule_results = CreateScheduleResultWithSingleAscGraph({2, 1}, graph);
  EXPECT_EQ(schedule_results.size(), 2UL);
  std::string tiling_func;
  options.emplace("enable_score_func", "1");
  EXPECT_TRUE(GenTilingImplAutoFuseV2("AddLayerNorm", schedule_results, options, tiling_func));
  EXPECT_NE(tiling_func.find(R"(graphTilingData)"), std::string::npos);
}

TEST_F(TestGenModelInfo, GenTilingImplAutoFuseV2WithScoreFunc) {
  ge::AscGraph graph("graph");
  map<size_t, ParsedScheduleResult> all_model_infos;
  std::map<std::string, std::string> options;
  ASSERT_EQ(CreateFaAscGraphWithAllModelInfos("", "HighPerf", graph,
                                              all_model_infos, options), ge::SUCCESS);
  EXPECT_EQ(all_model_infos.size(), 1);
  EXPECT_EQ(all_model_infos[0].groups_tiling_model_info.size(), 1);
  auto schedule_results = CreateScheduleResultWithSingleAscGraph({2, 1}, graph);
  EXPECT_EQ(schedule_results.size(), 2UL);
  schedule_results[0].score_func = "int32_t CalcScore(graph_normalTilingData &tiling_data) { return 1;}";
  std::string tiling_func;
  options.emplace("enable_score_func", "1");
  EXPECT_TRUE(GenTilingImplAutoFuseV2("AddLayerNorm", schedule_results, options, tiling_func));
  EXPECT_NE(tiling_func.find(R"(graphTilingData)"), std::string::npos);
}

TEST_F(TestGenModelInfo, ModelInfoParser) {
  std::string json_info;
  std::vector<ge::AscGraph> graphs;
  TilingModelInfo model_info_list;
  ge::AscGraph graph("graph");
  att::FaBeforeAutoFuse(graph);
  att::FaAfterScheduler(graph);
  att::FaAfterQueBufAlloc(graph);
  graphs.emplace_back(graph);
  EXPECT_EQ(GenerateModelInfo(graphs, model_info_list), ge::SUCCESS);
  EXPECT_EQ(MakeJson(model_info_list, json_info), ge::SUCCESS);
}

TEST_F(TestGenModelInfo, GetModelMap_set_env_small_shape) {
  setenv("experimental_autofusion_att_enable_small_shape_strategy", "1", 1);
  ge::AscGraph graph("graph");
  map<size_t, ParsedScheduleResult> all_model_infos;
  std::map<std::string, std::string> options;
  ASSERT_EQ(CreateFaAscGraphWithAllModelInfos("NpuKernel0TilingData", "HighPerf", graph,
                                              all_model_infos, options), ge::SUCCESS);
  EXPECT_EQ(all_model_infos.size(), 1);
  EXPECT_EQ(all_model_infos[0].groups_tiling_model_info.size(), 1);
  auto schedule_results = CreateScheduleResultWithSingleAscGraph({2, 1}, graph);
  EXPECT_EQ(schedule_results.size(), 2UL);
  std::string tiling_func;
  EXPECT_TRUE(GenTilingImplAutoFuseV2("AddLayerNorm", schedule_results, options, tiling_func));
  EXPECT_NE(tiling_func.find("TrySmallShapeTiling"), std::string::npos);
  unsetenv("experimental_autofusion_att_enable_small_shape_strategy");
}
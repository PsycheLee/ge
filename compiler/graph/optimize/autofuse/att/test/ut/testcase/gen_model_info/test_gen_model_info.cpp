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

TEST_F(TestGenModelInfo, case0)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;

  ge::AscGraph graph("graph");
  att::FaBeforeAutoFuse(graph);
  att::FaAfterScheduler(graph);
  att::FaAfterQueBufAlloc(graph);
  graphs.emplace_back(graph);

  EXPECT_EQ(att::GenerateModelInfo(graphs, model_info_list), att::SUCCESS);
  EXPECT_EQ(att::MakeJson(model_info_list, json_info), att::SUCCESS);
}

TEST_F(TestGenModelInfo, case1)
{
  att::ModelInfo model_info;
  std::string json_info;
  EXPECT_EQ(att::MakeJson(model_info, json_info), att::SUCCESS);
}


TEST_F(TestGenModelInfo, case2)
{
  std::vector<ge::AscGraph> graphs;
  std::vector<att::ModelInfo> model_info_list;

  ge::AscGraph graph("graph");
  att::FaBeforeAutoFuse(graph);
  att::FaAfterScheduler(graph);
  att::FaAfterQueBufAlloc(graph);
  graph.SetTilingKey(2);
  graphs.emplace_back(graph);

  EXPECT_EQ(att::GenerateModelInfo(graphs, model_info_list), att::SUCCESS);
  EXPECT_EQ(model_info_list[0].tiling_case_id, 2);
}
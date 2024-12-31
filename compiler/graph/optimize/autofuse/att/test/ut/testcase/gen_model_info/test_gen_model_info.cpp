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

TEST_F(TestGenModelInfo, input_check_01)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ge::AscGraph graph("graph");
  auto ONE = CreateExpr(1);
  auto ZERO = CreateExpr(0);

  auto B = ge::expression::Expression::CreateExpression("B");
  auto N = ge::expression::Expression::CreateExpression("N");
  auto G = ge::expression::Expression::CreateExpression("G");
  auto b = graph.CreateAxis("b", B, 1, 100000);
  auto n = graph.CreateAxis("n", N, 1, 100000);
  auto g = graph.CreateAxis("g", G, 1, 100000);

  Data query("query", graph);
  query.attr.sched.exec_order = 0;
  query.attr.sched.axis = {b.id, n.id, g.id};
  query.y.dtype = ge::DT_FLOAT16;
  *query.y.axis = {b.id, n.id, g.id};
  *query.y.repeats = {B, N, G};

  Data key("key", graph);
  key.attr.sched.exec_order = 1;
  key.attr.sched.axis = {b.id, n.id, g.id};
  key.y.dtype = ge::DT_FLOAT16;
  *key.y.axis = {b.id, n.id, g.id};
  *key.y.repeats = {B, N, G};

  query.index = 1;
  query.axis_continuous_map = {{1, 2}, {3}, {4}};
  query.format = ge::FORMAT_ND;

  key.index = 2;
  key.axis_continuous_map = {{1, 2}, {3}, {4}};

  graphs.emplace_back(graph);
  std::map<std::string, std::string> options;

  EXPECT_EQ(att::GenerateModelInfo(graphs, model_info_list, options), SUCCESS);
}

TEST_F(TestGenModelInfo, input_check_02)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ge::AscGraph graph("graph");
  auto ONE = CreateExpr(1);
  auto ZERO = CreateExpr(0);

  auto B = ge::expression::Expression::CreateExpression("B");
  auto N = ge::expression::Expression::CreateExpression("N");
  auto G = ge::expression::Expression::CreateExpression("G");
  auto b = graph.CreateAxis("b", B, 1, 100000);
  auto n = graph.CreateAxis("n", N, 1, 100000);
  auto g = graph.CreateAxis("g", G, 1, 100000);

  Data query("query", graph);
  query.attr.sched.exec_order = 0;
  query.attr.sched.axis = {b.id, n.id, g.id};
  query.y.dtype = ge::DT_FLOAT16;
  *query.y.axis = {b.id, n.id, g.id};
  *query.y.repeats = {B, N, G};

  Data key("key", graph);
  key.attr.sched.exec_order = 1;
  key.attr.sched.axis = {b.id, n.id, g.id};
  key.y.dtype = ge::DT_FLOAT16;
  *key.y.axis = {b.id, n.id, g.id};
  *key.y.repeats = {B, N, G};

  query.index = 1;
  query.axis_continuous_map = {{1, 2}, {3}};
  query.attr.sched.axis = {b.id, n.id, g.id};

  key.index = 2;
  key.axis_continuous_map = {{1, 2}, {3}, {4}};
  key.attr.sched.axis = {b.id, n.id, g.id};

  graphs.emplace_back(graph);
  std::map<std::string, std::string> options;

  EXPECT_NE(att::GenerateModelInfo(graphs, model_info_list, options), SUCCESS);
}

TEST_F(TestGenModelInfo, input_check_03)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ge::AscGraph graph("graph");
  auto ONE = CreateExpr(1);
  auto ZERO = CreateExpr(0);

  auto B = ge::expression::Expression::CreateExpression("B");
  auto N = ge::expression::Expression::CreateExpression("N");
  auto G = ge::expression::Expression::CreateExpression("G");
  auto b = graph.CreateAxis("b", B, 1, 100000);
  auto n = graph.CreateAxis("n", N, 1, 100000);
  auto g = graph.CreateAxis("g", G, 1, 100000);

  Data query("query", graph);
  query.attr.sched.exec_order = 0;
  query.attr.sched.axis = {b.id, n.id, g.id};
  query.y.dtype = ge::DT_FLOAT16;
  *query.y.axis = {b.id, n.id, g.id};
  *query.y.repeats = {B, N, G};

  Data key("key", graph);
  key.attr.sched.exec_order = 1;
  key.attr.sched.axis = {b.id, n.id, g.id};
  key.y.dtype = ge::DT_FLOAT16;
  *key.y.axis = {b.id, n.id, g.id};
  *key.y.repeats = {B, N, G};

  query.index = 1;
  query.axis_continuous_map = {{1, 2}, {3}, {4}};
  query.attr.sched.axis = {b.id, n.id, g.id};

  key.index = 1;
  key.axis_continuous_map = {{1, 2}, {3}, {4}};
  key.attr.sched.axis = {b.id, n.id, g.id};

  graphs.emplace_back(graph);
  std::map<std::string, std::string> options;

  EXPECT_NE(att::GenerateModelInfo(graphs, model_info_list, options), SUCCESS);
}

TEST_F(TestGenModelInfo, input_check_04)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ge::AscGraph graph("graph");
  auto ONE = CreateExpr(1);
  auto ZERO = CreateExpr(0);

  auto B = ge::expression::Expression::CreateExpression("B");
  auto N = ge::expression::Expression::CreateExpression("N");
  auto G = ge::expression::Expression::CreateExpression("G");
  auto b = graph.CreateAxis("b", B, 1, 100000);
  auto n = graph.CreateAxis("n", N, 1, 100000);
  auto g = graph.CreateAxis("g", G, 1, 100000);

  Data query("query", graph);
  query.attr.sched.exec_order = 0;
  query.attr.sched.axis = {b.id, n.id, g.id};
  query.y.dtype = ge::DT_FLOAT16;
  *query.y.axis = {b.id, n.id, g.id};
  *query.y.repeats = {B, N, G};

  Data key("key", graph);
  key.attr.sched.exec_order = 1;
  key.attr.sched.axis = {b.id, n.id, g.id};
  key.y.dtype = ge::DT_FLOAT16;
  *key.y.axis = {b.id, n.id, g.id};
  *key.y.repeats = {B, N, G};

  query.index = 1;
  query.axis_continuous_map = {{1, 2, 3}, {3}, {4}};
  query.attr.sched.axis = {b.id, n.id, g.id};

  key.index = 2;
  key.axis_continuous_map = {{1, 2}, {3}, {4}};
  key.attr.sched.axis = {b.id, n.id, g.id};

  graphs.emplace_back(graph);
  std::map<std::string, std::string> options;

  EXPECT_NE(att::GenerateModelInfo(graphs, model_info_list, options), SUCCESS);
}

TEST_F(TestGenModelInfo, input_check_05)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ge::AscGraph graph("graph");
  auto ONE = CreateExpr(1);
  auto ZERO = CreateExpr(0);

  auto B = ge::expression::Expression::CreateExpression("B");
  auto N = ge::expression::Expression::CreateExpression("N");
  auto G = ge::expression::Expression::CreateExpression("G");
  auto b = graph.CreateAxis("b", B, 1, 100000);
  auto n = graph.CreateAxis("n", N, 1, 100000);
  auto g = graph.CreateAxis("g", G, 1, 100000);

  Data query("query", graph);
  query.attr.sched.exec_order = 0;
  query.attr.sched.axis = {b.id, n.id, g.id};
  query.y.dtype = ge::DT_FLOAT16;
  *query.y.axis = {b.id, n.id, g.id};
  *query.y.repeats = {B, N, G};

  Data key("key", graph);
  key.attr.sched.exec_order = 1;
  key.attr.sched.axis = {b.id, n.id, g.id};
  key.y.dtype = ge::DT_FLOAT16;
  *key.y.axis = {b.id, n.id, g.id};
  *key.y.repeats = {B, N, G};

  std::tuple<ge::AxisPtr, ge::AxisPtr> split = graph.TileSplit(b.id);
  auto bT = *(std::get<0>(split));
  auto bt = *(std::get<1>(split));

  query.index = 1;
  query.axis_continuous_map = {{1, 2}, {3}, {4}};
  query.attr.sched.axis = {bT.id, n.id, g.id};

  key.index = 2;
  key.axis_continuous_map = {{1, 2}, {3}, {4}};
  key.attr.sched.axis = {b.id, n.id, g.id};

  graphs.emplace_back(graph);
  std::map<std::string, std::string> options;

  EXPECT_NE(att::GenerateModelInfo(graphs, model_info_list, options), SUCCESS);
}

TEST_F(TestGenModelInfo, input_check_06)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ge::AscGraph graph("graph");
  auto ONE = CreateExpr(1);
  auto ZERO = CreateExpr(0);

  auto B = ge::expression::Expression::CreateExpression("B");
  auto N = ge::expression::Expression::CreateExpression("N");
  auto G = ge::expression::Expression::CreateExpression("G");
  auto M = ge::expression::Expression::CreateExpression("G");
  auto b = graph.CreateAxis("b", B, 1, 100000);
  auto n = graph.CreateAxis("n", N, 1, 100000);
  auto g = graph.CreateAxis("g", G, 1, 100000);
  auto m = graph.CreateAxis("g", M, 1, 100000);

  Data query("query", graph);
  query.attr.sched.exec_order = 0;
  query.attr.sched.axis = {b.id, n.id, g.id};
  query.y.dtype = ge::DT_FLOAT16;
  *query.y.axis = {b.id, n.id, g.id};
  *query.y.repeats = {B, N, G};

  Data key("key", graph);
  key.attr.sched.exec_order = 1;
  key.attr.sched.axis = {b.id, n.id, g.id};
  key.y.dtype = ge::DT_FLOAT16;
  *key.y.axis = {b.id, n.id, g.id};
  *key.y.repeats = {B, N, G};

  query.index = 1;
  query.axis_continuous_map = {{1, 2}, {3}, {4}};
  query.attr.sched.axis = {b.id, n.id, g.id};

  key.index = 2;
  key.axis_continuous_map = {{1, 2}, {3}, {4}};
  key.attr.sched.axis = {b.id, n.id, g.id};

  graphs.emplace_back(graph);
  std::map<std::string, std::string> options;

  EXPECT_NE(att::GenerateModelInfo(graphs, model_info_list, options), SUCCESS);
}

TEST_F(TestGenModelInfo, test_sketch_gen)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::string op_name = "OpTest";
  std::vector<att::ModelInfo> model_info_list;
  ge::AscGraph graph("graph");
  FaBeforeAutoFuse(graph);
  FaAfterScheduler(graph);
  FaAfterQueBufAlloc(graph);

  graphs.emplace_back(graph);
  std::map<std::string, std::string> options;
  options[kDumpDebugInfo] = "./";
  EXPECT_EQ(att::GenerateModelInfo(graphs, model_info_list, options), SUCCESS);
  std::map<std::string, std::string> empty_options;
  GetThreadLocalContext().SetOption(empty_options);
}
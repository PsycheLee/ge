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
#include "parser/ascend_graph_parser.h"
#include "expr_gen/buf_occupy_expr.h"
#include "expr_gen/arg_list_manager.h"

namespace att {
class TestBufOccupyExpr : public ::testing::Test {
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

TEST_F(TestBufOccupyExpr, case0)
{
  ge::AscGraph graph("graph");
  att::FaBeforeAutoFuse(graph);
  att::FaAfterScheduler(graph);
  att::FaAfterQueBufAlloc(graph);

  TuningSpacePtr tuning_space = std::make_shared<TuningSpace>();
  EXPECT_NE(tuning_space, nullptr);
  att::AscendGraphParser ascend_graph_parser(tuning_space);
  EXPECT_EQ(ascend_graph_parser.GraphParser(graph), SUCCESS);
  EXPECT_EQ(ArgListManager::GetInstance().LoadArgList(tuning_space), SUCCESS);

  std::unordered_map<HardwareDef, Expr> buffer_occupy;
  std::map<std::string, Expr> container_exprs;
  BufOccupEvaluatorExprPtr buf_evaluator = std::make_shared<BufOccupyExpr>(tuning_space);
  EXPECT_NE(buf_evaluator, nullptr);
  EXPECT_EQ(buf_evaluator->GetTotalBufferOccup(buffer_occupy, container_exprs), SUCCESS);
}

TEST_F(TestBufOccupyExpr, TestGlobalOccupy)
{
  ge::AscGraph graph("graph");
  att::FaBeforeAutoFuse(graph);
  att::FaAfterScheduler(graph);
  att::FaAfterQueBufAlloc(graph);

  TuningSpacePtr tuning_space = std::make_shared<TuningSpace>();
  EXPECT_NE(tuning_space, nullptr);
  att::AscendGraphParser ascend_graph_parser(tuning_space);
  EXPECT_EQ(ascend_graph_parser.GraphParser(graph), SUCCESS);
  EXPECT_EQ(ArgListManager::GetInstance().LoadArgList(tuning_space), SUCCESS);

  Expr global_occup_expr;
  BufOccupEvaluatorExprPtr buf_evaluator = std::make_shared<BufOccupyExpr>(tuning_space);
  EXPECT_NE(buf_evaluator, nullptr);
  EXPECT_EQ(buf_evaluator->GetTotalGlobalOccup(global_occup_expr), SUCCESS);
}
}
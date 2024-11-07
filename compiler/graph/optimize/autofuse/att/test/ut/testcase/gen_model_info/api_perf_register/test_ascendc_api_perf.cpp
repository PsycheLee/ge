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
#include "api_perf_register/ascendc_api_perf.h"
#include "expr_gen/pipe_perf_expr.h"

using namespace att;
class TestAscendcApiPerf : public ::testing::Test {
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

TEST_F(TestAscendcApiPerf, case0)
{
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  std::map<att::HardwareDef, att::Expr> left_space;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::L0C;
  att::Expr dim0 = CreateExpr(20);
  att::Expr dim1 = CreateExpr(10);
  input.dims.push_back(dim0);
  input.dims.push_back(dim1);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::GM;
  dim0 = CreateExpr(20);
  dim1 = CreateExpr(10);
  output.dims.push_back(dim0);
  output.dims.push_back(dim1);
  output_shapes.emplace_back(output);

  std::string op_type = "CopyL0CToL2";
  auto perf = GetPerfFunc(op_type);
  auto ret = perf(op_type, input_shapes, output_shapes, left_space);
  std::cout << ret.begin()->second->Str() << std::endl;
  EXPECT_EQ(ret.begin()->second->Str(), "(double)(51200)/(double)(387)");
}

TEST_F(TestAscendcApiPerf, case1)
{
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  std::map<att::HardwareDef, att::Expr> left_space;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::L0C;
  att::Expr dim0 = CreateExpr(30);
  att::Expr dim1 = CreateExpr(100);
  input.dims.push_back(dim0);
  input.dims.push_back(dim1);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::GM;
  dim0 = CreateExpr(20);
  dim1 = CreateExpr(10);
  output.dims.push_back(dim0);
  output.dims.push_back(dim1);
  output_shapes.emplace_back(output);

  std::string op_type = "T_LoadTscm";
  auto perf = GetPerfFunc(op_type);
  auto ret = perf(op_type, input_shapes, output_shapes, left_space);
  std::cout << ret.begin()->second->Str() << std::endl;
  EXPECT_EQ(ret.begin()->second->Str(), "(double)(56960)/(double)(9)");
}

TEST_F(TestAscendcApiPerf, case2)
{
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  std::map<att::HardwareDef, att::Expr> left_space;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::L0C;
  att::Expr dim0 = CreateExpr(30);
  att::Expr dim1 = CreateExpr(100);
  input.dims.push_back(dim0);
  input.dims.push_back(dim1);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::GM;
  dim0 = CreateExpr(20);
  dim1 = CreateExpr(100);
  output.dims.push_back(dim0);
  output.dims.push_back(dim1);
  output_shapes.emplace_back(output);

  std::string op_type = "T_LoadA";
  auto perf = GetPerfFunc(op_type);
  auto ret = perf(op_type, input_shapes, output_shapes, left_space);
  std::cout << ret.begin()->second->Str() << std::endl;
  EXPECT_EQ(ret.begin()->second->Str(), "(double)(8656)/(double)(99)");
}

TEST_F(TestAscendcApiPerf, case3)
{
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  std::map<att::HardwareDef, att::Expr> left_space;
  att::TensorShapeInfo input1;
  input1.data_type_size = 2U;
  input1.loc = att::HardwareDef::L0C;
  att::Expr dim0 = CreateExpr(30);
  att::Expr dim1 = CreateExpr(100);
  input1.dims.push_back(dim0);
  input1.dims.push_back(dim1);
  input_shapes.emplace_back(input1);

  att::TensorShapeInfo input2;
  input2.data_type_size = 2U;
  input2.loc = att::HardwareDef::L0C;
  dim0 = CreateExpr(100);
  dim1 = CreateExpr(30);
  input2.dims.push_back(dim0);
  input2.dims.push_back(dim1);
  input_shapes.emplace_back(input2);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::GM;
  dim0 = CreateExpr(220);
  dim1 = CreateExpr(10);
  output.dims.push_back(dim0);
  output.dims.push_back(dim1);
  output_shapes.emplace_back(output);

  std::string op_type = "T_Mmad";
  auto perf = GetPerfFunc(op_type);
  auto ret = perf(op_type, input_shapes, output_shapes, left_space);
  std::cout << ret.begin()->second->Str() << std::endl;
  EXPECT_EQ(ret.begin()->second->Str(), "(double)(232875)/(double)(4096)");
}

TEST_F(TestAscendcApiPerf, case4)
{
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  std::map<att::HardwareDef, att::Expr> left_space;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::L0C;
  att::Expr dim0 = CreateExpr(30);
  att::Expr dim1 = CreateExpr(100);
  input.dims.push_back(dim0);
  input.dims.push_back(dim1);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::GM;
  dim0 = CreateExpr(200);
  dim1 = CreateExpr(10);
  output.dims.push_back(dim0);
  output.dims.push_back(dim1);
  output_shapes.emplace_back(output);

  std::string op_type = "VectorCompute";
  auto perf = GetPerfFunc(op_type);
  auto ret = perf(op_type, input_shapes, output_shapes, left_space);
  std::cout << ret.begin()->second->Str() << std::endl;
  EXPECT_EQ(ret.begin()->second->Str(), "(double)(4132)/(double)(33)");
}

TEST_F(TestAscendcApiPerf, case5)
{
  std::vector<att::TensorShapeInfo> input_shapes;
  std::vector<att::TensorShapeInfo> output_shapes;
  std::map<att::HardwareDef, att::Expr> left_space;
  att::TensorShapeInfo input;
  input.data_type_size = 2U;
  input.loc = att::HardwareDef::L0C;
  att::Expr dim0 = CreateExpr(30);
  att::Expr dim1 = CreateExpr(100);
  input.dims.push_back(dim0);
  input.dims.push_back(dim1);
  input_shapes.emplace_back(input);

  att::TensorShapeInfo output;
  output.data_type_size = 2U;
  output.loc = att::HardwareDef::GM;
  dim0 = CreateExpr(200);
  dim1 = CreateExpr(10);
  output.dims.push_back(dim0);
  output.dims.push_back(dim1);
  output_shapes.emplace_back(output);

  std::string op_type = "Sigmoid";
  auto perf = GetPerfFunc(op_type);
  auto ret = perf(op_type, input_shapes, output_shapes, left_space);
  std::cout << ret.begin()->second->Str() << std::endl;
  EXPECT_EQ(ret.begin()->second->Str(), "(double)(4132)/(double)(11)");
}

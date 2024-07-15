/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <iostream>
#include <string>
#include <vector>

#define protected public
#define private public
#include "param_calculate/tensorsize_calculator.h"
#undef protected
#undef private

using namespace std;
using namespace fe;
using namespace ge;

class TENSORSIZE_CALCULATOR_STEST: public testing::Test {
 protected:
  void SetUp() {
  }

  void TearDown() {
  }
};

TEST_F(TENSORSIZE_CALCULATOR_STEST, CalcSingleTensorSize_suc) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  OpDescPtr op_desc = std::make_shared<OpDesc>("add", "Add");
  vector<int64_t> dim = {-1, 1, 1, 1};
  GeShape shape(dim);
  GeTensorDesc in_desc(shape);
  in_desc.SetDataType(DT_FLOAT16);
  op_desc->AddInputDesc(in_desc);
  NodePtr node_0 = graph->AddNode(op_desc);
  ge::GeTensorDescPtr tensor_desc_ptr = op_desc->MutableInputDesc(0);
  string direction;
  size_t i = 0;
  bool output_real_calc_flag = false;
  int64_t tensor_size;

  TensorSizeCalculator tensor_size_calculator;
  Status ret = tensor_size_calculator.CalcSingleTensorSize(*op_desc, tensor_desc_ptr, direction, i,
                                                           output_real_calc_flag, tensor_size);
  EXPECT_EQ(ret, fe::SUCCESS);
}

TEST_F(TENSORSIZE_CALCULATOR_STEST, CalcSingleTensorSize_failed) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  OpDescPtr op_desc = std::make_shared<OpDesc>("add", "Add");
  vector<int64_t> dim = {1, 1, 1, 1};
  GeShape shape(dim);
  GeTensorDesc in_desc(shape);
  in_desc.SetDataType(DT_MAX);
  op_desc->AddInputDesc(in_desc);
  NodePtr node_0 = graph->AddNode(op_desc);
  ge::GeTensorDescPtr tensor_desc_ptr = op_desc->MutableInputDesc(0);
  string direction;
  size_t i = 0;
  bool output_real_calc_flag = false;
  int64_t tensor_size;

  TensorSizeCalculator tensor_size_calculator;
  Status ret = tensor_size_calculator.CalcSingleTensorSize(*op_desc, tensor_desc_ptr, direction, i,
                                                           output_real_calc_flag, tensor_size);
  EXPECT_EQ(ret, fe::FAILED);
}

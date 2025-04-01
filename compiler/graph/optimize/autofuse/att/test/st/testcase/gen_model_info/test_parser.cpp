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
#define private public
#include "parser/ascend_graph_parser.h"
#undef private

namespace att {
class TestAscendGraphParser : public ::testing::Test {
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
  std::shared_ptr<ge::AscGraph> graph;
};

TEST_F(TestAscendGraphParser, case_global_container)
{
  att::TuningSpacePtr tuning_space = std::make_shared<att::TuningSpace>();
  EXPECT_NE(tuning_space, nullptr);
  att::AscendGraphParser ascend_graph_parser(tuning_space);
  ge::AscTensorAttr ascir_tensor_info;
  TensorPtr tensor = std::make_shared<att::Tensor>();
  ascir_tensor_info.mem.hardware == ge::MemHardware::kMemHardwareGM;
  ascir_tensor_info.mem.reuse_id = 0;
  std::string node_type = "WorkspaceWithInput";
  EXPECT_EQ(ascend_graph_parser.ParseTensorMemInfo(ascir_tensor_info, node_type, tensor), att::SUCCESS);
}
}
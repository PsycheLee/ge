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
#define private public
#include "expr_gen/pipe_perf_expr.h"
#undef private
#include "expr_gen/arg_list_manager.h"

namespace att {
static TuningSpacePtr tuning_space = std::make_shared<TuningSpace>();
class TestPipePerfExpr : public ::testing::Test {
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
    ge::AscGraph graph("graph");
    att::FaBeforeAutoFuse(graph);
    att::FaAfterScheduler(graph);
    att::FaAfterQueBufAlloc(graph);

    EXPECT_NE(tuning_space, nullptr);
    att::AscendGraphParser ascend_graph_parser(tuning_space);
    EXPECT_EQ(ascend_graph_parser.GraphParser(graph), ge::SUCCESS);
    EXPECT_EQ(ArgListManager::GetInstance().LoadArgList(tuning_space), ge::SUCCESS);
  }
  void TearDown() override
  {
  }
};

TEST_F(TestPipePerfExpr, case0)
{
  PipePerfExpr pipe_perf(tuning_space);
  std::map<PipeType, Expr> pipe_costs;
  EXPECT_EQ(pipe_perf.GetPerfExpr(pipe_costs), ge::SUCCESS);
}

TEST_F(TestPipePerfExpr, case1)
{
  PipePerfExpr pipe_perf(tuning_space);
  std::unordered_set<std::string> skip_node_types = {kNodeData, kNodeWorkspace, kNodeOutput, kNodeTbufData};
  std::map<PipeType, Expr> pipe_costs;
  bool match_input_from_l2 = false;
  for (const auto &node : tuning_space->node_infos) {
    // 跳过不算pipe性能的node
    if (skip_node_types.count(node.node_type) != 0U) {
      continue;
    }
    std::vector<TensorPtr> l2_inputs; // 涉及L2的tensor
    std::map<uint32_t, uint32_t> tensor_ids; // stride==0的index

    uint32_t idx = 0U;
    bool is_input_from_l2 = false;
    GELOGD("Check node[%s] input is l2.", node.name.c_str());
    for (size_t i = 0U; i < node.inputs.size(); i++) {
      auto input_tensor = node.inputs[i];
      GELOGD("Input tensor is [%s].", input_tensor->name.c_str());
      if (input_tensor->loc == HardwareDef::GM) {
        auto node_type = input_tensor->node_type;
        GELOGD("Owner node type is [%s].", node_type.c_str());
        if (node_type != kNodeData) {
          continue;
        }
        for (auto &stride_info : input_tensor->ori_stride) {
          if (stride_info == 0) {
            tensor_ids[idx++] = i;
            l2_inputs.emplace_back(input_tensor);
            break;
          }
        }
      }
    }
    if (l2_inputs.size() != 0U) {
      is_input_from_l2 = true;
    }

    if (is_input_from_l2) {
        match_input_from_l2 = true;
//       EXPECT_TRUE(pipe_perf.GetL2PerfExpr(pipe_costs, node, l2_inputs, tensor_ids) != SUCCESS);
    }
  }
  // 当前构图不涉及L2，后续适配
  EXPECT_FALSE(match_input_from_l2);
}
}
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
#include <string>
#include <iostream>
#include "gtest/gtest.h"
#include "gen_model_info.h"
#include "test_fa_ascir_graph.h"
#include "parser/ascend_graph_parser.h"
#define private public
#include "expr_gen/pipe_perf_expr.h"
#undef private
#include "expr_gen/arg_list_manager.h"
#include "ascendc_ir/ascendc_ir_core/ascendc_ir.h"
#include "ascir_ops.h"

namespace ge {
namespace ascir {
namespace cg {
Status BuildEqAscendGraphND(ge::AscGraph &graph) {
  auto s0 = ge::Symbol("S0");
  auto s2 = ge::Symbol(2);
  auto s3 = ge::Symbol(10);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);
  auto [z0T, z0t] = graph.TileSplit(z0.id);
  auto [z0TB, z0Tb] = graph.BlockSplit(z0T->id);
  auto data1 = graph.CreateContiguousData("input1", DT_FLOAT, {z0, z2, z3},  FORMAT_ND);
  LOOP(*z0TB) {
    LOOP(*z0T) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 1);
      *load1.vectorized_axis = {z0t->id, z2.id, z3.id};
      auto eq = Eq("eq", load1, load1);
      *eq.vectorized_axis = {z0t->id, z2.id, z3.id};
      auto store1 = Store("store1", load1);
      auto output1 = Output("output1", store1);
    }
  }
  auto eq = graph.FindNode("eq");
  GE_ASSERT_NOTNULL(eq);
  eq->outputs[0].attr.vectorized_strides.resize(3);
  eq->outputs[0].attr.vectorized_strides[0] = ge::Symbol(32);
  eq->outputs[0].attr.vectorized_strides[1] = ge::Symbol(16);
  eq->outputs[0].attr.vectorized_strides[2] = ge::Symbol(1);
  return ge::SUCCESS;
}
}
}
}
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
  }
  void TearDown() override
  {
  }
};

TEST_F(TestPipePerfExpr, case0)
{
  ge::AscGraph graph("graph");
  att::FaBeforeAutoFuse(graph);
  att::FaAfterScheduler(graph);
  att::FaAfterQueBufAlloc(graph);

  EXPECT_NE(tuning_space, nullptr);
  att::AscendGraphParser ascend_graph_parser(tuning_space);
  EXPECT_EQ(ascend_graph_parser.GraphParser(graph), ge::SUCCESS);
  EXPECT_EQ(ArgListManager::GetInstance().LoadArgList(tuning_space), ge::SUCCESS);
  PipePerfExpr pipe_perf(tuning_space);
  std::map<PipeType, Expr> pipe_costs;
  std::map<Expr, TenaryOp, ExprCmp> exe_times;
  EXPECT_EQ(pipe_perf.GetPerfExpr(pipe_costs, exe_times), ge::SUCCESS);
}

TEST_F(TestPipePerfExpr, case_get_perf_for_loop)
{
  ge::AscGraph graph("graph");
  ASSERT_EQ(ge::ascir::cg::BuildEqAscendGraphND(graph), ge::SUCCESS);
  graph.FindNode("eq")->outputs[0].attr.dtype = ge::DT_UINT8;
  TuningSpacePtr ts = std::make_shared<TuningSpace>();
  ASSERT_NE(ts, nullptr);
  att::AscendGraphParser ascend_graph_parser(ts);
  EXPECT_EQ(ascend_graph_parser.GraphParser(graph), ge::SUCCESS);
  EXPECT_EQ(ArgListManager::GetInstance().LoadArgList(ts), ge::SUCCESS);
  PipePerfExpr pipe_perf(ts);
  std::map<PipeType, Expr> pipe_costs;
  std::map<Expr, TenaryOp, ExprCmp> exe_times;
  EXPECT_EQ(pipe_perf.GetPerfExpr(pipe_costs, exe_times), ge::SUCCESS);
  ASSERT_EQ(pipe_costs.size(), 3);
  std::vector<std::pair<Expr, Expr>> replace_vars;
  std::string var_name;
  std::string exe_time = "exe_time";
  for (const auto &pair : exe_times) {
    var_name = Str(pair.first);
    if (var_name.rfind(exe_time) == (var_name.length() - exe_time.length())) {
      EXPECT_EQ(pair.second.GetTenaryOpStr(), "Ceiling((S0 / (z0t_size)))");
    }
  }
  const auto &pipe_vec_cost = std::string(pipe_costs[PipeType::AIV_VEC].Serialize().get());
  // 外抛for循环
  // dma==1时：
  const auto &iter = pipe_vec_cost.find("((41.1570010781288 * eq_exe_time * z0t_size) + 37.3699989318848)");
  EXPECT_TRUE(iter != std::string::npos);
  for (const auto &pipe_cost : pipe_costs) {
    std::cout << "pipe_cost.first: " << static_cast<int32_t>(pipe_cost.first)
              << ", pipe_cost.second: " << pipe_cost.second << std::endl;
  }
}

TEST_F(TestPipePerfExpr, case1)
{
  ge::AscGraph graph("graph");
  att::FaBeforeAutoFuse(graph);
  att::FaAfterScheduler(graph);
  att::FaAfterQueBufAlloc(graph);

  EXPECT_NE(tuning_space, nullptr);
  att::AscendGraphParser ascend_graph_parser(tuning_space);
  EXPECT_EQ(ascend_graph_parser.GraphParser(graph), ge::SUCCESS);
  EXPECT_EQ(ArgListManager::GetInstance().LoadArgList(tuning_space), ge::SUCCESS);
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
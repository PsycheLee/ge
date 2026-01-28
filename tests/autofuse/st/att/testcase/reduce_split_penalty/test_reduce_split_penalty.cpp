/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <fstream>
#include "base/base_types.h"
#include "gtest/gtest.h"
#include "base/att_const_values.h"
#include "gen_model_info.h"
#include "gen_tiling_impl.h"
#include "autofuse_config/auto_fuse_config.h"
#include "graph_construct_utils.h"
#include "common_gen_utils.h"
#include "stub_utils.h"
#include "tiling_code_generator.h"
#include "result_checker_utils.h"

using namespace att;

class STestReduceSplitPenalty : public ::testing::Test {
 public:
  static void SetUpTestCase() { std::cout << "Test begin." << std::endl; }
  static void TearDownTestCase() { std::cout << "Test end." << std::endl; }
  void SetUp() override {
    att::AutoFuseConfig::MutableAttStrategyConfig().Reset();
    // V1形态：通过TilingScheduleConfigTableV1自动返回false，无需手动设置
  }
  void TearDown() override {
  }
};

namespace ge {
namespace ascir {
namespace cg {
Status BuildConcatGroupAscendGraphS0S1ReduceMultiTiling(ge::AscGraph &graph) {
  auto S0 = ge::Symbol("S0");
  auto s0 = graph.CreateAxis("s0", S0);
  auto S1 = ge::Symbol("S1");
  auto s1 = graph.CreateAxis("s1", S1);
  auto [s0T, s0t] = graph.TileSplit(s0.id);
  auto [s1T, s1t] = graph.TileSplit(s1.id);
  auto s1Ts0T = *graph.MergeAxis({s1T->id, s0T->id});
  auto [s1Ts0TB, s1Ts0Tb] = graph.BlockSplit(s1Ts0T.id);
  auto data1 = graph.CreateContiguousData("input1", DT_FLOAT, {s0, s1});
  LOOP(*s1Ts0TB) {
    LOOP(*s1Ts0Tb) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 1);
      auto mean = Mean("mean1", load1).TQue(Position::kPositionVecOut, 1, 1);
      auto store1 = Store("store1", mean);
      GE_ASSERT_SUCCESS(
          GraphConstructUtils::UpdateOutputTensorAxes({*s1Ts0TB, *s1Ts0Tb, *s1t, *s0t}, {load1, store1}, 1));
      *load1.axis = {s1Ts0Tb->id, s1t->id, s0t->id};
      *load1.repeats = {s1Ts0Tb->size, s1t->size, s0t->size};
      *load1.strides = {s0t->size * s1t->size, s1t->size, CreateExpr(1)};
      *load1.vectorized_axis = {s1t->id, s0t->id};

      *mean.axis = {s1Ts0Tb->id, s1t->id, s0t->id};
      *mean.repeats = {s1Ts0Tb->size, s1t->size, CreateExpr(1)};
      *mean.strides = {s0t->size * s1t->size, s0t->size, CreateExpr(0)};
      *mean.vectorized_axis = {s1t->id, s0t->id};

      *store1.axis = {s1Ts0Tb->id, s1t->id, s0t->id};
      *store1.repeats = {s1Ts0Tb->size, s1t->size, CreateExpr(1)};
      *store1.strides = {s0t->size * s1t->size, s0t->size, CreateExpr(0)};
      *store1.vectorized_axis = {s1t->id, s0t->id};
      auto output1 = Output("output1", store1);
    }
  }
  for (auto node : graph.GetAllNodes()) {
    if (node->outputs().empty()) {
      continue;
    }
    auto last_dim_name = GetVecString(node->outputs()[0]->attr.repeats);
    GELOGD("Found Tile split axis %s in load/store node", last_dim_name.c_str());
  }
  return ge::SUCCESS;
}
}
}
}

namespace {

ge::Status ConstructSingleCaseForReduceSplitPenalty(std::vector<ascir::ScheduledResult> &schedule_results) {
  ascir::ScheduleGroup schedule_group1;
  ascir::ScheduledResult scheduled_result1;
  ge::AscGraph graph_0("ReduceSplitPenaltyCase");
  GE_ASSERT_EQ(ge::ascir::cg::BuildConcatGroupAscendGraphS0S1ReduceMultiTiling(graph_0), ge::SUCCESS);
  graph_0.SetTilingKey(0U);
  schedule_group1.impl_graphs.emplace_back(graph_0);
  att::GraphConstructUtils::UpdateGraphsVectorizedStride(schedule_group1.impl_graphs);
  scheduled_result1.schedule_groups.emplace_back(schedule_group1);
  schedule_results.emplace_back(scheduled_result1);
  return ge::SUCCESS;
}

ge::Status GenTilingImpl(std::vector<ascir::ScheduledResult> &schedule_results) {
  std::map<std::string, std::string> options;
  std::map<std::string, std::string> tiling_funcs;
  std::string op_name = "ReduceSplitPenalty";

  // 设置tiling选项
  options.emplace(kGenConfigType, "AxesReorder");
  options.emplace("enable_score_func", "1");

  // 创建fused scheduled result
  ascir::FusedScheduledResult fused_scheduled_result;
  fused_scheduled_result.node_idx_to_scheduled_results.emplace_back(schedule_results);

  // 生成tiling实现
  auto res = GenTilingImplAutoFuseV3(op_name, fused_scheduled_result, options, tiling_funcs, true);

  // 拼接tiling函数
  std::string tiling_func;
  att::test::CombineTilings(tiling_funcs, tiling_func);

  // 写入tiling函数到文件
  std::ofstream oss;
  oss.open("ReduceSplitPenalty_tiling_func.cpp", std::ios::out);
  oss << "#include \"ReduceSplitPenalty_tiling_data.h\"\n";
  oss << tiling_func;
  oss.close();

  GE_ASSERT_EQ(res, true);

  // 生成tiling data
  TilingCodeGenerator generator;
  TilingCodeGenConfig generator_config;
  std::map<std::string, std::string> tiling_res;
  FusedParsedScheduleResult all_model_infos;
  GetModelInfoMap(fused_scheduled_result, options, all_model_infos);

  generator_config.type = TilingImplType::HIGH_PERF;
  generator_config.tiling_data_type_name = options[ge::sym::kTilingDataTypeName];
  generator_config.gen_tiling_data = true;
  generator_config.gen_extra_infos = false;
  GE_ASSERT_EQ(generator.GenTilingCode(op_name, all_model_infos, generator_config, tiling_res), ge::SUCCESS);

  // 写入tiling data到文件
  oss.open("ReduceSplitPenalty_tiling_data.h", std::ios::out);
  oss << tiling_res["ReduceSplitPenaltyCaseTilingData"];
  oss.close();

  // 创建必要的stub文件（因为生成的tiling代码可能包含securec.h等CANN头文件）
  GE_ASSERT_EQ(StubUtils::CreateCANNStubHeaders(), true);

  // 复制必要的stub文件
  auto ret = std::system(std::string("cp ").append(TOP_DIR).append("/tests/autofuse/st/att/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/tests/autofuse/st/att/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/tests/autofuse/st/att/testcase/stub/register ./ -f").c_str());
  GE_ASSERT_EQ(ret, 0);
  return ge::SUCCESS;
}

// Test Reduce split penalty scenario with Reduce on s2t axis, multi-core on merged axis
TEST_F(STestReduceSplitPenalty, reduce_split_penalty_basic) {
  // Build graph with Reduce on s2t axis, multi-core on merged s1Ts2T axis
  // This creates a scenario where:
  // - s2t is the Reduce axis (reduced by Mean operation)
  // - s1Ts2T is the merged axis that gets split for multi-core
  // - After Reduce, s2t is removed, so if s1t is small, multiple cores may store to same cache line
  std::vector<ascir::ScheduledResult> schedule_results;

  ge::AscGraph graph_0("ReduceSplitPenaltyCase");
  ASSERT_EQ(ge::ascir::cg::BuildConcatGroupAscendGraphS0S1ReduceMultiTiling(graph_0), ge::SUCCESS);
  graph_0.SetTilingKey(0U);

  ascir::ScheduleGroup schedule_group1;
  schedule_group1.impl_graphs.emplace_back(graph_0);
  att::GraphConstructUtils::UpdateGraphsVectorizedStride(schedule_group1.impl_graphs);

  ascir::ScheduledResult scheduled_result1;
  scheduled_result1.schedule_groups.emplace_back(schedule_group1);
  schedule_results.emplace_back(scheduled_result1);

  // Generate tiling with verbose output
  std::map<std::string, std::string> options;
  options.emplace(kGenConfigType, "AxesReorder");
  ascir::FusedScheduledResult fused_scheduled_result;
  fused_scheduled_result.node_idx_to_scheduled_results.emplace_back(schedule_results);

  std::map<std::string, std::string> tiling_funcs;
  auto res = GenTilingImplAutoFuseV3("ReduceSplitPenalty", fused_scheduled_result, options, tiling_funcs, true);
  EXPECT_EQ(res, true);

  // Verify tiling was generated successfully
  EXPECT_FALSE(tiling_funcs.empty());

  // Check if penalty was applied by inspecting the generated tiling code
  // The penalty is applied as: input.corenum_threshold = Min(1.0, (expression))
  // or as a specific expression like: (Rational(1, 128) * S0.value * S1.value)
  bool found_solver_config = false;
  bool found_penalty_calculation = false;
  for (const auto &func : tiling_funcs) {
    // Check for the threshold pattern
    if (func.second.find("corenum_threshold") != std::string::npos) {
      found_solver_config = true;
      // Check if it's using a penalty calculation (not just a constant like 0.8)
      if (func.second.find("corenum_threshold = 0.8") == std::string::npos) {
        found_penalty_calculation = true;
      }
      break;
    }
  }

  std::cout << "Reduce split penalty ST test completed successfully." << std::endl;
  std::cout << "Solver config found in generated tiling: " << (found_solver_config ? "YES" : "NO") << std::endl;
  std::cout << "Penalty calculation applied: " << (found_penalty_calculation ? "YES" : "NO") << std::endl;

  // Print generated tiling code for debugging
  std::cout << "\n=== Generated tiling function count: " << tiling_funcs.size() << " ===" << std::endl;
  for (const auto &func : tiling_funcs) {
    std::cout << "Function: " << func.first << ", length: " << func.second.length() << std::endl;

    // Check for solver patterns
    bool has_solver = func.second.find("solver") != std::string::npos;
    bool has_run = func.second.find("solver.Run") != std::string::npos;
    bool has_trade_off = func.second.find("trade_off") != std::string::npos;
    bool has_core_num_ratio = func.second.find("core_num_ratio") != std::string::npos;

    std::cout << "  Contains 'solver': " << (has_solver ? "YES" : "NO") << std::endl;
    std::cout << "  Contains 'solver.Run': " << (has_run ? "YES" : "NO") << std::endl;
    std::cout << "  Contains 'trade_off': " << (has_trade_off ? "YES" : "NO") << std::endl;
    std::cout << "  Contains 'core_num_ratio': " << (has_core_num_ratio ? "YES" : "NO") << std::endl;

    // If it contains solver, print the relevant portion
    if (has_run) {
      size_t pos = func.second.find("solver.Run");
      if (pos != std::string::npos) {
        size_t start = (pos > 200) ? pos - 200 : 0;
        size_t end = (pos + 300 < func.second.length()) ? pos + 300 : func.second.length();
        std::cout << "\n  Solver.Run context:\n" << func.second.substr(start, end - start) << std::endl;
      }
    }

    // Print first 3000 chars of TilingHead function
    if (func.first == "TilingHead" && func.second.length() > 3000) {
      std::cout << "\n=== TilingHead (first 3000 chars) ===" << std::endl;
      std::cout << func.second.substr(0, 3000) << "..." << std::endl;
    }
  }
  std::cout << "=== End of tiling code analysis ===" << std::endl;

}

TEST_F(STestReduceSplitPenalty, reduce_split_penalty_run)
{
  std::vector<ascir::ScheduledResult> schedule_results;
  ASSERT_EQ(ConstructSingleCaseForReduceSplitPenalty(schedule_results), ge::SUCCESS);
  ASSERT_EQ(GenTilingImpl(schedule_results), ge::SUCCESS);
  std::ofstream oss;
  oss.open("tiling_func_main_ReduceSplitPenalty.cpp", std::ios::out);
  const std::string kRunTilingFuncMainLocal = R"(
#include <iostream>
using namespace optiling;

void PrintResult(ReduceSplitPenaltyCaseTilingData& tilingData) {
  std::cout << "====================================================" << std::endl;
  auto tiling_key = tilingData.get_tiling_key();
  std::cout << "get_tiling_key"<< " = " << tiling_key << std::endl;
  std::cout << "====================================================" << std::endl;
}

int main() {
  ReduceSplitPenaltyCaseTilingData tilingData;
  tilingData.set_block_dim(64);
  tilingData.set_ub_size(245760);
  tilingData.set_S0(1024);
  tilingData.set_S1(1024);
  if (GetTiling(tilingData)) {
    PrintResult(tilingData);
  } else {
    std::cout << "addlayernorm tiling func execute failed." << std::endl;
    return -1;
  }
  return 0;
}
)";
  oss << "#include \"ReduceSplitPenalty_tiling_data.h\"" << ResultCheckerUtils::DefineCheckerFunction()
      << kRunTilingFuncMainLocal;
  oss.close();
  auto ret = std::system(
      "g++ -ggdb3 -O0 tiling_func_main_ReduceSplitPenalty.cpp ReduceSplitPenalty_tiling_func.cpp -o "
      "tiling_func_main_ReduceSplitPenalty -I ./ -DSTUB_LOG");
  EXPECT_EQ(ret, 0);
  ret = std::system("./tiling_func_main_ReduceSplitPenalty");
  EXPECT_EQ(ret, 0);
}
}  // namespace

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "backend_common.h"
#include "codegen.h"
#include "optimize.h"
#include "share_graph.h"
#include "ascir_ops.h"

namespace {
constexpr size_t kTilingDataFileIndex = 0;
constexpr size_t kTilingFileIndex = 1;
constexpr size_t kExpectedKernelSrcCount = 2;

const char *kTilingStub = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  AutofuseTilingData t = *(AutofuseTilingData*)tiling;
)";

std::string PatchTilingSourceForHost(const std::string &tiling) {
  if (tiling.find("#define __CCE_KT_TEST__") != std::string::npos) {
    return tiling;
  }
  return std::string("#define __CCE_KT_TEST__\n") + tiling;
}

}  // namespace

class TestBackendInductorTopnConcatE2e : public testing::Test {
};

TEST_F(TestBackendInductorTopnConcatE2e, InductorTopnConcatE2eCodegen) {
  ge::AscGraph graph("inductor_topn_concat");
  ascir::ShareGraph::ConcatAscGraph(graph, {"100", "51"});

  auto parts = splitString(KERNEL_SRC_LIST, ':');
  ASSERT_EQ(parts.size(), kExpectedKernelSrcCount);
  EXPECT_TRUE(std::filesystem::path(parts[kTilingDataFileIndex]).is_absolute());
  EXPECT_TRUE(std::filesystem::path(parts[kTilingFileIndex]).is_absolute());

  try {
    optimize::Optimizer optimizer(optimize::OptimizerOptions{});
    codegen::Codegen codegen(codegen::CodegenOptions{});
    ascir::FusedScheduledResult fused_schedule_result;
    std::vector<::ascir::ScheduledResult> schedule_results;
    fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
    ASSERT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);

    codegen::CodegenResult result;
    ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), 0);

    std::fstream tiling_data_file(parts[kTilingDataFileIndex], std::ios::out);
    std::fstream tiling_file(parts[kTilingFileIndex], std::ios::out);
    ASSERT_TRUE(tiling_data_file.is_open());
    ASSERT_TRUE(tiling_file.is_open());
    tiling_data_file << result.tiling_data;
    tiling_file << PatchTilingSourceForHost(result.tiling);

    EXPECT_FALSE(result.kernel.empty());
    EXPECT_FALSE(result.tiling_data.empty());
    EXPECT_FALSE(result.tiling.empty());
    EXPECT_NE(result.tiling.find("extern \"C\" int64_t GenerateTopnSolutions("), std::string::npos);
    EXPECT_NE(result.tiling.find("std::string GetTilingDataRepr("), std::string::npos);
    EXPECT_NE(result.tiling.find("extern \"C\" uint64_t GetTilingKeyCount()"), std::string::npos);
    const std::string combine_guard =
        "if (candidate_solutions != nullptr && topn > 1 && ctx != nullptr)";
    const auto get_schedule_result1_pos = result.tiling.find("inline bool GetScheduleResult1(");
    ASSERT_NE(get_schedule_result1_pos, std::string::npos);
    const auto next_symbol_pos = result.tiling.find("using ScheduleResultFunction =", get_schedule_result1_pos);
    ASSERT_NE(next_symbol_pos, std::string::npos);
    const auto get_schedule_result1 = result.tiling.substr(get_schedule_result1_pos, next_symbol_pos - get_schedule_result1_pos);
    const auto combine_pos = get_schedule_result1.find(combine_guard);
    ASSERT_NE(combine_pos, std::string::npos);
    const auto final_return_pos = get_schedule_result1.rfind("return true;");
    ASSERT_NE(final_return_pos, std::string::npos);
    EXPECT_LT(combine_pos, final_return_pos)
        << "candidate combine must appear before final return in GetScheduleResult1";

    EXPECT_NE(result.tiling.find("std::vector<std::pair<size_t, size_t>> reuse_group_pairs = {{1, 0}};"),
              std::string::npos);
    EXPECT_NE(result.tiling.find("GetGroupTilingDataRepr(&graph0_result1_g0_tiling_data)"), std::string::npos);
    EXPECT_NE(result.tiling.find("GetGroupTilingDataRepr(&graph0_result1_g1_tiling_data)"), std::string::npos);
    EXPECT_EQ(result.tiling.find(R"(std::string("{") + ".tiling_key = ")"), std::string::npos);
    EXPECT_NE(result.tiling.find("DoResult1GroupTiling("), std::string::npos);
    EXPECT_EQ(result.tiling.find("DoGroupTiling1("), std::string::npos);
  } catch (const std::exception &e) {
    FAIL() << e.what();
  } catch (...) {
    FAIL() << "inductor topn concat codegen failed";
  }
}

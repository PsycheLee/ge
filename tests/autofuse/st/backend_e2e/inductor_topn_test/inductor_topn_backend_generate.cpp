/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <exception>
#include <fstream>
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "backend_common.h"
#include "codegen.h"
#include "optimize.h"
#include "share_graph.h"

namespace {
constexpr size_t kKernelFileIndex = 0;
constexpr size_t kTilingDataFileIndex = 1;
constexpr size_t kTilingFileIndex = 2;
constexpr size_t kExpectedKernelSrcCount = 3;

const char *kTilingStub = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  AutofuseTilingData t = *(AutofuseTilingData*)tiling;
)";

class TestBackendInductorTopnE2e : public testing::Test {
};

TEST_F(TestBackendInductorTopnE2e, InductorTopnE2eCodegen) {
  auto graph = ascir::ShareGraph::AddAbsFusedGraph(3);
  auto parts = splitString(KERNEL_SRC_LIST, ':');
  ASSERT_EQ(parts.size(), kExpectedKernelSrcCount);

  try {
    optimize::Optimizer optimizer(optimize::OptimizerOptions{});
    codegen::Codegen codegen(codegen::CodegenOptions{});
    ascir::FusedScheduledResult fused_schedule_result;
    std::vector<::ascir::ScheduledResult> schedule_results;
    fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
    ASSERT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);

    codegen::CodegenResult result;
    ASSERT_EQ(codegen.GenerateForInductor(fused_schedule_result, result), 0);

    std::fstream kernel_file(parts[kKernelFileIndex], std::ios::out);
    std::fstream tiling_data_file(parts[kTilingDataFileIndex], std::ios::out);
    std::fstream tiling_file(parts[kTilingFileIndex], std::ios::out);
    ASSERT_TRUE(kernel_file.is_open());
    ASSERT_TRUE(tiling_data_file.is_open());
    ASSERT_TRUE(tiling_file.is_open());
    kernel_file << kTilingStub << RemoveSubDirInclude(result.kernel);
    tiling_data_file << result.tiling_data;
    tiling_file << result.tiling;

    EXPECT_FALSE(result.kernel.empty());
    EXPECT_FALSE(result.tiling_data.empty());
    EXPECT_FALSE(result.tiling.empty());
    EXPECT_NE(result.tiling.find("extern \"C\" int64_t GenerateTopnSolutions("), std::string::npos);
    // topn_status removed: input_configs is now pure input, no output metadata
    EXPECT_NE(result.tiling.find("std::string GetTilingDataRepr("), std::string::npos);
    EXPECT_NE(result.tiling.find("extern \"C\" int AscirCompileAndLaunch("), std::string::npos);
  } catch (const std::exception &e) {
    FAIL() << e.what();
  } catch (...) {
    FAIL() << "inductor topn codegen failed";
  }
}
}  // namespace

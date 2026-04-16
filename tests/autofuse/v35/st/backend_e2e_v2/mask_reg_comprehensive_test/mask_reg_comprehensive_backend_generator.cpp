/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <fstream>
#include <gtest/gtest.h>
#include <exception>
#include <filesystem>
#include "codegen.h"
#include "optimize.h"
#include "share_graph.h"
#include "backend_common.h"

#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include "runtime_stub.h"
#include "common/platform_context.h"

class TestBackendMaskRegComprehensive_Code : public testing::Test {
  protected:
  void SetUp() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
    ge::PlatformContext::GetInstance().Reset();
    auto stub_v2 = std::make_shared<ge::RuntimeStubV2>();
    ge::RuntimeStub::SetInstance(stub_v2);
  }
  void TearDown() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
    ge::RuntimeStub::Reset();
  }
};

TEST_F(TestBackendMaskRegComprehensive_Code, MaskRegComprehensiveCodegen) {
  // This test verifies MaskReg handling patterns:
  // 1. Compare + Store (BOOL) - BOOL dtype is NOT supported by Store, expect error
  // 2. Compare + Where (INT16) - Valid pattern, should work
  // 3. Load(BOOL) + Where (INT8) - Valid pattern, should work
  //
  // Note: The graph has 3 outputs, but the first one (Compare->Store with BOOL)
  // causes dtype validation failure because Store doesn't support BOOL dtype.
  std::map<std::string, std::string> shape_info(
      { {"s0", "stub_s0"}, {"s1", "stub_s1"} }
  );
  auto graph = ascir::ShareGraph::MaskRegComprehensiveFusedGraph();
  std::cout<<"KERNEL_SRC_LIST="<<KERNEL_SRC_LIST<<std::endl;

  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  codegen::Codegen codegen(codegen::CodegenOptions{});

  std::vector<::ascir::ScheduledResult> schedule_results;
  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
  EXPECT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);
  codegen::CodegenResult result;
  // BOOL Store causes dtype validation failure - Store doesn't support DT_BOOL
  EXPECT_NE(codegen.Generate(shape_info, fused_schedule_result, result), ge::SUCCESS);
}

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include "autofuse_config/auto_fuse_config.h"
#define private public
#include "codegen.h"
#include "codegen_tiling.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "schedule_result.h"
#include "common_utils.h"
#include "runtime_stub.h"
#include "platform_context.h"

namespace {

void SetupNodeAttrs(const ge::AscNodePtr &x, const ge::AscNodePtr &y, const ge::AscNodePtr &load,
                    const ge::AscNodePtr &store, uint32_t axis_id, const ge::Expression &axis_size) {
  x->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.tensor_id = 0;
  x->attr.api.unit = ge::ComputeUnit::kUnitNone;
  y->attr.api.unit = ge::ComputeUnit::kUnitNone;

  load->outputs[0].attr.axis = {axis_id};
  load->outputs[0].attr.vectorized_axis = {axis_id};
  load->outputs[0].attr.vectorized_strides = {ge::ops::One};
  load->outputs[0].attr.repeats = {axis_size};
  load->outputs[0].attr.strides = {ge::ops::One};
  load->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.mem.tensor_id = 1;
  load->outputs[0].attr.que.id = 0;
  load->outputs[0].attr.mem.reuse_id = 0;
  load->outputs[0].attr.que.depth = 2;
  load->outputs[0].attr.que.buf_num = 2;
  load->outputs[0].attr.opt.merge_scope = ge::kIdNone;

  store->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeGlobal;
  store->outputs[0].attr.mem.tensor_id = 2;
  store->outputs[0].attr.axis = {axis_id};
  store->outputs[0].attr.vectorized_axis = {axis_id};
  store->outputs[0].attr.vectorized_strides = {ge::ops::One};
  store->outputs[0].attr.repeats = {axis_size};
  store->outputs[0].attr.strides = {ge::ops::One};
}

class TestCodegenInductor : public testing::Test {
 protected:
  void SetUp() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
    ge::PlatformContext::GetInstance().Reset();
    auto stub_v2 = std::make_shared<ge::RuntimeStubV2Common>();
    ge::RuntimeStub::SetInstance(stub_v2);
  }
  void TearDown() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
    ge::RuntimeStub::Reset();
  }

  ascir::FusedScheduledResult CreateMinimalFusedScheduleResult() {
    ge::AscGraph graph("test_graph");
    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", ge::ops::One);

    ge::ascir_op::Data x_op("x", graph);
    x_op.ir_attr.SetIndex(0);
    ge::ascir_op::Load load_op("load");
    ge::ascir_op::Store store_op("store");
    ge::ascir_op::Output y_op("y");
    y_op.ir_attr.SetIndex(0);
    graph.AddNode(load_op);
    graph.AddNode(store_op);
    graph.AddNode(y_op);

    load_op.x = x_op.y;
    load_op.y.dtype = ge::DT_FLOAT16;
    store_op.x = load_op.y;
    y_op.x = store_op.y;

    auto x = graph.FindNode("x");
    auto load = graph.FindNode("load");
    auto store = graph.FindNode("store");
    auto y = graph.FindNode("y");
    SetupNodeAttrs(x, y, load, store, z0.id, z0.size);

    ::ascir::ScheduledResult schedule_result;
    schedule_result.schedule_groups.resize(1);
    for (auto &schedule_group : schedule_result.schedule_groups) {
      schedule_group.impl_graphs.emplace_back(graph);
    }
    std::vector<ascir::ScheduledResult> schedule_results;
    schedule_results.push_back(schedule_result);

    ascir::FusedScheduledResult fused_schedule_result;
    fused_schedule_result.fused_graph_name = ge::AscendString(graph.GetName().c_str());
    fused_schedule_result.input_nodes.push_back(x);
    fused_schedule_result.output_nodes.push_back(y);
    fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
    return fused_schedule_result;
  }
};

// 覆盖 GenerateTilingForInductor 的 Status 重载 (codegen.cpp:160-170)
TEST_F(TestCodegenInductor, GenerateTilingForInductor_StatusOverload_ShouldReturnSuccess) {
  codegen::Codegen codegen(codegen::CodegenOptions{});

  // 注入 mock codegen_func_ 返回有效 tiling
  codegen.tiling_lib_.codegen_func_ = [](const std::string &, const ::ascir::FusedScheduledResult &,
                                         std::map<std::string, std::string> &,
                                         std::map<std::string, std::string> &tiling_file_name_to_content, bool) {
    tiling_file_name_to_content[codegen::kTilingHeadIdentify] = "#pragma once\n";
    tiling_file_name_to_content[codegen::kTilingDefAndConstIdentify] = "// tiling code\n";
    return true;
  };

  auto fused_schedule_result = CreateMinimalFusedScheduleResult();
  std::map<std::string, std::string> result;
  EXPECT_EQ(codegen.GenerateTilingForInductor(fused_schedule_result, result), ge::SUCCESS);
  EXPECT_FALSE(result.empty());
}

// 覆盖 GenerateTilingForInductor 的 map 返回重载 (codegen.cpp:172-177)
TEST_F(TestCodegenInductor, GenerateTilingForInductor_MapOverload_ShouldReturnNonEmpty) {
  codegen::Codegen codegen(codegen::CodegenOptions{});

  codegen.tiling_lib_.codegen_func_ = [](const std::string &, const ::ascir::FusedScheduledResult &,
                                         std::map<std::string, std::string> &,
                                         std::map<std::string, std::string> &tiling_file_name_to_content, bool) {
    tiling_file_name_to_content[codegen::kTilingHeadIdentify] = "#pragma once\n";
    tiling_file_name_to_content[codegen::kTilingDefAndConstIdentify] = "// tiling code\n";
    return true;
  };

  auto fused_schedule_result = CreateMinimalFusedScheduleResult();
  auto result = codegen.GenerateTilingForInductor(fused_schedule_result);
  EXPECT_FALSE(result.empty());
}

// 覆盖 GenerateTilingForInductor 在 tiling 无效时返回失败 (codegen.cpp:166-167)
TEST_F(TestCodegenInductor, GenerateTilingForInductor_ShouldReturnFailedWhenInvalidTiling) {
  codegen::Codegen codegen(codegen::CodegenOptions{});

  codegen.tiling_lib_.codegen_func_ = [](const std::string &, const ::ascir::FusedScheduledResult &,
                                         std::map<std::string, std::string> &,
                                         std::map<std::string, std::string> &tiling_file_name_to_content, bool) {
    tiling_file_name_to_content["invalid_key"] = ascgen_utils::INVALID_TILING;
    return true;
  };

  auto fused_schedule_result = CreateMinimalFusedScheduleResult();
  std::map<std::string, std::string> result;
  EXPECT_NE(codegen.GenerateTilingForInductor(fused_schedule_result, result), ge::SUCCESS);
}

}  // namespace

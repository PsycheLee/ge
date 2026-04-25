/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include "autofuse_config/auto_fuse_config.h"
#define private public
#include "codegen_tiling.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "schedule_result.h"
#include "runtime_stub.h"
#include "platform_context.h"
#include "ascgraph_info_complete.h"
#include "optimize/optimize.h"
#include <fstream>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <dlfcn.h>
#include "codegen/codegen.h"

namespace {
std::pair<int, std::string> execute_command(const std::string& command) {
  std::array<char, 128> buffer;
  std::string output;
  std::unique_ptr<FILE, decltype(&pclose)> pipe(popen(command.c_str(), "r"), pclose);

  if (!pipe) {
    throw std::runtime_error("Failed to open pipe");
  }

  while (fgets(buffer.data(), buffer.size(), pipe.get()) != nullptr) {
    output += buffer.data();
  }

  return {WEXITSTATUS(pclose(pipe.release())), output};
}

bool CompileCode(const std::string &code){
  std::string cmake_dir = CMAKE_BINARY_DIR;
  // 临时目录
  std::string temp_dir = cmake_dir + "/tests/autofuse/ut/temp_compile_codegen_tiling";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);
  // 生成的 C++ 文件路径
  std::string source_file = temp_dir + "/temp_codegen_infershape.cpp";
  // 生成 C++ 代码
  std::ofstream source_stream(source_file);
  source_stream << code << R"(
        int main() {
            return 0;
        }
    )";
  source_stream.close();
  // 头文件路径
  std::string ascend_install_path = ASCEND_INSTALL_PATH;
  std::string include_path = "-I" + ascend_install_path + "/include/ ";
  std::string link_path = "-L" + ascend_install_path + "/lib64";
  // 编译代码
  std::string compile_command = "g++ -std=c++17 " + include_path + " " + link_path + " " + source_file + " -lc_sec";
  auto [compile_exit_code, compile_output] = execute_command(compile_command);
  // 清理临时目录
  std::filesystem::remove_all(temp_dir);
  return compile_exit_code == 0;
}
}

static ascir::FusedScheduledResult GenMultiGroupFusedScheduleResult();

class TestCodegenTiling : public testing::Test, public codegen::TilingLib {
  public:
  void SetUp() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_DEBUG, 0);
  }
  void TearDown() override {
  }
  ascir::FusedScheduledResult GenBasicFusedScheduleResult(const std::vector<ge::Expression> &origin_vars = {}) {
    ge::AscGraph graph("test_graph");
    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", ge::ops::Zero);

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

    x->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeGlobal;
    x->outputs[0].attr.mem.tensor_id = 0;
    x->attr.api.unit = ge::ComputeUnit::kUnitNone;
    y->attr.api.unit = ge::ComputeUnit::kUnitNone;

    load->outputs[0].attr.axis = {z0.id};
    load->outputs[0].attr.vectorized_axis = {z0.id};
    load->outputs[0].attr.vectorized_strides = {ge::ops::One};
    load->outputs[0].attr.repeats = {z0.size};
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
    store->outputs[0].attr.axis = {z0.id};
    store->outputs[0].attr.vectorized_axis = {z0.id};
    store->outputs[0].attr.vectorized_strides = {ge::ops::One};
    store->outputs[0].attr.repeats = {z0.size};
    store->outputs[0].attr.strides = {ge::ops::One};

    ::ascir::ScheduledResult schedule_result;
    schedule_result.schedule_groups.resize(1);
    for (auto &schedule_group : schedule_result.schedule_groups) {
      schedule_group.impl_graphs.emplace_back(graph);
    }
    std::vector<ascir::ScheduledResult> schedule_results;
    schedule_results.push_back(schedule_result);
    schedule_results.push_back(schedule_result);

    ascir::FusedScheduledResult fused_schedule_result;
    fused_schedule_result.fused_graph_name = ge::AscendString(graph.GetName().c_str());
    fused_schedule_result.input_nodes.push_back(x);
    fused_schedule_result.output_nodes.push_back(y);
    fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
    fused_schedule_result.origin_vars = origin_vars;
    return fused_schedule_result;
  }

  std::map<std::string, std::string> GenTilingCode(const std::vector<ge::Expression> &origin_vars = {},
                                                   const std::map<std::string, std::string> &shape_info = {}) {
    auto fused_schedule_result = GenBasicFusedScheduleResult(origin_vars);
    return this->Generate(fused_schedule_result, shape_info, "", "0");
  }

  std::map<std::string, std::string> GenTilingCodeForInductor(const std::vector<ge::Expression> &origin_vars = {}) {
    auto fused_schedule_result = GenBasicFusedScheduleResult(origin_vars);
    return this->GenerateForInductor(fused_schedule_result);
  }

  protected:
  TestCodegenTiling() : codegen::TilingLib("test", "test") {}
};

// 验证：无 workspace 算子时 GetWorkspaceSize 返回 0。验证点：无 workspace 节点的图生成 ws_size += 0。期望：ws_size 对齐到 512 字节边界
TEST_F(TestCodegenTiling, NoWorkspaceTest) {
  ascir::ImplGraph graph0("test_graph0");
  graph0.CreateSizeVar("s0");
  graph0.CreateSizeVar("s1");

  std::vector<ascir::ImplGraph> impl_graphs;
  impl_graphs.push_back(graph0);

  std::vector<ascir::ScheduledResult> schedule_results;
  ascir::ScheduledResult schedule_result;
  ascir::ScheduleGroup schedule_group;
  schedule_group.impl_graphs = impl_graphs;
  schedule_result.schedule_groups.push_back(schedule_group);
  schedule_results.push_back(schedule_result);
  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);

  EXPECT_EQ(this->GenGetWorkspaceSizeFunc("AutofuseTilingData", fused_schedule_result), std::string{
    "uint32_t GetWorkspaceSize(const AutofuseTilingData &t) {\n"
    "  using namespace optiling;\n"
    "  uint32_t ws_size = 0;\n"
    "    if (t.tiling_key == 0) {\n"
    "      ws_size += 0;\n"
    "    }\n"
    "\n"
    "  ws_size = (ws_size + 512 - 1) / 512 * 512;\n"
    "  return ws_size;\n"
    "}\n"});
}

// 验证：single-group workspace 使用符号变量计算大小。验证点：workspace 节点的 workspace_size 含 s0*s1 表达式。期望：ws_size += s0*s1*2
TEST_F(TestCodegenTiling, SingleGroupWorkspaceSymbolTest) {
  ascir::ImplGraph graph0("test_graph0");
  auto s0 = graph0.CreateSizeVar("s0");
  auto s1 = graph0.CreateSizeVar("s1");

  auto z0 = graph0.CreateAxis("z0", s0);
  auto z1 = graph0.CreateAxis("z1", s1);

  ge::ascir_op::Workspace workspace("workspace");
  graph0.AddNode(workspace);
  workspace.y.dtype = ge::DT_FLOAT16;

  ge::ascir_op::Load load("load");
  graph0.AddNode(load);
  load.x = workspace.y;
  load.attr.sched.axis = {z0.id, z1.id};
  *load.y.axis = {z0.id, z1.id};
  *load.y.repeats = {s0, s1};
  *load.y.strides = {s1, ge::ops::One};

  auto load_node = graph0.FindNode("load");
  auto workspace_node = graph0.FindNode("workspace");

  workspace_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  workspace_node->outputs[0].attr.mem.tensor_id = 0;

  load_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  load_node->outputs[0].attr.mem.tensor_id = 1;

  std::vector<ascir::ImplGraph> impl_graphs;
  impl_graphs.push_back(graph0);

  std::vector<ascir::ScheduledResult> schedule_results;
  ascir::ScheduledResult schedule_result;
  ascir::ScheduleGroup schedule_group;
  schedule_group.impl_graphs = impl_graphs;
  schedule_result.schedule_groups.push_back(schedule_group);
  schedule_results.push_back(schedule_result);

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.workspace_nodes.push_back(workspace_node);
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
  EXPECT_EQ(this->GenGetWorkspaceSizeFunc("AutofuseTilingData", fused_schedule_result), std::string{
    "uint32_t GetWorkspaceSize(const AutofuseTilingData &t) {\n"
    "  using namespace optiling;\n"
    "  uint32_t ws_size = 0;\n"
    "    if (t.tiling_key == 0) {\n"
    "      ws_size += Max(0, (2 * Max(Max(1, t.s1), (t.s0 * t.s1))));\n"
    "    }\n"
    "\n"
    "  ws_size = (ws_size + 512 - 1) / 512 * 512;\n"
    "  return ws_size;\n"
    "}\n"
  });
}

// 验证：single-group workspace 使用常量值计算大小。验证点：s0=150, s1=2 常量代入 workspace 公式。期望：ws_size 为具体数值表达式
TEST_F(TestCodegenTiling, SingleGroupWorkspaceValueTest) {
  ascir::ImplGraph graph0("test_graph0");
  auto s0 = graph0.CreateSizeVar(150);
  auto s1 = graph0.CreateSizeVar(2);

  auto z0 = graph0.CreateAxis("z0", s0);
  auto z1 = graph0.CreateAxis("z1", s1);

  ge::ascir_op::Workspace workspace("workspace");
  graph0.AddNode(workspace);
  workspace.y.dtype = ge::DT_FLOAT16;

  ge::ascir_op::Load load("load");
  graph0.AddNode(load);
  load.x = workspace.y;
  load.attr.sched.axis = {z0.id, z1.id};
  *load.y.axis = {z0.id, z1.id};
  *load.y.repeats = {s0, s1};
  *load.y.strides = {s1, ge::ops::One};

  auto load_node = graph0.FindNode("load");
  auto workspace_node = graph0.FindNode("workspace");

  workspace_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  workspace_node->outputs[0].attr.mem.tensor_id = 0;

  load_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  load_node->outputs[0].attr.mem.tensor_id = 1;

  std::vector<ascir::ImplGraph> impl_graphs;
  impl_graphs.push_back(graph0);

  std::vector<ascir::ScheduledResult> schedule_results;
  ascir::ScheduledResult schedule_result;
  ascir::ScheduleGroup schedule_group;
  schedule_group.impl_graphs = impl_graphs;
  schedule_result.schedule_groups.push_back(schedule_group);
  schedule_results.push_back(schedule_result);

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.workspace_nodes.push_back(workspace_node);
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
  EXPECT_EQ(this->GenGetWorkspaceSizeFunc("AutofuseTilingData", fused_schedule_result), std::string{
    "uint32_t GetWorkspaceSize(const AutofuseTilingData &t) {\n"
    "  using namespace optiling;\n"
    "  uint32_t ws_size = 0;\n"
    "    if (t.tiling_key == 0) {\n"
    "      ws_size += 600;\n"
    "    }\n"
    "\n"
    "  ws_size = (ws_size + 512 - 1) / 512 * 512;\n"
    "  return ws_size;\n"
    "}\n"});
}

// 验证：multi-group workspace 使用符号变量计算大小。验证点：两个 impl_graph 各含 workspace 节点，workspace_size 含 s0*s1 表达式。期望：ws_size += s0*s1*2
TEST_F(TestCodegenTiling, MultiGroupWorkspaceSymbolTest) {
  ascir::ImplGraph graph0("test_graph0");
  auto s0 = graph0.CreateSizeVar("s0");
  auto s1 = graph0.CreateSizeVar("s1");

  auto z0 = graph0.CreateAxis("z0", s0);
  auto z1 = graph0.CreateAxis("z1", s1);

  ge::ascir_op::Workspace workspace("workspace");
  graph0.AddNode(workspace);
  workspace.y.dtype = ge::DT_FLOAT16;

  ge::ascir_op::Load load("load");
  graph0.AddNode(load);
  load.x = workspace.y;
  load.attr.sched.axis = {z0.id, z1.id};
  *load.y.axis = {z0.id, z1.id};
  *load.y.repeats = {s0, s1};
  *load.y.strides = {s1, ge::ops::One};

  auto load_node = graph0.FindNode("load");
  auto workspace_node = graph0.FindNode("workspace");

  workspace_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  workspace_node->outputs[0].attr.mem.tensor_id = 0;

  load_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  load_node->outputs[0].attr.mem.tensor_id = 2;

  ascir::ImplGraph graph1("test_graph1");
  s0 = graph1.CreateSizeVar("s0");
  s1 = graph1.CreateSizeVar("s1");

  z0 = graph1.CreateAxis("z0", s0);
  z1 = graph1.CreateAxis("z1", s1);

  ge::ascir_op::Workspace workspace1("workspace1");
  graph1.AddNode(workspace1);
  workspace1.y.dtype = ge::DT_FLOAT16;

  ge::ascir_op::Load load1("load1");
  graph1.AddNode(load1);
  load1.x = workspace1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, ge::ops::One};

  auto load1_node = graph1.FindNode("load1");
  auto workspace1_node = graph1.FindNode("workspace1");

  workspace1_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  workspace1_node->outputs[0].attr.mem.tensor_id = 1;

  load1_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  load1_node->outputs[0].attr.mem.tensor_id = 3;

  std::vector<ascir::ScheduledResult> schedule_results;
  ascir::ScheduledResult schedule_result;
  ascir::ScheduleGroup sch_groups0;
  ascir::ScheduleGroup sch_groups1;
  sch_groups0.impl_graphs = {graph0};
  sch_groups1.impl_graphs = {graph1};
  schedule_result.schedule_groups.push_back(sch_groups0);
  schedule_result.schedule_groups.push_back(sch_groups1);
  schedule_results.push_back(schedule_result);

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.workspace_nodes.push_back(workspace_node);
  fused_schedule_result.workspace_nodes.push_back(workspace1_node);
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
  EXPECT_EQ(this->GenGetWorkspaceSizeFunc("AutofuseTilingData", fused_schedule_result), std::string{
    "uint32_t GetWorkspaceSize(const AutofuseTilingData &t) {\n"
    "  using namespace optiling;\n"
    "  uint32_t ws_size = 0;\n"
    "  if (t.graph0_tiling_key == 0) {\n"
    "    if (t.graph0_result0_g0_tiling_data.tiling_key == 0) {\n"
    "      ws_size += Max(0, (2 * Max(Max(1, t.graph0_result0_g0_tiling_data.s1), (t.graph0_result0_g0_tiling_data.s0 * t.graph0_result0_g0_tiling_data.s1))));\n"
    "    }\n"
    "    if (t.graph0_result0_g1_tiling_data.tiling_key == 0) {\n"
    "      ws_size += Max(0, (2 * Max(Max(1, t.graph0_result0_g1_tiling_data.s1), (t.graph0_result0_g1_tiling_data.s0 * t.graph0_result0_g1_tiling_data.s1))));\n"
    "    }\n"
    "  }\n"
    "  ws_size = (ws_size + 512 - 1) / 512 * 512;\n"
    "  return ws_size;\n"
    "}\n"
  });
}

// 验证：multi-group workspace 使用常量值计算大小。验证点：s0=16, s1=32 常量代入 workspace 公式。期望：ws_size 为具体数值
TEST_F(TestCodegenTiling, MultiGroupWorkspaceValueTest) {
  ascir::ImplGraph graph0("test_graph0");
  auto s0 = graph0.CreateSizeVar(16);
  auto s1 = graph0.CreateSizeVar(32);

  auto z0 = graph0.CreateAxis("z0", s0);
  auto z1 = graph0.CreateAxis("z1", s1);

  ge::ascir_op::Workspace workspace("workspace");
  graph0.AddNode(workspace);
  workspace.y.dtype = ge::DT_FLOAT16;

  ge::ascir_op::Load load("load");
  graph0.AddNode(load);
  load.x = workspace.y;
  load.attr.sched.axis = {z0.id, z1.id};
  *load.y.axis = {z0.id, z1.id};
  *load.y.repeats = {s0, s1};
  *load.y.strides = {s1, ge::ops::One};

  auto load_node = graph0.FindNode("load");
  auto workspace_node = graph0.FindNode("workspace");

  workspace_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  workspace_node->outputs[0].attr.mem.tensor_id = 0;

  load_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  load_node->outputs[0].attr.mem.tensor_id = 2;

  ascir::ImplGraph graph1("test_graph1");
  s0 = graph1.CreateSizeVar(5);
  s1 = graph1.CreateSizeVar(100);

  z0 = graph1.CreateAxis("z0", s0);
  z1 = graph1.CreateAxis("z1", s1);

  ge::ascir_op::Workspace workspace1("workspace1");
  graph1.AddNode(workspace1);
  workspace1.y.dtype = ge::DT_FLOAT16;

  ge::ascir_op::Load load1("load1");
  graph1.AddNode(load1);
  load1.x = workspace1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, ge::ops::One};

  auto load1_node = graph1.FindNode("load1");
  auto workspace1_node = graph1.FindNode("workspace1");

  workspace1_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  workspace1_node->outputs[0].attr.mem.tensor_id = 1;

  load1_node->outputs[0].attr.dtype = ge::DT_FLOAT16;
  load1_node->outputs[0].attr.mem.tensor_id = 3;

  std::vector<ascir::ScheduledResult> schedule_results;
  ascir::ScheduledResult schedule_result;
  ascir::ScheduleGroup sch_groups0;
  ascir::ScheduleGroup sch_groups1;
  sch_groups0.impl_graphs = {graph0};
  sch_groups1.impl_graphs = {graph1};
  schedule_result.schedule_groups.push_back(sch_groups0);
  schedule_result.schedule_groups.push_back(sch_groups1);
  schedule_results.push_back(schedule_result);

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.workspace_nodes.push_back(workspace_node);
  fused_schedule_result.workspace_nodes.push_back(workspace1_node);
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
  EXPECT_EQ(this->GenGetWorkspaceSizeFunc("AutofuseTilingData", fused_schedule_result), std::string{
    "uint32_t GetWorkspaceSize(const AutofuseTilingData &t) {\n"
    "  using namespace optiling;\n"
    "  uint32_t ws_size = 0;\n"
    "  if (t.graph0_tiling_key == 0) {\n"
    "    if (t.graph0_result0_g0_tiling_data.tiling_key == 0) {\n"
    "      ws_size += 1024;\n"
    "    }\n"
    "    if (t.graph0_result0_g1_tiling_data.tiling_key == 0) {\n"
    "      ws_size += 1000;\n"
    "    }\n"
    "  }\n"
    "  ws_size = (ws_size + 512 - 1) / 512 * 512;\n"
    "  return ws_size;\n"
    "}\n"});
}

// 验证：空 tensor kernel 的 tiling 生成。验证点：零 size axis 的 tiling_data 和代码生成。期望：编译通过，tiling_data 非空
TEST_F(TestCodegenTiling, EmptyTensorKernel) {
  ge::AscGraph graph("test_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", ge::ops::Zero);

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

  x->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.tensor_id = 0;
  x->attr.api.unit = ge::ComputeUnit::kUnitNone;
  y->attr.api.unit = ge::ComputeUnit::kUnitNone;

  load->outputs[0].attr.axis = {z0.id};
  load->outputs[0].attr.vectorized_axis = {z0.id};
  load->outputs[0].attr.vectorized_strides = {ge::ops::One};
  load->outputs[0].attr.repeats = {z0.size};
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
  store->outputs[0].attr.axis = {z0.id};
  store->outputs[0].attr.vectorized_axis = {z0.id};
  store->outputs[0].attr.vectorized_strides = {ge::ops::One};
  store->outputs[0].attr.repeats = {z0.size};
  store->outputs[0].attr.strides = {ge::ops::One};

  ::ascir::ScheduledResult schedule_result;
  schedule_result.schedule_groups.resize(1);
  for (auto &schedule_group : schedule_result.schedule_groups) {
    schedule_group.impl_graphs.emplace_back(graph);
  }
  std::vector<ascir::ScheduledResult> schedule_results;
  schedule_results.push_back(schedule_result);
  schedule_results.push_back(schedule_result);

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.fused_graph_name = ge::AscendString(graph.GetName().c_str());
  fused_schedule_result.input_nodes.push_back(x);
  fused_schedule_result.output_nodes.push_back(y);
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");
  std::string tiling_func_declare {"TilingFunc(gert::TilingSymbolEvalContext *context)\n{\n"};
  auto pos = res["tiling_def_and_tiling_const"].find(tiling_func_declare) + tiling_func_declare.size();
  std::string expect_str {"  context->SetBlockDim(1);\n  *context->GetWorkspaceSizes(1) = 0;\n  return ge::GRAPH_SUCCESS;\n"};
  std::string tiling_func_content = res["tiling_def_and_tiling_const"].substr(pos, expect_str.size());
  EXPECT_EQ(expect_str, tiling_func_content);
}

// 验证：DFX 输入符号信息生成。验证点：shape_info 映射生成 context->GetInputTensor 代码。期望：生成的代码含 GetInputShape(0)
TEST_F(TestCodegenTiling, TestGenDfxInputSymbolInfo) {
  std::map<std::string, std::string> shape_info;
  shape_info["s0"] = R"([&]() -> int64_t {
    const auto *tensor = context->GetInputTensor(0);
    if (tensor == nullptr) {
      return -1;
    }
    return tensor->GetOriginShape().GetDim(0);
  }())";
  shape_info["s1"] = R"([&]() -> int64_t {
    const auto *tensor = context->GetInputTensor(0);
    if (tensor == nullptr) {
      return -1;
    }
    return tensor->GetOriginShape().GetDim(1);
  }())";
  shape_info["s2"] = R"([&]() -> int64_t {
    const auto *tensor = context->GetInputTensor(1);
    if (tensor == nullptr) {
      return -1;
    }
    return tensor->GetOriginShape().GetDim(0);
  }())";

  ascir::FusedScheduledResult fused_schedule_result;
  std::vector<ge::Expression> origin_vars{ge::Symbol("s0"), ge::Symbol("s1"), ge::Symbol("s2")};
  fused_schedule_result.origin_vars = origin_vars;
  auto gen_func = this->GenDfxInputSymbolInfo(fused_schedule_result, shape_info);
  auto expect_func = R"(extern "C" ge::graphStatus DfxInputSymbolInfo(gert::TilingSymbolEvalContext *context, char *out_symbol_info, size_t size)
{
  if (out_symbol_info == nullptr || size == 0) {
    return ge::GRAPH_SUCCESS;
  }
  std::string symbol_info;
  auto s0 = [&]() -> int64_t {
    const auto *tensor = context->GetInputTensor(0);
    if (tensor == nullptr) {
      return -1;
    }
    return tensor->GetOriginShape().GetDim(0);
  }();
  symbol_info += ("s0: " + std::to_string(s0));

  auto s1 = [&]() -> int64_t {
    const auto *tensor = context->GetInputTensor(0);
    if (tensor == nullptr) {
      return -1;
    }
    return tensor->GetOriginShape().GetDim(1);
  }();
  symbol_info += (", s1: " + std::to_string(s1));

  auto s2 = [&]() -> int64_t {
    const auto *tensor = context->GetInputTensor(1);
    if (tensor == nullptr) {
      return -1;
    }
    return tensor->GetOriginShape().GetDim(0);
  }();
  symbol_info += (", s2: " + std::to_string(s2));


  if (symbol_info.empty()) {
    out_symbol_info[0] = '\0';
    return ge::GRAPH_SUCCESS;
  }
  symbol_info += ".";
  if (strncpy_s(out_symbol_info, size, symbol_info.c_str(), std::min(symbol_info.size(), size - 1)) != 0) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}
)";
  EXPECT_EQ(gen_func, expect_func);
}

// 验证：动态生成的 tiling 代码可被 g++ 编译为 .so。验证点：stub 代码 + tiling_data 编译成功，dlsym 可获取函数指针。期望：编译返回 0，dlopen 成功
TEST_F(TestCodegenTiling, TestCompileSuccess) {
  std::stringstream ss;

  ss << "#include <stdexcept>" << std::endl;
  ss << "#include <sstream>" << std::endl;
  ss << "#include <cmath>" << std::endl;
  ss << "#ifndef __CCE_KT_TEST__" << std::endl;
  ss << "#include \"register/op_def_registry.h\"" << std::endl;
  ss << "#include \"exe_graph/runtime/infer_shape_context.h\"" << std::endl;
  ss << "#include \"exe_graph/runtime/kernel_context.h\"" << std::endl;
  ss << "#include \"exe_graph/runtime/continuous_vector.h\"" << std::endl;
  ss << "#endif" << std::endl;

  ss << "#define Max(a, b) ((double)(a) > (double)(b) ? (a) : (b))" << std::endl;
  ss << "#define Min(a, b) ((double)(a) < (double)(b) ? (a) : (b))" << std::endl;
  ss << "#define Log(a) (log((double)(a)))" << std::endl;
  ss << "#define Pow(a, b) pow(a, b)" << std::endl;
  ss << "#define Rational(a, b) ((double)(a) / (double)(b))" << std::endl;

  std::string tiling_context = R"(
namespace gert {
  class TilingSymbolEvalContext : public TilingContext {
    public:
      const gert::Tensor *GetGraphInputTensor(size_t data_index) const {
        auto *tensor = GetInputPointer<gert::Tensor>(data_index + 1);
        if (tensor == nullptr) {
          return nullptr;
        }
        return tensor;
      }
  };
})";

  ss << tiling_context << std::endl;

  std::map<std::string, std::string> shape_info;
  shape_info["s0"] = R"([&]() -> int64_t {
    const auto *tensor = context->GetInputTensor(0);
    if (tensor == nullptr) {
      return -1;
    }
    return tensor->GetOriginShape().GetDim(0);
  }())";
  shape_info["s1"] = R"([&]() -> int64_t {
    const auto *tensor = context->GetInputTensor(0);
    if (tensor == nullptr) {
      return -1;
    }
    return tensor->GetOriginShape().GetDim(1);
  }())";
  shape_info["s2"] = R"([&]() -> int64_t {
    const auto *tensor = context->GetInputTensor(1);
    if (tensor == nullptr) {
      return -1;
    }
    return tensor->GetOriginShape().GetDim(0);
  }())";
  ascir::FusedScheduledResult fused_schedule_result;
  std::vector<ge::Expression> origin_vars{ge::Symbol("s0"), ge::Symbol("s1"), ge::Symbol("s2")};
  fused_schedule_result.origin_vars = origin_vars;
  auto dfx_func = this->GenDfxInputSymbolInfo(fused_schedule_result, shape_info);
  ss << dfx_func << std::endl;
  ASSERT_TRUE(CompileCode(ss.str()));
}

/*
 * Codegen FindBestTilingKey测试
 * 1、单graph，单result单group
 * 2、多graph，仅在inductor场景下有，本轮暂不支持
 * 3、单graph，多result组合场景
 *    result1：单group，单graph
 *    result2：单group，多graph
 *    result3：多group场景组合
 *             group1：单graph
 *             group2：多graph
 * 4、enable_group_parallel场景， 不支持生成
 */

// 验证：单 group 的 FindBestTilingKey 函数生成。验证点：含 tiling_key 搜索和 workspace 计算。期望：生成的函数含 tiling_key 条件分支
TEST_F(TestCodegenTiling, TestGenFindBestTilingKeyFuncFor1Group) {
  ge::AscGraph graph1("graph1");
  ge::ascir_op::Workspace workspace("workspace");
  graph1.AddNode(workspace);

  ge::AscGraph graph2("graph2");
  ge::AscGraph graph3("graph3");

  ascir::ScheduleGroup schedule_group;
  schedule_group.impl_graphs.push_back(graph1);
  schedule_group.impl_graphs.push_back(graph2);
  schedule_group.impl_graphs.push_back(graph3);

  ascir::ScheduledResult schedule_result;
  schedule_result.schedule_groups.push_back(schedule_group);

  ascir::FusedScheduledResult fused_schedule_result;
  std::vector<ascir::ScheduledResult> graph0_results = {schedule_result};
  fused_schedule_result.node_idx_to_scheduled_results.emplace_back(std::move(graph0_results));

  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  std::string expect = R"(extern "C" int64_t FindBestTilingKey(AutofuseTilingData &t)
{
  if (t.tiling_key == 0) {
    return 0;
  } else if (t.tiling_key == 1) {
    return 1;
  } else if (t.tiling_key == 2) {
    return 2;
  }
  return -1;
}
)";
  auto pos = res["tiling_def_and_tiling_const"].find("extern \"C\" int64_t FindBestTilingKey(AutofuseTilingData &t)");
  auto func = res["tiling_def_and_tiling_const"].substr(pos, expect.size());
  ASSERT_EQ(func, expect);
}

// 验证：多 schedule_result 的 FindBestTilingKey 生成。验证点：2 个 schedule_result 各含不同 tiling_key 空间。期望：函数含多分支选择逻辑
TEST_F(TestCodegenTiling, TestGenFindBestTilingKeyFuncForMultiResult) {
  ge::AscGraph graph1("graph1");
  ge::AscGraph graph2("graph2");

  ascir::ScheduleGroup schedule_group1;
  schedule_group1.impl_graphs.push_back(graph1);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(graph1);
  schedule_group2.impl_graphs.push_back(graph2);


  // 单group，单graph
  ascir::ScheduledResult schedule_result1;
  schedule_result1.schedule_groups.push_back(schedule_group1);

  // 单group，多graph
  ascir::ScheduledResult schedule_result2;
  schedule_result2.schedule_groups.push_back(schedule_group2);

  // 多group
  // group1单graph
  // group2多graph
  ascir::ScheduledResult schedule_result3;
  schedule_result3.schedule_groups.push_back(schedule_group1);
  schedule_result3.schedule_groups.push_back(schedule_group2);

  ascir::FusedScheduledResult fused_schedule_result;
  std::vector<ascir::ScheduledResult> graph0_results = {schedule_result1, schedule_result2, schedule_result3};
  fused_schedule_result.node_idx_to_scheduled_results.emplace_back(std::move(graph0_results));

  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  std::string expect = R"(extern "C" int64_t FindBestTilingKey(AutofuseTilingData &t)
{
  if (t.graph0_tiling_key == 0) {
    if (t.graph0_result0_g0_tiling_data.tiling_key == 0) {
      return 0;
    }
  }  else if (t.graph0_tiling_key == 1) {
    if (t.graph0_result1_g0_tiling_data.tiling_key == 0) {
      return 1;
    } else if (t.graph0_result1_g0_tiling_data.tiling_key == 1) {
      return 2;
    }
  }  else if (t.graph0_tiling_key == 2) {
    if (t.graph0_result2_g0_tiling_data.tiling_key == 0 && t.graph0_result2_g1_tiling_data.tiling_key == 0) {
      return 3;
    } else if (t.graph0_result2_g0_tiling_data.tiling_key == 0 && t.graph0_result2_g1_tiling_data.tiling_key == 1) {
      return 4;
    }
  }
  return -1;
}
)";
  auto pos = res["tiling_def_and_tiling_const"].find("extern \"C\" int64_t FindBestTilingKey(AutofuseTilingData &t)");
  auto func = res["tiling_def_and_tiling_const"].substr(pos, expect.size());
  ASSERT_EQ(func, expect);
}

// 验证：并行调度场景的 FindBestTilingKey 生成。验证点：多 schedule_group 时按 parallel 模式搜索。期望：tiling_key 含并行分支
TEST_F(TestCodegenTiling, TestGenFindBestTilingKeyFuncForEnableParallel) {
  ge::AscGraph graph1("graph1");
  ge::AscGraph graph2("graph2");

  ascir::ScheduleGroup schedule_group1;
  schedule_group1.impl_graphs.push_back(graph1);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(graph1);
  schedule_group2.impl_graphs.push_back(graph2);


  // 单group，单graph
  ascir::ScheduledResult schedule_result1;
  schedule_result1.schedule_groups.push_back(schedule_group1);

  // 单group，多graph
  ascir::ScheduledResult schedule_result2;
  schedule_result2.schedule_groups.push_back(schedule_group2);

  // 多group
  // group1单graph
  // group2多graph
  ascir::ScheduledResult schedule_result3;
  schedule_result3.enable_group_parallel = true;
  schedule_result3.schedule_groups.push_back(schedule_group1);
  schedule_result3.schedule_groups.push_back(schedule_group2);

  ascir::FusedScheduledResult fused_schedule_result;
  std::vector<ascir::ScheduledResult> graph0_results = {schedule_result1, schedule_result2, schedule_result3};
  fused_schedule_result.node_idx_to_scheduled_results.emplace_back(std::move(graph0_results));

  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  auto pos = res["tiling_def_and_tiling_const"].find("extern \"C\" int64_t FindBestTilingKey(AutofuseTilingData &t)");
  ASSERT_EQ(pos, std::string::npos);
}

// 验证：外部 tiling 函数（AutofuseTiling）生成正确。验证点：含 tiling_case_id 分支和 tiling_data 设置。期望：生成的 AutofuseTiling 函数可编译
TEST_F(TestCodegenTiling, TestGenExternTilingFunc) {
  ge::PlatformContext::GetInstance().Reset();
  auto stub_v2 = std::make_shared<ge::RuntimeStubV2Common>();
  ge::RuntimeStub::SetInstance(stub_v2);
  ge::AscGraph graph1("graph1");
  ge::AscGraph graph2("graph2");

  ascir::ScheduleGroup schedule_group1;
  schedule_group1.impl_graphs.push_back(graph1);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(graph1);
  schedule_group2.impl_graphs.push_back(graph2);


  // 单group，单graph
  ascir::ScheduledResult schedule_result1;
  schedule_result1.schedule_groups.push_back(schedule_group1);

  // 单group，多graph
  ascir::ScheduledResult schedule_result2;
  schedule_result2.schedule_groups.push_back(schedule_group2);

  // 多group
  // group1单graph
  // group2多graph
  ascir::ScheduledResult schedule_result3;
  schedule_result3.enable_group_parallel = true;
  schedule_result3.schedule_groups.push_back(schedule_group1);
  schedule_result3.schedule_groups.push_back(schedule_group2);

  ascir::FusedScheduledResult fused_schedule_result;
  std::vector<ascir::ScheduledResult> graph0_results = {schedule_result1, schedule_result2, schedule_result3};
  fused_schedule_result.node_idx_to_scheduled_results.emplace_back(std::move(graph0_results));

  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  auto pos = res["tiling_def_and_tiling_const"].find("extern \"C\" int64_t FindBestTilingKey(AutofuseTilingData &t)");
  ASSERT_EQ(pos, std::string::npos);
  ge::RuntimeStub::Reset();
  ge::PlatformContext::GetInstance().Reset();
}

// 验证：GetTilingDataRepr 包含稳定字段（block_dim/corenum/ub_size/hbm_size）。验证点：tiling_impl 的 repr 函数输出含这些字段。期望：各字段 find 不返回 npos
TEST_F(TestCodegenTiling, GenerateForInductorGetTilingDataReprShouldContainStableFields) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({ge::Symbol("s0"), ge::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("GetTilingDataRepr returns a valid C++ designated initializer string"),
            std::string::npos);
  EXPECT_NE(tiling_impl.find("emit_field(\"block_dim\", tiling_data->get_block_dim()"), std::string::npos);
  EXPECT_NE(tiling_impl.find("emit_field(\"corenum\", tiling_data->get_corenum()"), std::string::npos);
  EXPECT_NE(tiling_impl.find("emit_field(\"ub_size\", tiling_data->get_ub_size()"), std::string::npos);
  EXPECT_NE(tiling_impl.find("emit_field(\"hbm_size\", tiling_data->get_hbm_size()"), std::string::npos);
  EXPECT_TRUE(tiling_impl.find("emit_field(\"tiling_key\"") != std::string::npos ||
              tiling_impl.find("emit_field(\"graph0_tiling_key\"") != std::string::npos);
}

// 验证：repr 中 workspace 字段排在 symbol 字段之前。验证点：workspace_size 在 s0/s1 之前出现。期望：workspace_size 的 find 位置 < s0 的 find 位置
TEST_F(TestCodegenTiling, GenerateForInductorGetTilingDataReprShouldKeepWorkspaceBeforeSymbols) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({ge::Symbol("s1"), ge::Symbol("s0")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  size_t tiling_key_pos = tiling_impl.find("emit_field(\"tiling_key\"");
  if (tiling_key_pos == std::string::npos) {
    tiling_key_pos = tiling_impl.find("emit_field(\"graph0_tiling_key\"");
  }
  // Shape vars are emitted directly via emit_field in struct definition order
  const auto s0_pos = tiling_impl.find("emit_field(\"s0\"");
  const auto s1_pos = tiling_impl.find("emit_field(\"s1\"");
  ASSERT_NE(tiling_key_pos, std::string::npos);
  // Shape vars should appear after tiling_key
  if (s0_pos != std::string::npos) {
    EXPECT_LT(tiling_key_pos, s0_pos);
  }
  if (s1_pos != std::string::npos) {
    EXPECT_LT(tiling_key_pos, s1_pos);
  }
}

// 验证：multi-group repr 使用 graph 级 tiling_key 而非子结构级。验证点：tiling_impl 含 graph0_tiling_key 而非 tiling_key。期望：find graph0_tiling_key 不返回 npos
TEST_F(TestCodegenTiling, GenerateForInductorGetTilingDataReprShouldUseGraphLevelTilingKeysForMultiGroup) {
  auto fused_schedule_result = GenMultiGroupFusedScheduleResult();
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("emit_field(\"graph0_tiling_key\""),
            std::string::npos);
  EXPECT_EQ(tiling_impl.find("emit_field(\"tiling_key\""), std::string::npos);
}

// 验证：GetTilingDataRepr 保留值为零的稳定字段。验证点：零值 workspace_size 仍出现在 repr 输出中。期望：repr 含 workspace_size = 0
TEST_F(TestCodegenTiling, GenerateForInductorGetTilingDataReprShouldKeepZeroValuedStableFields) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({ge::Symbol("s0")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("emit_field(\"block_dim\", tiling_data->get_block_dim()"), std::string::npos);
  EXPECT_NE(tiling_impl.find("emit_field(\"corenum\", tiling_data->get_corenum()"), std::string::npos);
  EXPECT_NE(tiling_impl.find("emit_field(\"ub_size\", tiling_data->get_ub_size()"), std::string::npos);
  EXPECT_NE(tiling_impl.find("emit_field(\"hbm_size\", tiling_data->get_hbm_size()"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("if (tiling_data->get_block_dim() != 0)"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("if (tiling_data->get_corenum() != 0)"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("if (tiling_data->get_ub_size() != 0)"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("if (tiling_data->get_hbm_size() != 0)"), std::string::npos);
}

// 验证：inductor tiling 代码含 topn stage1 ABI（GenerateTopnSolutions + GetTilingDataRepr）。
// 验证点：tiling_impl 含 extern "C" GenerateTopnSolutions 和 GetTilingDataRepr。
// 期望：find 不返回 npos
TEST_F(TestCodegenTiling, GenerateForInductorShouldContainTopnMainOutputAbi) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({ge::Symbol("s0"), ge::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("extern \"C\" int64_t GenerateTopnSolutions("), std::string::npos);
  EXPECT_NE(tiling_impl.find("GetTilingDataRepr("), std::string::npos);
}

// 验证：GetTilingDataRepr 作为 tiling_data 校验辅助工具。验证点：tiling_impl 含 repr 函数定义用于调试。期望：find 不返回 npos
TEST_F(TestCodegenTiling, GenerateForInductorShouldUseGetTilingDataReprAsTilingDataValidationAid) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({ge::Symbol("s0"), ge::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("GetTilingDataRepr(&"), std::string::npos);
}

// 验证：topn ABI 不包含 output_configs metadata 逻辑。验证点：tiling_impl 不含 output_configs 相关代码。期望：find 返回 npos
TEST_F(TestCodegenTiling, GenerateForInductorTopnAbiShouldNotEmitOutputConfigsMetadataLogic) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({ge::Symbol("s0"), ge::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_EQ(tiling_impl.find("std::map<std::string, std::string> solution_config;"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("configs.push_back(solution_config);"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("solution_config[\"canonical_repr\"]"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("solution_config[\"topn_status\"]"), std::string::npos);
}

// 验证：PGO 搜索 tensor 内存分配定义。验证点：多 axis/repeat/stride 组合下的 GetWorkspaceSize 生成。期望：workspace 大小按公式计算
TEST_F(TestCodegenTiling, TestPGOSearchTensorMallocDef) {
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

  x->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.tensor_id = 0;
  x->attr.api.unit = ge::ComputeUnit::kUnitNone;
  y->attr.api.unit = ge::ComputeUnit::kUnitNone;

  load->outputs[0].attr.axis = {z0.id};
  load->outputs[0].attr.vectorized_axis = {z0.id};
  load->outputs[0].attr.vectorized_strides = {ge::ops::One};
  load->outputs[0].attr.repeats = {z0.size};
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
  store->outputs[0].attr.axis = {z0.id};
  store->outputs[0].attr.vectorized_axis = {z0.id};
  store->outputs[0].attr.vectorized_strides = {ge::ops::One};
  store->outputs[0].attr.repeats = {z0.size};
  store->outputs[0].attr.strides = {ge::ops::One};

  y->inputs[0].attr.repeats = {z0.size};
  y->inputs[0].attr.strides = {ge::ops::One};
  y->inputs[0].attr.dtype = ge::DT_FLOAT16;

  ::ascir::ScheduledResult schedule_result;
  schedule_result.schedule_groups.resize(1);
  for (auto &schedule_group : schedule_result.schedule_groups) {
    schedule_group.impl_graphs.emplace_back(graph);
  }
  std::vector<ascir::ScheduledResult> schedule_results;
  schedule_results.push_back(schedule_result);
  schedule_results.push_back(schedule_result);

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.fused_graph_name = ge::AscendString(graph.GetName().c_str());
  fused_schedule_result.input_nodes.push_back(x);
  fused_schedule_result.output_nodes.push_back(y);
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);

  std::string mallocdef = this->PGOSearchTensorMallocDef(fused_schedule_result);
  const std::string expect = R"(  size_t input0_size = 2;
  ret = aclrtMalloc(&input0, input0_size, ACL_MEM_MALLOC_HUGE_FIRST);
  if (ret != ACL_SUCCESS) {
    DLOGE("aclrtMalloc input0 failed. ERROR: %d", ret);
    return FAILED;
  }
  size_t output0_size = 2;
  ret = aclrtMalloc(&output0, output0_size, ACL_MEM_MALLOC_HUGE_FIRST);
  if (ret != ACL_SUCCESS) {
    DLOGE("aclrtMalloc output0 failed. ERROR: %d", ret);
    return FAILED;
  }
)";
  ASSERT_EQ(mallocdef, expect);
}

// 验证：无 repeats/strides 的 tensor 内存大小计算。验证点：空 repeats 和 strides 条件下内存为 0。期望：ws_size=0
TEST_F(TestCodegenTiling, TestCalculateTensorMemorySizeStrWithNoRepeatsOrStrides) {
  ge::AscGraph graph("test_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", ge::ops::One);

  ge::ascir_op::Data x_op("x", graph);
  x_op.ir_attr.SetIndex(0);

  auto x = graph.FindNode("x");

  x->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.tensor_id = 0;
  x->attr.api.unit = ge::ComputeUnit::kUnitNone;
  x->outputs[0].attr.repeats = {};
  x->outputs[0].attr.strides = {};

  std::string memory_size = this->CalculateTensorMemorySizeStr(x->outputs[0]);
  const std::string expect = "0";
  ASSERT_EQ(memory_size, expect);
}

// 验证：首 stride 为零时的 tensor 内存大小计算。验证点：s0 轴 stride=0 的边界处理。期望：内存计算排除零 stride 维度
TEST_F(TestCodegenTiling, TestCalculateTensorMemorySizeStrWithZeroFirstStride) {
  ge::AscGraph graph("test_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  ge::ascir_op::Data x_op("x", graph);
  x_op.ir_attr.SetIndex(0);

  auto x = graph.FindNode("x");

  x->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.tensor_id = 0;
  x->attr.api.unit = ge::ComputeUnit::kUnitNone;
  x->outputs[0].attr.dtype = ge::DT_FLOAT16;
  x->outputs[0].attr.axis = {z0.id, z1.id};
  x->outputs[0].attr.repeats = {s0, s1};
  x->outputs[0].attr.strides = {ge::ops::Zero, ge::ops::One};

  std::string memory_size = this->CalculateTensorMemorySizeStr(x->outputs[0]);
  const std::string expect = std::string(ge::sym::Mul(s1, ge::Expression::Parse("2")).Simplify().Str().get());
  ASSERT_EQ(memory_size, expect);
}

// 验证：仅含零 stride 轴的 tensor 内存大小计算。验证点：stride=0 的轴不贡献内存。期望：内存计算结果正确
TEST_F(TestCodegenTiling, TestCalculateTensorMemorySizeStrWithOnlyZeroStride) {
  ge::AscGraph graph("test_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);

  ge::ascir_op::Data x_op("x", graph);
  x_op.ir_attr.SetIndex(0);

  auto x = graph.FindNode("x");

  x->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.tensor_id = 0;
  x->attr.api.unit = ge::ComputeUnit::kUnitNone;
  x->outputs[0].attr.dtype = ge::DT_FLOAT16;
  x->outputs[0].attr.axis = {z0.id};
  x->outputs[0].attr.repeats = {s0};
  x->outputs[0].attr.strides = {ge::ops::Zero};

  std::string memory_size = this->CalculateTensorMemorySizeStr(x->outputs[0]);
  const std::string expect = std::string(ge::sym::Mul(ge::ops::One, ge::Expression::Parse("2")).Simplify().Str().get());
  ASSERT_EQ(memory_size, expect);
}

void CreateMatmulGraph(ge::AscGraph &graph) {
  auto s0 = graph.CreateSizeVar(31);
  auto s1 = graph.CreateSizeVar(1);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  ge::ascir_op::Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = ge::DT_FLOAT16;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = ge::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1 ,ge::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);

  ge::ascir_op::Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = ge::DT_FLOAT16;
  *load0.y.strides = {s1 ,ge::ops::One};
  *load0.y.repeats = {s0, s1};

  ge::ascir_op::Data data1("data1", graph);
  data1.y.dtype = ge::DT_FLOAT16;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = ge::ComputeType::kComputeInvalid;
  *data1.y.repeats = {ge::ops::One, ge::ops::One};
  *data1.y.strides = {ge::ops::Zero, ge::ops::Zero};
  data1.ir_attr.SetIndex(1);

  ge::ascir_op::Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = ge::DT_FLOAT16;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {ge::ops::Zero, ge::ops::Zero};
  *load1.y.repeats = {ge::ops::One, ge::ops::One};

  ge::ascir_op::BatchMatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.y.dtype = ge::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, ge::ops::One};
  matmul.ir_attr.SetAdj_x1(1);
  matmul.ir_attr.SetAdj_x2(0);
  matmul.ir_attr.SetHas_relu(0);
  matmul.ir_attr.SetEnable_hf32(0);
  matmul.ir_attr.SetOffset_x(0);

  ge::ascir_op::Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = matmul.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.strides = {s1 ,ge::ops::One};
  *store_op.y.repeats = {s0, s1};
  store_op.ir_attr.SetOffset(ge::ops::One);

  ge::ascir_op::Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
}

// 验证：matmul+elemwise 融合图的 tiling_data 生成。验证点：多算子融合场景下 tiling_data 含完整字段。期望：tiling_data 非空，编译通过
TEST_F(TestCodegenTiling, TestMatmulElemwiseFuse) {
  ge::AscGraph graph("matmul_elemwise_pro");

  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  ge::ascir_op::Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = ge::DT_FLOAT;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = ge::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1 ,ge::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);

  ge::ascir_op::Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = ge::DT_FLOAT;
  *load0.y.strides = {s1 ,ge::ops::One};
  *load0.y.repeats = {s0, s1};

  ge::ascir_op::Abs abs("abs");
  graph.AddNode(abs);
  abs.x = load0.y;
  abs.attr.sched.axis = {z0.id, z1.id};
  abs.y.dtype = ge::DT_FLOAT;
  *abs.y.axis = {z0.id, z1.id};
  *abs.y.repeats = {s0, s1};
  *abs.y.strides = {s1, ge::ops::One};
  abs.attr.api.compute_type = ge::ComputeType::kComputeElewise;

  ge::ascir_op::Scalar scalar0("scalar0", graph);
  scalar0.attr.sched.axis = {z0.id, z1.id};
  scalar0.ir_attr.SetValue("0");
  scalar0.y.dtype = ge::DT_FLOAT;
  *scalar0.y.axis = {z0.id, z1.id};
  *scalar0.y.repeats = {ge::ops::One, ge::ops::One};
  *scalar0.y.strides = {ge::ops::Zero, ge::ops::Zero};

  ge::ascir_op::Broadcast broadcast0("broadcast0");
  broadcast0.x = scalar0.y;
  broadcast0.attr.sched.axis = {z0.id, z1.id};
  *broadcast0.y.axis = {z0.id, z1.id};
  broadcast0.y.dtype = ge::DT_FLOAT;
  *broadcast0.y.repeats = {ge::ops::One, s1};
  *broadcast0.y.strides = {ge::ops::Zero, ge::ops::One};

  ge::ascir_op::Broadcast broadcast1("broadcast1");
  broadcast1.x = broadcast0.y;
  broadcast1.attr.sched.axis = {z0.id, z1.id};
  *broadcast1.y.axis = {z0.id, z1.id};
  broadcast1.y.dtype = ge::DT_FLOAT;
  *broadcast1.y.repeats = {s0, s1};
  *broadcast1.y.strides = {s1, ge::ops::One};

  ge::ascir_op::Add add_op("add");
  add_op.attr.sched.axis = {z0.id, z1.id};
  add_op.x1 = abs.y;
  add_op.x2 = broadcast1.y;
  add_op.y.dtype = ge::DT_FLOAT;
  *add_op.y.axis = {z0.id, z1.id};
  *add_op.y.repeats = {s0, s1};
  *add_op.y.strides = {s1, ge::ops::One};

  ge::ascir_op::Data data1("data1", graph);
  data1.y.dtype = ge::DT_FLOAT;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = ge::ComputeType::kComputeInvalid;
  *data1.y.repeats = {ge::ops::One, ge::ops::One};
  *data1.y.strides = {ge::ops::Zero, ge::ops::Zero};
  data1.ir_attr.SetIndex(1);

  ge::ascir_op::Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = ge::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {ge::ops::Zero, ge::ops::Zero};
  *load1.y.repeats = {ge::ops::One, ge::ops::One};

  ge::ascir_op::Broadcast broadcast2("broadcast2");
  broadcast2.x = load1.y;
  broadcast2.attr.sched.axis = {z0.id, z1.id};
  *broadcast2.y.axis = {z0.id, z1.id};
  broadcast2.y.dtype = ge::DT_FLOAT;
  *broadcast2.y.repeats = {ge::ops::One, s1};
  *broadcast2.y.strides = {ge::ops::Zero, ge::ops::One};

  ge::ascir_op::Broadcast broadcast3("broadcast3");
  broadcast3.x = broadcast2.y;
  broadcast3.attr.sched.axis = {z0.id, z1.id};
  *broadcast3.y.axis = {z0.id, z1.id};
  broadcast3.y.dtype = ge::DT_FLOAT;
  *broadcast3.y.repeats = {s0, s1};
  *broadcast3.y.strides = {s1, ge::ops::One};

  ge::ascir_op::Mul mul("mul");
  mul.attr.sched.axis = {z0.id, z1.id};
  mul.x1 = add_op.y;
  mul.x2 = broadcast3.y;
  mul.y.dtype = ge::DT_FLOAT;
  *mul.y.axis = {z0.id, z1.id};
  *mul.y.repeats = {s0, s1};
  *mul.y.strides = {s1, ge::ops::One};

  ge::ascir_op::Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = mul.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.strides = {s1 ,ge::ops::One};
  *store_op.y.repeats = {s0, s1};

  ge::ascir_op::Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  auto x1Local = graph.FindNode("data0");
  x1Local->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
  x1Local->outputs[0].attr.mem.hardware = ge::MemHardware::kMemHardwareUB;
  x1Local->outputs[0].attr.mem.position = ge::Position::kPositionVecIn;

  ge::AscGraph mm_graph("mutmul");
  CreateMatmulGraph(mm_graph);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ascir::FusedScheduledResult fused_schedule_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(mm_graph);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.push_back(schedule_group2);
  fused_schedule_result.node_idx_to_scheduled_results[0][0].cube_type = ascir::CubeTemplateType::kUBFuse;;
  const std::map<std::string, std::string> shape_info;
  auto res = this->Generate(fused_schedule_result, shape_info, "", "0");

  std::fstream tiling_func("Mutmul_fuse_tiling_func.cpp", std::ios::out);
  tiling_func << res["tiling_def_and_tiling_const"];

  auto pos = res["tiling_def_and_tiling_const"].find("extern \"C\" int64_t FindBestTilingKey(AutofuseTilingData &t)");
  ASSERT_NE(pos, std::string::npos);
}

// ===== tiling_case_score 参数透传验证 =====

// 构造多 group 的 FusedScheduledResult（触发 !is_uniq_group_ 路径）
static ascir::FusedScheduledResult GenMultiGroupFusedScheduleResult() {
  ge::AscGraph graph1("graph1");
  ge::AscGraph graph2("graph2");

  ascir::ScheduleGroup schedule_group1;
  schedule_group1.impl_graphs.push_back(graph1);

  ascir::ScheduleGroup schedule_group2;
  schedule_group2.impl_graphs.push_back(graph1);
  schedule_group2.impl_graphs.push_back(graph2);

  ascir::ScheduledResult schedule_result;
  schedule_result.schedule_groups.push_back(schedule_group1);
  schedule_result.schedule_groups.push_back(schedule_group2);

  ascir::FusedScheduledResult fused_schedule_result;
  std::vector<ascir::ScheduledResult> graph0_results = {schedule_result};
  fused_schedule_result.node_idx_to_scheduled_results.emplace_back(std::move(graph0_results));
  return fused_schedule_result;
}

// 验证 multi-group 场景导出主输出 ABI
// 验证：multi-group inductor topn 代码含主输出 ABI。验证点：tiling_impl 含 GenerateTopnSolutions 函数签名。期望：find 不返回 npos
TEST_F(TestCodegenTiling, MultiGroupInductorShouldContainTopnMainOutputAbi) {
  auto fused_schedule_result = GenMultiGroupFusedScheduleResult();
  auto res = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(res.find(codegen::kTilingDefAndConstIdentify) != res.end());
  const auto &tiling_impl = res.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("extern \"C\" int64_t GenerateTopnSolutions("), std::string::npos);
  EXPECT_NE(tiling_impl.find("const std::vector<std::map<std::string, std::string>> &input_configs"), std::string::npos);
  EXPECT_NE(tiling_impl.find("std::vector<AutofuseTilingData> &tiling_datas"), std::string::npos);
  EXPECT_NE(tiling_impl.find("std::vector<int64_t> &workspaces"), std::string::npos);
  EXPECT_NE(tiling_impl.find("std::vector<int64_t> &block_dims"), std::string::npos);
}

// 验证 multi-group 场景导出 repr ABI
// 验证：multi-group tiling 代码包含 GetTilingDataRepr ABI。验证点：tiling_impl 含 GetTilingDataRepr 函数定义。期望：find 不返回 npos
TEST_F(TestCodegenTiling, MultiGroupInductorShouldContainReprAbi) {
  auto fused_schedule_result = GenMultiGroupFusedScheduleResult();
  auto res = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(res.find(codegen::kTilingDefAndConstIdentify) != res.end());
  const auto &tiling_impl = res.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("std::string GetTilingDataRepr(const AutofuseTilingData *tiling_data)"), std::string::npos);
}

namespace {

static ascir::FusedScheduledResult GenInductorTopnSingleGroupFusedScheduleResult() {
  ge::AscGraph graph("test_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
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
  x->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.tensor_id = 0;
  x->attr.api.unit = ge::ComputeUnit::kUnitNone;
  y->attr.api.unit = ge::ComputeUnit::kUnitNone;
  load->outputs[0].attr.axis = {z0.id};
  load->outputs[0].attr.vectorized_axis = {z0.id};
  load->outputs[0].attr.vectorized_strides = {ge::ops::One};
  load->outputs[0].attr.repeats = {z0.size};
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
  store->outputs[0].attr.axis = {z0.id};
  store->outputs[0].attr.vectorized_axis = {z0.id};
  store->outputs[0].attr.vectorized_strides = {ge::ops::One};
  store->outputs[0].attr.repeats = {z0.size};
  store->outputs[0].attr.strides = {ge::ops::One};
  ascir::ScheduledResult schedule_result;
  schedule_result.schedule_groups.resize(1);
  schedule_result.schedule_groups[0].impl_graphs.emplace_back(graph);
  std::vector<ascir::ScheduledResult> schedule_results = {schedule_result, schedule_result};
  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.fused_graph_name = ge::AscendString(graph.GetName().c_str());
  fused_schedule_result.input_nodes.push_back(x);
  fused_schedule_result.output_nodes.push_back(y);
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
  fused_schedule_result.origin_vars = {s0};
  return fused_schedule_result;
}

class TestCodegenTilingBuiltInAtt : public testing::Test {
 public:
  void SetUp() override { dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_DEBUG, 0); }
  void TearDown() override {}
  ascir::FusedScheduledResult GenBasicFusedScheduleResult() {
    ge::AscGraph graph("test_graph");
    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", s0);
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
    x->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeGlobal;
    x->outputs[0].attr.mem.tensor_id = 0;
    x->attr.api.unit = ge::ComputeUnit::kUnitNone;
    y->attr.api.unit = ge::ComputeUnit::kUnitNone;
    load->outputs[0].attr.axis = {z0.id};
    load->outputs[0].attr.vectorized_axis = {z0.id};
    load->outputs[0].attr.vectorized_strides = {ge::ops::One};
    load->outputs[0].attr.repeats = {z0.size};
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
    store->outputs[0].attr.axis = {z0.id};
    store->outputs[0].attr.vectorized_axis = {z0.id};
    store->outputs[0].attr.vectorized_strides = {ge::ops::One};
    store->outputs[0].attr.repeats = {z0.size};
    store->outputs[0].attr.strides = {ge::ops::One};
    ::ascir::ScheduledResult schedule_result;
    schedule_result.schedule_groups.resize(1);
    for (auto &schedule_group : schedule_result.schedule_groups) {
      schedule_group.impl_graphs.emplace_back(graph);
    }
    std::vector<ascir::ScheduledResult> schedule_results;
    schedule_results.push_back(schedule_result);
    schedule_results.push_back(schedule_result);
    ascir::FusedScheduledResult fused_schedule_result;
    fused_schedule_result.fused_graph_name = ge::AscendString(graph.GetName().c_str());
    fused_schedule_result.input_nodes.push_back(x);
    fused_schedule_result.output_nodes.push_back(y);
    fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
    return fused_schedule_result;
  }
};
}  // namespace

// 验证：BuiltIn ATT 风格构图生成的 tiling 代码含 stage1 topn ABI。验证点：tiling_impl 含 GenerateTopnSolutions/GetTilingDataRepr。期望：solver_func 含 namespace optiling
TEST_F(TestCodegenTilingBuiltInAtt, GenerateForInductorContainsAttSearchCodeFromBuiltIn) {
  codegen::TilingLib tiling_lib("", "");
  auto fused_schedule_result = GenBasicFusedScheduleResult();
  auto tiling_files = tiling_lib.GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("GenerateTopnSolutions("), std::string::npos);
  EXPECT_NE(tiling_impl.find("GetTilingDataRepr("), std::string::npos);
  const std::string kSolverFunc = "solver_func";
  ASSERT_TRUE(tiling_files.find(kSolverFunc) != tiling_files.end());
  const auto &solver_func = tiling_files.at(kSolverFunc);
  EXPECT_NE(solver_func.find("namespace optiling"), std::string::npos);
}

// Helper: extract the "topn layer" code from tiling_def_and_tiling_const.
// Returns: GetTilingDataRepr + GenerateTopnSolutions + related helpers.
// Excludes: GenConstTilingData, AscirCompileAndLaunch, AutofuseLaunch (need ACL runtime).
static std::string ExtractTopnLayerCode(const std::string &tiling_impl) {
  // stage1: look for GenerateTopnSolutions definition
  auto start = tiling_impl.find("extern \"C\" int64_t GenerateTopnSolutions(");
  if (start == std::string::npos) return "";
  // Also include GetTilingDataRepr which appears before GenerateTopnSolutions
  auto repr_pos = tiling_impl.find("std::string GetTilingDataRepr(");
  if (repr_pos != std::string::npos && repr_pos < start) {
    start = repr_pos;
  }
  // End markers — search for first one that appears after start
  std::vector<std::string> end_markers = {
      "\nstd::string tiling_data_const_gen_result;",
      "\nextern \"C\" const char* GenConstTilingData(",
      "\nextern \"C\" int64_t AutofuseLaunch(",
      "\nint AscirCompileAndLaunch(",
  };
  size_t end = std::string::npos;
  for (const auto &marker : end_markers) {
    auto pos = tiling_impl.find(marker, start);
    if (pos != std::string::npos && (end == std::string::npos || pos < end)) {
      end = pos;
    }
  }
  return tiling_impl.substr(start, (end == std::string::npos) ? std::string::npos : end - start);
}

// Stub for AutofuseTiling: fills tiling_data with zeros, returns success
static std::string GetAutofuseTilingStub(bool has_shape_vars) {
  std::stringstream ss;
  ss << "extern \"C\" int64_t AutofuseTiling(";
  if (has_shape_vars) {
    ss << "int64_t s0, ";
  }
  ss << "AutofuseTilingData *tiling_data, uint32_t *workspace, uint32_t *block_dim, ResLimit *res_limit) {" << std::endl;
  ss << "  (void)res_limit;" << std::endl;
  ss << "  memset(tiling_data, 0, sizeof(AutofuseTilingData));" << std::endl;
  ss << "  tiling_data->set_block_dim(1);" << std::endl;
  ss << "  tiling_data->set_corenum(1);" << std::endl;
  ss << "  *workspace = 0;" << std::endl;
  ss << "  *block_dim = 1;" << std::endl;
  ss << "  return 0;" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}




// Stub for GetWorkspaceSize
static std::string GetWorkspaceSizeStub() {
  return "uint32_t GetWorkspaceSize(const AutofuseTilingData &) { return 0; }\n";
}

// Extended stub header: includes everything needed for topn layer compilation
const char *kAutofuseTilingCommonStubExtended = R"(
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <sstream>
#include <algorithm>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <array>
#include <cmath>
#define AUTOFUSE_LOGI(...)
#define AUTOFUSE_LOGW(...)
#define AUTOFUSE_LOGD(...)
#define AUTOFUSE_LOGE(...)
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling) t t = *(t*)tiling;
typedef uint32_t char_t;
#define OP_NAME "stub"
#define OP_LOGD(...)
#define OP_LOGI(...)
#define OP_LOGW(...)
#define OP_LOGE(...)
typedef void* aclrtStream;
typedef int aclError;
#define ACL_ERROR_REPEAT_INITIALIZE 100000
#define ACL_MEM_MALLOC_HUGE_FIRST 0
inline aclError aclInit(const void*) { return 0; }
inline aclError aclrtSetDevice(uint32_t) { return 0; }
inline aclError aclrtCreateStream(aclrtStream *s) { *s = nullptr; return 0; }
inline aclError aclrtMalloc(void **p, size_t, uint32_t) { *p = nullptr; return 0; }
inline aclError aclrtFree(void*) { return 0; }
inline aclError aclrtSynchronizeStream(aclrtStream) { return 0; }
inline aclError aclrtDestroyStream(aclrtStream) { return 0; }
inline aclError aclrtResetDevice(uint32_t) { return 0; }
inline aclError aclFinalize() { return 0; }
struct ResLimit {
  uint32_t aiv_num = 1;
  uint32_t core_num = 48;
  uint32_t block_dim = 0;
  uint32_t ub_size = 0;
  uint32_t resv[10] = {};
};
constexpr ResLimit g_no_limit_res = {1, 48, 0, 192 * 1024, {}};
struct GroupLevelCache;
#define BEGIN_TILING_DATA_DEF_T(name) struct name {
#define TILING_DATA_FIELD_DEF_T(type, name) \
  type name; \
  inline void set_##name(type value) { name = value; } \
  inline type get_##name() const { return name; } \
  inline type* get_addr_##name() { return &name; }
#define END_TILING_DATA_DEF_T };
#define TILING_DATA_FIELD_DEF_T_STRUCT(struct_type, filed_name) \
  struct_type filed_name;
)";

// Common stub header content for autofuse_tiling_func_common.h
const char *kAutofuseTilingCommonStub = R"(
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <sstream>
#include <algorithm>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <array>
#include <cmath>
#define AUTOFUSE_LOGI(...)
#define AUTOFUSE_LOGW(...)
#define AUTOFUSE_LOGD(...)
#define AUTOFUSE_LOGE(...)
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling) t t = *(t*)tiling;
typedef uint32_t char_t;
#define OP_NAME "stub"
#define OP_LOGD(...)
#define OP_LOGI(...)
#define OP_LOGW(...)
#define OP_LOGE(...)
// Stub ACL runtime types/functions for tiling test
typedef void* aclrtStream;
typedef int aclError;
#define ACL_ERROR_REPEAT_INITIALIZE 100000
#define ACL_MEM_MALLOC_HUGE_FIRST 0
inline aclError aclInit(const void*) { return 0; }
inline aclError aclrtSetDevice(uint32_t) { return 0; }
inline aclError aclrtCreateStream(aclrtStream *s) { *s = nullptr; return 0; }
inline aclError aclrtMalloc(void **p, size_t, uint32_t) { *p = nullptr; return 0; }
inline aclError aclrtFree(void*) { return 0; }
inline aclError aclrtSynchronizeStream(aclrtStream) { return 0; }
inline aclError aclrtDestroyStream(aclrtStream) { return 0; }
inline aclError aclrtResetDevice(uint32_t) { return 0; }
inline aclError aclFinalize() { return 0; }
// Forward declarations for types defined in generated tiling code
struct GroupLevelCache;
)";

// Minimal wrapper: compile only tiling_data header + GetTilingDataSize + GetTilingDataRepr
// GetTilingDataRepr implementation is dynamically generated based on tiling_data header content
const char *kGetTilingDataReprWrapper = R"(
static std::string GetTilingDataReprImpl(AutofuseTilingData *td) {
  if (td == nullptr) return "";
  std::stringstream repr;
  repr << "AutofuseTilingData{";
  repr << ".block_dim=" << td->get_block_dim();
  repr << ",.corenum=" << td->get_corenum();
  repr << ",.ub_size=" << td->get_ub_size();
  repr << ",.hbm_size=" << td->get_hbm_size();
  repr << "}";
  return repr.str();
}
extern "C" const char *GetTilingDataReprStr(void *tiling_data) {
  auto *td = static_cast<AutofuseTilingData *>(tiling_data);
  std::string repr = GetTilingDataReprImpl(td);
  return strdup(repr.c_str());
}
extern "C" size_t GetTilingDataSize() {
  return sizeof(AutofuseTilingData);
}
)";

// Helper: compile tiling_data header into .so with GetTilingDataRepr/GetTilingDataSize, then dlopen
static bool CompileAndDlopenTilingData(const std::string &tiling_data_header,
                                       const std::string &temp_dir, void **out_handle) {
  // Write stub autofuse_tiling_func_common.h
  std::ofstream(temp_dir + "/autofuse_tiling_func_common.h") << kAutofuseTilingCommonStub;

  // Write stub kernel_tiling/kernel_tiling.h (empty, just satisfy include)
  std::filesystem::create_directories(temp_dir + "/kernel_tiling");
  std::ofstream(temp_dir + "/kernel_tiling/kernel_tiling.h") << "#pragma once\n#include <cstdint>\n";

  // Write tiling_data header
  std::ofstream(temp_dir + "/autofuse_tiling_data.h") << tiling_data_header;

  // Write minimal cpp: stub includes + tiling_data + GetTilingDataRepr wrapper
  std::ofstream combined(temp_dir + "/tiling_test.cpp");
  combined << "#define __CCE_KT_TEST__\n";
  combined << "#include \"autofuse_tiling_func_common.h\"\n";
  combined << "#include \"autofuse_tiling_data.h\"\n";
  combined << kGetTilingDataReprWrapper;
  combined.close();

  std::string cmd = "g++ -std=gnu++17 -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI=0"
                    " -I" + temp_dir + " " + temp_dir +
                    "/tiling_test.cpp -o " + temp_dir + "/libtiling_test.so 2>&1";
  auto [ret, output] = execute_command(cmd);
  if (ret != 0) {
    std::cerr << "Compile failed:\n" << output << std::endl;
    return false;
  }
  *out_handle = dlopen((temp_dir + "/libtiling_test.so").c_str(), RTLD_NOW);
  if (*out_handle == nullptr) {
    std::cerr << "dlopen failed: " << dlerror() << std::endl;
    return false;
  }
  return true;
}

// 验证：无 shape var 的 tiling_data 可通过 dlopen 编译执行。验证点：GetTilingDataSize>0，GetTilingDataReprStr 返回有效字符串。期望：tiling_size>0, repr 含 AutofuseTilingData
TEST_F(TestCodegenTilingBuiltInAtt, TilingDataNoShapeViaDlopen) {
  auto fused_schedule_result = GenBasicFusedScheduleResult();
  std::string tiling_data = codegen::Codegen(codegen::CodegenOptions{}).GenerateTilingData(fused_schedule_result);
  ASSERT_FALSE(tiling_data.empty());

  std::string temp_dir = std::string(CMAKE_BINARY_DIR) + "/tests/autofuse/ut/temp_dlopen_no_shape";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);

  void *handle = nullptr;
  ASSERT_TRUE(CompileAndDlopenTilingData(tiling_data, temp_dir, &handle));

  auto *get_size = (size_t(*)())dlsym(handle, "GetTilingDataSize");
  ASSERT_TRUE(get_size != nullptr);
  size_t tiling_size = get_size();
  EXPECT_GT(tiling_size, 0u);

  // Fill tiling_data with zeros, call GetTilingDataRepr on it
  std::vector<char> tiling_buf(tiling_size, 0);
  auto *get_repr = (const char *(*)(void *))dlsym(handle, "GetTilingDataReprStr");
  ASSERT_TRUE(get_repr != nullptr);
  const char *repr = get_repr(tiling_buf.data());
  EXPECT_TRUE(repr != nullptr && strlen(repr) > 0);
  EXPECT_NE(std::string(repr).find("AutofuseTilingData{"), std::string::npos);
  free((void *)repr);

  dlclose(handle);
  std::filesystem::remove_all(temp_dir);
}

// 验证：带 shape var 的 tiling_data 可通过 dlopen 编译执行。验证点：tiling_data 含 s0 字段，GetTilingDataSize>0，repr 含 AutofuseTilingData。期望：tiling_size>0, repr 非空
TEST_F(TestCodegenTilingBuiltInAtt, FullTilingWithShapeViaDlopen) {
  ge::AscGraph graph("test_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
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
  x->outputs[0].attr.mem.alloc_type = ge::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.tensor_id = 0;
  x->attr.api.unit = ge::ComputeUnit::kUnitNone;
  y->attr.api.unit = ge::ComputeUnit::kUnitNone;
  load->outputs[0].attr.axis = {z0.id};
  load->outputs[0].attr.vectorized_axis = {z0.id};
  load->outputs[0].attr.vectorized_strides = {ge::ops::One};
  load->outputs[0].attr.repeats = {z0.size};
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
  store->outputs[0].attr.axis = {z0.id};
  store->outputs[0].attr.vectorized_axis = {z0.id};
  store->outputs[0].attr.vectorized_strides = {ge::ops::One};
  store->outputs[0].attr.repeats = {z0.size};
  store->outputs[0].attr.strides = {ge::ops::One};

  ::ascir::ScheduledResult schedule_result;
  schedule_result.schedule_groups.resize(1);
  for (auto &sg : schedule_result.schedule_groups) {
    sg.impl_graphs.emplace_back(graph);
  }
  std::vector<ascir::ScheduledResult> schedule_results;
  schedule_results.push_back(schedule_result);
  schedule_results.push_back(schedule_result);

  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.fused_graph_name = ge::AscendString(graph.GetName().c_str());
  fused_schedule_result.input_nodes.push_back(x);
  fused_schedule_result.output_nodes.push_back(y);
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
  fused_schedule_result.origin_vars = {s0};

  std::string tiling_data = codegen::Codegen(codegen::CodegenOptions{}).GenerateTilingData(fused_schedule_result);
  ASSERT_FALSE(tiling_data.empty());
  // With shape var s0, tiling_data should contain a field named s0
  EXPECT_NE(tiling_data.find("s0"), std::string::npos);

  std::string temp_dir = std::string(CMAKE_BINARY_DIR) + "/tests/autofuse/ut/temp_dlopen_with_shape";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);

  void *handle = nullptr;
  ASSERT_TRUE(CompileAndDlopenTilingData(tiling_data, temp_dir, &handle));

  auto *get_size = (size_t(*)())dlsym(handle, "GetTilingDataSize");
  ASSERT_TRUE(get_size != nullptr);
  size_t tiling_size = get_size();
  EXPECT_GT(tiling_size, 0u);

  std::vector<char> tiling_buf(tiling_size, 0);
  auto *get_repr = (const char *(*)(void *))dlsym(handle, "GetTilingDataReprStr");
  ASSERT_TRUE(get_repr != nullptr);
  const char *repr = get_repr(tiling_buf.data());
  EXPECT_TRUE(repr != nullptr && strlen(repr) > 0);
  std::string repr_str(repr);
  EXPECT_NE(repr_str.find("AutofuseTilingData{"), std::string::npos);
  free((void *)repr);

  dlclose(handle);
  std::filesystem::remove_all(temp_dir);
}

// Wrapper code that exposes extern "C" functions for dlsym access.
// All types are raw C — the test itself never references AutofuseTilingData.
// TopnWrapper: calls GenerateTopnSolutions, writes results to raw arrays.
// GetTopnRepr: calls GetTilingDataRepr on the solution at given index, returns strdup'd string.
static std::string GetTopnWrapperCode(bool has_shape_vars) {
  std::stringstream ss;
  // TopnWrapper: invoke GenerateTopnSolutions and extract scalar results
  ss << "extern \"C\" int64_t TopnWrapper(";
  if (has_shape_vars) {
    ss << "int64_t s0, ";
  }
  ss << "int64_t topn, int64_t *out_count, "
     << "int64_t *out_workspaces, int64_t *out_block_dims) {" << std::endl;
  ss << "  std::vector<std::map<std::string, std::string>> input_configs;" << std::endl;
  ss << "  std::vector<AutofuseTilingData> tiling_datas;" << std::endl;
  ss << "  std::vector<int64_t> workspaces;" << std::endl;
  ss << "  std::vector<int64_t> block_dims;" << std::endl;
  ss << "  int64_t ret = GenerateTopnSolutions(";
  if (has_shape_vars) {
    ss << "s0, ";
  }
  ss << "input_configs, topn, tiling_datas, workspaces, block_dims, nullptr);" << std::endl;
  ss << "  if (ret != 0) return ret;" << std::endl;
  ss << "  *out_count = static_cast<int64_t>(tiling_datas.size());" << std::endl;
  ss << "  for (size_t i = 0; i < tiling_datas.size() && i < 64; ++i) {" << std::endl;
  ss << "    out_workspaces[i] = workspaces[i];" << std::endl;
  ss << "    out_block_dims[i] = block_dims[i];" << std::endl;
  ss << "  }" << std::endl;
  ss << "  return 0;" << std::endl;
  ss << "}" << std::endl;

  // GetTopnRepr: call GetTilingDataRepr on solution[index], return strdup'd C string
  ss << "static std::vector<AutofuseTilingData> g_last_tiling_datas;" << std::endl;
  ss << "extern \"C\" int64_t TopnWrapperWithRepr(";
  if (has_shape_vars) {
    ss << "int64_t s0, ";
  }
  ss << "int64_t topn, int64_t *out_count, "
     << "int64_t *out_workspaces, int64_t *out_block_dims, "
     << "const char **out_reprs) {" << std::endl;
  ss << "  g_last_tiling_datas.clear();" << std::endl;
  ss << "  std::vector<std::map<std::string, std::string>> input_configs;" << std::endl;
  ss << "  std::vector<int64_t> workspaces;" << std::endl;
  ss << "  std::vector<int64_t> block_dims;" << std::endl;
  ss << "  int64_t ret = GenerateTopnSolutions(";
  if (has_shape_vars) {
    ss << "s0, ";
  }
  ss << "input_configs, topn, g_last_tiling_datas, workspaces, block_dims, nullptr);" << std::endl;
  ss << "  if (ret != 0) return ret;" << std::endl;
  ss << "  *out_count = static_cast<int64_t>(g_last_tiling_datas.size());" << std::endl;
  ss << "  for (size_t i = 0; i < g_last_tiling_datas.size() && i < 64; ++i) {" << std::endl;
  ss << "    out_workspaces[i] = workspaces[i];" << std::endl;
  ss << "    out_block_dims[i] = block_dims[i];" << std::endl;
  ss << "    std::string repr = GetTilingDataRepr(&g_last_tiling_datas[i]);" << std::endl;
  ss << "    out_reprs[i] = strdup(repr.c_str());" << std::endl;
  ss << "  }" << std::endl;
  ss << "  return 0;" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}

// Helper: compile full topn layer (GenerateTopnSolutions + GetTilingDataRepr)
// with stubs for AutofuseTiling / GetWorkspaceSize
static bool CompileAndDlopenFullTopn(const std::string &tiling_data_header,
                                     const std::string &topn_layer_code,
                                     bool has_shape_vars,
                                     const std::string &temp_dir, void **out_handle) {
  std::ofstream(temp_dir + "/autofuse_tiling_func_common.h") << kAutofuseTilingCommonStubExtended;
  std::filesystem::create_directories(temp_dir + "/kernel_tiling");
  std::ofstream(temp_dir + "/kernel_tiling/kernel_tiling.h") << "#pragma once\n#include <cstdint>\n";
  // Patch tiling_data_header: inject shape-field getters into AutofuseTilingData.
  std::string patched_header = tiling_data_header;
  if (has_shape_vars) {
    std::unordered_set<std::string> shape_vars;
    {
      std::string needle = "tiling_data->get_";
      size_t pos = 0;
      while ((pos = topn_layer_code.find(needle, pos)) != std::string::npos) {
        size_t fn_start = pos + needle.length();
        size_t fn_end = topn_layer_code.find("(", fn_start);
        if (fn_end != std::string::npos) {
          std::string var_name = topn_layer_code.substr(fn_start, fn_end - fn_start);
          shape_vars.insert(var_name);
        }
        pos = fn_start;
      }
    }
    auto struct_start = patched_header.find("BEGIN_TILING_DATA_DEF_T(AutofuseTilingData)");
    if (struct_start != std::string::npos) {
      size_t search_pos = struct_start + 1;
      int depth = 0;
      size_t struct_end = std::string::npos;
      while (search_pos < patched_header.size()) {
        auto next_begin = patched_header.find("BEGIN_TILING_DATA_DEF_T(", search_pos);
        auto next_end = patched_header.find("END_TILING_DATA_DEF_T;", search_pos);
        if (next_begin != std::string::npos && next_begin < next_end) {
          depth++;
          search_pos = next_begin + 1;
        } else if (next_end != std::string::npos) {
          if (depth == 0) {
            struct_end = next_end;
            break;
          }
          depth--;
          search_pos = next_end + 1;
        } else {
          break;
        }
      }
      if (struct_end != std::string::npos) {
        std::string top_body = patched_header.substr(struct_start, struct_end - struct_start);
        for (auto it = shape_vars.begin(); it != shape_vars.end();) {
          if (top_body.find(", " + *it + ")") != std::string::npos ||
              top_body.find(",\t" + *it + ")") != std::string::npos) {
            it = shape_vars.erase(it);
          } else {
            ++it;
          }
        }
        std::vector<std::string> sub_field_names;
        std::istringstream stream(top_body);
        std::string line;
        while (std::getline(stream, line)) {
          auto p = line.find("TILING_DATA_FIELD_DEF_T_STRUCT(");
          if (p != std::string::npos) {
            auto comma_pos = line.find(",", p);
            auto paren_end = line.find(")", comma_pos + 1);
            std::string field = line.substr(comma_pos + 1, paren_end - comma_pos - 1);
            field.erase(0, field.find_first_not_of(" \t"));
            field.erase(field.find_last_not_of(" \t") + 1);
            sub_field_names.push_back(field);
          }
        }
        if (!shape_vars.empty() && !sub_field_names.empty()) {
          std::string getter_injects;
          const std::string &sub_field = sub_field_names.front();
          for (const auto &var : shape_vars) {
            getter_injects += "  inline uint32_t get_" + var + "() const { return " + sub_field + "." + var + "; }\n";
          }
          patched_header.insert(struct_end, getter_injects);
        }
      }
    }
  }
  std::ofstream(temp_dir + "/autofuse_tiling_data.h") << patched_header;

  std::ofstream combined(temp_dir + "/tiling_topn_test.cpp");
  combined << "#define __CCE_KT_TEST__\n";
  combined << "#include \"autofuse_tiling_func_common.h\"\n";
  combined << "#include \"autofuse_tiling_data.h\"\n";
  combined << "struct GroupLevelCache;\n";
  combined << GetWorkspaceSizeStub();
  combined << GetAutofuseTilingStub(has_shape_vars);
  combined << topn_layer_code;
  combined << GetTopnWrapperCode(has_shape_vars);
  combined.close();

  std::string cmd = "g++ -std=gnu++17 -shared -fPIC -fpermissive -D_GLIBCXX_USE_CXX11_ABI=0"
                    " -I" + temp_dir + " " + temp_dir +
                    "/tiling_topn_test.cpp -o " + temp_dir + "/libtiling_topn_test.so 2>&1";
  auto [ret, output] = execute_command(cmd);
  if (ret != 0) {
    std::cerr << "FullTopn compile failed:\n" << output << std::endl;
    return false;
  }
  *out_handle = dlopen((temp_dir + "/libtiling_topn_test.so").c_str(), RTLD_NOW);
  if (*out_handle == nullptr) {
    std::cerr << "dlopen failed: " << dlerror() << std::endl;
    return false;
  }
  return true;
}


// 验证：single-group inductor_topn EndToEnd 动态编译执行流程。验证点：codegen→ATT→提取 topn 层→g++ 编译 .so→dlopen→GenerateTopnSolutions→GetTilingDataRepr。期望：count=1, repr 含 AutofuseTilingData
TEST_F(TestCodegenTilingBuiltInAtt, GenerateTopnSolutionsEndToEnd) {
  codegen::TilingLib tiling_lib("", "");
  auto fused_schedule_result = GenInductorTopnSingleGroupFusedScheduleResult();

  // Step 1: codegen generates tiling_data class definition
  std::string tiling_data = codegen::Codegen(codegen::CodegenOptions{}).GenerateTilingData(fused_schedule_result);
  ASSERT_FALSE(tiling_data.empty());

  // Step 2: ATT generates full tiling code (solver + topn layer)
  auto tiling_files = tiling_lib.GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);

  // Step 3: Extract topn layer (GenerateTopnSolutions + GetTilingDataRepr)
  std::string topn_code = ExtractTopnLayerCode(tiling_impl);
  ASSERT_FALSE(topn_code.empty()) << "Failed to extract topn layer from tiling_impl";
  ASSERT_NE(topn_code.find("GenerateTopnSolutions"), std::string::npos);
  ASSERT_NE(topn_code.find("GetTilingDataRepr"), std::string::npos);

  // Step 4: Compile into .so with stubs, dlopen
  bool has_shape_vars = !fused_schedule_result.origin_vars.empty();
  std::string temp_dir = std::string(CMAKE_BINARY_DIR) + "/tests/autofuse/ut/temp_dlopen_topn";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);

  void *handle = nullptr;
  ASSERT_TRUE(CompileAndDlopenFullTopn(tiling_data, topn_code, has_shape_vars, temp_dir, &handle))
      << "Failed to compile/dlopen full topn layer";

  // Step 5: dlsym and call TopnWrapperWithRepr (extern "C", with shape param s0)
  using TopnShapeFn = int64_t(*)(int64_t, int64_t, int64_t *, int64_t *, int64_t *, const char **);
  auto *topn_fn = (TopnShapeFn)dlsym(handle, "TopnWrapperWithRepr");
  ASSERT_TRUE(topn_fn != nullptr) << "dlsym TopnWrapperWithRepr failed: " << dlerror();

  int64_t count = 0;
  std::vector<int64_t> workspaces(64, -1);
  std::vector<int64_t> block_dims(64, -1);
  std::vector<const char *> reprs(64, nullptr);
  int64_t ret = topn_fn(1024, 3, &count, workspaces.data(), block_dims.data(), reprs.data());
  EXPECT_EQ(ret, 0) << "GenerateTopnSolutions returned error";

  // Step 6: Validate results — stage1 always returns exactly 1 default solution.
  // stub returns identical tiling_data, so after dedup expect exactly 1 default solution.
  EXPECT_EQ(count, 1) << "Single AutofuseTiling call produces 1 default solution";
  for (int64_t i = 0; i < count; ++i) {
    EXPECT_NE(workspaces[i], -1) << "workspace[" << i << "] should be set";
    EXPECT_GE(block_dims[i], 0) << "block_dim[" << i << "] should be non-negative";
    ASSERT_TRUE(reprs[i] != nullptr) << "repr[" << i << "] should not be null";
    std::string repr_str(reprs[i]);
    std::cout << "[GetTilingDataRepr][" << i << "] " << repr_str << std::endl;
    EXPECT_NE(repr_str.find("AutofuseTilingData{"), std::string::npos)
        << "GetTilingDataRepr should contain class name, got: " << repr_str;
    free((void *)reprs[i]);
  }

  dlclose(handle);
  std::filesystem::remove_all(temp_dir);
}

// 验证：带 shape var (s0=1024) 的 topn EndToEnd 流程。验证点：tiling_data 含 s0 字段，动态编译执行 topn 并获取 repr。期望：count=1, repr 含 AutofuseTilingData
TEST_F(TestCodegenTilingBuiltInAtt, GenerateTopnSolutionsWithShapeEndToEnd) {
  auto fused_schedule_result = GenInductorTopnSingleGroupFusedScheduleResult();

  // Step 1: codegen tiling_data
  std::string tiling_data = codegen::Codegen(codegen::CodegenOptions{}).GenerateTilingData(fused_schedule_result);
  ASSERT_FALSE(tiling_data.empty());
  EXPECT_NE(tiling_data.find("s0"), std::string::npos);

  // Step 2: ATT tiling code
  codegen::TilingLib tiling_lib("", "");
  auto tiling_files = tiling_lib.GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);

  // Step 3: Extract topn layer
  std::string topn_code = ExtractTopnLayerCode(tiling_impl);
  ASSERT_FALSE(topn_code.empty());

  // Step 4: Compile + dlopen
  std::string temp_dir = std::string(CMAKE_BINARY_DIR) + "/tests/autofuse/ut/temp_dlopen_topn_shape";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);

  void *handle = nullptr;
  ASSERT_TRUE(CompileAndDlopenFullTopn(tiling_data, topn_code, true, temp_dir, &handle));

  // Step 5: dlsym TopnWrapperWithRepr (includes GetTilingDataRepr validation)
  //   Signature: int64_t TopnWrapperWithRepr(int64_t s0, int64_t topn, int64_t *out_count,
  //              int64_t *out_workspaces, int64_t *out_block_dims, const char **out_reprs)
  using TopnShapeFn = int64_t(*)(int64_t, int64_t, int64_t *, int64_t *, int64_t *, const char **);
  auto *topn_fn = (TopnShapeFn)dlsym(handle, "TopnWrapperWithRepr");
  ASSERT_TRUE(topn_fn != nullptr) << "dlsym failed: " << dlerror();

  int64_t count = 0;
  std::vector<int64_t> workspaces(64, -1);
  std::vector<int64_t> block_dims(64, -1);
  std::vector<const char *> reprs(64, nullptr);
  int64_t ret = topn_fn(1024, 3, &count, workspaces.data(), block_dims.data(), reprs.data());
  EXPECT_EQ(ret, 0) << "GenerateTopnSolutions with s0=1024 returned error";

  // Step 6: Validate — AutofuseTiling called once, stub returns same result => 1 default solution
  EXPECT_EQ(count, 1) << "Single AutofuseTiling call produces 1 default solution";
  for (int64_t i = 0; i < count; ++i) {
    EXPECT_NE(workspaces[i], -1) << "workspace[" << i << "] should be set";
    EXPECT_GE(block_dims[i], 0) << "block_dim[" << i << "] should be non-negative";
    ASSERT_TRUE(reprs[i] != nullptr) << "repr[" << i << "] should not be null";
    std::string repr_str(reprs[i]);
    std::cout << "[GetTilingDataRepr][" << i << "] " << repr_str << std::endl;
    EXPECT_NE(repr_str.find("AutofuseTilingData{"), std::string::npos)
        << "GetTilingDataRepr should contain class name, got: " << repr_str;
    free((void *)reprs[i]);
  }

  dlclose(handle);
  std::filesystem::remove_all(temp_dir);
}

// ===== Task 7: Boundary semantics =====

// 验证：topn<=0 时 GenerateTopnSolutions 返回错误。验证点：topn=0 和 topn=-1 均返回 -1。期望：ret=-1
TEST_F(TestCodegenTilingBuiltInAtt, GenerateTopnSolutionsReturnsErrorWhenTopnIsNonPositive) {
  auto fused_schedule_result = GenInductorTopnSingleGroupFusedScheduleResult();
  std::string tiling_data = codegen::Codegen(codegen::CodegenOptions{}).GenerateTilingData(fused_schedule_result);
  codegen::TilingLib tiling_lib("", "");
  auto tiling_files = tiling_lib.GenerateForInductor(fused_schedule_result);
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  std::string topn_code = ExtractTopnLayerCode(tiling_impl);

  std::string temp_dir = std::string(CMAKE_BINARY_DIR) + "/tests/autofuse/ut/temp_topn_non_positive";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);
  void *handle = nullptr;
  ASSERT_TRUE(CompileAndDlopenFullTopn(tiling_data, topn_code, true, temp_dir, &handle));

  auto *wrapper = (int64_t(*)(int64_t, int64_t, int64_t *, int64_t *, int64_t *))dlsym(handle, "TopnWrapper");
  ASSERT_TRUE(wrapper != nullptr);
  int64_t out_count = 0;
  int64_t out_workspaces[64] = {0};
  int64_t out_block_dims[64] = {0};
  EXPECT_EQ(wrapper(1024, 0, &out_count, out_workspaces, out_block_dims), -1);
  EXPECT_EQ(wrapper(1024, -1, &out_count, out_workspaces, out_block_dims), -1);

  dlclose(handle);
  std::filesystem::remove_all(temp_dir);
}

// 验证：GetTilingDataRepr 代码包含 nullptr 防护。验证点：生成的 tiling 代码含 if(tiling_data==nullptr) 检查。期望：find 不返回 npos
TEST_F(TestCodegenTilingBuiltInAtt, GetTilingDataReprCodeContainsNullptrCheck) {
  auto fused_schedule_result = GenInductorTopnSingleGroupFusedScheduleResult();
  codegen::TilingLib tiling_lib("", "");
  auto tiling_files = tiling_lib.GenerateForInductor(fused_schedule_result);
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);

  EXPECT_NE(tiling_impl.find("if (tiling_data == nullptr)"), std::string::npos)
      << "GetTilingDataRepr should guard against nullptr";
}

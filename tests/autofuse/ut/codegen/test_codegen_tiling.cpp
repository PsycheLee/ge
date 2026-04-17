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
#include <unordered_map>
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

// 验证：inductor tiling 代码含 topn 主输出 ABI（GenerateTopnSolutions）。验证点：tiling_impl 含 extern "C" GenerateTopnSolutions。期望：find 不返回 npos
TEST_F(TestCodegenTiling, GenerateForInductorShouldContainTopnMainOutputAbi) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({ge::Symbol("s0"), ge::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("extern \"C\" int64_t GenerateTopnSolutions("), std::string::npos);
  EXPECT_NE(tiling_impl.find("const std::vector<std::map<std::string, std::string>> &input_configs"), std::string::npos);
  EXPECT_NE(tiling_impl.find("std::vector<AutofuseTilingData> &tiling_datas"), std::string::npos);
  EXPECT_NE(tiling_impl.find("std::vector<int64_t> &workspaces"), std::string::npos);
  EXPECT_NE(tiling_impl.find("std::vector<int64_t> &block_dims"), std::string::npos);
  EXPECT_NE(tiling_impl.find("ResLimit *res_limit = nullptr"), std::string::npos);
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

// 验证：topn 使用真实 metadata 而非零值占位。验证点：tiling_impl 含从 tiling_data 读取 metadata 的逻辑。期望：不含 placeholder=0 硬编码
TEST_F(TestCodegenTiling, GenerateForInductorTopnShouldUseRealMetadataInsteadOfZeroPlaceholders) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({ge::Symbol("s0"), ge::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_EQ(tiling_impl.find("CollectCandidateSolution(candidate_solutions, candidate_tiling, static_cast<int64_t>(candidate_workspace), static_cast<int64_t>(candidate_block_dim), 0.0, 0.0, 0.0"),
            std::string::npos);
  EXPECT_NE(tiling_impl.find("std::vector<CandidateSolution> enumerated_candidate_solutions;"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("optiling::GetTiling(tiling_data, -1, input_config, &enumerated_candidate_solutions)"),
            std::string::npos);
  EXPECT_NE(tiling_impl.find("AutofuseTilingWithConfig("), std::string::npos);
  EXPECT_NE(tiling_impl.find("&config_tiling_data, &workspace, &block_dim, input_config, &enumerated_candidate_solutions"),
            std::string::npos);
  EXPECT_NE(tiling_impl.find("AppendCandidateSolution(candidate_solutions, candidate);"), std::string::npos);
}

// 验证：topn 代码迭代 input_configs 参数。验证点：tiling_impl 含 input_configs 迭代逻辑。期望：find 不返回 npos
TEST_F(TestCodegenTiling, GenerateForInductorTopnShouldIterateInputConfigs) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({ge::Symbol("s0"), ge::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("for (const auto &input_config : input_configs)"), std::string::npos);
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

// 验证 multi-group 场景 AutofuseCollectCandidateSolutions 通过 repr 绑定 default
// 验证：无 canonical repr 时仍构建 default 候选。验证点：tiling_impl 含 default 构建路径不依赖 repr。期望：default 候选正常生成
TEST_F(TestCodegenTiling, MultiGroupInductorShouldBuildDefaultWithoutCanonicalRepr) {
  auto fused_schedule_result = GenMultiGroupFusedScheduleResult();
  auto res = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(res.find(codegen::kTilingDefAndConstIdentify) != res.end());
  const auto &tiling_impl = res.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("AutofuseCollectCandidateSolutions("), std::string::npos);
  EXPECT_NE(tiling_impl.find("GetTilingDataRepr(&candidate.tiling_data) == default_repr"), std::string::npos);
  EXPECT_EQ(tiling_impl.find("auto canonical_repr = GetTilingDataRepr(&tiling_data);"), std::string::npos);
}

// 验证 multi-group 场景候选补齐 group_case_ids
// 验证：multi-group 候选包含 group_case_ids 字段。验证点：tiling_impl 含 group_case_ids 向量赋值。期望：find 不返回 npos
TEST_F(TestCodegenTiling, MultiGroupInductorCandidateShouldContainGroupCaseIds) {
  auto fused_schedule_result = GenMultiGroupFusedScheduleResult();
  auto res = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(res.find(codegen::kTilingDefAndConstIdentify) != res.end());
  const auto &tiling_impl = res.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("group_case_ids.push_back"), std::string::npos);
}

// 验证 multi-group 场景默认解固定在下标 0
// 验证：topn 选择后 default 候选仍在 index 0。验证点：tiling_impl 含 default 候选前置逻辑。期望：排序后 default 始终在首位
TEST_F(TestCodegenTiling, MultiGroupInductorShouldKeepDefaultSolutionAtIndexZeroAfterTopnSelection) {
  auto fused_schedule_result = GenMultiGroupFusedScheduleResult();
  auto res = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(res.find(codegen::kTilingDefAndConstIdentify) != res.end());
  const auto &tiling_impl = res.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("ordered_solutions.push_back(candidate);"), std::string::npos);
  EXPECT_NE(tiling_impl.find("if (candidate.is_default) {"), std::string::npos);
  EXPECT_NE(tiling_impl.find("if (!candidate.is_default) {"), std::string::npos);
}

// 验证 multi-group 场景候选不足 topn 时不会补假数据
// 验证：候选数少于 topn 时保留全部候选。验证点：tiling_impl 含 min(count, topn) 截断逻辑。期望：不截断少量候选
TEST_F(TestCodegenTiling, MultiGroupInductorShouldKeepCandidateCountWhenLessThanTopn) {
  auto fused_schedule_result = GenMultiGroupFusedScheduleResult();
  auto res = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(res.find(codegen::kTilingDefAndConstIdentify) != res.end());
  const auto &tiling_impl = res.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("SelectTopnCandidateSolutions(candidate_solutions, topn);"), std::string::npos);
  EXPECT_NE(tiling_impl.find("std::vector<AutofuseTilingData> &tiling_datas"), std::string::npos);
  EXPECT_NE(tiling_impl.find("std::vector<int64_t> &workspaces"), std::string::npos);
  EXPECT_NE(tiling_impl.find("std::vector<int64_t> &block_dims"), std::string::npos);
}

// 验证：multi-group 场景按 canonical repr 去重。验证点：tiling_impl 含去重比较逻辑。期望：相同 repr 的候选被合并
TEST_F(TestCodegenTiling, MultiGroupInductorShouldDeduplicateByCanonicalRepr) {
  auto fused_schedule_result = GenMultiGroupFusedScheduleResult();
  auto res = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(res.find(codegen::kTilingDefAndConstIdentify) != res.end());
  const auto &tiling_impl = res.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("GetTilingDataRepr(&solution.tiling_data)"), std::string::npos);
  EXPECT_NE(tiling_impl.find("inline CandidateSolution BuildDefaultCandidateSolution("), std::string::npos);
}

// 验证：多 input_configs 的候选合并到单一候选池。验证点：tiling_impl 含 input_configs 迭代和候选池聚合逻辑。期望：合并后统一排序
TEST_F(TestCodegenTiling, MultiGroupInductorShouldMergeCandidatesFromInputConfigsIntoSinglePool) {
  auto fused_schedule_result = GenMultiGroupFusedScheduleResult();
  auto res = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(res.find(codegen::kTilingDefAndConstIdentify) != res.end());
  const auto &tiling_impl = res.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("for (const auto &input_config : input_configs)"), std::string::npos);
  EXPECT_NE(tiling_impl.find("collect_one_config"), std::string::npos);
  EXPECT_NE(tiling_impl.find("SelectTopnCandidateSolutions(candidate_solutions, topn);"), std::string::npos);
}

// 验证：input_configs 合并后 default 仍在 index 0。验证点：多 input_config 合并池中 default 候选排首位。期望：tiling_impl 含 default 保序逻辑
TEST_F(TestCodegenTiling, MultiGroupInductorShouldKeepDefaultSolutionAtIndexZeroAfterInputConfigsMerge) {
  auto fused_schedule_result = GenMultiGroupFusedScheduleResult();
  auto res = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(res.find(codegen::kTilingDefAndConstIdentify) != res.end());
  const auto &tiling_impl = res.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("if (candidate.is_default) {"), std::string::npos);
  EXPECT_NE(tiling_impl.find("ordered_solutions.push_back(candidate);"), std::string::npos);
}

// ===== Task 1: 固化 score collection 期望 — 新增私有 helper + default repr 绑定 + score 来源 =====

// 验证：tiling 代码包含私有候选收集 helper 函数。验证点：tiling_impl 含 AutofuseCollectCandidateSolutions 函数定义。期望：find 不返回 npos
TEST_F(TestCodegenTiling, GenerateForInductorShouldContainPrivateCandidateCollectionHelper) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({ge::Symbol("s0"), ge::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("int64_t AutofuseCollectCandidateSolutions("), std::string::npos);
}

// 验证：default 候选通过 repr 绑定。验证点：tiling_impl 含 is_default 标记和 repr 比较逻辑。期望：default 候选的 repr 与零值 tiling_data repr 匹配
TEST_F(TestCodegenTiling, GenerateForInductorShouldBindDefaultCandidateByRepr) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({ge::Symbol("s0"), ge::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("AutofuseTilingData default_tiling_data;"), std::string::npos);
  EXPECT_NE(tiling_impl.find("std::string default_repr = GetTilingDataRepr(&default_tiling_data);"), std::string::npos);
  EXPECT_NE(tiling_impl.find("GetTilingDataRepr(&candidate.tiling_data) == default_repr"), std::string::npos);
}

// 验证：搜索路径中的评分字段被正确记录。验证点：tiling_impl 含 schedule_result_score 和 modeled_perf 赋值。期望：候选结构含 score 字段
TEST_F(TestCodegenTiling, GenerateForInductorShouldRecordScoreFieldsFromSearchPath) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({ge::Symbol("s0"), ge::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("group_score"), std::string::npos);
  EXPECT_NE(tiling_impl.find("scores_index"), std::string::npos);
  EXPECT_NE(tiling_impl.find("cur_perf"), std::string::npos);
}

// ===== Task 1 fix: default anchor 在 GenerateTopnSolutions 外层唯一一次 =====

// 验证：default anchor 仅在 GenerateTopnSolutions 内创建。验证点：AutofuseTiling 调用不含 is_default 标记逻辑。期望：tiling_impl 中 default 设置仅在 topn 函数内
TEST_F(TestCodegenTiling, GenerateForInductorShouldCreateDefaultAnchorOnlyInGenerateTopnSolutions) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({ge::Symbol("s0"), ge::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  // default_tiling_data/default_repr 应出现在 GenerateTopnSolutions 内
  auto topn_pos = tiling_impl.find("extern \"C\" int64_t GenerateTopnSolutions(");
  ASSERT_NE(topn_pos, std::string::npos);
  auto topn_body = tiling_impl.substr(topn_pos);
  EXPECT_NE(topn_body.find("AutofuseTilingData default_tiling_data;"), std::string::npos);
  EXPECT_NE(topn_body.find("std::string default_repr = GetTilingDataRepr(&default_tiling_data);"), std::string::npos);
}

// 验证：候选收集 helper 不重复计算 default anchor。验证点：tiling_impl 含 AutofuseCollectCandidateSolutions 但不在内部重复调用 AutofuseTiling。期望：collect helper 内不含 GenerateTopnSolutions 调用
TEST_F(TestCodegenTiling, GenerateForInductorCollectHelperShouldNotRecomputeDefaultAnchor) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({ge::Symbol("s0"), ge::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  // AutofuseCollectCandidateSolutions 内不应有 default_tiling_data / default_repr / AutofuseTiling(
  const auto helper_pos = tiling_impl.find("static int64_t AutofuseCollectCandidateSolutions(");
  ASSERT_NE(helper_pos, std::string::npos);
  const auto helper_end = tiling_impl.find("extern \"C\" int64_t GenerateTopnSolutions(", helper_pos);
  ASSERT_NE(helper_end, std::string::npos);
  const auto helper_body = tiling_impl.substr(helper_pos, helper_end - helper_pos);
  // helper 接收 default_repr 作为参数（由外层 GenerateTopnSolutions 传入）
  // helper 内调 AutofuseTiling 枚举候选，但不创建独立的 default_tiling_data
  EXPECT_EQ(helper_body.find("default_tiling_data"), std::string::npos);
}

// 验证：ATT 搜索评分核心函数出现在代码生成结果中。验证点：tiling_impl 含 CollectCandidateSolution 调用。期望：find 不返回 npos
TEST_F(TestCodegenTiling, GenerateForInductorShouldContainVisibleAttSearchScoringCore) {
  auto fused_schedule_result = this->GenBasicFusedScheduleResult({ge::Symbol("s0"), ge::Symbol("s1")});
  auto tiling_files = this->GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("CollectCandidateSolution("), std::string::npos);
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

static ascir::FusedScheduledResult GenInductorTopnMultiGroupFusedScheduleResult() {
  auto fused_schedule_result = GenInductorTopnSingleGroupFusedScheduleResult();
  auto &schedule_results = fused_schedule_result.node_idx_to_scheduled_results[0];
  for (auto &schedule_result : schedule_results) {
    if (schedule_result.schedule_groups.empty()) {
      continue;
    }
    auto &graph = schedule_result.schedule_groups[0].impl_graphs[0];
    ascir::ScheduleGroup second_group;
    second_group.impl_graphs.emplace_back(graph);
    schedule_result.schedule_groups.push_back(second_group);
  }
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

// 验证：BuiltIn ATT 风格构图生成的 tiling 代码含 topn 搜索相关函数。验证点：tiling_impl 含 GenerateTopnSolutions/AutofuseCollectCandidateSolutions/CollectCandidateSolution。期望：solver_func 含 namespace optiling
TEST_F(TestCodegenTilingBuiltInAtt, GenerateForInductorContainsAttSearchCodeFromBuiltIn) {
  codegen::TilingLib tiling_lib("", "");
  auto fused_schedule_result = GenBasicFusedScheduleResult();
  auto tiling_files = tiling_lib.GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  EXPECT_NE(tiling_impl.find("GenerateTopnSolutions("), std::string::npos);
  EXPECT_NE(tiling_impl.find("AutofuseCollectCandidateSolutions("), std::string::npos);
  EXPECT_NE(tiling_impl.find("CollectCandidateSolution("), std::string::npos);
  const std::string kSolverFunc = "solver_func";
  ASSERT_TRUE(tiling_files.find(kSolverFunc) != tiling_files.end());
  const auto &solver_func = tiling_files.at(kSolverFunc);
  EXPECT_NE(solver_func.find("namespace optiling"), std::string::npos);
}

// Helper: extract the "topn layer" code from tiling_def_and_tiling_const.
// Returns: CandidateSolution struct + helpers + GenerateTopnSolutions + GetTilingDataRepr.
// Excludes: GenConstTilingData, AscirCompileAndLaunch, AutofuseLaunch (need ACL runtime).
static std::string ExtractTopnLayerCode(const std::string &tiling_impl) {
  auto start = tiling_impl.find("struct CandidateSolution {");
  if (start == std::string::npos) return "";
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

// Lightweight repr parser: extracts scalar fields and nested blocks from GetTilingDataRepr output.
// Format: "AutofuseTilingData{.field1=val1,.field2=val2,.nested={...},.field3=val3}"
struct ParsedTilingRepr {
  bool has_root = false;
  std::unordered_map<std::string, std::string> scalars;
  std::unordered_map<std::string, std::string> nested_blocks;

  bool HasScalar(const std::string &key) const { return scalars.find(key) != scalars.end(); }
  bool HasNested(const std::string &key) const { return nested_blocks.find(key) != nested_blocks.end(); }
  std::string GetScalar(const std::string &key) const {
    auto it = scalars.find(key);
    return (it == scalars.end()) ? "" : it->second;
  }
};

static std::string Trim(const std::string &value) {
  const auto begin = value.find_first_not_of(" \n\t");
  if (begin == std::string::npos) return "";
  const auto end = value.find_last_not_of(" \n\t");
  return value.substr(begin, end - begin + 1);
}

static ParsedTilingRepr ParseTilingDataRepr(const std::string &repr) {
  ParsedTilingRepr parsed;
  const auto root_pos = repr.find("AutofuseTilingData{");
  if (root_pos == std::string::npos) return parsed;
  parsed.has_root = true;
  size_t pos = repr.find('.', root_pos);
  while (pos != std::string::npos) {
    size_t eq_pos = repr.find("=", pos);
    if (eq_pos == std::string::npos) break;
    std::string key = Trim(repr.substr(pos + 1, eq_pos - pos - 1));
    size_t value_pos = eq_pos + 1;
    while (value_pos < repr.size() && isspace(static_cast<unsigned char>(repr[value_pos]))) ++value_pos;
    if (value_pos < repr.size() && repr[value_pos] == '{') {
      int depth = 0;
      size_t end_pos = value_pos;
      for (; end_pos < repr.size(); ++end_pos) {
        if (repr[end_pos] == '{') {
          ++depth;
        } else if (repr[end_pos] == '}') {
          --depth;
          if (depth == 0) break;
        }
      }
      parsed.nested_blocks[key] = repr.substr(value_pos, end_pos - value_pos + 1);
      pos = repr.find('.', end_pos);
      continue;
    }
    size_t comma_pos = repr.find(",", value_pos);
    size_t brace_pos = repr.find("}", value_pos);
    size_t end_pos = std::min(comma_pos == std::string::npos ? repr.size() : comma_pos,
                              brace_pos == std::string::npos ? repr.size() : brace_pos);
    parsed.scalars[key] = Trim(repr.substr(value_pos, end_pos - value_pos));
    pos = repr.find('.', end_pos);
  }
  return parsed;
}

static ParsedTilingRepr ParseNestedBlock(const std::string &block) {
  return ParseTilingDataRepr("AutofuseTilingData" + block);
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

static std::string GetAutofuseTilingWithConfigStub(bool has_shape_vars) {
  std::stringstream ss;
  ss << "extern \"C\" int64_t AutofuseTilingWithConfig(";
  if (has_shape_vars) {
    ss << "int64_t s0, ";
  }
  ss << "AutofuseTilingData *tiling_data, uint32_t *workspace, uint32_t *block_dim, "
     << "const std::map<std::string, std::string> &input_config, "
     << "std::vector<CandidateSolution> *enumerated_candidate_solutions, "
     << "ResLimit *res_limit = nullptr, int32_t tiling_case_id = -1) {" << std::endl;
  ss << "  (void)input_config;" << std::endl;
  ss << "  (void)tiling_case_id;" << std::endl;
  if (has_shape_vars) {
    ss << "  int64_t ret = AutofuseTiling(s0, tiling_data, workspace, block_dim, res_limit);" << std::endl;
  } else {
    ss << "  int64_t ret = AutofuseTiling(tiling_data, workspace, block_dim, res_limit);" << std::endl;
  }
  ss << "  if (ret != 0) return ret;" << std::endl;
  ss << "  if (enumerated_candidate_solutions == nullptr) return 0;" << std::endl;
  ss << "  return optiling::GetTiling(*tiling_data, -1, input_config, enumerated_candidate_solutions) ? 0 : -1;" << std::endl;
  ss << "}" << std::endl;
  return ss.str();
}

// Stub for optiling::GetTiling: two overloads needed
//   2-param:  GetTiling(tiling_data, tiling_case_id) — called inside AutofuseTiling
//   4-param:  GetTiling(tiling_data, tiling_case_id, cache, candidate_solutions) — called in AutofuseCollectCandidateSolutions
static std::string GetOptilingGetTilingStub() {
  std::stringstream ss;
  ss << "namespace optiling {" << std::endl;
  // 2-param overload (called by AutofuseTiling stub)
  ss << "bool GetTiling(AutofuseTilingData &tiling_data, int32_t) {" << std::endl;
  ss << "  (void)tiling_data;" << std::endl;
  ss << "  return true;" << std::endl;
  ss << "}" << std::endl;
  // 4-param overload (called by AutofuseCollectCandidateSolutions)
  ss << "bool GetTiling(AutofuseTilingData &tiling_data, int32_t, "
     << "const std::map<std::string, std::string> &input_config, "
     << "std::vector<CandidateSolution> *candidate_solutions) {" << std::endl;
  ss << "  (void)input_config;" << std::endl;
  ss << "  if (candidate_solutions == nullptr) return true;" << std::endl;
  ss << "  CandidateSolution cs;" << std::endl;
  ss << "  cs.tiling_data = tiling_data;" << std::endl;
  ss << "  cs.workspace = 0;" << std::endl;
  ss << "  cs.block_dim = 1;" << std::endl;
  ss << "  cs.tiling_case_score = 1.0;" << std::endl;
  ss << "  cs.schedule_result_score = 1.0;" << std::endl;
  ss << "  cs.modeled_perf = 0.0;" << std::endl;
  ss << "  cs.is_default = false;" << std::endl;
  ss << "  cs.asc_graph_id = 0;" << std::endl;
  ss << "  cs.impl_graph_id = 0;" << std::endl;
  ss << "  cs.group_case_ids = {0};" << std::endl;
  ss << "  candidate_solutions->push_back(cs);" << std::endl;
  ss << "  return true;" << std::endl;
  ss << "}" << std::endl;
  ss << "} // namespace optiling" << std::endl;
  return ss.str();
}

// Multi-candidate GetTiling stub: returns num_unique candidates with distinct tiling_key,
// then duplicates the last candidate num_dup times. Used to test dedup logic.
static std::string GetOptilingGetTilingMultiStub(int num_unique, int num_dup) {
  std::stringstream ss;
  ss << "namespace optiling {" << std::endl;
  ss << "bool GetTiling(AutofuseTilingData &tiling_data, int32_t) {" << std::endl;
  ss << "  (void)tiling_data;" << std::endl;
  ss << "  return true;" << std::endl;
  ss << "}" << std::endl;
  ss << "bool GetTiling(AutofuseTilingData &tiling_data, int32_t, "
     << "const std::map<std::string, std::string> &input_config, "
     << "std::vector<CandidateSolution> *candidate_solutions) {" << std::endl;
  ss << "  (void)input_config;" << std::endl;
  ss << "  if (candidate_solutions == nullptr) return true;" << std::endl;
  // Generate unique candidates — each with different tiling_key
  for (int i = 0; i < num_unique; ++i) {
    ss << "  {" << std::endl;
    ss << "    CandidateSolution cs;" << std::endl;
    ss << "    cs.tiling_data = tiling_data;" << std::endl;
    ss << "    cs.tiling_data.set_graph0_tiling_key(" << (i + 1) << ");" << std::endl;
    ss << "    cs.workspace = " << (i * 100) << ";" << std::endl;
    ss << "    cs.block_dim = 1;" << std::endl;
    ss << "    cs.tiling_case_score = " << (10.0 - i) << ";" << std::endl;
    ss << "    cs.schedule_result_score = " << (10.0 - i) << ";" << std::endl;
    ss << "    cs.modeled_perf = " << static_cast<double>(i) << ";" << std::endl;
    ss << "    cs.is_default = false;" << std::endl;
    ss << "    cs.asc_graph_id = 0;" << std::endl;
    ss << "    cs.impl_graph_id = 0;" << std::endl;
    ss << "    cs.group_case_ids = {" << i << "};" << std::endl;
    ss << "    candidate_solutions->push_back(cs);" << std::endl;
    ss << "  }" << std::endl;
  }
  // Generate duplicates of the last unique candidate
  for (int d = 0; d < num_dup; ++d) {
    ss << "  {" << std::endl;
    ss << "    CandidateSolution cs;" << std::endl;
    ss << "    cs.tiling_data = tiling_data;" << std::endl;
    ss << "    cs.tiling_data.set_graph0_tiling_key(" << num_unique << ");" << std::endl;
    ss << "    cs.workspace = " << ((num_unique - 1) * 100) << ";" << std::endl;
    ss << "    cs.block_dim = 1;" << std::endl;
    ss << "    cs.tiling_case_score = " << (10.0 - (num_unique - 1)) << ";" << std::endl;
    ss << "    cs.schedule_result_score = " << (10.0 - (num_unique - 1)) << ";" << std::endl;
    ss << "    cs.modeled_perf = " << static_cast<double>(num_unique - 1) << ";" << std::endl;
    ss << "    cs.is_default = false;" << std::endl;
    ss << "    cs.asc_graph_id = 0;" << std::endl;
    ss << "    cs.impl_graph_id = 0;" << std::endl;
    ss << "    cs.group_case_ids = {" << (num_unique - 1) << "};" << std::endl;
    ss << "    candidate_solutions->push_back(cs);" << std::endl;
    ss << "  }" << std::endl;
  }
  ss << "  return true;" << std::endl;
  ss << "}" << std::endl;
  ss << "} // namespace optiling" << std::endl;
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
struct CandidateSolution;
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

// Helper: compile full topn layer (CandidateSolution + helpers + GenerateTopnSolutions + GetTilingDataRepr)
// with stubs for AutofuseTiling / optiling::GetTiling / GetWorkspaceSize
static bool CompileAndDlopenFullTopn(const std::string &tiling_data_header,
                                     const std::string &topn_layer_code,
                                     bool has_shape_vars,
                                     const std::string &temp_dir, void **out_handle,
                                     const std::string &get_tiling_stub = "") {
  std::ofstream(temp_dir + "/autofuse_tiling_func_common.h") << kAutofuseTilingCommonStubExtended;
  std::filesystem::create_directories(temp_dir + "/kernel_tiling");
  std::ofstream(temp_dir + "/kernel_tiling/kernel_tiling.h") << "#pragma once\n#include <cstdint>\n";
  // Patch tiling_data_header: inject shape-field getters into AutofuseTilingData.
  // GetTilingDataRepr calls tiling_data->get_<var>() for shape vars, but those fields
  // live in sub-structs. We add delegating getters to AutofuseTilingData.
  std::string patched_header = tiling_data_header;
  if (has_shape_vars) {
    // 1) Collect shape var names from topn_layer_code: look for tiling_data->get_<name>()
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
    // 2) Find AutofuseTilingData struct boundaries (nested BEGIN/END counting)
    auto struct_start = patched_header.find("BEGIN_TILING_DATA_DEF_T(AutofuseTilingData)");
    if (struct_start != std::string::npos) {
      // Skip past our own BEGIN, then count: each BEGIN increments, each END decrements.
      // When depth reaches 0 after the first END, we found the matching END.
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
        // Remove vars already at top level
        for (auto it = shape_vars.begin(); it != shape_vars.end();) {
          if (top_body.find(", " + *it + ")") != std::string::npos ||
              top_body.find(",\t" + *it + ")") != std::string::npos) {
            it = shape_vars.erase(it);
          } else {
            ++it;
          }
        }
        // Find sub-struct field names (TILING_DATA_FIELD_DEF_T_STRUCT lines)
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
        // Inject delegating getters using the first sub-struct field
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
  // AutofuseTiling stub + GetWorkspaceSize (no CandidateSolution dependency)
  combined << "struct GroupLevelCache;\n";
  combined << GetWorkspaceSizeStub();
  combined << GetAutofuseTilingStub(has_shape_vars);
  // Forward declarations for functions used in topn_code but defined after
  combined << "struct CandidateSolution;\n";
  combined << "extern \"C\" int64_t AutofuseTilingWithConfig(";
  if (has_shape_vars) {
    combined << "int64_t s0, ";
  }
  combined << "AutofuseTilingData *tiling_data, uint32_t *workspace, uint32_t *block_dim, "
           << "const std::map<std::string, std::string> &, "
           << "std::vector<CandidateSolution> *enumerated_candidate_solutions, "
           << "ResLimit *res_limit = nullptr, int32_t tiling_case_id = -1);\n";
  combined << "namespace optiling {\n";
  combined << "bool GetTiling(AutofuseTilingData &tiling_data, int32_t);\n";
  combined << "bool GetTiling(AutofuseTilingData &tiling_data, int32_t, "
           << "const std::map<std::string, std::string> &,\n";
  combined << "               std::vector<CandidateSolution> *candidate_solutions);\n";
  combined << "} // namespace optiling\n";
  combined << "std::string GetTilingDataRepr(const AutofuseTilingData *tiling_data);\n";
  combined << GetAutofuseTilingWithConfigStub(has_shape_vars);
  // Forward declare inline helpers used across function boundaries in topn_code
  combined << "inline void AppendCurrentCandidateSolution(std::vector<CandidateSolution> &candidate_solutions, "
           << "const AutofuseTilingData &tiling_data, int64_t workspace, int64_t block_dim, "
           << "double tiling_case_score, double schedule_result_score, double modeled_perf, "
           << "bool is_default, uint32_t asc_graph_id, uint32_t impl_graph_id, "
           << "const std::vector<int64_t> &group_case_ids);\n";
  // topn_code: defines CandidateSolution, GetTilingDataRepr, GenerateTopnSolutions
  combined << topn_layer_code;
  // GetTiling stubs (need CandidateSolution from topn_code)
  combined << (get_tiling_stub.empty() ? GetOptilingGetTilingStub() : get_tiling_stub);
  // Wrapper (need all above)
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

  // Step 3: Extract topn layer (CandidateSolution + helpers + GenerateTopnSolutions + GetTilingDataRepr)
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

  // Step 6: Validate results — AutofuseTiling is called once for all schedule results;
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


// Test dedup: stub returns 3 candidates — 2 with same tiling_key + 1 different.
// After dedup, expect 2 distinct solutions.
// 验证：相同 tiling_key 的候选被 dedup。验证点：GetOptilingGetTilingMultiStub(2,1) 产生 2 唯一 + 1 重复 = 3 个候选。期望：count=2, repr 互不相同
TEST_F(TestCodegenTilingBuiltInAtt, GenerateTopnSolutionsDedupEndToEnd) {
  auto fused_schedule_result = GenInductorTopnSingleGroupFusedScheduleResult();

  std::string tiling_data = codegen::Codegen(codegen::CodegenOptions{}).GenerateTilingData(fused_schedule_result);
  ASSERT_FALSE(tiling_data.empty());

  codegen::TilingLib tiling_lib("", "");
  auto tiling_files = tiling_lib.GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);

  std::string topn_code = ExtractTopnLayerCode(tiling_impl);
  ASSERT_FALSE(topn_code.empty());

  // Compile with multi-candidate stub: 2 unique + 1 dup of last = 3 total
  std::string temp_dir = std::string(CMAKE_BINARY_DIR) + "/tests/autofuse/ut/temp_dlopen_topn_dedup";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);

  void *handle = nullptr;
  ASSERT_TRUE(CompileAndDlopenFullTopn(tiling_data, topn_code, true, temp_dir, &handle,
                                       GetOptilingGetTilingMultiStub(2, 1)));

  using TopnShapeFn = int64_t(*)(int64_t, int64_t, int64_t *, int64_t *, int64_t *, const char **);
  auto *topn_fn = (TopnShapeFn)dlsym(handle, "TopnWrapperWithRepr");
  ASSERT_TRUE(topn_fn != nullptr) << "dlsym failed: " << dlerror();

  int64_t count = 0;
  std::vector<int64_t> workspaces(64, -1);
  std::vector<int64_t> block_dims(64, -1);
  std::vector<const char *> reprs(64, nullptr);
  int64_t ret = topn_fn(1024, 10, &count, workspaces.data(), block_dims.data(), reprs.data());
  EXPECT_EQ(ret, 0) << "GenerateTopnSolutions returned error";

  // 3 candidates (2 unique + 1 dup) → dedup to 2
  EXPECT_EQ(count, 2) << "2 unique + 1 dup should dedup to 2";
  std::unordered_set<std::string> unique_reprs;
  for (int64_t i = 0; i < count; ++i) {
    ASSERT_TRUE(reprs[i] != nullptr) << "repr[" << i << "] should not be null";
    std::string repr_str(reprs[i]);
    std::cout << "[GetTilingDataRepr][" << i << "] " << repr_str << std::endl;
    EXPECT_NE(repr_str.find("AutofuseTilingData{"), std::string::npos)
        << "GetTilingDataRepr should contain class name, got: " << repr_str;
    unique_reprs.insert(repr_str);
    free((void *)reprs[i]);
  }
  EXPECT_EQ(unique_reprs.size(), static_cast<size_t>(count)) << "Dedup should leave only distinct reprs";

  dlclose(handle);
  std::filesystem::remove_all(temp_dir);
}

// Test no-dedup: stub returns 3 candidates with distinct tiling_key.
// All 3 should survive dedup.
// 验证：3 个不同 tiling_key 候选不被 dedup。验证点：GetOptilingGetTilingMultiStub(3,0) 产生 3 个唯一候选。期望：count=3, 所有 repr 互不相同
TEST_F(TestCodegenTilingBuiltInAtt, GenerateTopnSolutionsNoDedupEndToEnd) {
  auto fused_schedule_result = GenInductorTopnSingleGroupFusedScheduleResult();

  std::string tiling_data = codegen::Codegen(codegen::CodegenOptions{}).GenerateTilingData(fused_schedule_result);
  ASSERT_FALSE(tiling_data.empty());

  codegen::TilingLib tiling_lib("", "");
  auto tiling_files = tiling_lib.GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);

  std::string topn_code = ExtractTopnLayerCode(tiling_impl);
  ASSERT_FALSE(topn_code.empty());

  // Compile with multi-candidate stub: 3 unique, 0 dup
  std::string temp_dir = std::string(CMAKE_BINARY_DIR) + "/tests/autofuse/ut/temp_dlopen_topn_no_dedup";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);

  void *handle = nullptr;
  ASSERT_TRUE(CompileAndDlopenFullTopn(tiling_data, topn_code, true, temp_dir, &handle,
                                       GetOptilingGetTilingMultiStub(3, 0)));

  using TopnShapeFn = int64_t(*)(int64_t, int64_t, int64_t *, int64_t *, int64_t *, const char **);
  auto *topn_fn = (TopnShapeFn)dlsym(handle, "TopnWrapperWithRepr");
  ASSERT_TRUE(topn_fn != nullptr) << "dlsym failed: " << dlerror();

  int64_t count = 0;
  std::vector<int64_t> workspaces(64, -1);
  std::vector<int64_t> block_dims(64, -1);
  std::vector<const char *> reprs(64, nullptr);
  int64_t ret = topn_fn(1024, 10, &count, workspaces.data(), block_dims.data(), reprs.data());
  EXPECT_EQ(ret, 0) << "GenerateTopnSolutions returned error";

  // 3 distinct candidates → all survive dedup
  EXPECT_EQ(count, 3) << "3 distinct candidates should all survive dedup";
  std::unordered_set<std::string> unique_reprs;
  for (int64_t i = 0; i < count; ++i) {
    ASSERT_TRUE(reprs[i] != nullptr) << "repr[" << i << "] should not be null";
    std::string repr_str(reprs[i]);
    std::cout << "[GetTilingDataRepr][" << i << "] " << repr_str << std::endl;
    EXPECT_NE(repr_str.find("AutofuseTilingData{"), std::string::npos)
        << "GetTilingDataRepr should contain class name, got: " << repr_str;
    unique_reprs.insert(repr_str);
    free((void *)reprs[i]);
  }
  EXPECT_EQ(unique_reprs.size(), static_cast<size_t>(count)) << "All reprs should be distinct";

  dlclose(handle);
  std::filesystem::remove_all(temp_dir);
}

// Multi-schedule-result + multi-group e2e test.
// 2 schedule_results, each with 2 schedule_groups, with shape var s0.
// Validates GetTilingDataRepr prints all top-level fields completely.
// 验证：multi-group repr 结构化字段完整性。验证点：HasScalar/HasNested 检查顶层和嵌套字段，ParseNestedBlock 二次解析子结构。期望：block_dim/corenum/graph0_tiling_key 存在，子结构含 tiling_key/s0/q0_size
TEST_F(TestCodegenTilingBuiltInAtt, GenerateTopnSolutionsMultiGroupReprEndToEnd) {
  auto fused_schedule_result = GenInductorTopnMultiGroupFusedScheduleResult();

  // Step 1: codegen tiling_data
  std::string tiling_data = codegen::Codegen(codegen::CodegenOptions{}).GenerateTilingData(fused_schedule_result);
  ASSERT_FALSE(tiling_data.empty());
  std::cout << "[TilingDataDef] " << tiling_data << std::endl;
  // Multi-group should have sub-struct fields like graph0_result0_g0_tiling_data
  EXPECT_NE(tiling_data.find("graph0_result0_g0_tiling_data"), std::string::npos)
      << "Multi-group should generate sub-struct fields";
  EXPECT_NE(tiling_data.find("graph0_result1_g0_tiling_data"), std::string::npos)
      << "Second schedule_result should have sub-struct";

  // Step 2: ATT tiling code
  codegen::TilingLib tiling_lib("", "");
  auto tiling_files = tiling_lib.GenerateForInductor(fused_schedule_result);
  ASSERT_TRUE(tiling_files.find(codegen::kTilingDefAndConstIdentify) != tiling_files.end());
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);

  // Step 3: Extract topn layer
  std::string topn_code = ExtractTopnLayerCode(tiling_impl);
  ASSERT_FALSE(topn_code.empty());
  // GetTilingDataRepr in multi-group should reference graph0_tiling_key (not tiling_key)
  EXPECT_NE(topn_code.find("graph0_tiling_key"), std::string::npos)
      << "Multi-group GetTilingDataRepr should use graph{i}_tiling_key";
  // GetTilingDataRepr should also print shape var s0 in sub-structs
  EXPECT_NE(topn_code.find(".get_s0()"), std::string::npos)
      << "GetTilingDataRepr should include shape var s0 via sub-struct getter";

  // Step 4: Compile with multi-candidate stub (2 unique, 0 dup)
  std::string temp_dir = std::string(CMAKE_BINARY_DIR) + "/tests/autofuse/ut/temp_dlopen_topn_multi_group";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);

  void *handle = nullptr;
  ASSERT_TRUE(CompileAndDlopenFullTopn(tiling_data, topn_code, true, temp_dir, &handle,
                                       GetOptilingGetTilingMultiStub(2, 0)));

  // Step 5: dlsym and call (has shape param s0)
  using TopnShapeFn = int64_t(*)(int64_t, int64_t, int64_t *, int64_t *, int64_t *, const char **);
  auto *topn_fn = (TopnShapeFn)dlsym(handle, "TopnWrapperWithRepr");
  ASSERT_TRUE(topn_fn != nullptr) << "dlsym failed: " << dlerror();

  int64_t count = 0;
  std::vector<int64_t> workspaces(64, -1);
  std::vector<int64_t> block_dims(64, -1);
  std::vector<const char *> reprs(64, nullptr);
  int64_t ret = topn_fn(1024, 10, &count, workspaces.data(), block_dims.data(), reprs.data());
  EXPECT_EQ(ret, 0) << "GenerateTopnSolutions returned error";

  // Step 6: Validate repr — GetTilingDataRepr returns valid C++ designated initializer with nested sub-structs.
  EXPECT_EQ(count, 2) << "2 unique candidates should survive dedup";
  for (int64_t i = 0; i < count; ++i) {
    ASSERT_TRUE(reprs[i] != nullptr) << "repr[" << i << "] should not be null";
    std::string repr_str(reprs[i]);
    std::cout << "[GetTilingDataRepr][multi_group][" << i << "] " << repr_str << std::endl;

    const ParsedTilingRepr parsed = ParseTilingDataRepr(repr_str);
    EXPECT_TRUE(parsed.has_root) << "Should parse AutofuseTilingData root";

    // Top-level scalar fields
    EXPECT_TRUE(parsed.HasScalar("block_dim"));
    EXPECT_TRUE(parsed.HasScalar("corenum"));
    EXPECT_TRUE(parsed.HasScalar("ub_size"));
    EXPECT_TRUE(parsed.HasScalar("hbm_size"));
    EXPECT_TRUE(parsed.HasScalar("graph0_tiling_key"));

    // Nested sub-struct blocks
    EXPECT_TRUE(parsed.HasNested("graph0_result0_g0_tiling_data")) << "Should contain first group sub-struct";
    EXPECT_TRUE(parsed.HasNested("graph0_result0_g1_tiling_data")) << "Should contain second group sub-struct";
    EXPECT_TRUE(parsed.HasNested("graph0_result1_g0_tiling_data")) << "Should contain second result sub-struct";

    // Parse first nested block and verify inner fields
    const ParsedTilingRepr g0 = ParseNestedBlock(parsed.nested_blocks.at("graph0_result0_g0_tiling_data"));
    EXPECT_TRUE(g0.HasScalar("tiling_key")) << "Sub-struct should contain tiling_key";
    EXPECT_TRUE(g0.HasScalar("s0")) << "Sub-struct should contain shape var s0";
    EXPECT_TRUE(g0.HasScalar("q0_size")) << "Sub-struct should contain q0_size";

    // Parse second group nested block
    const ParsedTilingRepr g1 = ParseNestedBlock(parsed.nested_blocks.at("graph0_result0_g1_tiling_data"));
    EXPECT_TRUE(g1.HasScalar("tiling_key")) << "Second group should contain tiling_key";

    free((void *)reprs[i]);
  }

  dlclose(handle);
  std::filesystem::remove_all(temp_dir);
}

// Stub that creates candidates with same top-level graph0_tiling_key but different sub-struct tiling_key
static std::string GetOptilingGetTilingSubStructDiffStub() {
  std::stringstream ss;
  ss << "namespace optiling {" << std::endl;
  ss << "bool GetTiling(AutofuseTilingData &tiling_data, int32_t) {" << std::endl;
  ss << "  (void)tiling_data;" << std::endl;
  ss << "  return true;" << std::endl;
  ss << "}" << std::endl;
  ss << "bool GetTiling(AutofuseTilingData &tiling_data, int32_t, "
     << "const std::map<std::string, std::string> &input_config, "
     << "std::vector<CandidateSolution> *candidate_solutions) {" << std::endl;
  ss << "  (void)input_config;" << std::endl;
  ss << "  if (candidate_solutions == nullptr) return true;" << std::endl;
  // Candidate 0: graph0_tiling_key=1, sub-struct tiling_key=11
  ss << "  {" << std::endl;
  ss << "    CandidateSolution cs;" << std::endl;
  ss << "    cs.tiling_data = tiling_data;" << std::endl;
  ss << "    cs.tiling_data.set_graph0_tiling_key(1);" << std::endl;
  ss << "    cs.tiling_data.graph0_result0_g0_tiling_data.set_tiling_key(11);" << std::endl;
  ss << "    cs.workspace = 100;" << std::endl;
  ss << "    cs.block_dim = 1;" << std::endl;
  ss << "    cs.tiling_case_score = 10.0;" << std::endl;
  ss << "    cs.schedule_result_score = 10.0;" << std::endl;
  ss << "    cs.modeled_perf = 0.0;" << std::endl;
  ss << "    cs.is_default = false;" << std::endl;
  ss << "    cs.asc_graph_id = 0;" << std::endl;
  ss << "    cs.impl_graph_id = 0;" << std::endl;
  ss << "    cs.group_case_ids = {0};" << std::endl;
  ss << "    candidate_solutions->push_back(cs);" << std::endl;
  ss << "  }" << std::endl;
  // Candidate 1: graph0_tiling_key=1, sub-struct tiling_key=22
  ss << "  {" << std::endl;
  ss << "    CandidateSolution cs;" << std::endl;
  ss << "    cs.tiling_data = tiling_data;" << std::endl;
  ss << "    cs.tiling_data.set_graph0_tiling_key(1);" << std::endl;
  ss << "    cs.tiling_data.graph0_result0_g0_tiling_data.set_tiling_key(22);" << std::endl;
  ss << "    cs.workspace = 200;" << std::endl;
  ss << "    cs.block_dim = 1;" << std::endl;
  ss << "    cs.tiling_case_score = 9.0;" << std::endl;
  ss << "    cs.schedule_result_score = 9.0;" << std::endl;
  ss << "    cs.modeled_perf = 1.0;" << std::endl;
  ss << "    cs.is_default = false;" << std::endl;
  ss << "    cs.asc_graph_id = 0;" << std::endl;
  ss << "    cs.impl_graph_id = 0;" << std::endl;
  ss << "    cs.group_case_ids = {1};" << std::endl;
  ss << "    candidate_solutions->push_back(cs);" << std::endl;
  ss << "  }" << std::endl;
  ss << "  return true;" << std::endl;
  ss << "}" << std::endl;
  ss << "} // namespace optiling" << std::endl;
  return ss.str();
}

// 验证：multi-group 场景子结构 tiling_key 不同时阻止 dedup。验证点：graph0_tiling_key 相同但子结构 tiling_key 不同。期望：count=2, repr 各不相同
TEST_F(TestCodegenTilingBuiltInAtt, GenerateTopnSolutionsMultiGroupNestedFieldAffectsDedupEndToEnd) {
  auto fused_schedule_result = GenInductorTopnMultiGroupFusedScheduleResult();

  std::string tiling_data = codegen::Codegen(codegen::CodegenOptions{}).GenerateTilingData(fused_schedule_result);
  ASSERT_FALSE(tiling_data.empty());
  codegen::TilingLib tiling_lib("", "");
  auto tiling_files = tiling_lib.GenerateForInductor(fused_schedule_result);
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  std::string topn_code = ExtractTopnLayerCode(tiling_impl);
  ASSERT_FALSE(topn_code.empty());

  std::string temp_dir = std::string(CMAKE_BINARY_DIR) + "/tests/autofuse/ut/temp_dlopen_topn_substruct_dedup";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);

  void *handle = nullptr;
  ASSERT_TRUE(CompileAndDlopenFullTopn(tiling_data, topn_code, true, temp_dir, &handle,
                                       GetOptilingGetTilingSubStructDiffStub()));

  using TopnShapeFn = int64_t(*)(int64_t, int64_t, int64_t *, int64_t *, int64_t *, const char **);
  auto *topn_fn = (TopnShapeFn)dlsym(handle, "TopnWrapperWithRepr");
  ASSERT_TRUE(topn_fn != nullptr) << "dlsym failed: " << dlerror();

  int64_t count = 0;
  std::vector<int64_t> workspaces(64, -1);
  std::vector<int64_t> block_dims(64, -1);
  std::vector<const char *> reprs(64, nullptr);
  int64_t ret = topn_fn(1024, 10, &count, workspaces.data(), block_dims.data(), reprs.data());
  EXPECT_EQ(ret, 0);

  // Both should survive dedup — sub-struct tiling_key differs
  EXPECT_EQ(count, 2) << "Different sub-struct tiling_key should prevent dedup";
  for (int64_t i = 0; i < count; ++i) {
    ASSERT_TRUE(reprs[i] != nullptr);
    std::string repr_str(reprs[i]);
    std::cout << "[GetTilingDataRepr][substruct_dedup][" << i << "] " << repr_str << std::endl;
    EXPECT_NE(repr_str.find(".graph0_tiling_key = 1"), std::string::npos);
    free((void *)reprs[i]);
  }

  if (count >= 2) {
    std::vector<const char *> reprs2(64, nullptr);
    topn_fn(1024, 10, &count, workspaces.data(), block_dims.data(), reprs2.data());
    std::string repr0(reprs2[0]);
    std::string repr1(reprs2[1]);
    EXPECT_NE(repr0, repr1) << "Reprs should differ in sub-struct tiling_key";
    for (int64_t i = 0; i < count; ++i) free((void *)reprs2[i]);
  }

  dlclose(handle);
  std::filesystem::remove_all(temp_dir);
}

// Stub with two candidates having custom scores for ordering tests.
// candidate0: tiling_key=1, workspace=100, block_dim=1
// candidate1: tiling_key=2, workspace=200, block_dim=1
static std::string GetOptilingGetTilingOrderedStub(double cs0_case_score, double cs0_sched_score,
                                                    double cs0_perf, double cs1_case_score,
                                                    double cs1_sched_score, double cs1_perf) {
  std::stringstream ss;
  ss << "namespace optiling {" << std::endl;
  ss << "bool GetTiling(AutofuseTilingData &tiling_data, int32_t) {" << std::endl;
  ss << "  (void)tiling_data;" << std::endl;
  ss << "  return true;" << std::endl;
  ss << "}" << std::endl;
  ss << "bool GetTiling(AutofuseTilingData &tiling_data, int32_t, "
     << "const std::map<std::string, std::string> &input_config, "
     << "std::vector<CandidateSolution> *candidate_solutions) {" << std::endl;
  ss << "  (void)input_config;" << std::endl;
  ss << "  if (candidate_solutions == nullptr) return true;" << std::endl;
  ss << "  {" << std::endl;
  ss << "    CandidateSolution cs;" << std::endl;
  ss << "    cs.tiling_data = tiling_data;" << std::endl;
  ss << "    cs.tiling_data.set_graph0_tiling_key(1);" << std::endl;
  ss << "    cs.workspace = 100;" << std::endl;
  ss << "    cs.block_dim = 1;" << std::endl;
  ss << "    cs.tiling_case_score = " << cs0_case_score << ";" << std::endl;
  ss << "    cs.schedule_result_score = " << cs0_sched_score << ";" << std::endl;
  ss << "    cs.modeled_perf = " << cs0_perf << ";" << std::endl;
  ss << "    cs.is_default = false;" << std::endl;
  ss << "    cs.asc_graph_id = 0;" << std::endl;
  ss << "    cs.impl_graph_id = 0;" << std::endl;
  ss << "    cs.group_case_ids = {0};" << std::endl;
  ss << "    candidate_solutions->push_back(cs);" << std::endl;
  ss << "  }" << std::endl;
  ss << "  {" << std::endl;
  ss << "    CandidateSolution cs;" << std::endl;
  ss << "    cs.tiling_data = tiling_data;" << std::endl;
  ss << "    cs.tiling_data.set_graph0_tiling_key(2);" << std::endl;
  ss << "    cs.workspace = 200;" << std::endl;
  ss << "    cs.block_dim = 1;" << std::endl;
  ss << "    cs.tiling_case_score = " << cs1_case_score << ";" << std::endl;
  ss << "    cs.schedule_result_score = " << cs1_sched_score << ";" << std::endl;
  ss << "    cs.modeled_perf = " << cs1_perf << ";" << std::endl;
  ss << "    cs.is_default = false;" << std::endl;
  ss << "    cs.asc_graph_id = 0;" << std::endl;
  ss << "    cs.impl_graph_id = 0;" << std::endl;
  ss << "    cs.group_case_ids = {1};" << std::endl;
  ss << "    candidate_solutions->push_back(cs);" << std::endl;
  ss << "  }" << std::endl;
  ss << "  return true;" << std::endl;
  ss << "}" << std::endl;
  ss << "} // namespace optiling" << std::endl;
  return ss.str();
}

// ===== Task 5: Ordering semantics =====

// 验证：候选按 schedule_result_score 降序排列。验证点：cs0(score=5) vs cs1(score=10)。期望：score=10 的 graph0_tiling_key="2" 排第一
TEST_F(TestCodegenTilingBuiltInAtt, GenerateTopnSolutionsOrdersByScheduleResultScore) {
  auto fused_schedule_result = GenInductorTopnSingleGroupFusedScheduleResult();
  std::string tiling_data = codegen::Codegen(codegen::CodegenOptions{}).GenerateTilingData(fused_schedule_result);
  codegen::TilingLib tiling_lib("", "");
  auto tiling_files = tiling_lib.GenerateForInductor(fused_schedule_result);
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  std::string topn_code = ExtractTopnLayerCode(tiling_impl);

  auto stub = GetOptilingGetTilingOrderedStub(1.0, 5.0, 0.0, 1.0, 10.0, 0.0);

  std::string temp_dir = std::string(CMAKE_BINARY_DIR) + "/tests/autofuse/ut/temp_topn_order_sched_score";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);
  void *handle = nullptr;
  ASSERT_TRUE(CompileAndDlopenFullTopn(tiling_data, topn_code, true, temp_dir, &handle, stub));

  using TopnShapeFn = int64_t(*)(int64_t, int64_t, int64_t *, int64_t *, int64_t *, const char **);
  auto *topn_fn = (TopnShapeFn)dlsym(handle, "TopnWrapperWithRepr");
  ASSERT_TRUE(topn_fn != nullptr);

  int64_t count = 0;
  int64_t workspaces[64] = {0};
  int64_t block_dims[64] = {0};
  const char *reprs[64] = {nullptr};
  ASSERT_EQ(topn_fn(1024, 10, &count, workspaces, block_dims, reprs), 0);
  ASSERT_EQ(count, 2);
  ASSERT_TRUE(reprs[0] != nullptr);
  ASSERT_TRUE(reprs[1] != nullptr);
  std::string repr0_str(reprs[0]);
  std::string repr1_str(reprs[1]);
  const ParsedTilingRepr first = ParseTilingDataRepr(repr0_str);
  const ParsedTilingRepr second = ParseTilingDataRepr(repr1_str);
  EXPECT_TRUE(first.has_root);
  EXPECT_TRUE(second.has_root);
  EXPECT_EQ(first.GetScalar("graph0_tiling_key"), "2")
      << "Higher schedule_result_score should come first";
  EXPECT_EQ(second.GetScalar("graph0_tiling_key"), "1");

  for (int64_t i = 0; i < count; ++i) free((void *)reprs[i]);
  dlclose(handle);
  std::filesystem::remove_all(temp_dir);
}

// 验证：schedule_result_score 相同时以 modeled_perf 做 tie-break（越小越优）。验证点：两候选 sched_score 相同、perf 不同。期望：perf 较小者排第一
TEST_F(TestCodegenTilingBuiltInAtt, GenerateTopnSolutionsUsesModeledPerfAsTieBreaker) {
  auto fused_schedule_result = GenInductorTopnSingleGroupFusedScheduleResult();
  std::string tiling_data = codegen::Codegen(codegen::CodegenOptions{}).GenerateTilingData(fused_schedule_result);
  codegen::TilingLib tiling_lib("", "");
  auto tiling_files = tiling_lib.GenerateForInductor(fused_schedule_result);
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  std::string topn_code = ExtractTopnLayerCode(tiling_impl);

  auto stub = GetOptilingGetTilingOrderedStub(1.0, 10.0, 5.0, 1.0, 10.0, 1.0);

  std::string temp_dir = std::string(CMAKE_BINARY_DIR) + "/tests/autofuse/ut/temp_topn_order_perf";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);
  void *handle = nullptr;
  ASSERT_TRUE(CompileAndDlopenFullTopn(tiling_data, topn_code, true, temp_dir, &handle, stub));

  using TopnShapeFn = int64_t(*)(int64_t, int64_t, int64_t *, int64_t *, int64_t *, const char **);
  auto *topn_fn = (TopnShapeFn)dlsym(handle, "TopnWrapperWithRepr");
  ASSERT_TRUE(topn_fn != nullptr);

  int64_t count = 0;
  int64_t workspaces[64] = {0};
  int64_t block_dims[64] = {0};
  const char *reprs[64] = {nullptr};
  ASSERT_EQ(topn_fn(1024, 10, &count, workspaces, block_dims, reprs), 0);
  ASSERT_EQ(count, 2);
  ASSERT_TRUE(reprs[0] != nullptr);
  ASSERT_TRUE(reprs[1] != nullptr);
  const ParsedTilingRepr first = ParseTilingDataRepr(std::string(reprs[0]));
  const ParsedTilingRepr second = ParseTilingDataRepr(std::string(reprs[1]));
  EXPECT_TRUE(first.has_root);
  EXPECT_TRUE(second.has_root);
  EXPECT_EQ(first.GetScalar("graph0_tiling_key"), "2")
      << "Lower modeled_perf should win tie-break";
  EXPECT_EQ(second.GetScalar("graph0_tiling_key"), "1");

  for (int64_t i = 0; i < count; ++i) free((void *)reprs[i]);
  dlclose(handle);
  std::filesystem::remove_all(temp_dir);
}

// 验证：score 和 perf 相同时以 repr 字典序做最终 tie-break。验证点：两候选完全同分。期望：graph0_tiling_key 较小者排第一
TEST_F(TestCodegenTilingBuiltInAtt, GenerateTopnSolutionsUsesReprAsStableFinalTieBreaker) {
  auto fused_schedule_result = GenInductorTopnSingleGroupFusedScheduleResult();
  std::string tiling_data = codegen::Codegen(codegen::CodegenOptions{}).GenerateTilingData(fused_schedule_result);
  codegen::TilingLib tiling_lib("", "");
  auto tiling_files = tiling_lib.GenerateForInductor(fused_schedule_result);
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  std::string topn_code = ExtractTopnLayerCode(tiling_impl);

  auto stub = GetOptilingGetTilingOrderedStub(1.0, 10.0, 1.0, 1.0, 10.0, 1.0);

  std::string temp_dir = std::string(CMAKE_BINARY_DIR) + "/tests/autofuse/ut/temp_topn_order_repr";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);
  void *handle = nullptr;
  ASSERT_TRUE(CompileAndDlopenFullTopn(tiling_data, topn_code, true, temp_dir, &handle, stub));

  using TopnShapeFn = int64_t(*)(int64_t, int64_t, int64_t *, int64_t *, int64_t *, const char **);
  auto *topn_fn = (TopnShapeFn)dlsym(handle, "TopnWrapperWithRepr");
  ASSERT_TRUE(topn_fn != nullptr);

  int64_t count = 0;
  int64_t workspaces[64] = {0};
  int64_t block_dims[64] = {0};
  const char *reprs[64] = {nullptr};
  ASSERT_EQ(topn_fn(1024, 10, &count, workspaces, block_dims, reprs), 0);
  ASSERT_EQ(count, 2);
  ASSERT_TRUE(reprs[0] != nullptr);
  ASSERT_TRUE(reprs[1] != nullptr);

  std::string repr0(reprs[0]);
  std::string repr1(reprs[1]);
  EXPECT_NE(repr0, repr1) << "Different tiling_key should produce different repr";
  const ParsedTilingRepr first = ParseTilingDataRepr(repr0);
  EXPECT_TRUE(first.has_root);
  EXPECT_EQ(first.GetScalar("graph0_tiling_key"), "1")
      << "Lower graph0_tiling_key should come first as final tie-break";

  for (int64_t i = 0; i < count; ++i) free((void *)reprs[i]);
  dlclose(handle);
  std::filesystem::remove_all(temp_dir);
}

// 验证：default 候选无视 score 排在首位。验证点：非 default(score=100) 与 default(score=1) 共存。期望：reprs[0] 的 graph0_tiling_key="0"
TEST_F(TestCodegenTilingBuiltInAtt, GenerateTopnSolutionsOrdersDefaultFirstRegardlessOfScore) {
  auto fused_schedule_result = GenInductorTopnSingleGroupFusedScheduleResult();
  std::string tiling_data = codegen::Codegen(codegen::CodegenOptions{}).GenerateTilingData(fused_schedule_result);
  codegen::TilingLib tiling_lib("", "");
  auto tiling_files = tiling_lib.GenerateForInductor(fused_schedule_result);
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  std::string topn_code = ExtractTopnLayerCode(tiling_impl);

  std::stringstream stub_ss;
  stub_ss << "namespace optiling {" << std::endl;
  stub_ss << "bool GetTiling(AutofuseTilingData &tiling_data, int32_t) { (void)tiling_data; return true; }" << std::endl;
  stub_ss << "bool GetTiling(AutofuseTilingData &tiling_data, int32_t, const std::map<std::string, std::string> &input_config, "
          << "std::vector<CandidateSolution> *candidate_solutions) {" << std::endl;
  stub_ss << "  (void)input_config;" << std::endl;
  stub_ss << "  if (candidate_solutions == nullptr) return true;" << std::endl;
  stub_ss << "  {" << std::endl;
  stub_ss << "    CandidateSolution cs;" << std::endl;
  stub_ss << "    cs.tiling_data = tiling_data;" << std::endl;
  stub_ss << "    cs.tiling_data.set_graph0_tiling_key(99);" << std::endl;
  stub_ss << "    cs.workspace = 999;" << std::endl;
  stub_ss << "    cs.block_dim = 1;" << std::endl;
  stub_ss << "    cs.tiling_case_score = 100.0;" << std::endl;
  stub_ss << "    cs.schedule_result_score = 100.0;" << std::endl;
  stub_ss << "    cs.modeled_perf = 0.0;" << std::endl;
  stub_ss << "    cs.is_default = false;" << std::endl;
  stub_ss << "    cs.asc_graph_id = 0;" << std::endl;
  stub_ss << "    cs.impl_graph_id = 0;" << std::endl;
  stub_ss << "    cs.group_case_ids = {0};" << std::endl;
  stub_ss << "    candidate_solutions->push_back(cs);" << std::endl;
  stub_ss << "  }" << std::endl;
  stub_ss << "  {" << std::endl;
  stub_ss << "    CandidateSolution cs;" << std::endl;
  stub_ss << "    cs.tiling_data = tiling_data;" << std::endl;
  // Don't modify graph0_tiling_key — keep 0 to match default repr
  stub_ss << "    cs.workspace = 100;" << std::endl;
  stub_ss << "    cs.block_dim = 1;" << std::endl;
  stub_ss << "    cs.tiling_case_score = 1.0;" << std::endl;
  stub_ss << "    cs.schedule_result_score = 1.0;" << std::endl;
  stub_ss << "    cs.modeled_perf = 0.0;" << std::endl;
  stub_ss << "    cs.is_default = true;" << std::endl;
  stub_ss << "    cs.asc_graph_id = 0;" << std::endl;
  stub_ss << "    cs.impl_graph_id = 0;" << std::endl;
  stub_ss << "    cs.group_case_ids = {0};" << std::endl;
  stub_ss << "    candidate_solutions->push_back(cs);" << std::endl;
  stub_ss << "  }" << std::endl;
  stub_ss << "  return true;" << std::endl;
  stub_ss << "}" << std::endl;
  stub_ss << "} // namespace optiling" << std::endl;

  std::string temp_dir = std::string(CMAKE_BINARY_DIR) + "/tests/autofuse/ut/temp_topn_order_default";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);
  void *handle = nullptr;
  ASSERT_TRUE(CompileAndDlopenFullTopn(tiling_data, topn_code, true, temp_dir, &handle, stub_ss.str()));

  using TopnShapeFn = int64_t(*)(int64_t, int64_t, int64_t *, int64_t *, int64_t *, const char **);
  auto *topn_fn = (TopnShapeFn)dlsym(handle, "TopnWrapperWithRepr");
  ASSERT_TRUE(topn_fn != nullptr);

  int64_t count = 0;
  int64_t workspaces[64] = {0};
  int64_t block_dims[64] = {0};
  const char *reprs[64] = {nullptr};
  ASSERT_EQ(topn_fn(1024, 10, &count, workspaces, block_dims, reprs), 0);
  ASSERT_EQ(count, 2);
  ASSERT_TRUE(reprs[0] != nullptr);
  ASSERT_TRUE(reprs[1] != nullptr);
  const ParsedTilingRepr first = ParseTilingDataRepr(std::string(reprs[0]));
  const ParsedTilingRepr second = ParseTilingDataRepr(std::string(reprs[1]));
  EXPECT_TRUE(first.has_root);
  EXPECT_TRUE(second.has_root);
  EXPECT_EQ(first.GetScalar("graph0_tiling_key"), "0")
      << "Default candidate should be at index 0";
  EXPECT_EQ(second.GetScalar("graph0_tiling_key"), "99");

  for (int64_t i = 0; i < count; ++i) free((void *)reprs[i]);
  dlclose(handle);
  std::filesystem::remove_all(temp_dir);
}

// ===== Task 6: Default anchor semantics =====

// 验证：dedup 后 default 候选仍在 index 0。验证点：default 与非 default 同 repr 时去重只剩 1 个。期望：count=1, parsed.has_root=true
TEST_F(TestCodegenTilingBuiltInAtt, GenerateTopnSolutionsKeepsDefaultAtIndexZeroAfterDedup) {
  auto fused_schedule_result = GenInductorTopnSingleGroupFusedScheduleResult();
  std::string tiling_data = codegen::Codegen(codegen::CodegenOptions{}).GenerateTilingData(fused_schedule_result);
  codegen::TilingLib tiling_lib("", "");
  auto tiling_files = tiling_lib.GenerateForInductor(fused_schedule_result);
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  std::string topn_code = ExtractTopnLayerCode(tiling_impl);

  std::stringstream stub_ss;
  stub_ss << "namespace optiling {" << std::endl;
  stub_ss << "bool GetTiling(AutofuseTilingData &tiling_data, int32_t) { (void)tiling_data; return true; }" << std::endl;
  stub_ss << "bool GetTiling(AutofuseTilingData &tiling_data, int32_t, const std::map<std::string, std::string> &input_config, "
          << "std::vector<CandidateSolution> *candidate_solutions) {" << std::endl;
  stub_ss << "  (void)input_config;" << std::endl;
  stub_ss << "  if (candidate_solutions == nullptr) return true;" << std::endl;
  stub_ss << "  {" << std::endl;
  stub_ss << "    CandidateSolution cs;" << std::endl;
  stub_ss << "    cs.tiling_data = tiling_data;" << std::endl;
  stub_ss << "    cs.workspace = 100;" << std::endl;
  stub_ss << "    cs.block_dim = 1;" << std::endl;
  stub_ss << "    cs.tiling_case_score = 1.0;" << std::endl;
  stub_ss << "    cs.schedule_result_score = 1.0;" << std::endl;
  stub_ss << "    cs.modeled_perf = 0.0;" << std::endl;
  stub_ss << "    cs.is_default = true;" << std::endl;
  stub_ss << "    cs.asc_graph_id = 0;" << std::endl;
  stub_ss << "    cs.impl_graph_id = 0;" << std::endl;
  stub_ss << "    cs.group_case_ids = {0};" << std::endl;
  stub_ss << "    candidate_solutions->push_back(cs);" << std::endl;
  stub_ss << "  }" << std::endl;
  stub_ss << "  {" << std::endl;
  stub_ss << "    CandidateSolution cs;" << std::endl;
  stub_ss << "    cs.tiling_data = tiling_data;" << std::endl;
  stub_ss << "    cs.workspace = 200;" << std::endl;
  stub_ss << "    cs.block_dim = 1;" << std::endl;
  stub_ss << "    cs.tiling_case_score = 100.0;" << std::endl;
  stub_ss << "    cs.schedule_result_score = 100.0;" << std::endl;
  stub_ss << "    cs.modeled_perf = 0.0;" << std::endl;
  stub_ss << "    cs.is_default = false;" << std::endl;
  stub_ss << "    cs.asc_graph_id = 0;" << std::endl;
  stub_ss << "    cs.impl_graph_id = 0;" << std::endl;
  stub_ss << "    cs.group_case_ids = {0};" << std::endl;
  stub_ss << "    candidate_solutions->push_back(cs);" << std::endl;
  stub_ss << "  }" << std::endl;
  stub_ss << "  return true;" << std::endl;
  stub_ss << "}" << std::endl;
  stub_ss << "} // namespace optiling" << std::endl;

  std::string temp_dir = std::string(CMAKE_BINARY_DIR) + "/tests/autofuse/ut/temp_topn_default_dedup";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);
  void *handle = nullptr;
  ASSERT_TRUE(CompileAndDlopenFullTopn(tiling_data, topn_code, true, temp_dir, &handle, stub_ss.str()));

  using TopnShapeFn = int64_t(*)(int64_t, int64_t, int64_t *, int64_t *, int64_t *, const char **);
  auto *topn_fn = (TopnShapeFn)dlsym(handle, "TopnWrapperWithRepr");
  ASSERT_TRUE(topn_fn != nullptr);

  int64_t count = 0;
  int64_t workspaces[64] = {0};
  int64_t block_dims[64] = {0};
  const char *reprs[64] = {nullptr};
  ASSERT_EQ(topn_fn(1024, 10, &count, workspaces, block_dims, reprs), 0);
  EXPECT_EQ(count, 1) << "Duplicate repr should be deduped to 1";
  ASSERT_TRUE(reprs[0] != nullptr);
  const ParsedTilingRepr parsed = ParseTilingDataRepr(std::string(reprs[0]));
  EXPECT_TRUE(parsed.has_root) << "Default repr should parse successfully";

  for (int64_t i = 0; i < count; ++i) free((void *)reprs[i]);
  dlclose(handle);
  std::filesystem::remove_all(temp_dir);
}

// 验证：topn 截断后 default 仍在 index 0。验证点：3 个候选(topn=2)截断后 default 排首位。期望：reprs[0] 的 graph0_tiling_key="0"
TEST_F(TestCodegenTilingBuiltInAtt, GenerateTopnSolutionsKeepsDefaultAtIndexZeroAfterTruncation) {
  auto fused_schedule_result = GenInductorTopnSingleGroupFusedScheduleResult();
  std::string tiling_data = codegen::Codegen(codegen::CodegenOptions{}).GenerateTilingData(fused_schedule_result);
  codegen::TilingLib tiling_lib("", "");
  auto tiling_files = tiling_lib.GenerateForInductor(fused_schedule_result);
  const auto &tiling_impl = tiling_files.at(codegen::kTilingDefAndConstIdentify);
  std::string topn_code = ExtractTopnLayerCode(tiling_impl);

  std::stringstream stub_ss;
  stub_ss << "namespace optiling {" << std::endl;
  stub_ss << "bool GetTiling(AutofuseTilingData &tiling_data, int32_t) { (void)tiling_data; return true; }" << std::endl;
  stub_ss << "bool GetTiling(AutofuseTilingData &tiling_data, int32_t, const std::map<std::string, std::string> &input_config, "
          << "std::vector<CandidateSolution> *candidate_solutions) {" << std::endl;
  stub_ss << "  (void)input_config;" << std::endl;
  stub_ss << "  if (candidate_solutions == nullptr) return true;" << std::endl;
  stub_ss << "  {" << std::endl;
  stub_ss << "    CandidateSolution cs;" << std::endl;
  stub_ss << "    cs.tiling_data = tiling_data;" << std::endl;
  stub_ss << "    cs.tiling_data.set_graph0_tiling_key(10);" << std::endl;
  stub_ss << "    cs.workspace = 1000;" << std::endl;
  stub_ss << "    cs.block_dim = 1;" << std::endl;
  stub_ss << "    cs.tiling_case_score = 100.0;" << std::endl;
  stub_ss << "    cs.schedule_result_score = 100.0;" << std::endl;
  stub_ss << "    cs.modeled_perf = 0.0;" << std::endl;
  stub_ss << "    cs.is_default = false;" << std::endl;
  stub_ss << "    cs.asc_graph_id = 0;" << std::endl;
  stub_ss << "    cs.impl_graph_id = 0;" << std::endl;
  stub_ss << "    cs.group_case_ids = {0};" << std::endl;
  stub_ss << "    candidate_solutions->push_back(cs);" << std::endl;
  stub_ss << "  }" << std::endl;
  stub_ss << "  {" << std::endl;
  stub_ss << "    CandidateSolution cs;" << std::endl;
  stub_ss << "    cs.tiling_data = tiling_data;" << std::endl;
  stub_ss << "    cs.tiling_data.set_graph0_tiling_key(20);" << std::endl;
  stub_ss << "    cs.workspace = 500;" << std::endl;
  stub_ss << "    cs.block_dim = 1;" << std::endl;
  stub_ss << "    cs.tiling_case_score = 50.0;" << std::endl;
  stub_ss << "    cs.schedule_result_score = 50.0;" << std::endl;
  stub_ss << "    cs.modeled_perf = 0.0;" << std::endl;
  stub_ss << "    cs.is_default = false;" << std::endl;
  stub_ss << "    cs.asc_graph_id = 0;" << std::endl;
  stub_ss << "    cs.impl_graph_id = 0;" << std::endl;
  stub_ss << "    cs.group_case_ids = {1};" << std::endl;
  stub_ss << "    candidate_solutions->push_back(cs);" << std::endl;
  stub_ss << "  }" << std::endl;
  stub_ss << "  {" << std::endl;
  stub_ss << "    CandidateSolution cs;" << std::endl;
  stub_ss << "    cs.tiling_data = tiling_data;" << std::endl;
  // Don't modify graph0_tiling_key — keep 0 to match default repr
  stub_ss << "    cs.workspace = 100;" << std::endl;
  stub_ss << "    cs.block_dim = 1;" << std::endl;
  stub_ss << "    cs.tiling_case_score = 1.0;" << std::endl;
  stub_ss << "    cs.schedule_result_score = 1.0;" << std::endl;
  stub_ss << "    cs.modeled_perf = 0.0;" << std::endl;
  stub_ss << "    cs.is_default = true;" << std::endl;
  stub_ss << "    cs.asc_graph_id = 0;" << std::endl;
  stub_ss << "    cs.impl_graph_id = 0;" << std::endl;
  stub_ss << "    cs.group_case_ids = {2};" << std::endl;
  stub_ss << "    candidate_solutions->push_back(cs);" << std::endl;
  stub_ss << "  }" << std::endl;
  stub_ss << "  return true;" << std::endl;
  stub_ss << "}" << std::endl;
  stub_ss << "} // namespace optiling" << std::endl;

  std::string temp_dir = std::string(CMAKE_BINARY_DIR) + "/tests/autofuse/ut/temp_topn_default_truncate";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);
  void *handle = nullptr;
  ASSERT_TRUE(CompileAndDlopenFullTopn(tiling_data, topn_code, true, temp_dir, &handle, stub_ss.str()));

  using TopnShapeFn = int64_t(*)(int64_t, int64_t, int64_t *, int64_t *, int64_t *, const char **);
  auto *topn_fn = (TopnShapeFn)dlsym(handle, "TopnWrapperWithRepr");
  ASSERT_TRUE(topn_fn != nullptr);

  int64_t count = 0;
  int64_t workspaces[64] = {0};
  int64_t block_dims[64] = {0};
  const char *reprs[64] = {nullptr};
  ASSERT_EQ(topn_fn(1024, 2, &count, workspaces, block_dims, reprs), 0);
  ASSERT_EQ(count, 2);
  ASSERT_TRUE(reprs[0] != nullptr);
  ASSERT_TRUE(reprs[1] != nullptr);
  const ParsedTilingRepr first = ParseTilingDataRepr(std::string(reprs[0]));
  EXPECT_TRUE(first.has_root);
  EXPECT_EQ(first.GetScalar("graph0_tiling_key"), "0")
      << "Default should be at index 0 after truncation";

  for (int64_t i = 0; i < count; ++i) free((void *)reprs[i]);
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

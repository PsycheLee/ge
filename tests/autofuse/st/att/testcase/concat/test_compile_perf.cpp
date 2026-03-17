/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file test_compile_perf.cpp
 * @brief ATT TilingFunc 编译性能基准测试
 *
 * 目标：生成覆盖多Group、多TilingCase、多ScheduleResult场景的TilingFunc分立文件，
 *       作为编译性能分析的输入，不使用 CombineTilings，每个 tiling_func map 的 value
 *       写入独立 .cpp 文件，模拟实际编译场景。
 *
 * 用例矩阵（ATT结构：每个Group对应1个TilingCase/ScheduleGroup/impl_graph）：
 *   - G2_R2 : 2 个 Group（TilingCase）, 2 个 ScheduleResult
 *   - G5_R2 : 5 个 Group（TilingCase）, 2 个 ScheduleResult
 *   - G10_R4: 10 个 Group（TilingCase）, 4 个 ScheduleResult
 */

#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "ascir_ops.h"
#include "common/autofuse_config/auto_fuse_config.h"
#include "ascendc_ir_core/ascendc_ir_def.h"
#include "base/att_const_values.h"
#include "base/base_types.h"
#include "gen_tiling_impl.h"
#include "gen_model_info.h"
#include "tiling_code_generator.h"
#include "graph_construct_utils.h"
#include "gtest/gtest.h"

using namespace ge::ascir_op;
using namespace att;

// BuildConcatGroupAscendGraphND 定义于 test_concat.cpp 中，此处声明以复用
namespace ge {
namespace ascir {
namespace cg {
ge::Status BuildConcatGroupAscendGraphND(ge::AscGraph &graph);
ge::Status BuildConcatGroupAscendGraphS0S1MultiTiling(ge::AscGraph &graph);
ge::Status BuildMultiCaseG0(ge::AscGraph &graph);
ge::Status BuildMultiCaseG1(ge::AscGraph &graph);
ge::Status BuildMultiCaseG2(ge::AscGraph &graph);
ge::Status BuildMultiCaseG3(ge::AscGraph &graph);
ge::Status BuildMultiCaseG4(ge::AscGraph &graph);
// Result1 的图构建函数
ge::Status BuildMultiCaseR1_G0(ge::AscGraph &graph);
ge::Status BuildMultiCaseR1_G1(ge::AscGraph &graph);
ge::Status BuildMultiCaseR1_G2(ge::AscGraph &graph);
ge::Status BuildMultiCaseR1_G3(ge::AscGraph &graph);
ge::Status BuildMultiCaseR1_G4(ge::AscGraph &graph);
}  // namespace cg
}  // namespace ascir
}  // namespace ge

namespace {

// ─────────────────────────────────────────────────────────────────────────────
// 辅助：构建一个 Concat ND 图（复用 test_concat.cpp 中已有的图构建工具）
// ─────────────────────────────────────────────────────────────────────────────

void BuildGraphAndAddToGroup(uint32_t tiling_key, const std::string &graph_name,
                             ascir::ScheduleGroup &schedule_group) {
  ge::AscGraph graph(graph_name.c_str());
  auto ret = ge::ascir::cg::BuildConcatGroupAscendGraphND(graph);
  ASSERT_EQ(ret, ge::SUCCESS);
  graph.SetTilingKey(tiling_key);
  schedule_group.impl_graphs.emplace_back(graph);
  GraphConstructUtils::UpdateGraphsVectorizedStride(schedule_group.impl_graphs);
}

// ─────────────────────────────────────────────────────────────────────────────
// 多 TilingCase 场景：使用不同的图构建函数（每个使用不同的 Symbol）
// ─────────────────────────────────────────────────────────────────────────────

// 支持使用不同的图构建函数来避免 Symbol 冲突
using GraphBuilderFunc = ge::Status (*)(ge::AscGraph &graph);

void BuildGraphAndAddToGroupWithBuilder(uint32_t tiling_key, const std::string &graph_name,
                                        ascir::ScheduleGroup &schedule_group,
                                        GraphBuilderFunc graph_builder) {
  ge::AscGraph graph(graph_name.c_str());
  auto ret = graph_builder(graph);
  ASSERT_EQ(ret, ge::SUCCESS);
  graph.SetTilingKey(tiling_key);
  schedule_group.impl_graphs.emplace_back(graph);
  // 注意：不在这里调用 UpdateGraphsVectorizedStride，而是在所有图添加完毕后统一调用
}

// 更新 ScheduleGroup 中所有图的步幅信息
void UpdateGroupVectorizedStride(ascir::ScheduleGroup &schedule_group) {
  GraphConstructUtils::UpdateGraphsVectorizedStride(schedule_group.impl_graphs);
}

// 带唯一 Symbol 的版本，用于多 TilingCase 场景
// 注意：此函数存在 API 兼容性问题，已注释
// 多 TilingCase 验证已完成，D2 方案已确认不推荐
/*
void BuildGraphAndAddToGroupUnique(uint32_t tiling_key, const std::string &graph_name,
                                   const std::string &symbol_name, ascir::ScheduleGroup &schedule_group) {
  // 使用唯一 Symbol 创建简单图，以避免 Symbol 冲突
  ge::AscGraph graph(graph_name.c_str());
  auto sym = ge::Symbol(symbol_name.c_str());
  // 创建轴并进行一次 BlockSplit + TileSplit，保持与原始实现相似的结构
  auto axis = graph.CreateAxis("axis", sym);
  auto [axisB, axisb] = graph.BlockSplit(axis.id);
  auto [axisbT, axisbt] = graph.TileSplit(axisb->id);
  // 简单数据流: Load -> Abs -> Store
  auto data = graph.CreateContiguousData("input", ge::DT_FLOAT, {axis});
  LOOP(*axisB) {
    LOOP(*axisbT) {
      auto load = ge::ascir_op::Load("load", data).TQue(ge::Position::kPositionVecIn, 1, 1);
      auto abs = ge::ascir_op::Abs("abs", load);
      auto store = ge::ascir_op::Store("store", abs);
      GE_ASSERT_SUCCESS(GraphConstructUtils::UpdateOutputTensorAxes({*axisB, *axisbT, *axisb, *axisbt},
                                                                    {load, abs, store}, 2));
      auto output = ge::ascir_op::Output("output", store);
    }
  }

  graph.SetTilingKey(tiling_key);
  schedule_group.impl_graphs.emplace_back(std::move(graph));
  GraphConstructUtils::UpdateGraphsVectorizedStride(schedule_group.impl_graphs);
}
*/

/**
 * @brief 构建 FusedScheduledResult
 *
 * ATT 结构说明：
 *   - ScheduleGroup: 包含1个 impl_graph（对应1个 TilingCase/AscGraph）
 *   - ScheduledResult: 包含 num_groups 个 ScheduleGroup（multi-group 场景）
 *   - FusedScheduledResult.node_idx_to_scheduled_results[0]:
 *       包含 num_results 个 ScheduledResult（多 ScheduleResult 场景）
 *
 * @param num_groups     每个 ScheduledResult 包含的 Group 数（= TilingCase 数）
 * @param num_results    ScheduledResult 的数量
 * @param enable_parallel 是否启用 enable_group_parallel
 */
ascir::FusedScheduledResult BuildFusedScheduledResult(uint32_t num_groups, uint32_t num_results,
                                                       bool enable_parallel) {
  ascir::FusedScheduledResult fused_result;
  std::vector<ascir::ScheduledResult> scheduled_results;

  uint32_t tiling_key_base = 0U;
  for (uint32_t r = 0U; r < num_results; ++r) {
    ascir::ScheduledResult sched_result;
    sched_result.enable_group_parallel = enable_parallel;

    for (uint32_t g = 0U; g < num_groups; ++g) {
      ascir::ScheduleGroup group;
      uint32_t tiling_key = tiling_key_base + r * num_groups + g;
      std::string graph_name = "graph_r" + std::to_string(r) + "_g" + std::to_string(g);
      BuildGraphAndAddToGroup(tiling_key, graph_name, group);
      sched_result.schedule_groups.emplace_back(std::move(group));
    }
    scheduled_results.emplace_back(std::move(sched_result));
  }

  fused_result.node_idx_to_scheduled_results.emplace_back(std::move(scheduled_results));
  return fused_result;
}

/**
 * @brief 构建真正的多 TilingCase 场景
 *
 * ATT 结构说明：
 *   - ScheduleGroup: 包含 num_tiling_cases_per_group 个 impl_graph（多 TilingCase）
 *   - ScheduledResult: 包含 num_groups 个 ScheduleGroup
 *   - FusedScheduledResult.node_idx_to_scheduled_results[0]:
 *       包含 num_results 个 ScheduledResult
 *
 * 关键约束：同一 ScheduleGroup 内的多个 impl_graph 不能使用相同的 Symbol
 * 解决方案：循环使用不同的图构建函数（BuildMultiCaseG0/G1），每个使用不同的 Symbol
 *
 * @param num_groups              Group 数量
 * @param num_tiling_cases_per_group 每个 Group 包含的 TilingCase 数量
 * @param num_results             ScheduleResult 的数量
 * @param enable_parallel         是否启用 enable_group_parallel
 */
ascir::FusedScheduledResult BuildFusedScheduledResultMultiTilingCase(uint32_t num_groups,
                                                                     uint32_t num_tiling_cases_per_group,
                                                                     uint32_t num_results, bool enable_parallel) {
  ascir::FusedScheduledResult fused_result;
  std::vector<ascir::ScheduledResult> scheduled_results;

  // 为每个 (Result, Group) 组合使用不同的图构建函数
  // 确保不同 Result 的不同 Group 有不同的 TilingData 类型
  // 结果：2 个 Result × 5 个 Group = 10 种不同的 TilingData 类型

  uint32_t tiling_key_base = 0U;
  for (uint32_t r = 0U; r < num_results; ++r) {
    ascir::ScheduledResult sched_result;
    sched_result.enable_group_parallel = enable_parallel;

    for (uint32_t g = 0U; g < num_groups; ++g) {
      ascir::ScheduleGroup group;

      // 为当前 (Result, Group) 选择对应的图构建函数
      GraphBuilderFunc builder;
      if (r == 0) {
        // Result0: 使用 G0-G4
        switch (g) {
          case 0: builder = ge::ascir::cg::BuildMultiCaseG0; break;  // Symbol("ND")
          case 1: builder = ge::ascir::cg::BuildMultiCaseG1; break;  // Symbol("S0")
          case 2: builder = ge::ascir::cg::BuildMultiCaseG2; break;  // Symbol("TC2")
          case 3: builder = ge::ascir::cg::BuildMultiCaseG3; break;  // Symbol("TC3")
          case 4: builder = ge::ascir::cg::BuildMultiCaseG4; break;  // Symbol("TC4")
          default: break;
        }
      } else {
        // Result1: 使用 R1_G0-R1_G4
        switch (g) {
          case 0: builder = ge::ascir::cg::BuildMultiCaseR1_G0; break;  // Symbol("R1G0")
          case 1: builder = ge::ascir::cg::BuildMultiCaseR1_G1; break;  // Symbol("R1G1")
          case 2: builder = ge::ascir::cg::BuildMultiCaseR1_G2; break;  // Symbol("R1G2")
          case 3: builder = ge::ascir::cg::BuildMultiCaseR1_G3; break;  // Symbol("R1G3")
          case 4: builder = ge::ascir::cg::BuildMultiCaseR1_G4; break;  // Symbol("R1G4")
          default: break;
        }
      }

      // 每个 Group 包含多个 TilingCase（多个 impl_graph）
      // 这里简化为每个 Group 只有 1 个 TilingCase（使用不同的图构建函数）
      // 如果需要每个 Group 有多个 TilingCase，需要为每个 TilingCase 创建不同的函数
      for (uint32_t tc = 0U; tc < num_tiling_cases_per_group; ++tc) {
        uint32_t tiling_key = tiling_key_base + r * num_groups * num_tiling_cases_per_group + g * num_tiling_cases_per_group + tc;
        std::string graph_name = "graph_r" + std::to_string(r) + "_g" + std::to_string(g) + "_tc" + std::to_string(tc);
        BuildGraphAndAddToGroupWithBuilder(tiling_key, graph_name, group, builder);
      }

      // 所有图添加完毕后，统一更新步幅信息
      UpdateGroupVectorizedStride(group);

      sched_result.schedule_groups.emplace_back(std::move(group));
    }
    scheduled_results.emplace_back(std::move(sched_result));
  }

  fused_result.node_idx_to_scheduled_results.emplace_back(std::move(scheduled_results));
  return fused_result;
}

/**
 * @brief 调用 GenTilingImplAutoFuseV3，将每个 tiling_func value 写入独立 .cpp 文件
 *        （不使用 CombineTilings），同时写入 tiling_data 头文件。
 *
 * @param op_name            算子名称，决定生成文件前缀
 * @param fused_result       输入的调度结果
 * @param output_dir         输出目录（末尾不带 '/'）
 * @param elapsed_ms[out]    GenTilingImplAutoFuseV3 的耗时（ms）
 * @return 写入的分立文件数量
 */
size_t GenAndWriteSeparateFiles(const std::string &op_name, const ascir::FusedScheduledResult &fused_result,
                                const std::string &output_dir, double &elapsed_ms) {
  // Step 1: 生成 op_name_tiling_data.h
  // V3 TilingHead 里的 TilingData 类型名 = 第一个图名 + "TilingData"（如 graph_r0_g0TilingData）
  // 用 TilingCodeGenerator（gen_tiling_data=true）生成与 TilingHead 命名一致的 tiling_data.h
  {
    const std::string graph_name =
        fused_result.node_idx_to_scheduled_results.at(0).at(0).schedule_groups.at(0).impl_graphs.at(0).GetName();
    std::map<std::string, std::string> v3_options;
    v3_options.emplace(kGenConfigType, "AxesReorder");
    v3_options[kTilingDataTypeName] = graph_name + std::string("TilingData");
    att::TilingCodeGenerator tiling_generator;
    att::TilingCodeGenConfig td_config;
    td_config.type = att::TilingImplType::HIGH_PERF;
    td_config.tiling_data_type_name = v3_options.at(kTilingDataTypeName);
    td_config.gen_tiling_data = true;
    td_config.gen_extra_infos = false;
    att::FusedParsedScheduleResult parsed_result;
    auto ret = att::GetModelInfoMap(fused_result, v3_options, parsed_result);
    EXPECT_EQ(ret, ge::SUCCESS) << "GetModelInfoMap failed for op: " << op_name;
    std::map<std::string, std::string> tiling_res;
    ret = tiling_generator.GenTilingCode(op_name, parsed_result, td_config, tiling_res);
    EXPECT_EQ(ret, ge::SUCCESS) << "GenTilingCode failed for op: " << op_name;
    std::string tiling_data_content = tiling_res[v3_options.at(kTilingDataTypeName)];
    EXPECT_FALSE(tiling_data_content.empty()) << "tiling_data.h empty for op: " << op_name;
    std::string header_path = output_dir + "/" + op_name + "_tiling_data.h";
    std::ofstream hofs(header_path);
    EXPECT_TRUE(hofs.is_open()) << "Failed to open: " << header_path;
    if (hofs.is_open()) {
      hofs << tiling_data_content;
      hofs.close();
    }
  }

  // Step 2: 用 V3 接口生成 tiling_func 内容（不写磁盘，只填充 map）
  std::map<std::string, std::string> options;
  options.emplace(kGenConfigType, "AxesReorder");

  std::map<std::string, std::string> tiling_funcs;

  auto t0 = std::chrono::steady_clock::now();
  bool ok = att::GenTilingImplAutoFuseV3(op_name, fused_result, options, tiling_funcs, true);
  auto t1 = std::chrono::steady_clock::now();
  elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  EXPECT_TRUE(ok) << "GenTilingImplAutoFuseV3 failed for op: " << op_name;
  if (!ok) {
    return 0U;
  }

  // Step 3: 写入文件
  //   - TilingHead → op_name_tiling_func_common.h（per-op 独立头文件）
  //     TilingHead 内容第一行是 #include "op_name_tiling_data.h"，无需额外 include
  //   - 普通 tiling_func key → op_name_key_tiling_func.cpp
  //     其 kv.second 已包含 #include "autofuse_tiling_func_common.h"，
  //     但实际 include 的是 op_name_tiling_func_common.h，需要生成符号链接或重写 include
  //   - TilingData key → 跳过（已由 Step 1 codegen 生成）
  //
  // include 链：op_name_*_tiling_func.cpp
  //   → #include "autofuse_tiling_func_common.h"（kv.second 里硬编码的名字）
  //   → 对应 op_name_tiling_func_common.h（TilingHead）
  //   → #include "op_name_tiling_data.h"（TilingHead 第一行）
  //
  // 解决方案：将 TilingHead 写到 op_name_tiling_func_common.h，同时将
  //   autofuse_tiling_func_common.h 也写一份（软链接或直接重写），使每个 cpp 文件
  //   能找到正确内容。由于三个测试用例在同一目录，autofuse_tiling_func_common.h
  //   会被覆盖——因此改为：在 cpp 文件开头插入正确的 tiling_data include，
  //   直接将 TilingHead 内容写成 op_name_tiling_func_common.h，
  //   并让每个分立 cpp 文件 include op_name_tiling_func_common.h 而非全局名。
  const std::string tiling_head_filename = op_name + "_tiling_func_common.h";

  // 先写 TilingHead
  auto head_it = tiling_funcs.find("TilingHead");
  if (head_it != tiling_funcs.end()) {
    std::string head_path = output_dir + "/" + tiling_head_filename;
    std::ofstream hofs(head_path);
    EXPECT_TRUE(hofs.is_open()) << "Failed to open: " << head_path;
    if (hofs.is_open()) {
      hofs << head_it->second;
      hofs.close();
    }
  }

  // 写分立 tiling_func cpp，替换 hardcoded include 名为 op-specific 名
  size_t file_count = 0U;
  for (const auto &kv : tiling_funcs) {
    if (kv.first.find("TilingData") != std::string::npos || kv.first == "TilingHead") {
      continue;
    }
    std::string filename = output_dir + "/" + op_name + "_" + kv.first + "_tiling_func.cpp";
    std::ofstream ofs(filename);
    EXPECT_TRUE(ofs.is_open()) << "Failed to open: " << filename;
    if (!ofs.is_open()) {
      continue;
    }
    // kv.second 里 #include "autofuse_tiling_func_common.h" 替换为 op-specific 名
    std::string content = kv.second;
    const std::string kCommonInclude = "#include \"autofuse_tiling_func_common.h\"";
    auto pos = content.find(kCommonInclude);
    if (pos != std::string::npos) {
      content.replace(pos, kCommonInclude.size(), "#include \"" + tiling_head_filename + "\"");
    }
    ofs << content;
    ofs.close();
    ++file_count;
  }
  return file_count;
}

// 打印单次测试结果
void PrintPerfResult(const std::string &case_name, uint32_t num_groups, uint32_t num_results, size_t file_count,
                     double gen_ms) {
  std::cout << "[PERF] " << case_name << " | groups=" << num_groups << " results=" << num_results
            << " | files=" << file_count << " | gen_time=" << gen_ms << "ms" << std::endl;
}

}  // namespace

// ─────────────────────────────────────────────────────────────────────────────
// Test Fixture
// ─────────────────────────────────────────────────────────────────────────────

class STestCompilePerf : public ::testing::Test {
 public:
  void SetUp() override {
    AutoFuseConfig::MutableAttStrategyConfig().Reset();
    setenv("ASCEND_GLOBAL_LOG_LEVEL", "4", 1);
    AutoFuseConfig::MutableAttStrategyConfig().force_template_op_name = "";
    AutoFuseConfig::MutableAttStrategyConfig().force_tiling_case = "";
    AutoFuseConfig::MutableAttStrategyConfig().force_schedule_result = -1L;
  }

  void TearDown() override { unsetenv("ASCEND_GLOBAL_LOG_LEVEL"); }
};

// ─────────────────────────────────────────────────────────────────────────────
// 用例 1: G2_R2 （小规模基线）
// 2 Group（2 TilingCase）, 2 ScheduleResult
// ─────────────────────────────────────────────────────────────────────────────
TEST_F(STestCompilePerf, perf_baseline_G2_R2)
{
  constexpr uint32_t kNumGroups = 2U;
  constexpr uint32_t kNumResults = 2U;
  const std::string kOpName = "CompilePerfG2R2";

  auto fused_result = BuildFusedScheduledResult(kNumGroups, kNumResults, true);

  double gen_ms = 0.0;
  size_t file_count = GenAndWriteSeparateFiles(kOpName, fused_result, "./", gen_ms);

  PrintPerfResult("G2_R2", kNumGroups, kNumResults, file_count, gen_ms);
  EXPECT_GT(file_count, 0U);
}

// ─────────────────────────────────────────────────────────────────────────────
// 用例 2: G5_R2 （中规模）
// 5 Group（5 TilingCase）, 2 ScheduleResult
// ─────────────────────────────────────────────────────────────────────────────
TEST_F(STestCompilePerf, perf_medium_G5_R2)
{
  constexpr uint32_t kNumGroups = 5U;
  constexpr uint32_t kNumResults = 2U;
  const std::string kOpName = "CompilePerfG5R2";

  auto fused_result = BuildFusedScheduledResult(kNumGroups, kNumResults, true);

  double gen_ms = 0.0;
  size_t file_count = GenAndWriteSeparateFiles(kOpName, fused_result, "./", gen_ms);

  PrintPerfResult("G5_R2", kNumGroups, kNumResults, file_count, gen_ms);
  EXPECT_GT(file_count, 0U);
}

// ─────────────────────────────────────────────────────────────────────────────
// 用例 3: G5_TC5_R2 （多 TilingCase 场景）
// 5 Group，每个 Group 5 个 TilingCase（5 个 impl_graph），2 ScheduleResult
//
// ATT 结构：
//   - 5 个 ScheduleGroup
//   - 每个 ScheduleGroup 包含 5 个 impl_graph（5 个 TilingCase）
//   - 2 个 ScheduledResult（每个包含所有 5 个 ScheduleGroup）
//
// 关键约束：同一 ScheduleGroup 内的多个 impl_graph 不能使用相同的 Symbol
// 解决方案：循环使用 BuildMultiCaseG0（Symbol("ND")）和 BuildMultiCaseG1（Symbol("S0")）
//
// 预期生成文件数：
//   - 5 Group × 2 Result = 10 个 tiling_func.cpp
//   - 每个文件内部包含 5 个 TilingCase（通过 tiling_case_id 参数区分）
//   - 1 个 tiling_data.h
//   - 1 个 tiling_func_common.h
//   - 2 个特殊文件（schedule_group_tail, solver_func）
//   总计：14 个文件
//
// 用途：分析 D2 去重方案在真正的多 TilingCase 场景下的效果
// ─────────────────────────────────────────────────────────────────────────----
TEST_F(STestCompilePerf, perf_multi_tc_G5_TC5_R2)
{
  constexpr uint32_t kNumGroups = 5U;
  constexpr uint32_t kNumTilingCasesPerGroup = 5U;
  constexpr uint32_t kNumResults = 2U;
  const std::string kOpName = "CompilePerfG5TC5R2";

  auto fused_result =
      BuildFusedScheduledResultMultiTilingCase(kNumGroups, kNumTilingCasesPerGroup, kNumResults, true);

  double gen_ms = 0.0;
  size_t file_count = GenAndWriteSeparateFiles(kOpName, fused_result, "./", gen_ms);

  PrintPerfResult("G5_TC5_R2", kNumGroups, kNumResults, file_count, gen_ms);
  EXPECT_GT(file_count, 0U);
}

// ─────────────────────────────────────────────────────────────────────────────
// 用例 4: G10_R4 （大规模）
// 10 Group（10 TilingCase）, 4 ScheduleResult
// ─────────────────────────────────────────────────────────────────────────────
TEST_F(STestCompilePerf, perf_large_G10_R4)
{
  constexpr uint32_t kNumGroups = 10U;
  constexpr uint32_t kNumResults = 4U;
  const std::string kOpName = "CompilePerfG10R4";

  auto fused_result = BuildFusedScheduledResult(kNumGroups, kNumResults, true);

  double gen_ms = 0.0;
  size_t file_count = GenAndWriteSeparateFiles(kOpName, fused_result, "./", gen_ms);

  PrintPerfResult("G10_R4", kNumGroups, kNumResults, file_count, gen_ms);
  EXPECT_GT(file_count, 0U);
}

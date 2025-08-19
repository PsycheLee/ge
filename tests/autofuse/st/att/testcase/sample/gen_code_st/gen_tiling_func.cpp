/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <iostream>
#include <fstream>
#include <iostream>
#include <sstream>
#include <cstdlib>
#include "base/att_const_values.h"
#include "custom_ascend_graph.h"
#include "graph/graph.h"
#include "gen_tiling_impl.h"
#include "utils/gen_exec_tiling_utils.h"
#include "user_input_parser.h"
#include "common/checker.h"
#include "att_test_util.h"
using namespace att;
namespace {
constexpr int32_t kMaxArgsSize = 5;
constexpr int32_t kTilingEntranceId = 1;
constexpr int32_t kOutputPathId = 2;
constexpr int32_t kOpNameId = 3;
constexpr int32_t kSenceId = 4;
const std::set<std::string> kValidTilingEntrance = {kTilingDataEntrance, kTilingContextEntrance};
const std::set<std::string> kValidScence = {kAttToolScence, kAutofuseScence};
}
bool CheckTilingEntranceValid(const std::string &tiling_entrace) {
  return kValidTilingEntrance.find(tiling_entrace) != kValidTilingEntrance.cend();
}
bool CheckSenceValid(const std::string &scence) {
  return kValidScence.find(scence) != kValidScence.cend();
}

std::string ValidRangeStr(const std::set<std::string> &valid) {
  std::string valid_tiling_entrace_range_str;
  for (const auto &iter : valid) {
    valid_tiling_entrace_range_str.append(iter).append(",");
  }
  return valid_tiling_entrace_range_str;
}

int ParseInputArgs(int32_t argc, char *argv[], InputArgs &input_args, std::map<std::string, std::string> &options) {
  GE_ASSERT_TRUE(CheckTilingEntranceValid(argv[1]), "Check tiling entrance failed, argv[1]=%s(valid range is %s)",
                 argv[1], ValidRangeStr(kValidTilingEntrance).c_str());
  if (argc < (kTilingEntranceId + 1)) {
    return 0;
  }
  input_args.tiling_entrance = argv[kTilingEntranceId];
  if (argc < (kOutputPathId + 1)) {
    return 0;
  }
  input_args.output_path = argv[kOutputPathId];
  if (input_args.tiling_entrance == kTilingContextEntrance) {
    options["with_tiling_context"] = "1";
    options["gen_extra_info"] = "1";
  }
  if (argc < (kOpNameId + 1)) {
    return 0;
  }
  input_args.op_name = argv[kOpNameId];
  if (strlen(argv[kSenceId]) == 0) {
    input_args.scence = "tool";
  } else {
    input_args.scence = argv[kSenceId];
  }
  GE_ASSERT_TRUE(CheckSenceValid(input_args.scence), "Check scence failed, scence=%s(valid range is %s)",
                 argv[4], ValidRangeStr(kValidScence).c_str());
  return 0;
}

// arg1: tiling mode:[tiling_data, tiling_context]
// arg2: output_path: default is "./"
// arg3: op_name: default is "OpTest"
int main(int32_t argc, char *argv[]) {
  std::string op_name = "OpTest";
  GE_ASSERT_TRUE(argc <= kMaxArgsSize, "Get argc[%d] is invalid, valid range is [0, %d].", argc, kMaxArgsSize);
  // user graph define
  std::vector<ge::AscGraph> graphs;
  std::map<std::string, std::string> options;
  GE_ASSERT_SUCCESS(GenerateAscGraphs(graphs));
  GeneratorAttOptions(options);
  // default options
  options["solver_type"] = "AxesReorder";
  // gen tiling st
  InputArgs input_args;
  GE_ASSERT_SUCCESS(ParseInputArgs(argc, argv, input_args, options));
  int32_t size = 0;
  for (const auto &graph : graphs) {
    for (const auto &node : graph.GetAllNodes()) {
      size++;
    }
  }
  UpdateGraphsVectorizedStirde(graphs);
  GE_ASSERT_TRUE(size != 0,
                 "Please implement the Ascend graph construction first, then proceed with the gen code compilation.");
  // gen tiling code
  if (input_args.scence == kAttToolScence) {
    GELOGI("Enter att tool scence.\n");
    GE_ASSERT_TRUE(GenTilingImpl(input_args.op_name, graphs, options), "Gen tiling implement failed.");
  } else if (input_args.scence == kAutofuseScence) {
    GELOGI("Enter att autofuse scence.\n");
    // for gen tiling data
    options.emplace(kGenTilingDataDef, "1");
    GE_ASSERT_TRUE(GenTilingImpl(input_args.op_name, graphs, options), "Gen tiling implement failed.");
    // for gen tiling func
    ascir::FusedScheduledResult fused_schedule_result;
    std::vector<ascir::ScheduledResult> scheduled_results;
    for (const auto &graph : graphs) {
      ascir::ScheduleGroup schedule_group;
      schedule_group.impl_graphs.emplace_back(graph);
      ascir::ScheduledResult scheduled_result;
      scheduled_result.schedule_groups.emplace_back(schedule_group);
      scheduled_results.emplace_back(scheduled_result);
    }
    fused_schedule_result.node_idx_to_scheduled_results.emplace_back(scheduled_results);
    std::ofstream oss;
    std::string tiling_func;
    GE_ASSERT_TRUE(GenTilingImplAutoFuseV3(input_args.op_name, fused_schedule_result, options, tiling_func),
                   "Gen tiling implement for autofuse failed.");
    oss.open(input_args.op_name + "_tiling_func.cpp", std::ios::out);
    oss << "#include \"" << input_args.op_name << "_tiling_data.h\"\n";
    oss << tiling_func;
    oss.close();
  }
  GELOGI("Gen tiling implement successfully.\n");
  GE_ASSERT_SUCCESS(GenExecTilingUtils::GenExecFunc(graphs, input_args));
  return 0;
}  // namespace att

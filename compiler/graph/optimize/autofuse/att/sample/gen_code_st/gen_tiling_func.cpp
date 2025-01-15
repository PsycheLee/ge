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
#include "custom_ascend_graph.h"
#include "graph/graph.h"
#include "gen_tiling_impl.h"
#include "utils/gen_exec_tiling_utils.h"
#include "user_input_parser.h"
#include "checker.h"
using namespace att;
namespace {
constexpr int32_t kMaxArgsSize = 4;
constexpr int32_t kTilingEntranceId = 1;
constexpr int32_t kOutputPathId = 2;
constexpr int32_t kOpNameId = 3;
const std::set<std::string> kValidTilingEntrance = {kTilingDataEntrance, kTilingContextEntrance};
}
bool CheckTilingEntranceValid(const std::string &tiling_entrace) {
  return kValidTilingEntrance.find(tiling_entrace) != kValidTilingEntrance.cend();
}

std::string ValidTilingEntranceRange() {
  std::string valid_tiling_entrace_range_str;
  for (const auto &iter : kValidTilingEntrance) {
    valid_tiling_entrace_range_str.append(iter).append(" ");
  }
  return valid_tiling_entrace_range_str;
}

int ParseInputArgs(int32_t argc, char *argv[], InputArgs &input_args, std::map<std::string, std::string> &options) {
  ST_ASSERT_TRUE(CheckTilingEntranceValid(argv[1]), "Check tiling entrance failed, argv[1]=%s(valid range is %s)",
                 argv[1], ValidTilingEntranceRange().c_str());
  if (argc < (kTilingEntranceId + 1)) {
    return 0;
  }
  input_args.tiling_entrance = argv[1];
  if (argc < (kOutputPathId + 1)) {
    return 0;
  }
  input_args.output_path = argv[2];
  if (input_args.tiling_entrance == kTilingContextEntrance) {
    options["with_tiling_context"] = "1";
    options["gen_extra_info"] = "1";
  }
  if (argc < (kOpNameId + 1)) {
    return 0;
  }
  input_args.op_name = argv[3];
  return 0;
}

// arg1: tiling mode:[tiling_data, tiling_context]
// arg2: output_path: default is "./"
// arg3: op_name: default is "OpTest"
int main(int32_t argc, char *argv[]) {
  std::string op_name = "OpTest";
  ST_ASSERT_TRUE(argc <= kMaxArgsSize, "Get argc[%d] is invalid, valid range is [0, %d].", argc, kMaxArgsSize);
  // user graph define
  std::vector<ge::AscGraph> graphs;
  std::map<std::string, std::string> options;
  ST_ASSERT_SUCCESS(GenerateAscGraphs(graphs));
  GeneratorAttOptions(options);
  // default options
  options["solver_type"] = "HighPerf";
  // gen tiling st
  InputArgs input_args;
  ST_ASSERT_SUCCESS(ParseInputArgs(argc, argv, input_args, options));
  int32_t size = 0;
  for (const auto &graph : graphs) {
    for (const auto &node : graph.GetAllNodes()) {
      size++;
    }
  }
  ST_ASSERT_TRUE(size != 0,
                 "Please implement the Ascend graph construction first, then proceed with the gen code compilation.");
  // gen tiling code
  ST_ASSERT_TRUE(GenTilingImpl(input_args.op_name, graphs, options), "Gen tiling implement failed.");
  ATTLOGI("Gen tiling implement successfully.\n");
  ST_ASSERT_SUCCESS(GenExecTilingUtils::GenExecFunc(graphs, input_args));
  return 0;
}  // namespace att

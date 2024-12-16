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
constexpr char kTilingDataEntrance[] = "tiling_data";
constexpr char kTilingContextEntrance[] = "tiling_context";
constexpr int32_t kWithCtxArgsSize = 3;
constexpr int32_t kWithoutCtxArgsSize = 2;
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

int ParseInputArgs(int32_t argc, char *argv[], std::string &output_path, std::string &tiling_entrance,
                   std::map<std::string, std::string> &options) {
  if (argc >= kWithCtxArgsSize) {
    ST_ASSERT_TRUE(CheckTilingEntranceValid(argv[1]), "Check tiling entrance failed, argv[1]=%s(valid range is %s)",
                   argv[1], ValidTilingEntranceRange().c_str());
    tiling_entrance = argv[1];
    output_path = argv[kWithCtxArgsSize - 1];
  } else if (argc == kWithoutCtxArgsSize) {
    output_path = argv[kWithoutCtxArgsSize - 1];
  }
  if (tiling_entrance == kTilingContextEntrance) {
    options["with_tiling_context"] = "1";
    options["gen_extra_info"] = "1";
  }
  return 0;
}

int main(int32_t argc, char *argv[]) {
  std::string op_name = "OpTest";
  ST_ASSERT_TRUE(argc <= kWithCtxArgsSize, "Get argc[%d] is invalid, valid range is [0, 3].", argc);
  // user graph define
  std::vector<ge::AscGraph> graphs;
  std::map<std::string, std::string> options;
  ST_ASSERT_SUCCESS(GenerateAscGraphs(graphs));
  GeneratorAttOptions(options);
  options["solver_type"] = "HighPerf";
  // gen tiling st
  std::string output_path = "./";
  std::string tiling_entrance = kTilingDataEntrance;
  ST_ASSERT_SUCCESS(ParseInputArgs(argc, argv, output_path, tiling_entrance, options));
  int32_t size = 0;
  for (const auto &graph : graphs) {
    for (const auto &node : graph.GetAllNodes()) {
      size++;
    }
  }
  ST_ASSERT_TRUE(size != 0,
                 "Please implement the Ascend graph construction first, then proceed with the gen code compilation.");
  // gen tiling code
  ST_ASSERT_TRUE(GenTilingImpl(op_name, graphs, options), "Gen tiling implement failed.");
  ATTLOGI("Gen tiling implement successfully.\n");
  if (tiling_entrance == kTilingDataEntrance) {
    ST_ASSERT_SUCCESS(GenExecTilingUtils::GenInputJson(graphs, output_path), "Gen input json failed, output_path[%s].",
                      output_path.c_str());
    ST_ASSERT_SUCCESS(GenExecTilingUtils::GenExecFunc(graphs, output_path), "Gen tiling st failed, output_path[%s].",
                      output_path.c_str());
  } else {
    ST_ASSERT_SUCCESS(GenExecTilingUtils::GenContextEntranceExecFunc(graphs, output_path),
                      "Gen execute func with tiling context failed, output_path[%s].",
                      output_path.c_str());
  }
  return 0;
}  // namespace att

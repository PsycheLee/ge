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
constexpr char kInvalidGraphName[] = "InvaidGraph";
int main(int32_t argc, char *argv[]) {
  ST_ASSERT_TRUE(argc <= 2, "Get argc[%d] is invalid, valid range is [0, 2].", argc);
  // user graph define
  std::vector<std::pair<uint32_t, ge::AscGraph>> keys_to_graphs;
  std::vector<ge::AscGraph> graphs;
  std::map<std::string, std::string> options;
  ge::AscGraph graph("graph");
  BuildOriginGraph(graph);
  AddScheInfoToGraph(graph);
  AddBuffInfoToGraph(graph);
  keys_to_graphs.emplace_back(0, graph);  // default tiling_key is 0, it can be modified
  ST_ASSERT_TRUE(graph.GetName() != kInvalidGraphName,
                 "Please implement the Ascend graph construction first, then proceed with the gen code compilation.");
  // gen tiling code
  ST_ASSERT_TRUE(GenTilingImpl(graphs, options), "Gen tiling implement failed.");
  ATTLOGI("Gen tiling implement successfully.\n");
  // gen tiling st
  std::string output_path = "./";
  if (argc > 1) {
    output_path = argv[1];
  }
  ST_ASSERT_SUCCESS(GenExecTilingUtils::GenInputJson(keys_to_graphs, output_path), "Gen input json failed, output_path[%s].",
                    output_path.c_str());
  ST_ASSERT_SUCCESS(GenExecTilingUtils::GenExecFunc(keys_to_graphs, output_path), "Gen tiling st failed, output_path[%s].",
                    output_path.c_str());
  return 0;
}  // namespace att
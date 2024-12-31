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
#include "gtest/gtest.h"
#include "gen_model_info.h"
#include "ascir_ops.h"
#include "tiling_code_generator.h"
#include "api_tiling_gen/gen_api_tiling.h"
#include "graph/utils/graph_utils.h"
#include "generator/decision_tree/decision_tree_gen.h"
#include "gen_tiling_impl.h"
#include "decision_tree/fa.h"
#include "decision_tree/add_layer_norm.h"

using namespace ge::ascir_op;
namespace ascir {
using namespace ge;
}
using namespace att;
using AscGraph = ge::AscGraph;

class TestDecisionTreeGen : public ::testing::Test {
 public:
  static void TearDownTestCase() {
    unsetenv("DUMP_GE_GRAPH");
    unsetenv("DUMP_GRAPH_LEVEL");
    setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "1", 1);
    std::cout << "Test end." << std::endl;
  }
  static void SetUpTestCase() {
    setenv("DUMP_GE_GRAPH", "2", 1);
    setenv("DUMP_GRAPH_LEVEL", "1", 1);
    setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "0", 1);
    std::cout << "Test begin." << std::endl;
  }
  void SetUp() override {
    // Code here will be called immediately after the constructor (right
    // before each test).
  }

  void TearDown() override {
    // Code here will be called immediately after each test (right
    // before the destructor).
  }
};
#if 0
TEST_F(TestDecisionTreeGen, addlayernorm_case0)
{
  std::vector<ascir::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;

  // dtype 固定fp16, 1000
  // 固定需要输出x-out  100
  // 分三个模板 normal(0)  slice(1) welford(5)
  // 固定带bias，并且不需要broadcast 1

  // 1101
  ascir::AscGraph graph_normal("graph_normal");
  std::vector<std::vector<int64_t>> ranges = {{1, 512}, {1, 16384}};
  ge::dt::Add_Layer_Norm_Normal_BeforeAutofuseV2(graph_normal, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<0>(graph_normal);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<0>(graph_normal);
  graphs.emplace_back(graph_normal);

  // 1111
  ascir::AscGraph graph_slice("graph_slice");
  ge::dt::Add_Layer_Norm_Slice_BeforeAutofuseV2(graph_slice, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<10>(graph_slice);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<10>(graph_slice);
  graphs.emplace_back(graph_slice);

  // 1151
  ascir::AscGraph graph_welford("graph_welford");
  ge::dt::Add_Layer_Norm_Welford_BeforeAutofuseV2(graph_welford, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<50>(graph_welford);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<50>(graph_welford);
  graphs.emplace_back(graph_welford);

  att::GenerateModelInfo(graphs, model_info_list);
  att::MakeJson(model_info_list, json_info);
  std::cout << json_info << std::endl;
  
  std::system("pwd");
  auto ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/tiling_func_main_add_layer_norm.cpp ./ -f").c_str());
  ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  std::map<std::string, std::string> options;
  options[kGenExtraInfo] = kIsTrue;
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  options["solver_type"] = "HighPerf";
  EXPECT_EQ(att::GenTilingImpl("AddLayerNorm", graphs, options), true);
}
#endif
TEST_F(TestDecisionTreeGen, addlayernorm_case1)
{
  std::vector<ascir::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;

  // dtype 固定fp16, 1000
  // 固定需要输出x-out  100
  // 分三个模板 normal(0)  slice(1) welford(5)
  // 固定带bias，并且不需要broadcast 1

  // 1101
  ascir::AscGraph graph_normal("graph_normal");
  std::vector<std::vector<int64_t>> ranges = {{1, 100000000}, {1, 100000000}};
  ge::dt::Add_Layer_Norm_Normal_BeforeAutofuseV2(graph_normal, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<0>(graph_normal);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<0>(graph_normal);
  graphs.emplace_back(graph_normal);

  // 1111
  ascir::AscGraph graph_slice("graph_slice");
  ge::dt::Add_Layer_Norm_Slice_BeforeAutofuseV2(graph_slice, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<10>(graph_slice);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<10>(graph_slice);
  graphs.emplace_back(graph_slice);

  // 1151
  ascir::AscGraph graph_welford("graph_welford");
  ge::dt::Add_Layer_Norm_Welford_BeforeAutofuseV2(graph_welford, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<50>(graph_welford);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<50>(graph_welford);
  graphs.emplace_back(graph_welford);

  att::GenerateModelInfo(graphs, model_info_list);
  att::MakeJson(model_info_list, json_info);
  std::cout << json_info << std::endl;
  
  std::system("pwd");
  auto ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/tiling_func_main_add_layer_norm.cpp ./ -f").c_str());
  ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  std::map<std::string, std::string> options;
  options[kGenExtraInfo] = kIsTrue;
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  options["solver_type"] = "HighPerf";
  EXPECT_EQ(att::GenTilingImpl("AddLayerNorm", graphs, options), true);
}

TEST_F(TestDecisionTreeGen, addlayernorm_case2)
{
  std::vector<ascir::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;

  // dtype 固定fp16, 1000
  // 固定需要输出x-out  100
  // 分三个模板 normal(0)  slice(1) welford(5)
  // 固定带bias，并且不需要broadcast 1

  // 1101
  ascir::AscGraph graph_normal("graph_normal");
  std::vector<std::vector<int64_t>> ranges = {{-1, -1}, {-1, -1}};
  ge::dt::Add_Layer_Norm_Normal_BeforeAutofuseV2(graph_normal, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<0>(graph_normal);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<0>(graph_normal);
  graphs.emplace_back(graph_normal);

  // 1111
  ascir::AscGraph graph_slice("graph_slice");
  ge::dt::Add_Layer_Norm_Slice_BeforeAutofuseV2(graph_slice, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<10>(graph_slice);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<10>(graph_slice);
  graphs.emplace_back(graph_slice);

  // 1151
  ascir::AscGraph graph_welford("graph_welford");
  ge::dt::Add_Layer_Norm_Welford_BeforeAutofuseV2(graph_welford, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<50>(graph_welford);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<50>(graph_welford);
  graphs.emplace_back(graph_welford);

  att::GenerateModelInfo(graphs, model_info_list);
  att::MakeJson(model_info_list, json_info);
  std::cout << json_info << std::endl;
  
  std::system("pwd");
  auto ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/tiling_func_main_add_layer_norm.cpp ./ -f").c_str());
  ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  std::map<std::string, std::string> options;
  options[kGenExtraInfo] = kIsTrue;
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  options["solver_type"] = "HighPerf";
  EXPECT_EQ(att::GenTilingImpl("AddLayerNorm", graphs, options), true);
}

TEST_F(TestDecisionTreeGen, addlayernorm_case3)
{
  std::vector<ascir::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;

  // dtype 固定fp16, 1000
  // 固定需要输出x-out  100
  // 分三个模板 normal(0)  slice(1) welford(5)
  // 固定带bias，并且不需要broadcast 1

  // 1101
  ascir::AscGraph graph_normal("graph_normal");
  std::vector<std::vector<int64_t>> ranges = {{1, 100000}, {1, 1000000}};
  ge::dt::Add_Layer_Norm_Normal_BeforeAutofuseV2(graph_normal, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<0>(graph_normal);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<0>(graph_normal);
  graphs.emplace_back(graph_normal);

  // 1111
  ascir::AscGraph graph_slice("graph_slice");
  ge::dt::Add_Layer_Norm_Slice_BeforeAutofuseV2(graph_slice, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<10>(graph_slice);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<10>(graph_slice);
  graphs.emplace_back(graph_slice);

  // 1151
  ascir::AscGraph graph_welford("graph_welford");
  ge::dt::Add_Layer_Norm_Welford_BeforeAutofuseV2(graph_welford, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<50>(graph_welford);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<50>(graph_welford);
  graphs.emplace_back(graph_welford);

  att::GenerateModelInfo(graphs, model_info_list);
  att::MakeJson(model_info_list, json_info);
  std::cout << json_info << std::endl;
  
  std::system("pwd");
  auto ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/tiling_func_main_add_layer_norm.cpp ./ -f").c_str());
  ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  std::map<std::string, std::string> options;
  options[kGenExtraInfo] = kIsTrue;
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  options["solver_type"] = "HighPerf";
  EXPECT_EQ(att::GenTilingImpl("AddLayerNorm", graphs, options), true);
}

TEST_F(TestDecisionTreeGen, addlayernorm_formal)
{
  std::vector<ascir::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;

  // dtype 固定fp16, 1000
  // 固定需要输出x-out  100
  // 分三个模板 normal(0)  slice(1) welford(5)
  // 固定带bias，并且不需要broadcast 1

  // 1101
  ascir::AscGraph graph_normal("graph_normal");
  std::vector<std::vector<int64_t>> ranges = {{1, 10000}, {1, 1048576}};
  ge::dt::Add_Layer_Norm_Normal_BeforeAutofuseV2(graph_normal, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<0>(graph_normal);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<0>(graph_normal);
  graphs.emplace_back(graph_normal);

  // 1111
  ascir::AscGraph graph_slice("graph_slice");
  ge::dt::Add_Layer_Norm_Slice_BeforeAutofuseV2(graph_slice, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<10>(graph_slice);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<10>(graph_slice);
  graphs.emplace_back(graph_slice);

  // 1151
  ascir::AscGraph graph_welford("graph_welford");
  ge::dt::Add_Layer_Norm_Welford_BeforeAutofuseV2(graph_welford, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<50>(graph_welford);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<50>(graph_welford);
  graphs.emplace_back(graph_welford);

  att::GenerateModelInfo(graphs, model_info_list);
  att::MakeJson(model_info_list, json_info);
  std::cout << json_info << std::endl;
  
  std::system("pwd");
  auto ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/tiling_func_main_add_layer_norm.cpp ./ -f").c_str());
  ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  std::map<std::string, std::string> options;
  options[kGenExtraInfo] = kIsTrue;
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  options[kWithTilingContext] = kIsTrue;
  options["solver_type"] = "HighPerf";
  EXPECT_EQ(att::GenTilingImpl("AddLayerNorm", graphs, options), true);
}



TEST_F(TestDecisionTreeGen, fa_case0)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::string op_name = "FA";
  std::vector<att::ModelInfo> model_info_list;

  ge::AscGraph graph("graph");
  std::vector<std::vector<int64_t>> ranges = {{1, 32}, {1, 20}, {1, 2}, {1, 8192}, {1, 8192}, {64, 128}};
  dt::FaBeforeAutoFuse(graph, ranges);
  dt::FaAfterScheduler(graph);
  dt::FaAfterQueBufAlloc(graph);
  graphs.emplace_back(graph);
  att::GenerateModelInfo(graphs, model_info_list);
  att::MakeJson(model_info_list, json_info);
  std::cout << json_info << std::endl;

  auto ret = std::system("cp ../test/st/testcase/tiling_func_main_fa.cpp ./ -f");
  ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/op_log.h ./ -f").c_str());
  ret = std::system("cp -r ../test/st/testcase/stub/tiling ./ -f");
  ret = std::system("cp -r ../test/st/testcase/stub/register ./ -f");
  EXPECT_EQ(ret, 0);

  std::map<std::string, std::string> options;
  options[kGenExtraInfo] = kIsTrue;
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  options[kHighPrecision] = kIsTrue;
  options["solver_type"] = "HighPerf";
  EXPECT_EQ(att::GenTilingImpl(op_name, graphs, options), true);
}


TEST_F(TestDecisionTreeGen, addlayernorm_e2e_case0) {
  std::vector<ascir::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;

  // dtype 固定fp16, 1000
  // 固定需要输出x-out  100
  // 分三个模板 normal(0)  slice(1) welford(5)
  // 固定带bias，并且不需要broadcast 1

  // 1101
  ascir::AscGraph graph_normal("graph_normal");
  graph_normal.SetTilingKey(1101u);
  ge::dt::Add_Layer_Norm_Normal_BeforeAutofuseNewCg(graph_normal);
  graphs.emplace_back(graph_normal);

  // 1102
  ascir::AscGraph graph_normal_brc("graph_normal_brc");
  graph_normal_brc.SetTilingKey(1102u);
  ge::dt::Add_Layer_Norm_Normal_BeforeAutofuseNewCg(graph_normal_brc, true);
  graphs.emplace_back(graph_normal_brc);

  // 1111
  ascir::AscGraph graph_slice("graph_slice");
  graph_slice.SetTilingKey(1111u);
  ge::dt::Add_Layer_Norm_Slice_BeforeAutofuseNewCg(graph_slice);
  graphs.emplace_back(graph_slice);

  // 1112
  ascir::AscGraph graph_slice_brc("graph_slice_brc");
  graph_slice_brc.SetTilingKey(1112u);
  ge::dt::Add_Layer_Norm_Slice_BeforeAutofuseNewCg(graph_slice_brc, true);
  graphs.emplace_back(graph_slice_brc);

  // 1151
  ascir::AscGraph graph_welford("graph_welford");
  graph_welford.SetTilingKey(1151u);
  ge::dt::Add_Layer_Norm_Welford_BeforeAutofuseNewCg(graph_welford);
  graphs.emplace_back(graph_welford);

  // 1152
  ascir::AscGraph graph_welford_brc("graph_welford_brc");
  graph_welford_brc.SetTilingKey(1152u);
  ge::dt::Add_Layer_Norm_Welford_BeforeAutofuseNewCg(graph_welford_brc, true);
  graphs.emplace_back(graph_welford_brc);

  std::map<std::string, std::string> options;
  options["output_file_path"] = "./";
  options["duration_level"] = "1";
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  options["solver_type"] = "HighPerf";
  // options[kSocVersion] = "Ascend910D";
  EXPECT_EQ(att::GenTilingImpl("AddLayerNorm", graphs, options), true);
}



TEST_F(TestDecisionTreeGen, addlayernorm_e2e_case1) {
  std::vector<ascir::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;

  // dtype 固定fp16, 1000
  // 固定需要输出x-out  100
  // 分三个模板 normal(0)  slice(1) welford(5)
  // 固定带bias，并且不需要broadcast 1

  // 1101
  ascir::AscGraph graph_normal("graph_normal");
  graph_normal.SetTilingKey(1101u);
  ge::dt::Add_Layer_Norm_Normal_BeforeAutofuseNewCg(graph_normal);
  graphs.emplace_back(graph_normal);

  // 1102
  ascir::AscGraph graph_normal_brc("graph_normal_brc");
  graph_normal_brc.SetTilingKey(1102u);
  ge::dt::Add_Layer_Norm_Normal_BeforeAutofuseNewCg(graph_normal_brc, true);
  graphs.emplace_back(graph_normal_brc);

  // 1111
  ascir::AscGraph graph_slice("graph_slice");
  graph_slice.SetTilingKey(1111u);
  ge::dt::Add_Layer_Norm_Slice_BeforeAutofuseNewCg(graph_slice);
  graphs.emplace_back(graph_slice);

  // 1112
  ascir::AscGraph graph_slice_brc("graph_slice_brc");
  graph_slice_brc.SetTilingKey(1112u);
  ge::dt::Add_Layer_Norm_Slice_BeforeAutofuseNewCg(graph_slice_brc, true);
  graphs.emplace_back(graph_slice_brc);

  // 1151
  ascir::AscGraph graph_welford("graph_welford");
  graph_welford.SetTilingKey(1151u);
  ge::dt::Add_Layer_Norm_Welford_BeforeAutofuseNewCg(graph_welford);
  graphs.emplace_back(graph_welford);

  // 1152
  ascir::AscGraph graph_welford_brc("graph_welford_brc");
  graph_welford_brc.SetTilingKey(1152u);
  ge::dt::Add_Layer_Norm_Welford_BeforeAutofuseNewCg(graph_welford_brc, true);
  graphs.emplace_back(graph_welford_brc);

  std::map<std::string, std::string> options;
  options["output_file_path"] = "./";
  options["gen_extra_info"] = "1";
  options["with_tiling_context"] = "1";
  options["duration_level"] = "1";
  options["solver_type"] = "HighPerf";
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  // options[kSocVersion] = "Ascend910D";
  EXPECT_EQ(att::GenTilingImpl("AddLayerNorm", graphs, options), true);

  auto ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/tiling_func ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/create_struct.cpp ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system("g++ create_struct.cpp -o create_struct");
  EXPECT_EQ(ret, 0);
  ret = std::system("./create_struct");
  EXPECT_EQ(ret, 0);
  std::cout << "gen struct success!" << std::endl;
  ret = std::system(
      std::string("cp ").append(TOP_DIR).append("/test/st/testcase/op_log.h ./tiling_func/include/op_log.h -f").c_str());
  EXPECT_EQ(ret, 0);

  ret = std::system("cp ./tiling_func.cpp ./tiling_func/src/ -f");
  EXPECT_EQ(ret, 0);
  ret = std::system("cp ./decision_tree.h ./tiling_func/src/ -f");
  EXPECT_EQ(ret, 0);
  ret = std::system("cp ./tiling_data.h ./tiling_func/include/ -f");
  EXPECT_EQ(ret, 0);
  ret = std::system("cp ./struct_info.h ./tiling_func/include/ -f");
  EXPECT_EQ(ret, 0);
  std::cout << "cp success!" << std::endl;

  std::string run_bash = "cd ./tiling_func/ && bash ./build.sh";
#ifdef ASCEND_INSTALL_PATH
  std::string path(ASCEND_INSTALL_PATH);
  run_bash += " " + path;
#endif
  run_bash.append(" ").append(TOP_DIR);
  std::cout << run_bash << std::endl;
  ret = std::system(run_bash.c_str());
  EXPECT_EQ(ret, 0);
  std::cout << "run bash success!" << std::endl;
}

TEST_F(TestDecisionTreeGen, addlayernorm_e2e_case2) {
  std::vector<ascir::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;

  // dtype 固定fp16, 1000
  // 固定需要输出x-out  100
  // 分三个模板 normal(0)  slice(1) welford(5)
  // 固定带bias，并且不需要broadcast 1

  // 1101
  ascir::AscGraph graph_normal("graph_normal");
  graph_normal.SetTilingKey(1101u);
  ge::dt::Add_Layer_Norm_Normal_BeforeAutofuseNewCg(graph_normal);
  graphs.emplace_back(graph_normal);

  // 1102
  ascir::AscGraph graph_normal_brc("graph_normal_brc");
  graph_normal_brc.SetTilingKey(1102u);
  ge::dt::Add_Layer_Norm_Normal_BeforeAutofuseNewCg(graph_normal_brc, true);
  graphs.emplace_back(graph_normal_brc);

  // 1111
  ascir::AscGraph graph_slice("graph_slice");
  graph_slice.SetTilingKey(1111u);
  ge::dt::Add_Layer_Norm_Slice_BeforeAutofuseNewCg(graph_slice);
  graphs.emplace_back(graph_slice);

  // 1112
  ascir::AscGraph graph_slice_brc("graph_slice_brc");
  graph_slice_brc.SetTilingKey(1112u);
  ge::dt::Add_Layer_Norm_Slice_BeforeAutofuseNewCg(graph_slice_brc, true);
  graphs.emplace_back(graph_slice_brc);

  // 1151
  ascir::AscGraph graph_welford("graph_welford");
  graph_welford.SetTilingKey(1151u);
  ge::dt::Add_Layer_Norm_Welford_BeforeAutofuseNewCg(graph_welford);
  graphs.emplace_back(graph_welford);

  // 1152
  ascir::AscGraph graph_welford_brc("graph_welford_brc");
  graph_welford_brc.SetTilingKey(1152u);
  ge::dt::Add_Layer_Norm_Welford_BeforeAutofuseNewCg(graph_welford_brc, true);
  graphs.emplace_back(graph_welford_brc);

  std::map<std::string, std::string> options;
  options["output_file_path"] = "./";
  options["gen_extra_info"] = "1";
  options["with_tiling_context"] = "1";
  options["duration_level"] = "1";
  options["solver_type"] = "HighPerf";
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  options[kSocVersion] = "Ascend910D";
  EXPECT_EQ(att::GenTilingImpl("AddLayerNorm", graphs, options), true);

  auto ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/tiling_func ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/create_struct.cpp ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system("g++ create_struct.cpp -o create_struct");
  EXPECT_EQ(ret, 0);
  ret = std::system("./create_struct");
  EXPECT_EQ(ret, 0);
  std::cout << "gen struct success!" << std::endl;
  ret = std::system(
      std::string("cp ").append(TOP_DIR).append("/test/st/testcase/op_log.h ./tiling_func/include/op_log.h -f").c_str());
  EXPECT_EQ(ret, 0);

  ret = std::system("cp ./tiling_func.cpp ./tiling_func/src/ -f");
  EXPECT_EQ(ret, 0);
  ret = std::system("cp ./decision_tree.h ./tiling_func/src/ -f");
  EXPECT_EQ(ret, 0);
  ret = std::system("cp ./tiling_data.h ./tiling_func/include/ -f");
  EXPECT_EQ(ret, 0);
  ret = std::system("cp ./struct_info.h ./tiling_func/include/ -f");
  EXPECT_EQ(ret, 0);
  std::cout << "cp success!" << std::endl;

  std::string run_bash = "cd ./tiling_func/ && bash ./build.sh";
#ifdef ASCEND_INSTALL_PATH
  std::string path(ASCEND_INSTALL_PATH);
  run_bash += " " + path;
#endif
  run_bash.append(" ").append(TOP_DIR);
  std::cout << run_bash << std::endl;
  ret = std::system(run_bash.c_str());
  EXPECT_EQ(ret, 0);
  std::cout << "run bash success!" << std::endl;
}

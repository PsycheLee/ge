/**
 * Copyright (C) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed unde the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the license is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */
#include "gtest/gtest.h"
#include <iostream>
#include <fstream>
#include "ascir_ops.h"
#include "decision_tree/trainer.h"
#include "decision_tree/decision_tree_gen.h"
#include "decision_tree/decision_tree_eval.h"
#include "add_layer_norm.h"
#include "code_printer.h"
#include "tiling_code_generator.h"
#include "fa.h"
#include "gen_tiling_impl.h"

using namespace ge::ascir_op;
namespace ascir {
using namespace ge;
}
using namespace att;
using AscGraph = ge::AscGraph;

// using namespace ge::ascir_op;
class TestDecisionTreeGen : public ::testing::Test {
 public:
  static void TearDownTestCase() {
    setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "1", 1);
    std::cout << "Test end." << std::endl;
  }
  static void SetUpTestCase() {
    setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "0", 1);
    std::cout << "Test begin." << std::endl;
  }
  void SetUp() override {}
  void TearDown() override {}
};


TEST_F(TestDecisionTreeGen, TrainerTest) {
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> train_inputs_map = {{0, {{1, 2, 3}, {4, 5, 6}}}, {1, {{7, 8, 9}, {10, 11, 12}}}};
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> train_tilings_map = {{0, {{1, 2, 3}, {4, 5, 6}}}, {1, {{7, 8, 9}, {10, 11, 12}}}};
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> test_inputs_map = {{0, {{1, 2, 3}, {4, 5, 6}}}, {1, {{7, 8, 9}, {10, 11, 12}}}};
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> test_tilings_map = {{0, {{1, 2, 3}, {4, 5, 6}}}, {1, {{7, 8, 9}, {10, 11, 12}}}};
  DecisionTreeTrainer trainer(train_inputs_map, train_tilings_map, test_inputs_map, test_tilings_map, "./", true);
  EXPECT_EQ(trainer.DoTraining(), SUCCESS);
}


TEST_F(TestDecisionTreeGen, DTGenTest1) {
  std::vector<ascir::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;

  // dtype 固定fp16, 1000
  // 固定需要输出x-out  100
  // 分三个模板 normal(0)  slice(1) welford(5)
  // 固定带bias，并且不需要broadcast 1

  std::vector<std::vector<int64_t>> ranges = {{1, 512}, {1, 16384}};
  // 1101
  ascir::AscGraph graph_normal("graph_normal");
  graph_normal.SetTilingKey(1101u);
  ge::dt::Add_Layer_Norm_Normal_BeforeAutofuseV2(graph_normal, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<0>(graph_normal);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<0>(graph_normal);
  graphs.emplace_back(graph_normal);

  // 1111
  ascir::AscGraph graph_slice("graph_slice");
  graph_slice.SetTilingKey(1111u);
  ge::dt::Add_Layer_Norm_Slice_BeforeAutofuseV2(graph_slice, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<10>(graph_slice);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<10>(graph_slice);
  graphs.emplace_back(graph_slice);

  // 1151
  ascir::AscGraph graph_welford("graph_welford");
  graph_welford.SetTilingKey(1151u);
  ge::dt::Add_Layer_Norm_Welford_BeforeAutofuseV2(graph_welford, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<50>(graph_welford);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<50>(graph_welford);
  graphs.emplace_back(graph_welford);

  att::GenerateModelInfo(graphs, model_info_list);
  att::MakeJson(model_info_list, json_info);
  std::cout << json_info << std::endl;

  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.gen_extra_infos = true;
  config.open_dt = true;
  config.training_phase = true;
  config.debug_mode = true;
  config.high_precision = true;
  
  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode("AddLayerNorm", model_info_list, config), SUCCESS);
  std::system("pwd");
  auto ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  DecisionTreeGenerator dt_gen(model_info_list, config.path, config.debug_mode, config.high_precision);
  EXPECT_EQ(dt_gen.GenDecisionTree(), SUCCESS);
  config.debug_mode = false;
  DecisionTreeGenerator dt_gen_no_debug(model_info_list, config.path, config.debug_mode, config.high_precision);
  EXPECT_EQ(dt_gen_no_debug.GenDecisionTree(), SUCCESS);
}

TEST_F(TestDecisionTreeGen, DTGenTest2) {
  std::vector<ascir::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;

  // dtype 固定fp16, 1000
  // 固定需要输出x-out  100
  // 分三个模板 normal(0)  slice(1) welford(5)
  // 固定带bias，并且不需要broadcast 1

  std::vector<std::vector<int64_t>> ranges = {{-1, -1}, {-1, -1}};
  // 1101
  ascir::AscGraph graph_normal("graph_normal");
  graph_normal.SetTilingKey(1101u);
  ge::dt::Add_Layer_Norm_Normal_BeforeAutofuseV2(graph_normal, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<0>(graph_normal);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<0>(graph_normal);
  graphs.emplace_back(graph_normal);

  // 1111
  ascir::AscGraph graph_slice("graph_slice");
  graph_slice.SetTilingKey(1111u);
  ge::dt::Add_Layer_Norm_Slice_BeforeAutofuseV2(graph_slice, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<10>(graph_slice);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<10>(graph_slice);
  graphs.emplace_back(graph_slice);

  // 1151
  ascir::AscGraph graph_welford("graph_welford");
  graph_welford.SetTilingKey(1151u);
  ge::dt::Add_Layer_Norm_Welford_BeforeAutofuseV2(graph_welford, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<50>(graph_welford);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<50>(graph_welford);
  graphs.emplace_back(graph_welford);

  att::GenerateModelInfo(graphs, model_info_list);
  att::MakeJson(model_info_list, json_info);
  std::cout << json_info << std::endl;

  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.gen_extra_infos = true;
  config.open_dt = true;
  config.training_phase = true;
  config.debug_mode = true;
  config.high_precision = true;

  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode("AddLayerNorm", model_info_list, config), SUCCESS);
  std::system("pwd");
  auto ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  DecisionTreeGenerator dt_gen(model_info_list, config.path, config.debug_mode, config.high_precision);
  EXPECT_EQ(dt_gen.GenDecisionTree(), SUCCESS);
}

TEST_F(TestDecisionTreeGen, DTGenTest3) {
  std::vector<ascir::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;

  // dtype 固定fp16, 1000
  // 固定需要输出x-out  100
  // 分三个模板 normal(0)  slice(1) welford(5)
  // 固定带bias，并且不需要broadcast 1

  std::vector<std::vector<int64_t>> ranges = {{1, 512}, {1, 512}};
  // 1101
  ascir::AscGraph graph_normal("graph_normal");
  graph_normal.SetTilingKey(1101u);
  ge::dt::Add_Layer_Norm_Normal_BeforeAutofuseV2(graph_normal, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<0>(graph_normal);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<0>(graph_normal);
  graphs.emplace_back(graph_normal);

  // 1111
  ascir::AscGraph graph_slice("graph_slice");
  graph_slice.SetTilingKey(1111u);
  ge::dt::Add_Layer_Norm_Slice_BeforeAutofuseV2(graph_slice, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<10>(graph_slice);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<10>(graph_slice);
  graphs.emplace_back(graph_slice);

  // 1151
  ascir::AscGraph graph_welford("graph_welford");
  graph_welford.SetTilingKey(1151u);
  ge::dt::Add_Layer_Norm_Welford_BeforeAutofuseV2(graph_welford, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<50>(graph_welford);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<50>(graph_welford);
  graphs.emplace_back(graph_welford);

  att::GenerateModelInfo(graphs, model_info_list);
  att::MakeJson(model_info_list, json_info);
  std::cout << json_info << std::endl;

  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.gen_extra_infos = true;
  config.open_dt = true;
  config.training_phase = true;
  config.debug_mode = true;
  config.high_precision = true;

  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode("AddLayerNorm", model_info_list, config), SUCCESS);
  std::system("pwd");
  auto ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  DecisionTreeGenerator dt_gen(model_info_list, config.path, config.debug_mode, config.high_precision);
  EXPECT_EQ(dt_gen.GenDecisionTree(), SUCCESS);
}


TEST_F(TestDecisionTreeGen, DTGenTest4) {
  std::vector<ascir::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;

  // dtype 固定fp16, 1000
  // 固定需要输出x-out  100
  // 分三个模板 normal(0)  slice(1) welford(5)
  // 固定带bias，并且不需要broadcast 1

  std::vector<std::vector<int64_t>> ranges = {{1, 256 * 1024+1}, {1, -1}};
  // 1101
  ascir::AscGraph graph_normal("graph_normal");
  graph_normal.SetTilingKey(1101u);
  ge::dt::Add_Layer_Norm_Normal_BeforeAutofuseV2(graph_normal, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<0>(graph_normal);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<0>(graph_normal);
  graphs.emplace_back(graph_normal);

  // 1111
  ascir::AscGraph graph_slice("graph_slice");
  graph_slice.SetTilingKey(1111u);
  ge::dt::Add_Layer_Norm_Slice_BeforeAutofuseV2(graph_slice, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<10>(graph_slice);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<10>(graph_slice);
  graphs.emplace_back(graph_slice);

  // 1151
  ascir::AscGraph graph_welford("graph_welford");
  graph_welford.SetTilingKey(1151u);
  ge::dt::Add_Layer_Norm_Welford_BeforeAutofuseV2(graph_welford, ranges);
  ge::dt::Add_Layer_Norm_AfterSchedulerV2<50>(graph_welford);
  ge::dt::Add_Layer_Norm_AfterQueBufAllocV2<50>(graph_welford);
  graphs.emplace_back(graph_welford);

  att::GenerateModelInfo(graphs, model_info_list);
  att::MakeJson(model_info_list, json_info);
  std::cout << json_info << std::endl;

  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.gen_extra_infos = true;
  config.open_dt = true;
  config.training_phase = true;
  config.debug_mode = true;
  config.high_precision = true;

  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode("AddLayerNorm", model_info_list, config), SUCCESS);
  std::system("pwd");
  auto ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  DecisionTreeGenerator dt_gen(model_info_list, config.path, config.debug_mode);
  EXPECT_EQ(dt_gen.GenDecisionTree(), FAILED);
}


TEST_F(TestDecisionTreeGen, DTGenTest5) {
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::string op_name = "FA";
  std::vector<att::ModelInfo> model_info_list;

  ge::AscGraph graph("graph");
  std::vector<std::vector<int64_t>> ranges = {{1, 100000}, {1, 100000}, {1, 100000}, {1, 100000}, {1, 100000}, {1, 100000}};
  dt::FaBeforeAutoFuse(graph, ranges);
  dt::FaAfterScheduler(graph);
  dt::FaAfterQueBufAlloc(graph);
  graphs.emplace_back(graph);
  att::GenerateModelInfo(graphs, model_info_list);

  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.gen_extra_infos = true;
  config.open_dt = true;
  config.training_phase = true;
  config.debug_mode = true;
  
  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode("FA", model_info_list, config), SUCCESS);
  std::system("pwd");
  auto ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  DecisionTreeGenerator dt_gen(model_info_list, config.path, config.debug_mode);
  EXPECT_EQ(dt_gen.GenDecisionTree(), FAILED);
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.gen_extra_infos = true;
  config.open_dt = true;
  config.training_phase = true;
  config.debug_mode = false;
  config.high_precision = true;
  
  EXPECT_EQ(generator.GenTilingCode("FA", model_info_list, config), SUCCESS);
  DecisionTreeGenerator dt_gen_no_debug(model_info_list, config.path, config.debug_mode);
  EXPECT_EQ(dt_gen_no_debug.GenDecisionTree(), FAILED);
}


TEST_F(TestDecisionTreeGen, fa_e2e)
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
  options[kGenConfigType] = "HighPerf";
  EXPECT_EQ(att::GenTilingImpl(op_name, graphs, options), true);
}
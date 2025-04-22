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
  void SetUp() override {
    setenv("ASCEND_GLOBAL_LOG_LEVEL", "4", 1);
  }
  void TearDown() override {
    unsetenv("ASCEND_GLOBAL_LOG_LEVEL");
  }
};


TEST_F(TestDecisionTreeGen, TrainerTest) {
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> train_inputs_map = {{0, {{1, 2, 3}, {4, 5, 6}}}, {1, {{7, 8, 9}, {10, 11, 12}}}};
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> train_tilings_map = {{0, {{1, 2, 3}, {4, 5, 6}}}, {1, {{7, 8, 9}, {10, 11, 12}}}};
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> test_inputs_map = {{0, {{1, 2, 3}, {4, 5, 6}}}, {1, {{7, 8, 9}, {10, 11, 12}}}};
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> test_tilings_map = {{0, {{1, 2, 3}, {4, 5, 6}}}, {1, {{7, 8, 9}, {10, 11, 12}}}};
  DecisionTreeTrainer trainer(train_inputs_map, train_tilings_map, test_inputs_map, test_tilings_map, "./", "OpTest", true);
  EXPECT_EQ(trainer.DoTraining(), ge::SUCCESS);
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

  auto ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/tiling_func_main_fa.cpp ./ -f").c_str());
  ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  std::map<std::string, std::string> options;
  options[kGenExtraInfo] = kIsTrue;
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  options[kHighPrecision] = kIsTrue;
  options[kGenConfigType] = "HighPerf";
  EXPECT_EQ(att::GenTilingImpl(op_name, graphs, options), true);
}
TEST_F(TestDecisionTreeGen, fa_with_json)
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

  auto ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/tiling_func_main_fa.cpp ./ -f").c_str());
  ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  std::map<std::string, std::string> options;
  options[kGenExtraInfo] = kIsTrue;
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  options[kHighPrecision] = kIsTrue;
  options["solver_type"] = "HighPerf";
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/ut/testcase/decision_tree/flash_attention.json ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  options[kDTConfigPath] = "./flash_attention.json";
  EXPECT_EQ(att::GenTilingImpl(op_name, graphs, options), true);
}

TEST_F(TestDecisionTreeGen, fa_with_json_error_tiling_key)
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

  auto ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/tiling_func_main_fa.cpp ./ -f").c_str());
  ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  std::map<std::string, std::string> options;
  options[kGenExtraInfo] = kIsTrue;
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  options[kHighPrecision] = kIsTrue;
  options["solver_type"] = "HighPerf";
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/ut/testcase/decision_tree/flash_attention_2.json ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  options[kDTConfigPath] = "./flash_attention_2.json";
  EXPECT_EQ(att::GenTilingImpl(op_name, graphs, options), true);
}

TEST_F(TestDecisionTreeGen, fa_with_json_error_range)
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

  auto ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/tiling_func_main_fa.cpp ./ -f").c_str());
  ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  std::map<std::string, std::string> options;
  options[kGenExtraInfo] = kIsTrue;
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  options[kHighPrecision] = kIsTrue;
  options["solver_type"] = "HighPerf";
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/ut/testcase/decision_tree/flash_attention_3.json ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  options[kDTConfigPath] = "./flash_attention_3.json";
  EXPECT_EQ(att::GenTilingImpl(op_name, graphs, options), true);
}

TEST_F(TestDecisionTreeGen, fa_with_json_error_align)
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

  auto ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/tiling_func_main_fa.cpp ./ -f").c_str());
  ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  std::map<std::string, std::string> options;
  options[kGenExtraInfo] = kIsTrue;
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  options[kHighPrecision] = kIsTrue;
  options["solver_type"] = "HighPerf";
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/ut/testcase/decision_tree/flash_attention_4.json ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  options[kDTConfigPath] = "./flash_attention_4.json";
  EXPECT_EQ(att::GenTilingImpl(op_name, graphs, options), true);
}

TEST_F(TestDecisionTreeGen, fa_with_json_error_align_is_str)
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

  auto ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/tiling_func_main_fa.cpp ./ -f").c_str());
  ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  std::map<std::string, std::string> options;
  options[kGenExtraInfo] = kIsTrue;
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  options[kHighPrecision] = kIsTrue;
  options["solver_type"] = "HighPerf";
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/ut/testcase/decision_tree/flash_attention_5.json ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  options[kDTConfigPath] = "./flash_attention_5.json";
  EXPECT_EQ(att::GenTilingImpl(op_name, graphs, options), true);
}

TEST_F(TestDecisionTreeGen, fa_with_json_error_range_overflow)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::string op_name = "FA";
  std::vector<att::ModelInfo> model_info_list;

  ge::AscGraph graph("graph");
  std::vector<std::vector<int64_t>> ranges = {{1, 32}, {1, 20}, {1, 2}, {1, 262145}, {1, 262145}, {64, 128}};
  dt::FaBeforeAutoFuse(graph, ranges);
  dt::FaAfterScheduler(graph);
  dt::FaAfterQueBufAlloc(graph);
  graphs.emplace_back(graph);
  att::GenerateModelInfo(graphs, model_info_list);
  att::MakeJson(model_info_list, json_info);
  std::cout << json_info << std::endl;

  auto ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/tiling_func_main_fa.cpp ./ -f").c_str());
  ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  std::map<std::string, std::string> options;
  options[kGenExtraInfo] = kIsTrue;
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  options[kHighPrecision] = kIsTrue;
  options["solver_type"] = "HighPerf";
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/ut/testcase/decision_tree/flash_attention_6.json ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  options[kDTConfigPath] = "./flash_attention_6.json";
  EXPECT_EQ(att::GenTilingImpl(op_name, graphs, options), true);
}

TEST_F(TestDecisionTreeGen, fa_with_json_input_var_miss)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::string op_name = "FA";
  std::vector<att::ModelInfo> model_info_list;

  ge::AscGraph graph("graph");
  std::vector<std::vector<int64_t>> ranges = {{1, 32}, {1, 20}, {1, 2}, {1, 262145}, {1, 262145}, {64, 128}};
  dt::FaBeforeAutoFuse(graph, ranges);
  dt::FaAfterScheduler(graph);
  dt::FaAfterQueBufAlloc(graph);
  graphs.emplace_back(graph);
  att::GenerateModelInfo(graphs, model_info_list);
  att::MakeJson(model_info_list, json_info);
  std::cout << json_info << std::endl;

  auto ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/tiling_func_main_fa.cpp ./ -f").c_str());
  ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  std::map<std::string, std::string> options;
  options[kGenExtraInfo] = kIsTrue;
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  options[kHighPrecision] = kIsTrue;
  options["solver_type"] = "HighPerf";
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/ut/testcase/decision_tree/flash_attention_7.json ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  options[kDTConfigPath] = "./flash_attention_7.json";
  EXPECT_EQ(att::GenTilingImpl(op_name, graphs, options), true);
}

TEST_F(TestDecisionTreeGen, fa_with_json_min_gt_max)
{
  std::vector<ge::AscGraph> graphs;
  std::string json_info;
  std::string op_name = "FA";
  std::vector<att::ModelInfo> model_info_list;

  ge::AscGraph graph("graph");
  std::vector<std::vector<int64_t>> ranges = {{1, 32}, {1, 20}, {1, 2}, {1, 262145}, {1, 262145}, {64, 128}};
  dt::FaBeforeAutoFuse(graph, ranges);
  dt::FaAfterScheduler(graph);
  dt::FaAfterQueBufAlloc(graph);
  graphs.emplace_back(graph);
  att::GenerateModelInfo(graphs, model_info_list);
  att::MakeJson(model_info_list, json_info);
  std::cout << json_info << std::endl;

  auto ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/tiling_func_main_fa.cpp ./ -f").c_str());
  ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  std::map<std::string, std::string> options;
  options[kGenExtraInfo] = kIsTrue;
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  options[kHighPrecision] = kIsTrue;
  options["solver_type"] = "HighPerf";
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/ut/testcase/decision_tree/flash_attention_8.json ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  options[kDTConfigPath] = "./flash_attention_8.json";
  EXPECT_EQ(att::GenTilingImpl(op_name, graphs, options), true);
}

TEST_F(TestDecisionTreeGen, fa_with_json_range_not_array)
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
  std::map<std::string, std::string> options;
  options[kDumpDebugInfo] = "./";
  att::GenerateModelInfo(graphs, model_info_list, options);
  att::MakeJson(model_info_list, json_info);
  std::cout << json_info << std::endl;

  auto ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/tiling_func_main_fa.cpp ./ -f").c_str());
  ret = std::system(std::string("cp ").append(UT_DIR).append("/testcase/op_log.h ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/tiling ./ -f").c_str());
  ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  options[kGenExtraInfo] = kIsTrue;
  options[kOpenDT] = kIsTrue;
  options[kDTDebug] = kIsTrue;
  options[kHighPrecision] = kIsTrue;
  options["solver_type"] = "HighPerf";
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/test/ut/testcase/decision_tree/flash_attention_9.json ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  options[kDTConfigPath] = "./flash_attention_9.json";
  EXPECT_EQ(att::GenTilingImpl(op_name, graphs, options), true);
}
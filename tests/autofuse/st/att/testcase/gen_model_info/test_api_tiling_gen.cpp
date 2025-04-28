/**
* Copyright (C) Huawei Technologies Co., Ltd. 2025 All rights reserved.
*
* Licensed under the Apache License, Version 2.0 (the "License");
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
#include <iostream>
#include "gtest/gtest.h"
#include "tiling_code_generator.h"
#include "gen_model_info.h"
#include "ascir_ops.h"
#include "autofuse_config/auto_fuse_config.h"
#include "base/model_info.h"
#include "common/ascgen_log.h"
#include "gen_tiling_impl.h"

using namespace ge::ascir_op;
namespace ascir {
constexpr int64_t ID_NONE = -1;
using namespace ge;
using HintGraph=AscGraph;
}
using namespace att;
class TestApiTilingGen : public ::testing::Test {
 public:
  static void TearDownTestCase()
  {
    std::cout << "Test end." << std::endl;
  }
  static void SetUpTestCase()
  {
    std::cout << "Test begin." << std::endl;
  }
  void SetUp() override {
     // Code here will be called immediately after the constructor (right
     // before each test).
     setenv("ASCEND_GLOBAL_LOG_LEVEL", "4", 1);
  }

  void TearDown() override {
     // Code here will be called immediately after each test (right
     // before the destructor).
     unsetenv("ASCEND_GLOBAL_LOG_LEVEL");
  }
};

namespace ge {
namespace ascir {
namespace cg {
Status BuildTransposeAscendGraph(ge::AscGraph &graph) {
  auto ND = ge::Symbol("ND");
  auto nd = graph.CreateAxis("nd", ND);
  auto [ndB, ndb] = graph.BlockSplit(nd.id);
  auto [ndbT, ndbt] = graph.TileSplit(ndb->id);
  auto data1 = graph.CreateContiguousData("input1", DT_FLOAT, {nd});
  auto data2 = graph.CreateContiguousData("input2", DT_FLOAT, {nd});
  LOOP(*ndB) {
    LOOP(*ndbT) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 1);
      auto load2_perm = Load("load2", data2).TQue(Position::kPositionVecIn, 1, 2);
      auto broadcast = Broadcast("broadcast", load1).TBuf(Position::kPositionVecOut);
      auto transpose = Transpose("transpose", broadcast, load2_perm).TQue(Position::kPositionVecOut, 1, 2);
      auto store1 = Store("store1", transpose);
      auto output1 = Output("output1", store1);
      auto add = Add("add", broadcast, load2_perm).TQue(Position::kPositionVecOut, 1, 2);
      auto store2 = Store("store2", add);
      auto output2 = Output("output2", store2);
      load1.mem->reuse_id = 0;
      transpose.mem->reuse_id = 1;
      load2_perm.mem->reuse_id = 2;
      add.mem->reuse_id = 3;
    }
  }
  auto transpose = graph.FindNode("transpose");
  GE_ASSERT_NOTNULL(transpose);
  transpose->attr.api.unit = ComputeUnit::kUnitVector;
  return ge::SUCCESS;
}

Status BuildFlashSoftmaxAscendGraph(ge::AscGraph &graph) {
  auto ND = ge::Symbol("ND");
  auto nd = graph.CreateAxis("nd", ND);
  auto [ndB, ndb] = graph.BlockSplit(nd.id);
  auto [ndbT, ndbt] = graph.TileSplit(ndb->id);
  auto data1 = graph.CreateContiguousData("input1", DT_FLOAT, {nd});
  auto data2 = graph.CreateContiguousData("input2", DT_FLOAT, {nd});
  LOOP(*ndB) {
    LOOP(*ndbT) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 1);
      auto load2 = Load("load2", data2).TQue(Position::kPositionVecIn, 1, 2);
      auto broadcast = Broadcast("broadcast", load1).TBuf(Position::kPositionVecOut);
      auto [softmax_out1, softmax_out2, softmax_out3] = FlashSoftmax("softmax", broadcast, load2, load2);
      auto store1 = Store("store1", softmax_out1);
      auto store2 = Store("store2", softmax_out2);
      auto store3 = Store("store3", softmax_out3);
      auto output1 = Output("output1", store1);
      auto output2 = Output("output2", store2);
      auto output3 = Output("output2", store3);
    }
  }
  auto softmax = graph.FindNode("softmax");
  GE_ASSERT_NOTNULL(softmax);
  softmax->attr.api.unit = ComputeUnit::kUnitVector;
  return ge::SUCCESS;
}

Status BuildMatMulDemoAscendGraph(ge::AscGraph &graph) {
  auto ND = ge::Symbol("ND");
  auto nd = graph.CreateAxis("nd", ND);
  auto [ndB, ndb] = graph.BlockSplit(nd.id);
  auto [ndbT, ndbt] = graph.TileSplit(ndb->id);
  auto data1 = graph.CreateContiguousData("input1", DT_FLOAT, {nd});
  auto data2 = graph.CreateContiguousData("input2", DT_FLOAT, {nd});
  LOOP(*ndB) {
    LOOP(*ndbT) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 1);
      auto load2 = Load("load2", data2).TQue(Position::kPositionVecIn, 1, 2);
      auto broadcast = Broadcast("broadcast", load1).TBuf(Position::kPositionVecOut);
      auto mat_mul_out = MatMul("mat_mul", broadcast, load2);
      auto store1 = Store("store1", mat_mul_out);
      auto output1 = Output("output1", store1);
    }
  }
  auto mat_mul = graph.FindNode("mat_mul");
  GE_ASSERT_NOTNULL(mat_mul);
  mat_mul->attr.api.unit = ComputeUnit::kUnitVector;
  return ge::SUCCESS;
}
}
}
}

TEST_F(TestApiTilingGen, gen_transpose_api_tiling_success)
{
  std::vector<ascir::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ascir::AscGraph graph_normal("graph_normal");
  graph_normal.SetTilingKey(1101u);
  ASSERT_EQ(ge::ascir::cg::BuildTransposeAscendGraph(graph_normal), ge::SUCCESS);
  graphs.emplace_back(graph_normal);

  std::map<std::string, std::string> options;
  options["output_file_path"] = "./";
  options["solver_type"] = "AxesReorder";
  ascir::ScheduleGroup schedule_group1;
  ascir::ScheduleGroup schedule_group2;
  ascir::ScheduleResult schedule_result1;
  ascir::ScheduleResult schedule_result2;
  std::vector<ascir::ScheduleResult> schedule_results;
  schedule_group1.impl_graphs.emplace_back(graph_normal);
  schedule_group2.impl_graphs.emplace_back(graph_normal);
  schedule_result1.schedule_groups.emplace_back(schedule_group1);
  schedule_result2.schedule_groups.emplace_back(schedule_group2);
  schedule_results.emplace_back(schedule_result1);
  schedule_results.emplace_back(schedule_result2);
  std::string tiling_func;
  EXPECT_EQ(GenTilingImplAutoFuseV2("Transpose", schedule_results, options, tiling_func), true);
  std::ofstream oss;
  oss.open("transpose_autofuse_tiling_func.cpp", std::ios::out);
  oss << "#include \"Transpose_tiling_data.h\"\n";
  oss << tiling_func;
  oss.close();

  TilingCodeGenerator generator;
  TilingCodeGenConfig generator_config;
  std::map<std::string, std::string> tiling_res;
  std::map<size_t, ParsedScheduleResult> all_model_infos;
  GetModelInfoMap(schedule_results, options, all_model_infos);
  generator_config.type = TilingImplType::HIGH_PERF;
  generator_config.tiling_data_type_name = options[kTilingDataTypeName];
  generator_config.gen_tiling_data = true;
  generator_config.gen_extra_infos = true;
  EXPECT_EQ(generator.GenTilingCode("Transpose", all_model_infos, generator_config, tiling_res), ge::SUCCESS);
  oss.open("Transpose_tiling_data.h", std::ios::out);
  oss << tiling_res["graph_normalTilingData"];
  oss.close();
  auto ret = std::system(
      std::string("cp ").append(TOP_DIR).append("/tests/st/att/testcase/tiling_func_main_transpose.cpp ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system(std::string("cp ").append(TOP_DIR).append("/tests/st/att/testcase/op_log.h ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/tests/st/att/testcase/stub/tiling ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/tests/st/att/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);

  ret = std::system(
      "g++ tiling_func_main_transpose.cpp transpose_autofuse_tiling_func.cpp -o tiling_func_main_transpose -I ./ "
      "-DSTUB_LOG");
  // 校验编译是否通过
  EXPECT_EQ(ret, 0);
  // 校验生成的TilingApi是否可以正常执行
  ret = std::system("./tiling_func_main_transpose");
}

TEST_F(TestApiTilingGen, gen_softmax_api_tiling_success)
{
  std::vector<ascir::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ascir::AscGraph graph_normal("graph_normal");
  graph_normal.SetTilingKey(1101u);
  ASSERT_EQ(ge::ascir::cg::BuildFlashSoftmaxAscendGraph(graph_normal), ge::SUCCESS);
  graphs.emplace_back(graph_normal);

  std::map<std::string, std::string> options;
  options["output_file_path"] = "./";
  options["solver_type"] = "AxesReorder";
  ascir::ScheduleGroup schedule_group1;
  ascir::ScheduleGroup schedule_group2;
  ascir::ScheduleResult schedule_result1;
  ascir::ScheduleResult schedule_result2;
  std::vector<ascir::ScheduleResult> schedule_results;
  schedule_group1.impl_graphs.emplace_back(graph_normal);
  schedule_group2.impl_graphs.emplace_back(graph_normal);
  schedule_result1.schedule_groups.emplace_back(schedule_group1);
  schedule_result2.schedule_groups.emplace_back(schedule_group2);
  schedule_results.emplace_back(schedule_result1);
  schedule_results.emplace_back(schedule_result2);
  std::string tiling_func;
  EXPECT_EQ(GenTilingImplAutoFuseV2("FlashSoftmax", schedule_results, options, tiling_func), true);
  std::ofstream oss;
  oss.open("flash_softmax_tiling_func.cpp", std::ios::out);
  oss << "#include \"FlashSoftmax_tiling_data.h\"\n";
  oss << tiling_func;
  oss.close();

  TilingCodeGenerator generator;
  TilingCodeGenConfig generator_config;
  std::map<std::string, std::string> tiling_res;
  std::map<size_t, ParsedScheduleResult> all_model_infos;
  GetModelInfoMap(schedule_results, options, all_model_infos);
  generator_config.type = TilingImplType::HIGH_PERF;
  generator_config.tiling_data_type_name = options[kTilingDataTypeName];
  generator_config.gen_tiling_data = true;
  generator_config.gen_extra_infos = true;
  EXPECT_EQ(generator.GenTilingCode("FlashSoftmax", all_model_infos, generator_config, tiling_res), ge::SUCCESS);
  oss.open("FlashSoftmax_tiling_data.h", std::ios::out);
  oss << tiling_res["graph_normalTilingData"];
  oss.close();
  auto ret = std::system(
      std::string("cp ").append(TOP_DIR).append("/tests/st/att/testcase/tiling_func_main_transpose.cpp ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system(std::string("cp ").append(TOP_DIR).append("/tests/st/att/testcase/op_log.h ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/tests/st/att/testcase/stub/tiling ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/tests/st/att/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system(
      "g++ tiling_func_main_transpose.cpp flash_softmax_tiling_func.cpp -o tiling_func_main_softmax -I ./ "
      "-DSTUB_LOG");
  // 校验编译是否通过
  EXPECT_EQ(ret, 0);
  // 校验生成的TilingApi是否可以正常执行
  ret = std::system("./tiling_func_main_softmax");
}

TEST_F(TestApiTilingGen, gen_mat_mul_tiling_success)
{
  std::vector<ascir::AscGraph> graphs;
  std::string json_info;
  std::vector<att::ModelInfo> model_info_list;
  ascir::AscGraph graph_normal("graph_normal");
  graph_normal.SetTilingKey(1101u);
  ASSERT_EQ(ge::ascir::cg::BuildMatMulDemoAscendGraph(graph_normal), ge::SUCCESS);
  graphs.emplace_back(graph_normal);

  std::map<std::string, std::string> options;
  options["output_file_path"] = "./";
  options["solver_type"] = "AxesReorder";
  ascir::ScheduleGroup schedule_group1;
  ascir::ScheduleGroup schedule_group2;
  ascir::ScheduleResult schedule_result1;
  ascir::ScheduleResult schedule_result2;
  std::vector<ascir::ScheduleResult> schedule_results;
  schedule_group1.impl_graphs.emplace_back(graph_normal);
  schedule_group2.impl_graphs.emplace_back(graph_normal);
  schedule_result1.schedule_groups.emplace_back(schedule_group1);
  schedule_result2.schedule_groups.emplace_back(schedule_group2);
  schedule_results.emplace_back(schedule_result1);
  schedule_results.emplace_back(schedule_result2);
  std::string tiling_func;
  EXPECT_EQ(GenTilingImplAutoFuseV2("MatMul", schedule_results, options, tiling_func), true);
  std::ofstream oss;
  oss.open("mat_mul_tiling_func.cpp", std::ios::out);
  oss << "#include \"MatMul_tiling_data.h\"\n";
  oss << tiling_func;
  oss.close();

  TilingCodeGenerator generator;
  TilingCodeGenConfig generator_config;
  std::map<std::string, std::string> tiling_res;
  std::map<size_t, ParsedScheduleResult> all_model_infos;
  GetModelInfoMap(schedule_results, options, all_model_infos);
  generator_config.type = TilingImplType::HIGH_PERF;
  generator_config.tiling_data_type_name = options[kTilingDataTypeName];
  generator_config.gen_tiling_data = true;
  generator_config.gen_extra_infos = true;
  EXPECT_EQ(generator.GenTilingCode("MatMul", all_model_infos, generator_config, tiling_res), ge::SUCCESS);
  oss.open("MatMul_tiling_data.h", std::ios::out);
  oss << tiling_res["graph_normalTilingData"];
  oss.close();
  auto ret = std::system(
      std::string("cp ").append(TOP_DIR).append("/tests/st/att/testcase/tiling_func_main_transpose.cpp ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system(std::string("cp ").append(TOP_DIR).append("/tests/st/att/testcase/op_log.h ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/tests/st/att/testcase/stub/tiling ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system(std::string("cp -r ").append(TOP_DIR).append("/tests/st/att/testcase/stub/register ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system(
      "g++ tiling_func_main_transpose.cpp mat_mul_tiling_func.cpp -o tiling_func_main_mat_mul -I ./ "
      "-DSTUB_LOG");
  // 校验编译是否通过
  EXPECT_EQ(ret, 0);
  // 校验生成的TilingApi是否可以正常执行
  ret = std::system("./tiling_func_main_mat_mul");
}
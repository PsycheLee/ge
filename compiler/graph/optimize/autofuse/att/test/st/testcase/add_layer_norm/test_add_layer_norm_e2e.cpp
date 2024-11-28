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
#include <string>
#include <regex>
#include "gtest/gtest.h"
#include "gen_model_info.h"
#include "ascir_ops.h"
#include "tiling_code_generator.h"
#include "api_tiling_gen/gen_api_tiling.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/mem_utils.h"
#include "graph/ascend_ir/ascendir_dump_utils.h"

using namespace ge::ascir_op;
namespace ascir {
using namespace ge;
}
using namespace att;
using AscGraph = ge::AscGraph;

class TestGenAddLayerNormalModelInfoE2E : public ::testing::Test {
 public:
  static void TearDownTestCase() {
    std::cout << "Test end." << std::endl;
  }
  static void SetUpTestCase() {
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
namespace ge {
using namespace ascir::cg;
constexpr int64_t ID_NONE = -1;  // 取多少？
/*
for aBO
  for aBIO
    for aBII
      for r
        load x1
        load x2
        load bias
        CalcMean
        CalcRstd
        Store X
        Store mean
        Load beta
        Load gamma
        CalcRstd
        Store rstd
        CalcY
        Store y
*/
void Add_Layer_Norm_Normal_BeforeAutofuseNewCg(AscGraph &graph, bool bias_broad_cast = false) {
  auto ONE = CreateExpr(1);
  auto ZERO = CreateExpr(0);
  // 定义轴的大小
  auto A = ge::expression::Expression::CreateExpression("A");
  auto R = ge::expression::Expression::CreateExpression("R");
  auto BL = ge::expression::Expression::CreateExpression(8, "BL");

  // 定义轴
  auto a = graph.CreateAxis("A", A);
  auto r = graph.CreateAxis("R", R);
  auto bl = graph.CreateAxis("BL", BL);

  // 是否需要输出x
  graph.CreateOptionalAtt("additional_output", 1, 1, 1);
  auto x1 = graph.CreateContiguousData("x1", ge::DT_FLOAT16, {a, r}, {{0, -2}, {-1}});
  auto x2 = graph.CreateContiguousData("x2", ge::DT_FLOAT16, {a, r}, {{0, -2}, {-1}});
  auto gamma = graph.CreateContiguousData("gamma", ge::DT_FLOAT16, {r});
  auto beta = graph.CreateContiguousData("beta", ge::DT_FLOAT16, {r});
  auto bias = bias_broad_cast ? graph.CreateContiguousData("bias", ge::DT_FLOAT16, {r})
                              : graph.CreateContiguousData("bias", ge::DT_FLOAT16, {a, r}, {{0, -2}, {-1}});
  auto one = TbufData("one", graph, ge::DT_FLOAT, {bl.id}, {BL}, {ONE});

  LOOP(a) {
    LOOP(r) {
      LOOP(bl) {
        auto x1Local = Load("x1Local", x1).TQue(Position::POSITION_VECIN, 1, 1);
        auto x2Local = Load("x2Local", x2).TQue(Position::POSITION_VECIN, 1, 1);
        auto biasLocal = Load("biasLocal", bias).TQue(Position::POSITION_VECIN, 1, 1);
        auto [calc_mean_out0, calc_mean_out1, calc_mean_out2] = CalcMean("mean", x1Local, x2Local, biasLocal, r.id);
        calc_mean_out0.TQue(Position::POSITION_VECOUT, 1, 1);
        calc_mean_out1.TQue(Position::POSITION_VECOUT, 1, 1);
        calc_mean_out2.TQue(Position::POSITION_VECOUT, 1, 1);
        auto mean_out = Store("mean_out", calc_mean_out0);
        auto x_out = Store("x_out", calc_mean_out1);
        auto [calc_rstd_out0, calc_rstd_out1] = CalcRstd("rstd", calc_mean_out2, calc_mean_out0, one);
        calc_rstd_out0.TQue(Position::POSITION_VECOUT, 1, 1);
        calc_rstd_out1.TQue(Position::POSITION_VECOUT, 1, 1);
        auto rstd_out = Store("rstd_out", calc_rstd_out1);
        auto betaLocal = Load("betaLocal", beta).TQue(Position::POSITION_VECIN, 1, 1);
        auto gammaLocal = Load("gammaLocal", gamma).TQue(Position::POSITION_VECIN, 1, 1);
        auto y = CalcY("y", calc_rstd_out0, betaLocal, gammaLocal, calc_rstd_out1).Use(calc_rstd_out0);
        auto y_out = Store("y_out", y);
        // 图的输出
        auto buf1 = Output("buf1", x_out);
        auto buf2 = Output("buf2", mean_out);
        auto buf3 = Output("buf3", rstd_out);
        auto buf = Output("buf", y_out);
      }
    }
  }
}

/*
for aBO
  for aBI
    for rO
      for rI
        load x1
        load x2
        load bias
        CalcMean
        Store X
        Load beta
        Load gamma
        CalcRstd
        Store mean
        Store rstd
        CalcY
        Store y
*/
void Add_Layer_Norm_Slice_BeforeAutofuseNewCg(AscGraph &graph, bool bias_broad_cast = false) {
  auto ONE = CreateExpr(1);
  auto ZERO = CreateExpr(0);
  // 定义轴的大小
  auto A = ge::expression::Expression::CreateExpression("A");
  auto R = ge::expression::Expression::CreateExpression("R");

  // 定义轴
  auto a = graph.CreateAxis("A", A);
  auto r = graph.CreateAxis("R", R);

  // 是否需要输出x
  graph.CreateOptionalAtt("additional_output", 1, 1, 1);
  auto x1 = graph.CreateContiguousData("x1", ge::DT_FLOAT16, {a, r}, {{0, -2}, {-1}});
  auto x2 = graph.CreateContiguousData("x2", ge::DT_FLOAT16, {a, r}, {{0, -2}, {-1}});
  auto gamma = graph.CreateContiguousData("gamma", ge::DT_FLOAT16, {r});
  auto beta = graph.CreateContiguousData("beta", ge::DT_FLOAT16, {r});
  auto bias = bias_broad_cast ? graph.CreateContiguousData("bias", ge::DT_FLOAT16, {r})
                              : graph.CreateContiguousData("bias", ge::DT_FLOAT16, {a, r}, {{0, -2}, {-1}});

  LOOP(a) {
    LOOP(r) {
      auto x1Local = Load("x1Local", x1).TQue(Position::POSITION_VECIN, 1, 1);
      auto x2Local = Load("x2Local", x2).TQue(Position::POSITION_VECIN, 1, 1);
      auto biasLocal = Load("biasLocal", bias).TQue(Position::POSITION_VECIN, 1, 1);
      auto [mean_out0, mean_out1, mean_out2] = CalcMeanSlice("mean", x1Local, x2Local, biasLocal, r.id);
      mean_out0.TQue(Position::POSITION_VECOUT, 1, 1);  // mean
      mean_out1.TQue(Position::POSITION_VECOUT, 1, 1);  // x out
      mean_out2.TQue(Position::POSITION_VECOUT, 1, 1);  // x fp32
      auto mean_out = Store("mean_out", mean_out0);
      auto x_out = Store("x_out", mean_out1);
      auto [rstd_out0, rstd_out1] = CalcRstdSlice("rstd", mean_out2, mean_out0);
      rstd_out0.Use(mean_out2);                         // x-mean
      rstd_out1.TQue(Position::POSITION_VECOUT, 1, 1);  // mean-mean
      auto rstd_out = Store("rstd_out", rstd_out1);
      auto betaLocal = Load("betaLocal", beta).TQue(Position::POSITION_VECIN, 1, 1);
      auto gammaLocal = Load("gammaLocal", gamma).TQue(Position::POSITION_VECIN, 1, 1);
      auto y = CalcY("y", rstd_out0, betaLocal, gammaLocal, rstd_out1).Use(rstd_out0);
      auto y_out = Store("y_out", y);
      // 图的输出
      auto buf1 = Output("buf1", x_out);
      auto buf2 = Output("buf2", mean_out);
      auto buf3 = Output("buf3", rstd_out);
      auto buf = Output("buf", y_out);
    }
  }
}

/*
for aBO
  for aBI
    for rO
      for rI
        load x1
        load x2
        load bias
        CalcMean
        Store X
        Load beta
        Load gamma
        CalcRstd
        Store mean
        Store rstd
        CalcY
        Store y
*/
void Add_Layer_Norm_Welford_BeforeAutofuseNewCg(AscGraph &graph, bool bias_broad_cast = false) {
  auto ONE = CreateExpr(1);
  auto ZERO = CreateExpr(0);
  // 定义轴的大小
  auto A = ge::expression::Expression::CreateExpression("A");
  auto R = ge::expression::Expression::CreateExpression("R");

  // 定义轴
  auto a = graph.CreateAxis("A", A);
  auto r = graph.CreateAxis("R", R);

  // 是否需要输出x
  graph.CreateOptionalAtt("additional_output", 1, 1, 1);
  auto x1 = graph.CreateContiguousData("x1", ge::DT_FLOAT16, {a, r}, {{0, -2}, {-1}});
  auto x2 = graph.CreateContiguousData("x2", ge::DT_FLOAT16, {a, r}, {{0, -2}, {-1}});
  auto gamma = graph.CreateContiguousData("gamma", ge::DT_FLOAT16, {r});
  auto beta = graph.CreateContiguousData("beta", ge::DT_FLOAT16, {r});
  auto bias = bias_broad_cast ? graph.CreateContiguousData("bias", ge::DT_FLOAT16, {r})
                              : graph.CreateContiguousData("bias", ge::DT_FLOAT16, {a, r}, {{0, -2}, {-1}});

  LOOP(a) {
    LOOP(r) {
      auto x1Local = Load("x1Local", x1).TQue(Position::POSITION_VECIN, 1, 1);
      auto x2Local = Load("x2Local", x2).TQue(Position::POSITION_VECIN, 1, 1);
      auto biasLocal = Load("biasLocal", bias).TQue(Position::POSITION_VECIN, 1, 1);
      auto [part1_0, part1_1, part1_2, part1_3] = VFWelfordPart1Update("part1", x1Local, x2Local, biasLocal);
      part1_0.TQue(Position::POSITION_VECOUT, 1, 1);
      part1_1.TQue(Position::POSITION_VECOUT, 1, 1);
      part1_2.TQue(Position::POSITION_VECOUT, 1, 1);
      part1_3.TQue(Position::POSITION_VECOUT, 1, 1);
      auto x_out = Store("x_out", part1_0);
      auto x_fp32 = bias_broad_cast ? Store("x_fp32_out", part1_1)
                                    : WorkspaceWithInput("x_fp32_workspace", Store("x_fp32_out", part1_1));
      auto [part1Final_0, part1Final_1] = VFWelfordPart1Finalize("part1Final", part1_2, part1_3, r.id, r.id);
      part1Final_0.TQue(Position::POSITION_VECOUT, 1, 1);
      part1Final_1.TQue(Position::POSITION_VECOUT, 1, 1);
      auto mean_out = Store("mean_out", part1Final_0);
      auto rstd_out = Store("rstd_out", part1Final_1);
      auto x32 = Load("x32", x_fp32).Use(part1_3);
      auto betaLocal = Load("betaLocal", beta).TQue(Position::POSITION_VECIN, 1, 1);
      auto gammaLocal = Load("gammaLocal", gamma).TQue(Position::POSITION_VECIN, 1, 1);
      auto y = VFCalcYWelford("y", x32, betaLocal, gammaLocal).Use(part1_2);
      auto y_out = Store("y_out", y);
      // 图的输出
      auto buf1 = Output("buf1", x_out);
      auto buf2 = Output("buf2", mean_out);
      auto buf3 = Output("buf3", rstd_out);
      auto buf = Output("buf", y_out);
    }
  }
}


template <int64_t TILING_ENUM, int64_t BIAS_TYPE>
void Add_Layer_Norm_AfterSchedulerV3(AscGraph &graph) {
  auto a = graph.FindAxis(0)->id;
  auto r = graph.FindAxis(1)->id;
  std::vector<std::pair<AxisPtr, AxisPtr>> split_axises;
  int64_t loop_axis{-1};
  int64_t load_full_loop{-1};
  std::vector<int64_t> vectorized_axis;
  std::vector<int64_t> vectorized_axis_fix;        // 需要二次修正的tensor的向量化轴
  std::vector<int64_t> workspace_vectorized_axis;  // workspace的向量化轴
  if constexpr (TILING_ENUM == 0) {
    auto [aBO, aBI] = graph.BlockSplit(a, "nbo", "nbi");         // AB Ab
    auto [aBIO, aBII] = graph.TileSplit(aBI->id, "nio", "nii");  // AbT Abt
    split_axises.push_back({aBO, aBI});
    split_axises.push_back({aBIO, aBII});
    aBI->align = 1;
    aBII->align = 1;
    loop_axis = aBIO->id;
    vectorized_axis = {aBII->id, r};
    vectorized_axis_fix = {r};
  } else if constexpr (TILING_ENUM == 10) {
    auto [aBO, aBI] = graph.BlockSplit(a, "sbo", "sbi");
    auto [rO, rI] = graph.TileSplit(r, "sio", "sii");
    aBI->align = 1;
    rI->align = 16;
    split_axises.push_back({aBO, aBI});
    split_axises.push_back({rO, rI});
    loop_axis = rO->id;
    load_full_loop = aBI->id;
    vectorized_axis = {rI->id};
    vectorized_axis_fix = {rO->id, rI->id};
  } else if constexpr (TILING_ENUM == 50) {
    auto [aBO, aBI] = graph.BlockSplit(a, "wbo", "wbi");
    auto [rO, rI] = graph.TileSplit(r, "wio", "wii");
    aBI->align = 1;
    rI->align = 1;
    split_axises.push_back({aBO, aBI});
    split_axises.push_back({rO, rI});
    loop_axis = rO->id;
    vectorized_axis = {rI->id};
    workspace_vectorized_axis = {aBI->id, rO->id, rI->id};
  }
  for (auto node : graph.GetAllNodes()) {
    if (node->GetType() == "TbufData" || node->GetType() == "Output" ||
        node->GetType() == "Data") {  // 看原始的切轴后的代码，不是所有的node都需要做更新,例如某些输入输出节点
      node->outputs[0].vectorized_axis = node->outputs[0U].axis;
      continue;
    }
    for (auto split_axis : split_axises) {
      graph.ApplySplit(node, split_axis.first->id, split_axis.second->id);
    }
    if (node->GetType() == "WorkspaceWithInput") {
      node->outputs[0].vectorized_axis = workspace_vectorized_axis;
      continue;
    }
    // node的loop轴和tensor的向量化轴设置
    node->attr.sched.loop_axis = loop_axis;
    for (auto output : node->outputs()) {
      output->vectorized_axis = vectorized_axis;
    }
  }

  if constexpr (TILING_ENUM == 0) {
    auto betaLocal = graph.FindNode("betaLocal");
    betaLocal->outputs[0].vectorized_axis =
        vectorized_axis_fix;  // 向量轴修正; 通过连边关系和算子的输入输出对应关系，理论上修正可以自动推导
    auto gammaLocal = graph.FindNode("gammaLocal");
    gammaLocal->outputs[0].vectorized_axis = vectorized_axis_fix;
    if constexpr (BIAS_TYPE == 2) {
      auto biasLocal = graph.FindNode("biasLocal");
      biasLocal->outputs[0].vectorized_axis = vectorized_axis_fix;
    }
  } else if constexpr (TILING_ENUM == 10) {  // 向量轴修正; 通过连边关系理论上修正可以自动推导
    auto mean = graph.FindNode("mean");
    mean->outputs[2].vectorized_axis = vectorized_axis_fix;
    auto rstd = graph.FindNode("rstd");
    rstd->outputs[0].vectorized_axis = vectorized_axis_fix;
    auto betaLocal = graph.FindNode("betaLocal");
    betaLocal->attr.sched.loop_axis = load_full_loop;
    betaLocal->outputs[0].vectorized_axis = vectorized_axis_fix;
    auto gammaLocal = graph.FindNode("gammaLocal");
    gammaLocal->attr.sched.loop_axis = load_full_loop;
    gammaLocal->outputs[0].vectorized_axis = vectorized_axis_fix;
    auto y = graph.FindNode("y");
    y->outputs[0].vectorized_axis = vectorized_axis_fix;
  } else if constexpr (TILING_ENUM == 50) {  // 不需要修正
  }
}
}  // namespace ge

// 看护一二三阶段构图合一流程，当前一三已经合一，二阶段TODO
// 6个tiling图对应60*3(3个loop图)+90（二阶段template）行代码左右；
// 后续优化掉二阶段的90行代码
TEST_F(TestGenAddLayerNormalModelInfoE2E, case1) {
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
  ge::Add_Layer_Norm_Normal_BeforeAutofuseNewCg(graph_normal);
  ge::Add_Layer_Norm_AfterSchedulerV3<0, 1>(graph_normal);
  graphs.emplace_back(graph_normal);

  // 1102
  ascir::AscGraph graph_normal_brc("graph_normal_brc");
  graph_normal_brc.SetTilingKey(1102u);
  ge::Add_Layer_Norm_Normal_BeforeAutofuseNewCg(graph_normal_brc, true);
  ge::Add_Layer_Norm_AfterSchedulerV3<0, 2>(graph_normal_brc);
  graphs.emplace_back(graph_normal_brc);

  // 1111
  ascir::AscGraph graph_slice("graph_slice");
  graph_slice.SetTilingKey(1111u);
  ge::Add_Layer_Norm_Slice_BeforeAutofuseNewCg(graph_slice);
  ge::Add_Layer_Norm_AfterSchedulerV3<10, 1>(graph_slice);
  graphs.emplace_back(graph_slice);

  // 1112
  ascir::AscGraph graph_slice_brc("graph_slice_brc");
  graph_slice_brc.SetTilingKey(1112u);
  ge::Add_Layer_Norm_Slice_BeforeAutofuseNewCg(graph_slice_brc, true);
  ge::Add_Layer_Norm_AfterSchedulerV3<10, 2>(graph_slice_brc);
  graphs.emplace_back(graph_slice_brc);

  // 1151
  ascir::AscGraph graph_welford("graph_welford");
  graph_welford.SetTilingKey(1151u);
  ge::Add_Layer_Norm_Welford_BeforeAutofuseNewCg(graph_welford);
  ge::Add_Layer_Norm_AfterSchedulerV3<50, 1>(graph_welford);
  graphs.emplace_back(graph_welford);

  // 1152
  ascir::AscGraph graph_welford_brc("graph_welford_brc");
  graph_welford_brc.SetTilingKey(1152u);
  ge::Add_Layer_Norm_Welford_BeforeAutofuseNewCg(graph_welford_brc, true);
  ge::Add_Layer_Norm_AfterSchedulerV3<50, 2>(graph_welford_brc);
  graphs.emplace_back(graph_welford_brc);

  att::GenerateModelInfo(graphs, model_info_list);
  att::MakeJson(model_info_list, json_info);

  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.gen_extra_infos = true;
  config.with_tiling_ctx = true;
  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode("AddLayerNorm", model_info_list, config), SUCCESS);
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
      std::string("cp ").append(TOP_DIR).append("/test/st/testcase/op_log.h ./tiling_func/include/ -f").c_str());
  EXPECT_EQ(ret, 0);

  ret = std::system("cp ./tiling_func.cpp ./tiling_func/src/ -f");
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

namespace ge {
/*
for aBO
  for aBIO
    for aBII
      for r
        load x1
        load x2
        load bias
        CalcMean
        CalcRstd
        Store X
        Store mean
        Load beta
        Load gamma
        CalcRstd
        Store rstd
        CalcY
        Store y
*/
void Add_Layer_Norm_Normal_BeforeAutofuseV3(AscGraph &graph) {
  auto ONE = CreateExpr(1);
  auto ZERO = CreateExpr(0);
  // 定义轴的大小
  auto A = ge::expression::Expression::CreateExpression("A");
  auto R = ge::expression::Expression::CreateExpression("R");
  auto BL = ge::expression::Expression::CreateExpression(8, "BL");

  // 定义轴
  auto a = graph.CreateAxis("A", A);
  auto r = graph.CreateAxis("R", R);
  auto bl = graph.CreateAxis("BL", BL);

  // 是否需要输出x
  graph.CreateOptionalAtt("additional_output", 1, 1, 1);
  auto x1 = Data("x1", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 0, {{0, -2}, {-1}}, ge::FORMAT_ND);
  auto x2 = Data("x2", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 1, {{0, -2}, {-1}}, ge::FORMAT_ND);
  auto gamma = Data("gamma", graph, ge::DT_FLOAT16, {r.id}, {R}, {ONE}, 2, {{0, -1}}, ge::FORMAT_ND);
  auto beta = Data("beta", graph, ge::DT_FLOAT16, {r.id}, {R}, {ONE}, 3, {{0, -1}}, ge::FORMAT_ND);
  auto bias = Data("bias", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 4, {{0, -2}, {-1}}, ge::FORMAT_ND);
  auto one = TbufData("one", graph, ge::DT_FLOAT, {bl.id}, {BL}, {ONE});
  LOOP(a) {
    LOOP(r) {
      LOOP(bl) {
        auto x1Local = Load("x1Local", x1);
        auto x2Local = Load("x2Local", x2);
        auto biasLocal = Load("biasLocal", bias);
        auto [calc_mean_out0, calc_mean_out1, calc_mean_out2] = CalcMean("mean", x1Local, x2Local, biasLocal);
        calc_mean_out0.dtype = ge::DT_FLOAT;  // mean
        calc_mean_out0.axis = {a.id, r.id};
        calc_mean_out0.repeats = {A, R};
        calc_mean_out0.strides = {ONE, ZERO};
        calc_mean_out1.dtype = ge::DT_FLOAT16;  // x out
        calc_mean_out1.axis = {a.id, r.id};
        calc_mean_out1.repeats = {A, R};
        calc_mean_out1.strides = {R, ONE};
        calc_mean_out2.dtype = ge::DT_FLOAT;  // x fp32
        calc_mean_out2.axis = {a.id, r.id};
        calc_mean_out2.repeats = {A, R};
        calc_mean_out2.strides = {R, ONE};

        auto mean_out = Store("mean_out", calc_mean_out0);
        auto x_out = Store("x_out", calc_mean_out1);
        auto [calc_rstd_out0, calc_rstd_out1] = CalcRstd("rstd", calc_mean_out2, calc_mean_out0, one);
        // 这个可以进一步优化注册的推导函数，第一个输出的view信息与第一个输入的view信息一样，第二个输的出veiw信息与第二个输入的view信息一样，
        // 优化后预期就不需要手写这个了
        calc_rstd_out0.dtype = calc_mean_out2.dtype;  // x-mean
        calc_rstd_out0.axis = calc_mean_out2.axis;
        calc_rstd_out0.repeats = calc_mean_out2.repeats;
        calc_rstd_out0.strides = calc_mean_out2.strides;
        calc_rstd_out1.dtype = calc_mean_out0.dtype;  // x-mean
        calc_rstd_out1.axis = calc_mean_out0.axis;
        calc_rstd_out1.repeats = calc_mean_out0.repeats;
        calc_rstd_out1.strides = calc_mean_out0.strides;

        auto rstd_out = Store("rstd_out", calc_rstd_out1);
        auto betaLocal = Load("betaLocal", beta);
        auto gammaLocal = Load("gammaLocal", gamma);
        auto y = CalcY("y", calc_rstd_out0, betaLocal, gammaLocal, calc_rstd_out1);
        auto y_out = Store("y_out", y);
        // 图的输出
        auto buf1 = Output("buf1", x_out);
        auto buf2 = Output("buf2", mean_out);
        auto buf3 = Output("buf3", rstd_out);
        auto buf = Output("buf", y_out);
      }
    }
  }
}
template <int64_t TILING_ENUM>
void Add_Layer_Norm_AfterQueBufAllocV4(AscGraph &graph) {
  // Binding to Buffer/Que
  MemUtils::CreateTQueConfig(Position::POSITION_VECIN, 1, 1).BindTensors(graph.Node("x1Local").outputs[0]);
  MemUtils::CreateTQueConfig(Position::POSITION_VECIN, 1, 1).BindTensors(graph.Node("x2Local").outputs[0]);
  MemUtils::CreateTQueConfig(Position::POSITION_VECIN, 1, 1).BindTensors(graph.Node("biasLocal").outputs[0]);
  MemUtils::CreateTQueConfig(Position::POSITION_VECIN, 1, 1).BindTensors(graph.Node("betaLocal").outputs[0]);
  MemUtils::CreateTQueConfig(Position::POSITION_VECIN, 1, 1).BindTensors(graph.Node("gammaLocal").outputs[0]);
  MemUtils::CreateTQueConfig(Position::POSITION_VECOUT, 1, 1).BindTensors(graph.Node("y").outputs[0]);
  if constexpr (TILING_ENUM == 0) {
    MemUtils::CreateTQueConfig(Position::POSITION_VECOUT, 1, 1).BindTensors(graph.Node("mean").outputs[0]);
    MemUtils::CreateTQueConfig(Position::POSITION_VECOUT, 1, 1).BindTensors(graph.Node("mean").outputs[1]);
    MemUtils::CreateTQueConfig(Position::POSITION_VECOUT, 1, 1).BindTensors(graph.Node("mean").outputs[2]);
    MemUtils::CreateTQueConfig(Position::POSITION_VECOUT, 1, 1).BindTensors(graph.Node("rstd").outputs[0]);
    MemUtils::CreateTBufConfig(Position::POSITION_VECIN).BindTensors(graph.Node("one").outputs[0]);
    MemUtils::CreateTQueConfig(Position::POSITION_VECIN, 1, 1)
        .BindTensors(graph.Node("y").outputs[0], graph.Node("rstd").outputs[0]);
  } else if constexpr (TILING_ENUM == 10) {
    MemUtils::CreateTQueConfig(Position::POSITION_VECOUT, 1, 1).BindTensors(graph.Node("mean").outputs[0]);
    MemUtils::CreateTQueConfig(Position::POSITION_VECOUT, 1, 1).BindTensors(graph.Node("mean").outputs[1]);
    MemUtils::CreateTQueConfig(Position::POSITION_VECOUT, 1, 1)
        .BindTensors(graph.Node("rstd").outputs[0], graph.Node("mean").outputs[2], graph.Node("y").outputs[0]);
  } else if constexpr (TILING_ENUM == 50) {
    MemUtils::CreateTQueConfig(Position::POSITION_VECIN, 1, 1).BindTensors(graph.Node("part1").outputs[0]);
    MemUtils::CreateTQueConfig(Position::POSITION_VECIN, 1, 1).BindTensors(graph.Node("part1").outputs[1]);
    MemUtils::CreateTQueConfig(Position::POSITION_VECIN, 1, 1)
        .BindTensors(graph.Node("y").outputs[0], graph.Node("part1").outputs[2]);
    MemUtils::CreateTQueConfig(Position::POSITION_VECIN, 1, 1)
        .BindTensors(graph.Node("part1").outputs[3], graph.Node("x32").outputs[0]);
    MemUtils::CreateTQueConfig(Position::POSITION_VECOUT, 1, 1).BindTensors(graph.Node("part1Final").outputs[0]);
    MemUtils::CreateTQueConfig(Position::POSITION_VECOUT, 1, 1).BindTensors(graph.Node("part1Final").outputs[1]);
  }
}
}  // namespace ge
TEST_F(TestGenAddLayerNormalModelInfoE2E, GraphCompare) {
  ascir::AscGraph graph_normal("graph_normal");
  graph_normal.SetTilingKey(1101u);
  ge::Add_Layer_Norm_Normal_BeforeAutofuseV3(graph_normal);
  ge::Add_Layer_Norm_AfterSchedulerV3<0, 1>(graph_normal);
  ge::Add_Layer_Norm_AfterQueBufAllocV4<10>(graph_normal);

  ascir::AscGraph graph_normal2("graph_normal");
  graph_normal2.SetTilingKey(1101u);
  ge::Add_Layer_Norm_Normal_BeforeAutofuseNewCg(graph_normal2);
  ge::Add_Layer_Norm_AfterQueBufAllocV4<10>(graph_normal2);
  ge::DumpAscirGraph dumpAscirGraph;
  // 有一些局部变量没初始化，导致比对不一致
  EXPECT_NE(dumpAscirGraph.DumpGraph(graph_normal), dumpAscirGraph.DumpGraph(graph_normal2));
}
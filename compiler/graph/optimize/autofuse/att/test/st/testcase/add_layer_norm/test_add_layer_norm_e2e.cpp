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
  auto bias = Data("bias", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 4, {{0, -2}, {-1}}, ge::FORMAT_ND);
  auto one = TbufData("one", graph, ge::DT_FLOAT, {bl.id}, {BL}, {ONE});
  auto beta = Data("beta", graph, ge::DT_FLOAT16, {r.id}, {R}, {ONE}, 3, {{0, -1}}, ge::FORMAT_ND);
  auto gamma = Data("gamma", graph, ge::DT_FLOAT16, {r.id}, {R}, {ONE}, 2, {{0, -1}}, ge::FORMAT_ND);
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
void Add_Layer_Norm_Slice_BeforeAutofuseV3(AscGraph &graph) {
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
  auto x1 = Data("x1", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 0, {{0, -2}, {-1}}, ge::FORMAT_ND);
  auto x2 = Data("x2", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 1, {{0, -2}, {-1}}, ge::FORMAT_ND);
  auto bias =
      Data("bias", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 4, {{0, -2}, {-1}}, ge::FORMAT_ND);
  auto beta = Data("beta", graph, ge::DT_FLOAT16, {r.id}, {R}, {ONE}, 3, {{0, -1}}, ge::FORMAT_ND);
  auto gamma = Data("gamma", graph, ge::DT_FLOAT16, {r.id}, {R}, {ONE}, 2, {{0, -1}}, ge::FORMAT_ND);

  LOOP(a) {
    LOOP(r) {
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
      auto [calc_rstd_slice_out0, calc_rstd_slice_out1] = CalcRstdSlice("rstd", calc_mean_out2, calc_mean_out0);
      // 这个可以进一步优化注册的推导函数，第一个输出的view信息与第一个输入的view信息一样，第二个输的出veiw信息与第二个输入的view信息一样，
      // 优化后预期就不需要手写这个了
      calc_rstd_slice_out0.dtype = calc_mean_out2.dtype;  // x-mean
      calc_rstd_slice_out0.axis = calc_mean_out2.axis;
      calc_rstd_slice_out0.repeats = calc_mean_out2.repeats;
      calc_rstd_slice_out0.strides = calc_mean_out2.strides;
      calc_rstd_slice_out1.dtype = calc_mean_out0.dtype;  // mean-mean
      calc_rstd_slice_out1.axis = calc_mean_out0.axis;
      calc_rstd_slice_out1.repeats = calc_mean_out0.repeats;
      calc_rstd_slice_out1.strides = calc_mean_out0.strides;

      auto rstd_out = Store("rstd_out", calc_rstd_slice_out1);
      auto betaLocal = Load("betaLocal", beta);
      auto gammaLocal = Load("gammaLocal", gamma);
      auto y = CalcY("y", calc_rstd_slice_out0, betaLocal, gammaLocal, calc_rstd_slice_out1);
      auto y_out = Store("y_out", y);
      // 图的输出
      auto buf1 = Output("buf1", x_out);
      auto buf2 = Output("buf2", mean_out);
      auto buf3 = Output("buf3", rstd_out);
      auto buf = Output("buf", y_out);
    }
  }
}

void Add_Layer_Norm_Welford_BeforeAutofuseV3(AscGraph &graph) {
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
  auto x1 = Data("x1", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 0, {{0, -2}, {-1}}, ge::FORMAT_ND);
  auto x2 = Data("x2", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 1, {{0, -2}, {-1}}, ge::FORMAT_ND);
  auto bias =
      Data("bias", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 4, {{0, -2}, {-1}}, ge::FORMAT_ND);
  auto beta = Data("beta", graph, ge::DT_FLOAT16, {r.id}, {R}, {ONE}, 3, {{0, -1}}, ge::FORMAT_ND);
  auto gamma = Data("gamma", graph, ge::DT_FLOAT16, {r.id}, {R}, {ONE}, 2, {{0, -1}}, ge::FORMAT_ND);
  LOOP(a) {
    LOOP(r) {
      auto x1Local = Load("x1Local", x1);
      auto x2Local = Load("x2Local", x2);
      auto biasLocal = Load("biasLocal", bias);
      auto [update_out0, update_out1, update_out2, update_out3] =
          VFWelfordPart1Update("part1", x1Local, x2Local, biasLocal);
      update_out0.dtype = ge::DT_FLOAT16;  // x out
      update_out1.dtype = ge::DT_FLOAT;    // x fp32
      update_out2.dtype = ge::DT_FLOAT;    // m
      update_out3.dtype = ge::DT_FLOAT;    // v

      auto x_out = Store("x_out", update_out0);
      auto x_fp32_out = Store("x_fp32_out", update_out1);
      auto x_fp32_workspace = WorkspaceWithInput("x_fp32_workspace", x_fp32_out);

      auto [finalize_out0, finalize_out1] = VFWelfordPart1Finalize("part1Final", update_out2, update_out3);
      finalize_out0.axis = {a.id, r.id};
      finalize_out0.repeats = {A, R};
      finalize_out0.strides = {ONE, ZERO};
      finalize_out1.axis = {a.id, r.id};
      finalize_out1.repeats = {A, R};
      finalize_out1.strides = {ONE, ZERO};

      auto mean_out = Store("mean_out", finalize_out0);
      auto rstd_out = Store("rstd_out", finalize_out1);

      auto x32 = Load("x32", x_fp32_workspace);
      auto betaLocal = Load("betaLocal", beta);
      auto gammaLocal = Load("gammaLocal", gamma);
      // 输出使用第二个输入的dtype，第一个输的入view信息
      auto y = VFCalcYWelford("y", x32, betaLocal, gammaLocal);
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
void Add_Layer_Norm_Normal_Brc_BeforeAutofuseV3(AscGraph &graph) {
  auto ONE = ge::expression::Expression::CreateExpression(1);
  auto ZERO = ge::expression::Expression::CreateExpression(0);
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
  auto bias = Data("bias", graph, ge::DT_FLOAT16, {r.id}, {R}, {ONE}, 4, {{0, -1}}, ge::FORMAT_ND);
  auto one = TbufData("one", graph, ge::DT_FLOAT, {bl.id}, {BL}, {ONE});
  auto beta = Data("beta", graph, ge::DT_FLOAT16, {r.id}, {R}, {ONE}, 3, {{0, -1}}, ge::FORMAT_ND);
  auto gamma = Data("gamma", graph, ge::DT_FLOAT16, {r.id}, {R}, {ONE}, 2, {{0, -1}}, ge::FORMAT_ND);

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
        auto [cacl_rstd_out0, cacl_rstd_out1] = CalcRstd("rstd", calc_mean_out2, calc_mean_out0, one);
        // 这个可以进一步优化注册的推导函数，第一个输出的view信息与第一个输入的view信息一样，第二个输的出veiw信息与第二个输入的view信息一样，
        // 优化后预期就不需要手写这个了
        cacl_rstd_out0.dtype = calc_mean_out2.dtype;  // x-mean
        cacl_rstd_out0.axis = calc_mean_out2.axis;
        cacl_rstd_out0.repeats = calc_mean_out2.repeats;
        cacl_rstd_out0.strides = calc_mean_out2.strides;
        cacl_rstd_out1.dtype = calc_mean_out0.dtype;  // x-mean
        cacl_rstd_out1.axis = calc_mean_out0.axis;
        cacl_rstd_out1.repeats = calc_mean_out0.repeats;
        cacl_rstd_out1.strides = calc_mean_out0.strides;

        auto rstd_out = Store("rstd_out", cacl_rstd_out1);
        auto betaLocal = Load("betaLocal", beta);
        auto gammaLocal = Load("gammaLocal", gamma);
        auto y = CalcY("y", cacl_rstd_out0, betaLocal, gammaLocal, cacl_rstd_out1);
        // 这个也可以进一步优化推导函数，使用第二个输入的dtype作为自己的输出type，优化后预期这行也不需要手写了
        y.dtype = betaLocal.dtype;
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
void Add_Layer_Norm_Slice_Brc_BeforeAutofuseV3(AscGraph &graph) {
  auto ONE = ge::expression::Expression::CreateExpression(1);
  auto ZERO = ge::expression::Expression::CreateExpression(0);
  // 定义轴的大小
  auto A = ge::expression::Expression::CreateExpression("A");
  auto R = ge::expression::Expression::CreateExpression("R");

  // 定义轴
  auto a = graph.CreateAxis("A", A);
  auto r = graph.CreateAxis("R", R);

  // 是否需要输出x
  graph.CreateOptionalAtt("additional_output", 1, 1, 1);
  auto x1 = Data("x1", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 0, {{0, -2}, {-1}}, ge::FORMAT_ND);
  auto x2 = Data("x2", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 1, {{0, -2}, {-1}}, ge::FORMAT_ND);
  auto bias = Data("bias", graph, ge::DT_FLOAT16, {r.id}, {R}, {ONE}, 4, {{0, -1}}, ge::FORMAT_ND);
  auto beta = Data("beta", graph, ge::DT_FLOAT16, {r.id}, {R}, {ONE}, 3, {{0, -1}}, ge::FORMAT_ND);
  auto gamma = Data("gamma", graph, ge::DT_FLOAT16, {r.id}, {R}, {ONE}, 2, {{0, -1}}, ge::FORMAT_ND);
  LOOP(a) {
    LOOP(r) {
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
      auto [rstd_slice_out0, rstd_slice_out1] = CalcRstdSlice("rstd", calc_mean_out2, calc_mean_out0);
      // 这个可以进一步优化注册的推导函数，第一个输出的view信息与第一个输入的view信息一样，第二个输的出veiw信息与第二个输入的view信息一样，
      // 优化后预期就不需要手写这个了
      rstd_slice_out0.dtype = calc_mean_out2.dtype;  // x-mean
      rstd_slice_out0.axis = calc_mean_out2.axis;
      rstd_slice_out0.repeats = calc_mean_out2.repeats;
      rstd_slice_out0.strides = calc_mean_out2.strides;
      rstd_slice_out1.dtype = calc_mean_out0.dtype;  // mean-mean
      rstd_slice_out1.axis = calc_mean_out0.axis;
      rstd_slice_out1.repeats = calc_mean_out0.repeats;
      rstd_slice_out1.strides = calc_mean_out0.strides;

      auto rstd_out = Store("rstd_out", rstd_slice_out1);
      auto betaLocal = Load("betaLocal", beta);
      auto gammaLocal = Load("gammaLocal", gamma);
      auto y = CalcY("y", rstd_slice_out0, betaLocal, gammaLocal, rstd_slice_out1);
      // 这个也可以进一步优化推导函数，使用第二个输入的dtype作为自己的输出type，优化后预期这行也不需要手写了
      y.dtype = betaLocal.dtype;
      auto y_out = Store("y_out", y);
      // 图的输出
      auto buf1 = Output("buf1", x_out);
      auto buf2 = Output("buf2", mean_out);
      auto buf3 = Output("buf3", rstd_out);
      auto buf = Output("buf", y_out);
    }
  }
}

void Add_Layer_Norm_Welford_Brc_BeforeAutofuseV3(AscGraph &graph) {
  auto ONE = ge::expression::Expression::CreateExpression(1);
  auto ZERO = ge::expression::Expression::CreateExpression(0);
  // 定义轴的大小
  auto A = ge::expression::Expression::CreateExpression("A");
  auto R = ge::expression::Expression::CreateExpression("R");

  // 定义轴
  auto a = graph.CreateAxis("A", A);
  auto r = graph.CreateAxis("R", R);

  // 是否需要输出x
  graph.CreateOptionalAtt("additional_output", 1, 1, 1);
  auto x1 = Data("x1", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 0, {{0, -2}, {-1}}, ge::FORMAT_ND);
  auto x2 = Data("x2", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 1, {{0, -2}, {-1}}, ge::FORMAT_ND);
  auto bias = Data("bias", graph, ge::DT_FLOAT16, {r.id}, {R}, {ONE}, 4, {{0, -1}}, ge::FORMAT_ND);
  auto beta = Data("beta", graph, ge::DT_FLOAT16, {r.id}, {R}, {ONE}, 3, {{0, -1}}, ge::FORMAT_ND);
  auto gamma = Data("gamma", graph, ge::DT_FLOAT16, {r.id}, {R}, {ONE}, 2, {{0, -1}}, ge::FORMAT_ND);

  LOOP(a) {
    LOOP(r) {
      auto x1Local = Load("x1Local", x1);
      auto x2Local = Load("x2Local", x2);
      auto biasLocal = Load("biasLocal", bias);
      auto [update_out0, update_out1, update_out2, update_out3] =
          VFWelfordPart1Update("part1", x1Local, x2Local, biasLocal);
      update_out0.dtype = ge::DT_FLOAT16;  // x out
      update_out1.dtype = ge::DT_FLOAT;    // x fp32
      update_out2.dtype = ge::DT_FLOAT;    // m
      update_out3.dtype = ge::DT_FLOAT;    // v

      auto x_out = Store("x_out", update_out0);
      auto x_fp32_out = Store("x_fp32_out", update_out1);

      auto [final_out0, final_out1] = VFWelfordPart1Finalize("part1Final", update_out2, update_out3);
      final_out0.axis = {a.id, r.id};
      final_out0.repeats = {A, R};
      final_out0.strides = {ONE, ZERO};
      final_out1.axis = {a.id, r.id};
      final_out1.repeats = {A, R};
      final_out1.strides = {ONE, ZERO};

      auto mean_out = Store("mean_out", final_out0);
      auto rstd_out = Store("rstd_out", final_out1);

      auto x32 = Load("x32", x_fp32_out);
      auto betaLocal = Load("betaLocal", beta);
      auto gammaLocal = Load("gammaLocal", gamma);
      // 输出使用第二个输入的dtype，第一个输的入view信息
      auto y = VFCalcYWelford("y", x32, betaLocal, gammaLocal);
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
  std::vector<int64_t> vectorized_axis_fix;  // 需要二次修正的tensor的向量化轴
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
    workspace_vectorized_axis={aBI->id, rO->id, rI->id};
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

template <int64_t TILING_ENUM>
void Add_Layer_Norm_AfterQueBufAllocV3(AscGraph &graph) {
  int tensorID = 0;
  int queID = 0;
  int bufID = 0;
  int mergescopeID = 0;

  // 看起来data, load, store的行为是确定的，可以做个优化，放在cg接口里面设置
  for (auto node : graph.GetAllNodes()) {
    if (node->GetType() == "Data" || node->GetType() == "Store") {
      for (auto output : node->outputs()) {
        output->mem.hardware = ge::MemHardware::MEM_HARDWARE_GM;
        output->mem.position = ge::Position::POSITION_GM;
      }
    } else if (node->GetType() == "Load") {
      for (auto output : node->outputs()) {
        output->mem.tensor_id = tensorID++;
        output->mem.alloc_type = ge::AllocType::ALLOC_TYPE_QUEUE;
        output->mem.hardware = ge::MemHardware::MEM_HARDWARE_UB;
        output->mem.position = ge::Position::POSITION_VECIN;
        output->buf.id = ge::ID_NONE;
        output->que.depth = 1;
        output->que.buf_num = 1;
        output->opt.ref_tensor = ge::ID_NONE;
        output->opt.merge_scope = ge::ID_NONE;
      }
    } else if (node->GetType() == "TbufData") {
      for (auto output : node->outputs()) {
        output->mem.tensor_id = tensorID++;
        output->mem.alloc_type = ge::AllocType::ALLOC_TYPE_BUFFER;
        output->mem.hardware = ge::MemHardware::MEM_HARDWARE_UB;
        output->mem.position = ge::Position::POSITION_VECIN;
        output->buf.id = bufID++;  // tbuf使能，tqueue不使能
        output->que.id = ge::ID_NONE;
        output->que.depth = ge::ID_NONE;
        output->que.buf_num = ge::ID_NONE;
        output->opt.ref_tensor = ge::ID_NONE;
        output->opt.merge_scope = ge::ID_NONE;
      }
    } else if (node->GetType() == "WorkspaceWithInput") {
      auto store_node = graph.FindNode("x_fp32_out");
      for (auto output : node->outputs()) {
        output->mem.tensor_id = tensorID++;
        output->mem.alloc_type = ge::AllocType::ALLOC_TYPE_GLOBAL;
        output->mem.hardware = ge::MemHardware::MEM_HARDWARE_GM;
        output->mem.position = ge::Position::POSITION_GM;
        output->buf.id = ge::ID_NONE;
        output->que.id = ge::ID_NONE;
        output->que.depth = ge::ID_NONE;
        output->que.buf_num = ge::ID_NONE;
        output->opt.ref_tensor = store_node->outputs()[0]->mem.tensor_id;
        output->opt.merge_scope = mergescopeID;
      }
    } else {  // 当前比较粗暴，其他的非图输出节点统一刷一下
      if (node->GetType() == "Output") {
        continue;
      }
      for (auto output : node->outputs()) {
        output->mem.tensor_id = tensorID++;
        output->mem.alloc_type = ge::AllocType::ALLOC_TYPE_QUEUE;
        output->mem.hardware = ge::MemHardware::MEM_HARDWARE_UB;
        output->mem.position = ge::Position::POSITION_VECOUT;
        output->buf.id = ge::ID_NONE;
        output->que.depth = 1;
        output->que.buf_num = 1;
        output->opt.ref_tensor = ge::ID_NONE;
        output->opt.merge_scope = ge::ID_NONE;
      }
    }
  }

  // 这个实现了que id的编排复用，que的复用应该是个优化算法逻辑
  if constexpr (TILING_ENUM == 0) {
    int x1Que = queID++;
    int x2Que = queID++;
    int biasQue = queID++;
    int gammaQue = queID++;
    int betaQue = queID++;
    int meanQue = queID++;
    int rstdQue = queID++;
    int yQue = queID++;
    int xQue = queID++;
    int x32Queue = queID++;
    auto x1Local = graph.FindNode("x1Local");
    x1Local->outputs[0].que.id = x1Que;
    auto x2Local = graph.FindNode("x2Local");
    x2Local->outputs[0].que.id = x2Que;
    auto biasLocal = graph.FindNode("biasLocal");
    biasLocal->outputs[0].que.id = biasQue;
    auto mean = graph.FindNode("mean");
    mean->outputs[0].que.id = meanQue;
    mean->outputs[1].que.id = xQue;
    mean->outputs[2].que.id = x32Queue;
    auto rstd = graph.FindNode("rstd");
    rstd->outputs[0].que.id = yQue;
    rstd->outputs[1].que.id = rstdQue;
    auto betaLocal = graph.FindNode("betaLocal");
    betaLocal->outputs[0].que.id = betaQue;
    auto gammaLocal = graph.FindNode("gammaLocal");
    gammaLocal->outputs[0].que.id = gammaQue;
    auto y = graph.FindNode("y");
    y->outputs[0].que.id = yQue;
  } else if constexpr (TILING_ENUM == 10) {
    int x1Que = queID++;
    int x2Que = queID++;
    int biasQue = queID++;
    int xQue = queID++;
    int yQue = queID++;
    int betaQue = queID++;
    int gammaQue = queID++;
    int meanQue = queID++;
    int rstdQue = queID++;

    auto x1Local = graph.FindNode("x1Local");
    x1Local->outputs[0].que.id = x1Que;
    auto x2Local = graph.FindNode("x2Local");
    x2Local->outputs[0].que.id = x2Que;
    auto biasLocal = graph.FindNode("biasLocal");
    biasLocal->outputs[0].que.id = biasQue;
    auto mean = graph.FindNode("mean");
    mean->outputs[0].que.id = meanQue;
    mean->outputs[1].que.id = xQue;
    mean->outputs[2].que.id = yQue;
    auto rstd = graph.FindNode("rstd");
    rstd->outputs[0].que.id = yQue;
    rstd->outputs[1].que.id = rstdQue;
    auto betaLocal = graph.FindNode("betaLocal");
    betaLocal->outputs[0].que.id = betaQue;
    auto gammaLocal = graph.FindNode("gammaLocal");
    gammaLocal->outputs[0].que.id = gammaQue;
    auto y = graph.FindNode("y");
    y->outputs[0].que.id = yQue;
  } else if constexpr (TILING_ENUM == 50) {
    int x1Que = queID++;
    int x2Que = queID++;
    int biasQue = queID++;
    int xQue = queID++;
    int yQue = queID++;
    int x32Que = queID++;
    int vQue = queID++;
    int meanQue = queID++;
    int rstdQue = queID++;
    auto x1Local = graph.FindNode("x1Local");
    x1Local->outputs[0].que.id = x1Que;
    auto x2Local = graph.FindNode("x2Local");
    x2Local->outputs[0].que.id = x2Que;
    auto biasLocal = graph.FindNode("biasLocal");
    biasLocal->outputs[0].que.id = biasQue;
    auto part1 = graph.FindNode("part1");
    part1->outputs[0].que.id = xQue;
    part1->outputs[1].que.id = x32Que;
    part1->outputs[2].que.id = yQue;
    part1->outputs[3].que.id = vQue;
    auto part1Final = graph.FindNode("part1Final");
    part1Final->outputs[0].que.id = meanQue;
    part1Final->outputs[1].que.id = rstdQue;
    auto x32 = graph.FindNode("x32");
    x32->outputs[0].que.id = vQue;
    auto betaLocal = graph.FindNode("betaLocal");
    betaLocal->outputs[0U].que.id = x2Local->outputs[0U].que.id;
    auto gammaLocal = graph.FindNode("gammaLocal");
    gammaLocal->outputs[0].que.id = biasLocal->outputs[0].que.id;
    auto y = graph.FindNode("y");
    y->outputs[0].que.id = yQue;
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
void Add_Layer_Norm_Normal_BeforeAutofuseV4Unified(AscGraph &graph) {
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

  LOOP(a) {
    LOOP(r) {
      LOOP(bl) {
        auto x1 = Data("x1", graph, ge::DT_FLOAT16, {a.id, r.id, bl.id}, {A, R, ONE}, {R, ONE, ZERO}, 0,
                       {{0, -2}, {-1}, {INT64_MAX}}, ge::FORMAT_ND);
        auto x2 = Data("x2", graph, ge::DT_FLOAT16, {a.id, r.id, bl.id}, {A, R, ONE}, {R, ONE, ZERO}, 1,
                       {{0, -2}, {-1}, {INT64_MAX}}, ge::FORMAT_ND);
        auto bias = Data("bias", graph, ge::DT_FLOAT16, {a.id, r.id, bl.id}, {A, R, ONE}, {R, ONE, ZERO}, 4,
                         {{0, -2}, {-1}, {INT64_MAX}}, ge::FORMAT_ND);
        auto one = TbufData("one", graph, ge::DT_FLOAT, {a.id, r.id, bl.id}, {ONE, ONE, BL}, {ZERO, ZERO, ONE}).TBuf(Position::POSITION_VECIN);
        auto beta = Data("beta", graph, ge::DT_FLOAT16, {a.id, r.id, bl.id}, {ONE, R, ONE}, {ZERO, ONE, ZERO}, 3,
                         {{INT64_MAX}, {-1}, {INT64_MAX}}, ge::FORMAT_ND);
        auto gamma = Data("gamma", graph, ge::DT_FLOAT16, {a.id, r.id, bl.id}, {ONE, R, ONE}, {ZERO, ONE, ZERO}, 2,
                          {{INT64_MAX}, {-1}, {INT64_MAX}}, ge::FORMAT_ND);

        auto x1Local = Load("x1Local", x1).TQue(Position::POSITION_VECIN, 1, 1);
        auto x2Local = Load("x2Local", x2).TQue(Position::POSITION_VECIN, 1, 1);
        auto biasLocal = Load("biasLocal", bias).TQue(Position::POSITION_VECIN, 1, 1);
        auto [mean_out0, mean_out1, mean_out2] = CalcMean("mean", x1Local, x2Local, biasLocal);
        mean_out0.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT;  // mean
        mean_out0.axis = {a.id, r.id, bl.id};
        mean_out0.repeats = {A, R, ONE};
        mean_out0.strides = {ONE, ZERO, ZERO};
        mean_out1.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT16;  // x out
        mean_out1.axis = {a.id, r.id, bl.id};
        mean_out1.repeats = {A, R, ONE};
        mean_out1.strides = {R, ONE, ZERO};
        mean_out2.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT;  // x fp32
        mean_out2.axis = {a.id, r.id, bl.id};
        mean_out2.repeats = {A, R, ONE};
        mean_out2.strides = {R, ONE, ZERO};

        auto mean_out = Store("mean_out", mean_out0);
        auto x_out = Store("x_out", mean_out1);
        auto [rstd_out0, rstd_out1] = CalcRstd("rstd", mean_out2, mean_out0, one);
        // 这个可以进一步优化注册的推导函数，第一个输出的view信息与第一个输入的view信息一样，第二个输的出veiw信息与第二个输入的view信息一样，
        // 优化后预期就不需要手写这个了
        rstd_out0.TQue(Position::POSITION_VECOUT, 1, 1).dtype = mean_out2.dtype;  // x-mean
        rstd_out0.axis = mean_out2.axis;
        rstd_out0.repeats = mean_out2.repeats;
        rstd_out0.strides = mean_out2.strides;
        rstd_out1.TQue(Position::POSITION_VECOUT, 1, 1).dtype = mean_out0.dtype;  // x-mean
        rstd_out1.axis = mean_out0.axis;
        rstd_out1.repeats = mean_out0.repeats;
        rstd_out1.strides = mean_out0.strides;

        auto rstd_out = Store("rstd_out", rstd_out1);
        auto betaLocal = Load("betaLocal", beta).TQue(Position::POSITION_VECIN, 1, 1);
        auto gammaLocal = Load("gammaLocal", gamma).TQue(Position::POSITION_VECIN, 1, 1);
        auto y = CalcY("y", rstd_out0, betaLocal, gammaLocal, rstd_out1).Use(rstd_out0);
        // 这个也可以进一步优化推导函数，使用第二个输入的dtype作为自己的输出type，优化后预期这行也不需要手写了
        y.dtype = betaLocal.dtype;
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
void Add_Layer_Norm_Normal_Brc_BeforeAutofuseV4Unified(AscGraph &graph) {
  auto ONE = ge::expression::Expression::CreateExpression(1);
  auto ZERO = ge::expression::Expression::CreateExpression(0);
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

  LOOP(a) {
    LOOP(r) {
      LOOP(bl) {
        auto x1 = Data("x1", graph, ge::DT_FLOAT16, {a.id, r.id, bl.id}, {A, R, ONE}, {R, ONE, ZERO}, 0,
                       {{0, -2}, {-1}, {INT64_MAX}}, ge::FORMAT_ND);
        auto x2 = Data("x2", graph, ge::DT_FLOAT16, {a.id, r.id, bl.id}, {A, R, ONE}, {R, ONE, ZERO}, 1,
                       {{0, -2}, {-1}, {INT64_MAX}}, ge::FORMAT_ND);
        auto bias = Data("bias", graph, ge::DT_FLOAT16, {a.id, r.id, bl.id}, {ONE, R, ONE}, {ZERO, ONE, ZERO}, 4,
                         {{INT64_MAX}, {-1}, {INT64_MAX}}, ge::FORMAT_ND);
        auto one = TbufData("one", graph, ge::DT_FLOAT, {a.id, r.id, bl.id}, {ONE, ONE, BL}, {ZERO, ZERO, ONE}).TBuf(Position::POSITION_VECIN);
        auto beta = Data("beta", graph, ge::DT_FLOAT16, {a.id, r.id, bl.id}, {ONE, R, ONE}, {ZERO, ONE, ZERO}, 3,
                         {{INT64_MAX}, {-1}, {INT64_MAX}}, ge::FORMAT_ND);
        auto gamma = Data("gamma", graph, ge::DT_FLOAT16, {a.id, r.id, bl.id}, {ONE, R, ONE}, {ZERO, ONE, ZERO}, 2,
                          {{INT64_MAX}, {-1}, {INT64_MAX}}, ge::FORMAT_ND);

        auto x1Local = Load("x1Local", x1).TQue(Position::POSITION_VECIN, 1, 1);
        auto x2Local = Load("x2Local", x2).TQue(Position::POSITION_VECIN, 1, 1);
        auto biasLocal = Load("biasLocal", bias).TQue(Position::POSITION_VECIN, 1, 1);
        auto [mean_out0, mean_out1, mean_out2] = CalcMean("mean", x1Local, x2Local, biasLocal);
        mean_out0.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT;  // mean
        mean_out0.axis = {a.id, r.id, bl.id};
        mean_out0.repeats = {A, ONE, ONE};
        mean_out0.strides = {ONE, ZERO, ZERO};
        mean_out1.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT16;  // x out
        mean_out1.axis = {a.id, r.id, bl.id};
        mean_out1.repeats = {A, R, ONE};
        mean_out1.strides = {R, ONE, ZERO};
        mean_out2.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT;  // x fp32
        mean_out2.axis = {a.id, r.id, bl.id};
        mean_out2.repeats = {A, R, ONE};
        mean_out2.strides = {R, ONE, ZERO};

        auto mean_out = Store("mean_out", mean_out0);
        auto x_out = Store("x_out", mean_out1);
        auto [rstd_out0, rstd_out1] = CalcRstd("rstd", mean_out2, mean_out0, one);
        // 这个可以进一步优化注册的推导函数，第一个输出的view信息与第一个输入的view信息一样，第二个输的出veiw信息与第二个输入的view信息一样，
        // 优化后预期就不需要手写这个了
        rstd_out0.TQue(Position::POSITION_VECOUT, 1, 1).dtype = mean_out2.dtype;  // x-mean
        rstd_out0.axis = mean_out2.axis;
        rstd_out0.repeats = mean_out2.repeats;
        rstd_out0.strides = mean_out2.strides;
        rstd_out1.TQue(Position::POSITION_VECOUT, 1, 1).dtype = mean_out0.dtype;  // x-mean
        rstd_out1.axis = mean_out0.axis;
        rstd_out1.repeats = mean_out0.repeats;
        rstd_out1.strides = mean_out0.strides;

        auto rstd_out = Store("rstd_out", rstd_out1);
        auto betaLocal = Load("betaLocal", beta).TQue(Position::POSITION_VECIN, 1, 1);
        auto gammaLocal = Load("gammaLocal", gamma).TQue(Position::POSITION_VECIN, 1, 1);
        auto y = CalcY("y", rstd_out0, betaLocal, gammaLocal, rstd_out1).Use(rstd_out0);
        // 这个也可以进一步优化推导函数，使用第二个输入的dtype作为自己的输出type，优化后预期这行也不需要手写了
        y.dtype = betaLocal.dtype;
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
void Add_Layer_Norm_Slice_BeforeAutofuseV4Unified(AscGraph &graph) {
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

  LOOP(a) {
    LOOP(r) {
      auto x1 = Data("x1", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 0, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto x2 = Data("x2", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 1, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto bias =
          Data("bias", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 4, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto beta =
          Data("beta", graph, ge::DT_FLOAT16, {a.id, r.id}, {ONE, R}, {ZERO, ONE}, 3, {{INT64_MAX}, {-1}}, ge::FORMAT_ND);
      auto gamma =
          Data("gamma", graph, ge::DT_FLOAT16, {a.id, r.id}, {ONE, R}, {ZERO, ONE}, 2, {{INT64_MAX}, {-1}}, ge::FORMAT_ND);

      auto x1Local = Load("x1Local", x1).TQue(Position::POSITION_VECIN, 1, 1);
      auto x2Local = Load("x2Local", x2).TQue(Position::POSITION_VECIN, 1, 1);
      auto biasLocal = Load("biasLocal", bias).TQue(Position::POSITION_VECIN, 1, 1);
      auto [mean_out0, mean_out1, mean_out2] = CalcMeanSlice("mean", x1Local, x2Local, biasLocal);
      mean_out0.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT;  // mean
      mean_out0.axis = {a.id, r.id};
      mean_out0.repeats = {A, R};
      mean_out0.strides = {ONE, ZERO};  // 应该是{ONE, ZERO}更合理，但是当改成{ONE, ZERO}结果不一样
      mean_out1.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT16;  // x out
      mean_out1.axis = {a.id, r.id};
      mean_out1.repeats = {A, R};
      mean_out1.strides = {R, ONE};
      mean_out2.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT;  // x fp32
      mean_out2.axis = {a.id, r.id};
      mean_out2.repeats = {A, R};
      mean_out2.strides = {R, ONE};

      auto mean_out = Store("mean_out", mean_out0);
      auto x_out = Store("x_out", mean_out1);
      auto [rstd_out0, rstd_out1] = CalcRstdSlice("rstd", mean_out2, mean_out0);
      // 这个可以进一步优化注册的推导函数，第一个输出的view信息与第一个输入的view信息一样，第二个输的出veiw信息与第二个输入的view信息一样，
      // 优化后预期就不需要手写这个了
      rstd_out0.Use(mean_out2).dtype = mean_out2.dtype;  // x-mean
      rstd_out0.axis = mean_out2.axis;
      rstd_out0.repeats = mean_out2.repeats;
      rstd_out0.strides = mean_out2.strides;
      rstd_out1.TQue(Position::POSITION_VECOUT, 1, 1).dtype = mean_out0.dtype;  // mean-mean
      rstd_out1.axis = mean_out0.axis;
      rstd_out1.repeats = mean_out0.repeats;
      rstd_out1.strides = mean_out0.strides;

      auto rstd_out = Store("rstd_out", rstd_out1);
      auto betaLocal = Load("betaLocal", beta).TQue(Position::POSITION_VECIN, 1, 1);
      auto gammaLocal = Load("gammaLocal", gamma).TQue(Position::POSITION_VECIN, 1, 1);
      auto y = CalcY("y", rstd_out0, betaLocal, gammaLocal, rstd_out1).Use(rstd_out0);
      // 这个也可以进一步优化推导函数，使用第二个输入的dtype作为自己的输出type，优化后预期这行也不需要手写了
      y.dtype = betaLocal.dtype;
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
void Add_Layer_Norm_Slice_Brc_BeforeAutofuseV4Unified(AscGraph &graph) {
  auto ONE = ge::expression::Expression::CreateExpression(1);
  auto ZERO = ge::expression::Expression::CreateExpression(0);
  // 定义轴的大小
  auto A = ge::expression::Expression::CreateExpression("A");
  auto R = ge::expression::Expression::CreateExpression("R");

  // 定义轴
  auto a = graph.CreateAxis("A", A);
  auto r = graph.CreateAxis("R", R);

  // 是否需要输出x
  graph.CreateOptionalAtt("additional_output", 1, 1, 1);

  LOOP(a) {
    LOOP(r) {
      auto x1 = Data("x1", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 0, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto x2 = Data("x2", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 1, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto bias =
          Data("bias", graph, ge::DT_FLOAT16, {a.id, r.id}, {ONE, R}, {ZERO, ONE}, 4, {{INT64_MAX}, {-1}}, ge::FORMAT_ND);
      auto beta =
          Data("beta", graph, ge::DT_FLOAT16, {a.id, r.id}, {ONE, R}, {ZERO, ONE}, 3, {{INT64_MAX}, {-1}}, ge::FORMAT_ND);
      auto gamma =
          Data("gamma", graph, ge::DT_FLOAT16, {a.id, r.id}, {ONE, R}, {ZERO, ONE}, 2, {{INT64_MAX}, {-1}}, ge::FORMAT_ND);

      auto x1Local = Load("x1Local", x1).TQue(Position::POSITION_VECIN, 1, 1);
      auto x2Local = Load("x2Local", x2).TQue(Position::POSITION_VECIN, 1, 1);
      auto biasLocal = Load("biasLocal", bias).TQue(Position::POSITION_VECIN, 1, 1);
      auto [mean_out0, mean_out1, mean_out2] = CalcMeanSlice("mean", x1Local, x2Local, biasLocal);
      mean_out0.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT;  // mean
      mean_out0.axis = {a.id, r.id};
      mean_out0.repeats = {A, ONE};
      mean_out0.strides = {ONE, ONE};  // 应该是{ONE, ZERO}更合理，但是当改成{ONE, ZERO}结果不一样
      mean_out1.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT16;  // x out
      mean_out1.axis = {a.id, r.id};
      mean_out1.repeats = {A, R};
      mean_out1.strides = {R, ONE};
      mean_out2.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT;  // x fp32
      mean_out2.axis = {a.id, r.id};
      mean_out2.repeats = {A, R};
      mean_out2.strides = {R, ONE};

      auto mean_out = Store("mean_out", mean_out0);
      auto x_out = Store("x_out", mean_out1);
      auto [rstd_out0, rstd_out1] = CalcRstdSlice("rstd", mean_out2, mean_out0);
      // 这个可以进一步优化注册的推导函数，第一个输出的view信息与第一个输入的view信息一样，第二个输的出veiw信息与第二个输入的view信息一样，
      // 优化后预期就不需要手写这个了
      rstd_out0.Use(mean_out2).dtype = mean_out2.dtype;  // x-mean
      rstd_out0.axis = mean_out2.axis;
      rstd_out0.repeats = mean_out2.repeats;
      rstd_out0.strides = mean_out2.strides;
      rstd_out1.TQue(Position::POSITION_VECOUT, 1, 1).dtype = mean_out0.dtype;  // mean-mean
      rstd_out1.axis = mean_out0.axis;
      rstd_out1.repeats = mean_out0.repeats;
      rstd_out1.strides = mean_out0.strides;

      auto rstd_out = Store("rstd_out", rstd_out1);
      auto betaLocal = Load("betaLocal", beta).TQue(Position::POSITION_VECIN, 1, 1);
      auto gammaLocal = Load("gammaLocal", gamma).TQue(Position::POSITION_VECIN, 1, 1);
      auto y = CalcY("y", rstd_out0, betaLocal, gammaLocal, rstd_out1).Use(rstd_out0);
      // 这个也可以进一步优化推导函数，使用第二个输入的dtype作为自己的输出type，优化后预期这行也不需要手写了
      y.dtype = betaLocal.dtype;
      auto y_out = Store("y_out", y);
      // 图的输出
      auto buf1 = Output("buf1", x_out);
      auto buf2 = Output("buf2", mean_out);
      auto buf3 = Output("buf3", rstd_out);
      auto buf = Output("buf", y_out);
    }
  }
}

void Add_Layer_Norm_Welford_BeforeAutofuseV4Unified(AscGraph &graph) {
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

  LOOP(a) {
    LOOP(r) {
      auto x1 = Data("x1", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 0, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto x2 = Data("x2", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 1, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto bias =
          Data("bias", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 4, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto beta =
          Data("beta", graph, ge::DT_FLOAT16, {a.id, r.id}, {ONE, R}, {ZERO, ONE}, 3, {{INT64_MAX}, {-1}}, ge::FORMAT_ND);
      auto gamma =
          Data("gamma", graph, ge::DT_FLOAT16, {a.id, r.id}, {ONE, R}, {ZERO, ONE}, 2, {{INT64_MAX}, {-1}}, ge::FORMAT_ND);
      auto x1Local = Load("x1Local", x1).TQue(Position::POSITION_VECIN, 1, 1);
      auto x2Local = Load("x2Local", x2).TQue(Position::POSITION_VECIN, 1, 1);
      auto biasLocal = Load("biasLocal", bias).TQue(Position::POSITION_VECIN, 1, 1);
      auto [part1_0, part1_1, part1_2, part1_3] = VFWelfordPart1Update("part1", x1Local, x2Local, biasLocal);
      part1_0.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT16;  // x out
      part1_1.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT;    // x fp32
      part1_2.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT;    // m
      part1_3.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT;    // v

      auto x_out = Store("x_out", part1_0);
      auto x_fp32_out = Store("x_fp32_out", part1_1);
      auto x_fp32_workspace = WorkspaceWithInput("x_fp32_workspace", x_fp32_out);

      auto [part1Final_0, part1Final_1] = VFWelfordPart1Finalize("part1Final", part1_2, part1_3);
      part1Final_0.TQue(Position::POSITION_VECOUT, 1, 1).axis = {a.id, r.id};
      part1Final_0.repeats = {A, R};
      part1Final_0.strides = {ONE, ZERO};
      part1Final_1.TQue(Position::POSITION_VECOUT, 1, 1).axis = {a.id, r.id};
      part1Final_1.repeats = {A, R};
      part1Final_1.strides = {ONE, ZERO};

      auto mean_out = Store("mean_out", part1Final_0);
      auto rstd_out = Store("rstd_out", part1Final_1);

      auto x32 = Load("x32", x_fp32_workspace).Use(part1_3);
      auto betaLocal = Load("betaLocal", beta).TQue(Position::POSITION_VECIN, 1, 1);
      auto gammaLocal = Load("gammaLocal", gamma).TQue(Position::POSITION_VECIN, 1, 1);
      // 输出使用第二个输入的dtype，第一个输的入view信息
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

void Add_Layer_Norm_Welford_Brc_BeforeAutofuseV4Unified(AscGraph &graph) {
  auto ONE = ge::expression::Expression::CreateExpression(1);
  auto ZERO = ge::expression::Expression::CreateExpression(0);
  // 定义轴的大小
  auto A = ge::expression::Expression::CreateExpression("A");
  auto R = ge::expression::Expression::CreateExpression("R");

  // 定义轴
  auto a = graph.CreateAxis("A", A);
  auto r = graph.CreateAxis("R", R);

  // 是否需要输出x
  graph.CreateOptionalAtt("additional_output", 1, 1, 1);

  LOOP(a) {
    LOOP(r) {
      auto x1 = Data("x1", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 0, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto x2 = Data("x2", graph, ge::DT_FLOAT16, {a.id, r.id}, {A, R}, {R, ONE}, 1, {{0, -2}, {-1}}, ge::FORMAT_ND);
      auto bias =
          Data("bias", graph, ge::DT_FLOAT16, {a.id, r.id}, {ONE, R}, {ZERO, ONE}, 4, {{INT64_MAX}, {-1}}, ge::FORMAT_ND);
      auto beta =
          Data("beta", graph, ge::DT_FLOAT16, {a.id, r.id}, {ONE, R}, {ZERO, ONE}, 3, {{INT64_MAX}, {-1}}, ge::FORMAT_ND);
      auto gamma =
          Data("gamma", graph, ge::DT_FLOAT16, {a.id, r.id}, {ONE, R}, {ZERO, ONE}, 2, {{INT64_MAX}, {-1}}, ge::FORMAT_ND);
      auto x1Local = Load("x1Local", x1).TQue(Position::POSITION_VECIN, 1, 1);
      auto x2Local = Load("x2Local", x2).TQue(Position::POSITION_VECIN, 1, 1);
      auto biasLocal = Load("biasLocal", bias).TQue(Position::POSITION_VECIN, 1, 1);
      auto [part1_0, part1_1, part1_2, part1_3] = VFWelfordPart1Update("part1", x1Local, x2Local, biasLocal);
      part1_0.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT16;  // x out
      part1_1.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT;    // x fp32
      part1_2.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT;    // m
      part1_3.TQue(Position::POSITION_VECOUT, 1, 1).dtype = ge::DT_FLOAT;    // v

      auto x_out = Store("x_out", part1_0);
      auto x_fp32_out = Store("x_fp32_out", part1_1);

      auto [part1Final_0, part1Final_1] = VFWelfordPart1Finalize("part1Final", part1_2, part1_3);
      part1Final_0.TQue(Position::POSITION_VECOUT, 1, 1).axis = {a.id, r.id};
      part1Final_0.repeats = {A, ONE};
      part1Final_0.strides = {ONE, ONE};
      part1Final_1.TQue(Position::POSITION_VECOUT, 1, 1).axis = {a.id, r.id};
      part1Final_1.repeats = {A, ONE};
      part1Final_1.strides = {ONE, ONE};

      auto mean_out = Store("mean_out", part1Final_0);
      auto rstd_out = Store("rstd_out", part1Final_1);

      auto x32 = Load("x32", x_fp32_out).Use(part1_3);
      auto betaLocal = Load("betaLocal", beta).TQue(Position::POSITION_VECIN, 1, 1);
      auto gammaLocal = Load("gammaLocal", gamma).TQue(Position::POSITION_VECIN, 1, 1);
      // 输出使用第二个输入的dtype，第一个输的入view信息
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
}  // namespace ge

// 用于看护一/二/三阶段单独构图，当前为一/三阶段构图合一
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
  ge::Add_Layer_Norm_Normal_BeforeAutofuseV4Unified(graph_normal);
  ge::Add_Layer_Norm_AfterSchedulerV3<0, 1>(graph_normal);
  graphs.emplace_back(graph_normal);

  // 1102
  ascir::AscGraph graph_normal_brc("graph_normal_brc");
  graph_normal_brc.SetTilingKey(1102u);
  ge::Add_Layer_Norm_Normal_Brc_BeforeAutofuseV4Unified(graph_normal_brc);
  ge::Add_Layer_Norm_AfterSchedulerV3<0, 2>(graph_normal_brc);
  graphs.emplace_back(graph_normal_brc);

  // 1111
  ascir::AscGraph graph_slice("graph_slice");
  graph_slice.SetTilingKey(1111u);
  ge::Add_Layer_Norm_Slice_BeforeAutofuseV4Unified(graph_slice);
  ge::Add_Layer_Norm_AfterSchedulerV3<10, 1>(graph_slice);
  graphs.emplace_back(graph_slice);

  // 1112
  ascir::AscGraph graph_slice_brc("graph_slice_brc");
  graph_slice_brc.SetTilingKey(1112u);
  ge::Add_Layer_Norm_Slice_Brc_BeforeAutofuseV4Unified(graph_slice_brc);
  ge::Add_Layer_Norm_AfterSchedulerV3<10, 2>(graph_slice_brc);
  graphs.emplace_back(graph_slice_brc);

  // 1151
  ascir::AscGraph graph_welford("graph_welford");
  graph_welford.SetTilingKey(1151u);
  ge::Add_Layer_Norm_Welford_BeforeAutofuseV4Unified(graph_welford);
  ge::Add_Layer_Norm_AfterSchedulerV3<50, 1>(graph_welford);
  graphs.emplace_back(graph_welford);

  // 1152
  ascir::AscGraph graph_welford_brc("graph_welford_brc");
  graph_welford_brc.SetTilingKey(1152u);
  ge::Add_Layer_Norm_Welford_Brc_BeforeAutofuseV4Unified(graph_welford_brc);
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
  auto ret = std::system(
      std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/tiling_func ./ -f")
          .c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/create_struct.cpp ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system("g++ create_struct.cpp -o create_struct");
  EXPECT_EQ(ret, 0);
  ret = std::system("./create_struct");
  EXPECT_EQ(ret, 0);
  std::cout << "gen struct success!" << std::endl;
  ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/op_log.h ./tiling_func/include/ -f").c_str());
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

// 用于看护三阶段单独简化构图+一/二阶段构图
TEST_F(TestGenAddLayerNormalModelInfoE2E, case2) {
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
  ge::Add_Layer_Norm_Normal_BeforeAutofuseV3(graph_normal);
  ge::Add_Layer_Norm_AfterSchedulerV3<0, 1>(graph_normal);
  ge::Add_Layer_Norm_AfterQueBufAllocV4<0>(graph_normal);
  graphs.emplace_back(graph_normal);

  // 1102
  ascir::AscGraph graph_normal_brc("graph_normal_brc");
  graph_normal_brc.SetTilingKey(1102u);
  ge::Add_Layer_Norm_Normal_Brc_BeforeAutofuseV3(graph_normal_brc);
  ge::Add_Layer_Norm_AfterSchedulerV3<0, 2>(graph_normal_brc);
  ge::Add_Layer_Norm_AfterQueBufAllocV4<0>(graph_normal_brc);
  graphs.emplace_back(graph_normal_brc);

  // 1111
  ascir::AscGraph graph_slice("graph_slice");
  graph_slice.SetTilingKey(1111u);
  ge::Add_Layer_Norm_Slice_BeforeAutofuseV3(graph_slice);
  ge::Add_Layer_Norm_AfterSchedulerV3<10, 1>(graph_slice);
  ge::Add_Layer_Norm_AfterQueBufAllocV4<10>(graph_slice);
  graphs.emplace_back(graph_slice);

  // 1112
  ascir::AscGraph graph_slice_brc("graph_slice_brc");
  graph_slice_brc.SetTilingKey(1112u);
  ge::Add_Layer_Norm_Slice_Brc_BeforeAutofuseV3(graph_slice_brc);
  ge::Add_Layer_Norm_AfterSchedulerV3<10, 2>(graph_slice_brc);
  ge::Add_Layer_Norm_AfterQueBufAllocV4<10>(graph_slice_brc);
  graphs.emplace_back(graph_slice_brc);

  // 1151
  ascir::AscGraph graph_welford("graph_welford");
  graph_welford.SetTilingKey(1151u);
  ge::Add_Layer_Norm_Welford_BeforeAutofuseV3(graph_welford);
  ge::Add_Layer_Norm_AfterSchedulerV3<50, 1>(graph_welford);
  ge::Add_Layer_Norm_AfterQueBufAllocV4<50>(graph_welford);
  graphs.emplace_back(graph_welford);

  // 1152
  ascir::AscGraph graph_welford_brc("graph_welford_brc");
  graph_welford_brc.SetTilingKey(1152u);
  ge::Add_Layer_Norm_Welford_Brc_BeforeAutofuseV3(graph_welford_brc);
  ge::Add_Layer_Norm_AfterSchedulerV3<50, 2>(graph_welford_brc);
  ge::Add_Layer_Norm_AfterQueBufAllocV4<50>(graph_welford_brc);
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
  auto ret = std::system(
      std::string("cp -r ").append(TOP_DIR).append("/test/st/testcase/tiling_func ./ -f")
          .c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/create_struct.cpp ./ -f").c_str());
  EXPECT_EQ(ret, 0);
  ret = std::system("g++ create_struct.cpp -o create_struct");
  EXPECT_EQ(ret, 0);
  ret = std::system("./create_struct");
  EXPECT_EQ(ret, 0);
  std::cout << "gen struct success!" << std::endl;
  ret = std::system(std::string("cp ").append(TOP_DIR).append("/test/st/testcase/op_log.h ./tiling_func/include/ -f").c_str());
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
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

#include <cstdlib>
#include <iostream>
#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include "tiling_code_generator.h"
#include "high_perf_tiling_code_gen_impl.h"
#include "tiling_code_gen_impl.h"
#include "args_manager.h"
#include "generator_utils/tilingdata_gen_utils.h"

#include <symengine/symengine_rcp.h>
#include <symengine/basic.h>
#include <symengine/symbol.h>
#include <symengine/add.h>
#include <symengine/mul.h>
#include <symengine/integer.h>
#include "solver_pass_manager/stub_model_info.h"
#include <nlohmann/json.hpp>

const std::string op_name = "OpTest";

namespace att {
class MockHighPerfTilingCodeGenImpl : public HighPerfTilingCodeGenImpl {
  public:
  MockHighPerfTilingCodeGenImpl(const std::string &mock_op_name, const TilingCodeGenConfig &config, const TilingModelInfo &model_infos, const bool is_uniq_group) :
    HighPerfTilingCodeGenImpl(mock_op_name, config, model_infos, is_uniq_group) {}
  protected:
    Status GenTilingCaseImpl(const ModelInfo &model_info) override {
      return FAILED;
    }
};

class MockTilingCodeGenerator : public TilingCodeGenerator {
  protected:
    TilingCodeGenImplPtr CreateTilingCodeGenImpl(const std::string &mock_op_name, 
      const TilingCodeGenConfig &config, const TilingModelInfo &model_infos, const bool is_uniq_group) override {
      std::shared_ptr<MockHighPerfTilingCodeGenImpl> impl =
        std::make_shared<MockHighPerfTilingCodeGenImpl>(mock_op_name, config, model_infos, is_uniq_group);
      return impl;
    }
};

class GeneratorUT : public testing::Test {};

TEST(GeneratorUT, Normal) {
  TilingModelInfo modelInfos;
  ModelInfo modelInfo = CreateModelInfo();
  modelInfos.emplace_back(modelInfo);
  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.gen_extra_infos = true;
  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode(op_name, modelInfos, config), SUCCESS);
  // compile failed, to solve
  // auto ret = std::system("cp ../test/ut/testcase/tiling_func_main.cpp ./ -f");
  // EXPECT_EQ(ret, 0);

  // ret = std::system("g++ tiling_func_main.cpp tiling_func.cpp -o tiling_func_main -g");
  // EXPECT_EQ(ret, 0);

  // ret = std::system("./tiling_func_main");
  // EXPECT_EQ(ret, 0);
}

TEST(GeneratorUT, Golden) {
  TilingModelInfo modelInfos;
  ModelInfo modelInfo = CreateModelInfo();
  modelInfos.emplace_back(modelInfo);
  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::GOLDEN;
  config.gen_extra_infos = true;
  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode(op_name, modelInfos, config), SUCCESS);
}

TEST(GeneratorUT, GenWithTilingCTX) {
  TilingModelInfo modelInfos;
  ModelInfo modelInfo = CreateModelInfo();
  modelInfos.emplace_back(modelInfo);
  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.gen_extra_infos = true;
  config.with_tiling_ctx = true;
  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode(op_name, modelInfos, config), SUCCESS);
}

TEST(GeneratorUT, GenAxesReorderTilingCTX) {
  TilingModelInfo modelInfos;
  ModelInfo modelInfo = CreateModelInfo();
  modelInfos.emplace_back(modelInfo);
  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::AXES_REORDER;
  config.gen_extra_infos = true;
  config.with_tiling_ctx = true;
  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode(op_name, modelInfos, config), SUCCESS);
}

TEST(GeneratorUT, GenWithTilingCTXAlignM) {
  TilingModelInfo modelInfos;
  ModelInfo modelInfo = CreateModelInfo(8);
  modelInfos.emplace_back(modelInfo);
  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.gen_extra_infos = true;
  config.with_tiling_ctx = true;
  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode(op_name, modelInfos, config), SUCCESS);
}

TEST(GeneratorUT, GenTilingSolverSuccess) {
  TilingModelInfo modelInfos;
  ModelInfo modelInfo = CreateModelInfo();
  modelInfos.emplace_back(modelInfo);
  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  MockTilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode(op_name, modelInfos, config), SUCCESS);
}

TEST(GeneratorUT, GenWithTilingCTXSuccess) {
  TilingModelInfo modelInfos;
  ModelInfo modelInfo = CreateModelInfo();
  modelInfos.emplace_back(modelInfo);
  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.with_tiling_ctx = true;
  MockTilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode(op_name, modelInfos, config), SUCCESS);
}

TEST(GeneratorUT, GenWithTilingCTXSuccess2) {
  TilingModelInfo modelInfos;
  ModelInfo modelInfo = CreateModelInfo();
  modelInfos.emplace_back(modelInfo);
  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.with_tiling_ctx = true;
  config.gen_extra_infos = true;
  MockTilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode(op_name, modelInfos, config), SUCCESS);
}


TEST(GeneratorUT, InvalidConfig) {
  TilingModelInfo modelInfos;
  ModelInfo modelInfo;
  modelInfos.emplace_back(modelInfo);
  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::MAX;
  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode(op_name, modelInfos, config), FAILED);
}

TEST(GeneratorUT, TestSymengine) {
  using namespace SymEngine;
  using SymEngine::RCP;
  using SymEngine::make_rcp;
  using SymEngine::Basic;
  using SymEngine::Symbol;
  const RCP<const Basic> x = make_rcp<SymEngine::Symbol>("x");
  EXPECT_EQ(x->__str__(), "x");
}

TEST(GeneratorUT, TestSymengine2) {
  using namespace SymEngine;
  RCP<const Basic> x1 = symbol("x1");
  RCP<const Basic> x2 = symbol("x2");
  RCP<const Basic> int1 = integer(1);
  RCP<const Basic> int2 = integer(2);
  RCP<const Basic> y = mul(x2, add(x1, int1));
  RCP<const Basic> z = mul(add(int1, x1), x2);
  EXPECT_EQ(x1->__str__(), "x1");
  EXPECT_EQ(x2->__str__(), "x2");
  EXPECT_EQ(y->__str__(), "x2*(1 + x1)");
  EXPECT_EQ(z->__str__(), "x2*(1 + x1)");
  EXPECT_EQ(is_a<Symbol>(*x1), true);
  EXPECT_EQ(is_a<Symbol>(*x2), true);
  EXPECT_EQ(is_a<Symbol>(*y), false);
  EXPECT_EQ(is_a<Symbol>(*z), false);
  EXPECT_EQ(is_a<Integer>(*int1), true);
  RCP<const Basic> multi_add = add(add(int1, x1), int2);
  EXPECT_EQ(multi_add->__str__(), "3 + x1");
  RCP<const Basic> m = add(mul(add(int1, x1), x2), int2);
  EXPECT_EQ(m->get_args()[0]->__str__(), "2");
  EXPECT_EQ(m->get_args()[1]->__str__(), "x2*(1 + x1)");
}

TEST(GeneratorUT, AddElementInTilingData) {
  ge::CodePrinter dumper;
  TilingDataGenUtils::AddStructElementDefinition(dumper, "TCubeTiling", "mm_tiling");
  EXPECT_TRUE(dumper.GetOutputStr().find("TCubeTiling, mm_tiling") != std::string::npos);
}

TEST(GeneratorUT, TestSchedGroup) {
  ModelInfo modelInfo = CreateModelInfo();
  std::map<size_t, std::map<size_t, std::vector<ModelInfo>>> all_model_infos;
  std::map<size_t, std::vector<ModelInfo>> model_infos1;
  
  model_infos1[0] = {modelInfo, modelInfo};
  model_infos1[0][0].schedule_group_ident.impl_graph_id_ = 0;
  model_infos1[0][0].schedule_group_ident.group_id_ = 0;
  model_infos1[0][0].tiling_case_id = 0;
  model_infos1[0][1].schedule_group_ident.impl_graph_id_ = 0;
  model_infos1[0][1].schedule_group_ident.group_id_ = 0;
  model_infos1[0][1].tiling_case_id = 1;

  model_infos1[1] = {modelInfo};
  model_infos1[1][0].schedule_group_ident.impl_graph_id_ = 0;
  model_infos1[1][0].schedule_group_ident.group_id_ = 1;
  model_infos1[1][0].tiling_case_id = 2;
  all_model_infos[0] = model_infos1;
  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  config.tiling_data_type_name = "OpTestTilingData";
  config.gen_tiling_data = true;
  config.gen_extra_infos = true;
  std::map<std::string, std::string> tiling_res;
  TilingCodeGenerator generator;
  EXPECT_EQ(generator.GenTilingCode(op_name, all_model_infos, config, tiling_res), SUCCESS);
}
}
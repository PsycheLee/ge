/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "base/model_info.h"
#include "gen_model_info/parser/tuning_space.h"
#define private public
#include "expr_gen/generate_tiling_expr.h"
#undef private

namespace att {
class TestGenerateTilingExprPenalty : public testing::Test {
 public:
  void SetUp() override {
    tuning_space = std::make_shared<TuningSpace>();
    config_table = std::make_shared<MockTilingScheduleConfigTable>();
    tuning_space->tiling_schedule_config_table = config_table.get();
  }
  void TearDown() override {}

  class MockTilingScheduleConfigTable : public TilingScheduleConfigTable {
   public:
    bool IsEnableBlockLoopAutoTune() const override { return true; }
    bool IsEnableCacheLineCheck() const override { return false; }
    TradeOffConfig GetTradeOffConfig() const override {
      TradeOffConfig config;
      config.is_enable = false;
      config.ub_ratio = ge::Symbol(0.1);
      config.core_num_ratio = ge::Symbol(0.8);
      return config;
    }
    double GetUbThresholdPerfValEffect() const override { return 0.5; }
    TilingScheduleConfig GetModelTilingScheduleConfig() const override {
      TilingScheduleConfig config;
      config.trade_off_config.is_enable = false;
      config.cache_line_size = 128;
      config.is_penalty_config = false;
      return config;
    }
    uint32_t GetCacheLineSize() const override { return 128; }
    // 新增：实现IsCoreNumThresholdPenaltyEnable()，默认返回true
    bool IsCoreNumThresholdPenaltyEnable() const override { return true; }
  };

  TuningSpacePtr tuning_space;
  std::shared_ptr<MockTilingScheduleConfigTable> config_table;
};

// Test FindAAxis - Basic case
TEST_F(TestGenerateTilingExprPenalty, FindAAxis_BasicCase) {
  GenerateTilingExpr generator(tuning_space);

  auto r_axis = std::make_shared<AttAxis>();
  r_axis->name = "R";
  r_axis->axis_pos = AxisPosition::OUTER;
  r_axis->is_reduce_split_axis = true;

  auto c_axis = std::make_shared<AttAxis>();
  c_axis->name = "C";
  c_axis->axis_pos = AxisPosition::INNER;
  c_axis->is_reduce_split_axis = false;

  std::vector<AttAxisPtr> arg_list = {r_axis, c_axis};

  const AttAxis* result = generator.FindAAxis(arg_list);

  EXPECT_NE(result, nullptr);
  EXPECT_EQ(result->name, "C");
}

// Test FindAAxis - All Reduce axes
TEST_F(TestGenerateTilingExprPenalty, FindAAxis_AllReduceAxes) {
  GenerateTilingExpr generator(tuning_space);

  auto r_axis1 = std::make_shared<AttAxis>();
  r_axis1->name = "R1";
  r_axis1->is_reduce_split_axis = true;

  auto r_axis2 = std::make_shared<AttAxis>();
  r_axis2->name = "R2";
  r_axis2->is_reduce_split_axis = true;

  std::vector<AttAxisPtr> arg_list = {r_axis1, r_axis2};

  const AttAxis* result = generator.FindAAxis(arg_list);

  EXPECT_EQ(result, nullptr);
}

// Test GetOriginalAxisSize - Single orig_axis
TEST_F(TestGenerateTilingExprPenalty, GetOriginalAxisSize_SingleOrigAxis) {
  GenerateTilingExpr generator(tuning_space);

  auto axis = std::make_shared<AttAxis>();
  axis->name = "A";

  auto orig_axis = std::make_shared<AttAxis>();
  orig_axis->name = "OrigA";
  auto size_info = std::make_shared<SymVarInfo>(ge::Symbol(128));
  size_info->symbol_expr = ge::Symbol(128);
  orig_axis->size = size_info;

  axis->orig_axis = {orig_axis.get()};

  Expr result = generator.GetOriginalAxisSize(axis.get());

  EXPECT_TRUE(result.IsValid());
}

// Test ApplyPenaltyConfig - Basic penalty (enabled by config table)
TEST_F(TestGenerateTilingExprPenalty, ApplyPenaltyConfig_BasicPenalty) {
  GenerateTilingExpr generator(tuning_space);

  ModelInfo model_info;
  model_info.graph_name = "test_graph";
  model_info.tiling_schedule_config_table = config_table.get();

  auto r_axis = std::make_shared<AttAxis>();
  r_axis->name = "R_split";
  r_axis->is_reduce_split_axis = true;

  // Create a valid A axis with size
  auto a_axis = std::make_shared<AttAxis>();
  a_axis->name = "A";
  a_axis->is_reduce_split_axis = false;
  auto size_info = std::make_shared<SymVarInfo>(ge::Symbol(128));
  size_info->symbol_expr = ge::Symbol(128);
  a_axis->size = size_info;

  model_info.arg_list = {r_axis, a_axis};

  generator.ApplyPenaltyConfigToModelInfo(model_info);

  EXPECT_TRUE(model_info.tiling_schedule_config.is_penalty_config);
}

// Test ApplyPenaltyConfig - No Reduce split axis
TEST_F(TestGenerateTilingExprPenalty, ApplyPenaltyConfig_NoReduceSplitAxis) {
  GenerateTilingExpr generator(tuning_space);

  ModelInfo model_info;
  model_info.graph_name = "test_graph";
  model_info.tiling_schedule_config_table = config_table.get();

  auto a_axis = std::make_shared<AttAxis>();
  a_axis->name = "A";
  a_axis->is_reduce_split_axis = false;

  model_info.arg_list = {a_axis};

  generator.ApplyPenaltyConfigToModelInfo(model_info);

  EXPECT_FALSE(model_info.tiling_schedule_config.is_penalty_config);
}

// Test ApplyPenaltyConfig - Null config table (should skip penalty)
TEST_F(TestGenerateTilingExprPenalty, ApplyPenaltyConfig_NullConfigTable) {
  // Set tuning_space config_table to null
  tuning_space->tiling_schedule_config_table = nullptr;

  GenerateTilingExpr generator(tuning_space);

  ModelInfo model_info;
  model_info.graph_name = "test_graph";
  model_info.tiling_schedule_config.is_penalty_config = false;

  auto r_axis = std::make_shared<AttAxis>();
  r_axis->name = "R_split";
  r_axis->is_reduce_split_axis = true;

  model_info.arg_list = {r_axis};

  generator.ApplyPenaltyConfigToModelInfo(model_info);

  // The penalty should NOT be applied when config_table is null
  EXPECT_FALSE(model_info.tiling_schedule_config.is_penalty_config);
}

// Test ApplyPenaltyConfig - Disabled by config table
TEST_F(TestGenerateTilingExprPenalty, ApplyPenaltyConfig_DisabledByConfig) {
  // Create a config table that returns false for IsCoreNumThresholdPenaltyEnable
  class DisabledConfigTable : public TilingScheduleConfigTable {
   public:
    bool IsEnableBlockLoopAutoTune() const override { return true; }
    bool IsEnableCacheLineCheck() const override { return false; }
    TradeOffConfig GetTradeOffConfig() const override {
      TradeOffConfig config;
      config.is_enable = false;
      return config;
    }
    double GetUbThresholdPerfValEffect() const override { return 0.5; }
    TilingScheduleConfig GetModelTilingScheduleConfig() const override {
      TilingScheduleConfig config;
      config.trade_off_config.is_enable = false;
      return config;
    }
    uint32_t GetCacheLineSize() const override { return 128; }
    // Return false to disable penalty
    bool IsCoreNumThresholdPenaltyEnable() const override { return false; }
  };

  auto disabled_config = std::make_shared<DisabledConfigTable>();
  tuning_space->tiling_schedule_config_table = disabled_config.get();

  GenerateTilingExpr generator(tuning_space);

  ModelInfo model_info;
  model_info.graph_name = "test_graph";
  model_info.tiling_schedule_config_table = disabled_config.get();

  auto r_axis = std::make_shared<AttAxis>();
  r_axis->name = "R_split";
  r_axis->is_reduce_split_axis = true;

  model_info.arg_list = {r_axis};

  generator.ApplyPenaltyConfigToModelInfo(model_info);

  // The penalty should NOT be applied when disabled by config
  EXPECT_FALSE(model_info.tiling_schedule_config.is_penalty_config);
}
}  // namespace att

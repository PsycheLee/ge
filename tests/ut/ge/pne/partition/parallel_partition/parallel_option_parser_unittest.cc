/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "macro_utils/dt_public_scope.h"
#include "dflow/compiler/partition/parallel_partition/parallel_option_parser.h"
#include "macro_utils/dt_public_unscope.h"
#include "graph/ge_context.h"
#include "graph/ge_local_context.h"

namespace ge {
class ParallelOptionParserTest : public testing::Test {
 protected:
  void SetUp() {
  }
  void TearDown() {
    ParallelOptionParser::Instance().ResetStatus();
    GEThreadLocalContext().SetGlobalOption({});
    GEThreadLocalContext().SetSessionOption({});
    GEThreadLocalContext().SetGraphOption({});
  }

  nlohmann::json Json(const std::string &json_str) {
    nlohmann::json json;
    std::stringstream ss;
    ss << json_str;
    ss >> json;
    return json;
  }
};

TEST_F(ParallelOptionParserTest, ParseDataParallelOptionSuccess) {
  const auto &config = R"(
{
    "data_parallel_size":4,
    "optimizer_state_sharding": true,
    "gradient_sharding":true,
    "model_weight_sharding": true,
    "model_weight_prefetch": true,
    "model_weight_prefetch_buffer_size": 50
}
)";
  nlohmann::json json;
  std::stringstream ss;
  ss << config;
  ss >> json;
  DataParallelOption data_parallel_option{};
  ASSERT_EQ(ParallelOptionParser::Instance().ParseDataParallelOption(json, data_parallel_option), SUCCESS);
  ASSERT_EQ(data_parallel_option.data_parallel_size, 4);
  ASSERT_EQ(data_parallel_option.optimizer_state_sharding, true);
  ASSERT_EQ(data_parallel_option.gradient_sharding, true);
  ASSERT_EQ(data_parallel_option.model_weight_sharding, true);
  ASSERT_EQ(data_parallel_option.model_weight_prefetch, true);
  ASSERT_EQ(data_parallel_option.model_weight_prefetch_buffer_size, 50);
}

TEST_F(ParallelOptionParserTest, ParseDataParallelOptionSuccess_2) {
  const auto &config = R"(
{
    "data_parallel_size": 8,
    "optimizer_state_sharding": false,
    "gradient_sharding": false,
    "model_weight_sharding": false,
    "model_weight_prefetch": false,
    "model_weight_prefetch_buffer_size": 100
}
)";
  nlohmann::json json;
  std::stringstream ss;
  ss << config;
  ss >> json;
  DataParallelOption data_parallel_option{};
  ASSERT_EQ(ParallelOptionParser::Instance().ParseDataParallelOption(json, data_parallel_option), SUCCESS);
  ASSERT_EQ(data_parallel_option.data_parallel_size, 8);
  ASSERT_EQ(data_parallel_option.optimizer_state_sharding, false);
  ASSERT_EQ(data_parallel_option.gradient_sharding, false);
  ASSERT_EQ(data_parallel_option.model_weight_sharding, false);
  ASSERT_EQ(data_parallel_option.model_weight_prefetch, false);
  ASSERT_EQ(data_parallel_option.model_weight_prefetch_buffer_size, 100);
}

TEST_F(ParallelOptionParserTest, ParseDataParallelOptionDefault) {
  const auto &config = R"({})";
  nlohmann::json json;
  std::stringstream ss;
  ss << config;
  ss >> json;
  DataParallelOption data_parallel_option{};
  ASSERT_EQ(ParallelOptionParser::Instance().ParseDataParallelOption(json, data_parallel_option), SUCCESS);
  ASSERT_EQ(data_parallel_option.data_parallel_size, -1);
  ASSERT_EQ(data_parallel_option.optimizer_state_sharding, false);
  ASSERT_EQ(data_parallel_option.gradient_sharding, false);
  ASSERT_EQ(data_parallel_option.model_weight_sharding, false);
  ASSERT_EQ(data_parallel_option.model_weight_prefetch, true);
  ASSERT_EQ(data_parallel_option.model_weight_prefetch_buffer_size, 0U);
}

TEST_F(ParallelOptionParserTest, ParseDataParallelOptionFailed) {
  const auto &config = R"(
{
    "data_parallel_size":4,
    "optimizer_state_sharding": "invalid",
    "gradient_sharding":true,
    "model_weight_sharding": true,
    "model_weight_prefetch": true,
    "model_weight_prefetch_buffer_size": 50
}
)";
  nlohmann::json json;
  std::stringstream ss;
  ss << config;
  ss >> json;
  DataParallelOption data_parallel_option{};
  ASSERT_EQ(ParallelOptionParser::Instance().ParseDataParallelOption(json, data_parallel_option), PARAM_INVALID);
}

TEST_F(ParallelOptionParserTest, ParseGraphParallelOption) {
  const auto &config = R"(
{
  "graph_id":"1",
  "version":1,
  "auto":false,
  "work_dir":"./",
  "data_parallel_option": {
    "data_parallel_size":4,
    "optimizer_state_sharding": true,
    "gradient_sharding":true,
    "model_weight_sharding": true,
    "model_weight_prefetch": true,
    "model_weight_prefetch_buffer_size": 50
  }
}
)";
  nlohmann::json json;
  std::stringstream ss;
  ss << config;
  ss >> json;
  nlohmann::json data_parallel_option_json;
  ASSERT_EQ(ParallelOptionParser::Instance().GetDataParallelOption(json, data_parallel_option_json), SUCCESS);
  ASSERT_TRUE(ParallelOptionParser::Instance().graph_parallel_option_.data_parallel_option.is_enabled);
}

TEST_F(ParallelOptionParserTest, GetDataParallelOption_GetOffloadOptionSuc_OffloadOptionEnable) {
  const auto &config = R"(
  {
    "graph_id":"1",
    "version":1,
    "auto":false,
    "optimizer_offload_option": {
      "offload": "cpu",
      "offload_path": ""
    }
  }
  )";
  nlohmann::json json;
  std::stringstream ss;
  ss << config;
  ss >> json;
  nlohmann::json offload_option_json;
  ASSERT_EQ(ParallelOptionParser::Instance().GetOffloadOption(json, offload_option_json), SUCCESS);
  ASSERT_TRUE(ParallelOptionParser::Instance().graph_parallel_option_.optimizer_offload_option.is_enabled);
}

TEST_F(ParallelOptionParserTest, GetDataParallelOption_GetOffloadOptionSuc_OffloadOptionDisable) {
  const auto &config = R"(
  {
    "graph_id":"1",
    "version":1,
    "auto":false
  }
  )";
  nlohmann::json json;
  std::stringstream ss;
  ss << config;
  ss >> json;
  nlohmann::json offload_option_json;
  ParallelOptionParser::Instance().graph_parallel_option_.optimizer_offload_option.is_enabled = false;
  ASSERT_EQ(ParallelOptionParser::Instance().GetOffloadOption(json, offload_option_json), SUCCESS);
  ASSERT_FALSE(ParallelOptionParser::Instance().graph_parallel_option_.optimizer_offload_option.is_enabled);
}

TEST_F(ParallelOptionParserTest, ParseOffloadOption_ParseOffloadOptionSuc_OffloadCpu) {
  const auto &config = R"(
    {
      "offload": "CPU",
      "offload_path": ""
    }
  )";
  nlohmann::json json;
  std::stringstream ss;
  ss << config;
  ss >> json;
  OptimizerOffloadGraphOption offload_parallel_option;
  ASSERT_EQ(ParallelOptionParser::Instance().ParseOffloadOption(json, offload_parallel_option), SUCCESS);
  ASSERT_EQ(offload_parallel_option.offload, "CPU");
  ASSERT_TRUE(offload_parallel_option.offload_path.empty());
}

TEST_F(ParallelOptionParserTest, ParseOffloadOption_ParseOffloadOptionFailed_OffloadCpuExecption) {
  const auto &config = R"(
    {
      "offload": "CpU",
      "offload_path": 1
    }
  )";
  nlohmann::json json;
  std::stringstream ss;
  ss << config;
  ss >> json;
  OptimizerOffloadGraphOption offload_parallel_option;
  ASSERT_EQ(ParallelOptionParser::Instance().ParseOffloadOption(json, offload_parallel_option), PARAM_INVALID);
}

TEST_F(ParallelOptionParserTest, ParseOffloadOption_ParseOffloadOptionSuc_OffloadNvme) {
  const auto &config = R"(
    {
      "offload": "NVME",
      "offload_path": "/"
    }
  )";
  nlohmann::json json;
  std::stringstream ss;
  ss << config;
  ss >> json;
  OptimizerOffloadGraphOption offload_parallel_option;
  ASSERT_EQ(ParallelOptionParser::Instance().ParseOffloadOption(json, offload_parallel_option), SUCCESS);
  ASSERT_FALSE(offload_parallel_option.is_enabled);
  ASSERT_EQ(offload_parallel_option.offload, "NVME");
  ASSERT_FALSE(offload_parallel_option.offload_path.empty());
}

TEST_F(ParallelOptionParserTest, ParseEngineParallelOption_Expert_NoConfigPath) {
  EngineParallelOption engine_parallel_option;
  ASSERT_EQ(ParallelOptionParser::Instance().ParseEngineParallelOption(engine_parallel_option), SUCCESS);
}

TEST_F(ParallelOptionParserTest, ParseEngineParallelOption_Expert_EmptyConfigPath) {
  std::map<std::string, std::string> options = {{OPTION_EXEC_ENABLE_ENGINE_PARALLEL, "1"}};
  (void)GEThreadLocalContext().SetGlobalOption(options);
  EngineParallelOption engine_parallel_option;
  ASSERT_EQ(ParallelOptionParser::Instance().ParseEngineParallelOption(engine_parallel_option), SUCCESS);
}

TEST_F(ParallelOptionParserTest, ParseOption_ExpertPipelineWithTp_OptionIsInvalid) {
  ParallelOptionParser::Instance().graph_parallel_option_.auto_deploy = false;
  ParallelOptionParser::Instance().graph_parallel_option_.pipeline_parallel_option.is_enabled = true;
  ParallelOptionParser::Instance().graph_parallel_option_.pipeline_parallel_option.is_auto = false;
  ParallelOptionParser::Instance().graph_parallel_option_.tensor_parallel_option.is_enabled = true;
  EXPECT_EQ(ParallelOptionParser::Instance().IsOptionValid(), FAILED);
}

TEST_F(ParallelOptionParserTest, ParseOption_ParseTensorShardingOptionException) {
  const auto &option_json = R"(
    {
      "gradient_sharding":"error"
    }
  )";
  nlohmann::json json;
  std::stringstream ss;
  ss << option_json;
  ss >> json;
  TensorShardingOption tensor_sharding_option;
  EXPECT_EQ(ParallelOptionParser::Instance().ParseTensorShardingOption(json, tensor_sharding_option), PARAM_INVALID);
}

TEST_F(ParallelOptionParserTest, ParseEngineParallelOption_IsAuto) {
  std::map<std::string, std::string> options_map;
  options_map.emplace(std::string(OPTION_EXEC_ENABLE_ENGINE_PARALLEL), "1");
  GetThreadLocalContext().SetGlobalOption(options_map);
  EngineParallelOption engine_parallel_option;
  ASSERT_EQ(ParallelOptionParser::Instance().ParseEngineParallelOption(engine_parallel_option), SUCCESS);
  EXPECT_TRUE(engine_parallel_option.is_enabled);
  EXPECT_TRUE(engine_parallel_option.is_auto);
}

TEST_F(ParallelOptionParserTest, ParseEngineParallelOption_IsExpert) {
  std::map<std::string, std::string> options_map;
  options_map.emplace(std::string(OPTION_EXEC_ENABLE_ENGINE_PARALLEL), "1");
  options_map.emplace(std::string(OPTION_EXEC_ENGINE_PARALLEL_CONFIG_PATH), "some path");
  GetThreadLocalContext().SetGlobalOption(options_map);
  EngineParallelOption engine_parallel_option;
  ASSERT_EQ(ParallelOptionParser::Instance().ParseEngineParallelOption(engine_parallel_option), SUCCESS);
  EXPECT_TRUE(engine_parallel_option.is_enabled);
  EXPECT_FALSE(engine_parallel_option.is_auto);
  EXPECT_EQ(engine_parallel_option.config_path, "some path");
}
}  // namespace ge

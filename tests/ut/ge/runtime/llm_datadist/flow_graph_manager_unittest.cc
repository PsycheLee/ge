/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <vector>
#include <fstream>
#include <gtest/gtest.h>
#include "ge/ge_api_types.h"
#include "ge/ge_api.h"
#include "macro_utils/dt_public_scope.h"
#include "common/flow_graph_manager.h"
#include "inc/external/llm_datadist/llm_engine_types.h"
#include "llm_datadist/llm_error_codes.h"

using namespace ::testing;
using namespace llm;

namespace ge {
class FlowGraphManagerTest : public ::testing::Test {
 protected:
  void SetUp() override {}

  void TearDown() override {}
};
TEST_F(FlowGraphManagerTest, TestLoadOmSuccess) {
  char_t om_path[4096]{};
  (void)realpath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path);
  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> model_type_to_buffer_datas;
  std::map<ge::AscendString, ge::AscendString> options;
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OM_CACHE_PATH, ge::AscendString(om_path)));
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path.c_str()));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES,
                                                          "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"));
  options.insert(
      pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "8192,8192;8192,8192"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "1;1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MAX_PROMPT_LEN, "4096"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_ROLE, kPrompt));
  FlowGraphManager flow_graph_manager(1);
  EXPECT_EQ(flow_graph_manager.PrepareFlowGraphInfo({model_type_to_buffer_datas}, {options}, options), ge::SUCCESS);
}

TEST_F(FlowGraphManagerTest, TestLoadOmOptionFailed) {
  char_t om_path[4096]{};
  (void)realpath("../tests/st/testcase/llm_datadist/om_path/llm_model_buff.om", om_path);
  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> model_type_to_buffer_datas;
  std::map<ge::AscendString, ge::AscendString> options;
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OM_CACHE_PATH, ge::AscendString(om_path)));
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path.c_str()));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES,
                                                          "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"));
  options.insert(
      pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "8192,8192;8192,8192"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "1;1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MAX_PROMPT_LEN, "-100"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_ROLE, kPrompt));
  FlowGraphManager flow_graph_manager(1);
  EXPECT_NE(flow_graph_manager.PrepareFlowGraphInfo({model_type_to_buffer_datas}, {options}, options), ge::SUCCESS);
}

TEST_F(FlowGraphManagerTest, TestLoadEnableBufCfgOmOptionFailed) {
  char_t om_path[4096]{};
  (void)realpath("../tests/st/testcase/llm/om_path/llm_model_buff.om", om_path);
  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> model_type_to_buffer_datas;
  std::map<ge::AscendString, ge::AscendString> options;
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OM_CACHE_PATH, ge::AscendString(om_path)));
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000}]}";
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path.c_str()));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_SHAPES,
                                                          "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"));
  options.insert(
      pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, "8192,8192;8192,8192"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, "1;1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_OUTPUT_NUM, "1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_ENABLE_BUF_CFG, "-1"));
  options.insert(pair<ge::AscendString, ge::AscendString>(llm::LLM_OPTION_ROLE, kPrompt));
  FlowGraphManager flow_graph_manager(1);
  EXPECT_NE(flow_graph_manager.PrepareFlowGraphInfo({model_type_to_buffer_datas}, {options}, options), ge::SUCCESS);
}

TEST_F(FlowGraphManagerTest, ModelContainsPostprocess_ParamCheckFailed) {
  // 构建选项参数
  std::string ref_shapes;
  std::string ref_dtype;
  const uint32_t kv_size = 2;
  for (uint32_t i = 0U; i < kv_size; i++) {
    if (i < kv_size - 1U) {
      ref_shapes.append("8192,8192;");
      ref_dtype.append("1;");
    } else {
      ref_shapes.append("8192,8192");
      ref_dtype.append("1");
    }
  }
  std::map<ge::AscendString, ge::AscendString> llm_options = {
      {llm::LLM_OPTION_OM_CACHE_PATH, "./"},
      {llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"},
      {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"},
      {llm::LLM_OPTION_OUTPUT_NUM, "2;1"},
      {llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, ref_shapes.c_str()},
      {llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, ref_dtype.c_str()},
      {llm::LLM_OPTION_INPUTS_BATCH_DIM_INDEX, "0;0;0;0"},
      {llm::LLM_OPTION_INPUT_WAIT_TIME, "1"},
  };

  llm::NnModelIoInfo nn_model_io_info1;
  ASSERT_EQ(nn_model_io_info1.ParserInferenceModelIoInfo(llm_options), LLM_PARAM_INVALID);  // 初始化inference相关

  llm_options[llm::LLM_OPTION_OUTPUT_NUM] = "2";

  llm::NnModelIoInfo nn_model_io_info;
  ASSERT_EQ(nn_model_io_info.ParserInferenceModelIoInfo(llm_options), SUCCESS);  // 初始化inference相关

  auto reset_func = [&nn_model_io_info]() {
    nn_model_io_info.postprocess_inputs_shape_.clear();
    nn_model_io_info.postprocess_inputs_dtypes_.clear();
    nn_model_io_info.postprocess_model_output_indices_.clear();
  };

  // 缺少必要option
  std::map<ge::AscendString, ge::AscendString> postprocess_options;
  EXPECT_EQ(nn_model_io_info.ParsePostProcessModelInputs(postprocess_options), LLM_PARAM_INVALID);
  reset_func();

  EXPECT_EQ(nn_model_io_info.ParsePostProcessModelOutputs(postprocess_options), LLM_PARAM_INVALID);
  reset_func();

  postprocess_options = {{llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_SHAPES, "2,8192;2,1"}};
  EXPECT_EQ(nn_model_io_info.ParsePostProcessModelInputs(postprocess_options), LLM_PARAM_INVALID);
  reset_func();

  postprocess_options = {{llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_DTYPES, "0;0"}};
  EXPECT_EQ(nn_model_io_info.ParsePostProcessModelInputs(postprocess_options), LLM_PARAM_INVALID);
  reset_func();

  // 个数不匹配
  postprocess_options = {
      {llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_SHAPES, "2,8192"},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_DTYPES, "0;0"},
  };
  EXPECT_EQ(nn_model_io_info.ParsePostProcessModelInputs(postprocess_options), LLM_PARAM_INVALID);
  reset_func();

  // postprocess的输入个数比inference输出个数少
  postprocess_options = {
      {llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_SHAPES, "2,8192"},
      {llm::LLM_OPTION_POSTPROCESS_MODEL_INPUTS_DTYPES, "0"},
  };
  EXPECT_EQ(nn_model_io_info.ParsePostProcessModelInputs(postprocess_options), LLM_PARAM_INVALID);
  reset_func();

  // 缺少必要option
  EXPECT_EQ(nn_model_io_info.ParsePostProcessModelOutputs({}), LLM_PARAM_INVALID);
  reset_func();

  // output num不是数字
  postprocess_options = {
      {llm::LLM_OPTION_POSTPROCESS_OUTPUT_NUM, "invalid"},
  };
  EXPECT_EQ(nn_model_io_info.ParsePostProcessModelOutputs(postprocess_options), LLM_PARAM_INVALID);
  reset_func();

  // 异常LLM_OPTION_POSTPROCESS_OUTPUT_MAPPING
  postprocess_options = {
      {llm::LLM_OPTION_POSTPROCESS_OUTPUT_NUM, "3"},
      {llm::LLM_OPTION_OUTPUT_MAPPING, "1;postprocess:2"},
  };
  EXPECT_EQ(nn_model_io_info.ParsePostProcessModelOutputs(postprocess_options), LLM_PARAM_INVALID);
  reset_func();

  // out of range
  postprocess_options = {
      {llm::LLM_OPTION_POSTPROCESS_OUTPUT_NUM, "3"},
      {llm::LLM_OPTION_OUTPUT_MAPPING, "postprocess:1;postprocess:2;postprocess:3"},
  };
  EXPECT_EQ(nn_model_io_info.ParsePostProcessModelOutputs(postprocess_options), LLM_PARAM_INVALID);

  // duplicated
  postprocess_options = {
      {llm::LLM_OPTION_POSTPROCESS_OUTPUT_NUM, "3"},
      {llm::LLM_OPTION_OUTPUT_MAPPING, "postprocess:1;postprocess:1"},
  };
  EXPECT_EQ(nn_model_io_info.ParsePostProcessModelOutputs(postprocess_options), LLM_PARAM_INVALID);
}

TEST_F(FlowGraphManagerTest, CreateModelPpCompileConfigFailed) {
  const std::string &compile_config_file = "/abc/1/1.json";
  auto ret = ProcessPointCompileConfig::CreateModelPpCompileConfig(compile_config_file, 1, 1);
  EXPECT_EQ(ret, LLM_PARAM_INVALID);
}

TEST_F(FlowGraphManagerTest, DeployInfoCreateHcomClusterDescFailed) {
  llm::DeployInfo deploy_info;
  const uint64_t cluster_id = 0;
  std::map<ge::AscendString, ge::AscendString> options;
  std::string hcom_cluster_config0 =
      R"({"comm_group":[{"group_name": "tp_group_0", "group_rank_list" : ""}, {"group_name": "tp_group_1", "group_rank_list" : "[2, 3]"}], "rank_table": "rank_table"})";
  options[LLM_OPTION_HCOM_CLUSTER_CONFIG] = hcom_cluster_config0.c_str();
  EXPECT_EQ(deploy_info.CreateHcomClusterDesc(options, cluster_id), ge::LLM_PARAM_INVALID);
  std::string hcom_cluster_config1 =
      R"({"comm_group":[{"group_name": "tp_group_0", "group_rank_list" : "["}, {"group_name": "tp_group_1", "group_rank_list" : "[2, 3]"}], "rank_table": "rank_table"})";
  options[LLM_OPTION_HCOM_CLUSTER_CONFIG] = hcom_cluster_config1.c_str();
  EXPECT_EQ(deploy_info.CreateHcomClusterDesc(options, cluster_id), ge::LLM_PARAM_INVALID);
  std::string hcom_cluster_config2 =
      R"({"comm_group":[{"group_name": "tp_group_0", "group_rank_list" : "[a, 3]"}, {"group_name": "tp_group_1", "group_rank_list" : "[2, 3]"}], "rank_table": "rank_table"})";
  options[LLM_OPTION_HCOM_CLUSTER_CONFIG] = hcom_cluster_config2.c_str();
  EXPECT_EQ(deploy_info.CreateHcomClusterDesc(options, cluster_id), ge::LLM_PARAM_INVALID);
  std::string hcom_cluster_config3 =
      R"({"comm_group":[{"group_name": "tp_group_0", "group_rank_list" : "[9999999999999999999999999999999999999999999999999999999999999, 3]"}, {"group_name": "tp_group_1", "group_rank_list" : "[2, 3]"}], "rank_table": "rank_table"})";
  options[LLM_OPTION_HCOM_CLUSTER_CONFIG] = hcom_cluster_config3.c_str();
  EXPECT_EQ(deploy_info.CreateHcomClusterDesc(options, cluster_id), ge::LLM_PARAM_INVALID);
}
}  // namespace ge

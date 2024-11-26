/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <memory>
#include <vector>
#include <cstdlib>
#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include "llm_datadist.h"
#include "common/llm_ge_api.h"
#include "cache_engine_stubs.h"
#include "graph/ge_local_context.h"
#include "compiler/inc/kernel_factory.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/operator_factory_impl.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_adapter.h"
#include "pne/flow_model.h"

#include "slog/toolchain/slog.h"
#include "depends/mmpa/src/mmpa_stub.h"
#include "llm_engine_test_helper.h"

using namespace std;
using namespace ::testing;
using ::testing::Invoke;
using ::testing::Mock;
namespace ge {
namespace {
class GeApiStub : public ge::DefaultGeApiStub {
 public:
  ge::Status FeedDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indices,
                               const std::vector<ge::Tensor> &inputs, const ge::DataFlowInfo &info,
                               int32_t timeout) override {
    auto index = indices[0];
    if (index == 3U) {  // allocate
      cache_get_tensors_.clear();
      ge::TensorDesc output_desc(ge::Shape({2L}), ge::FORMAT_ND, ge::DT_UINT32);
      ge::Tensor output_tensor(output_desc);
      std::vector<uint8_t> output_data(8);
      reinterpret_cast<int32_t *>(output_data.data())[0] = ge::SUCCESS;
      reinterpret_cast<int32_t *>(output_data.data())[1] = 1;
      output_tensor.SetData(output_data);
      cache_get_tensors_.emplace_back(output_tensor);
      cache_get_tensors_.insert(cache_get_tensors_.cbegin(), output_tensor);
      return ge::SUCCESS;
    }
    std::vector<ge::Tensor> outputs;
    if (index == 1U || index == 2U || index == 4U || index == 5U || index == 8U) {
      ge::Tensor output_tensor;
      int32_t input_tensor_data = 0;
      ge::TensorDesc desc(ge::Shape(std::vector<int64_t>{1}), ge::FORMAT_ND, ge::DT_INT32);
      output_tensor.SetTensorDesc(desc);
      output_tensor.SetData(reinterpret_cast<uint8_t *>(&input_tensor_data), sizeof(int32_t));
      outputs.push_back(output_tensor);
    } else if (index == 0U) {  // allocate
      ge::Tensor output_tensor;
      ge::TensorDesc desc(ge::Shape(std::vector<int64_t>{9}), ge::FORMAT_ND, ge::DT_INT64);
      output_tensor.SetTensorDesc(desc);
      std::vector<uint8_t> tensor_data(81 * sizeof(int64_t));
      output_tensor.SetData(std::move(tensor_data));
      outputs.push_back(output_tensor);
    } else {
      GELOGE(ge::FAILED, "invalid indices: %s", ToString(indices).c_str());
      return ge::FAILED;
    }

    index_to_output_tensors_[index] = std::move(outputs);
    return ge::SUCCESS;
  }

  ge::Status FetchDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                std::vector<ge::Tensor> &outputs, ge::DataFlowInfo &info, int32_t timeout) override {
    auto index = indexes[0];
    if (index == 3) {
      outputs = {cache_get_tensors_.back()};
      cache_get_tensors_.pop_back();
      return ge::SUCCESS;
    }
    outputs = std::move(index_to_output_tensors_[index]);
    return ge::SUCCESS;
  }

  std::unique_ptr<GeApi> NewSession(const map<ge::AscendString, ge::AscendString> &options) override {
    return ge::MakeUnique<GeApiStub>();
  }

  std::map<uint32_t, std::vector<ge::Tensor>> index_to_output_tensors_;
  std::vector<ge::Tensor> cache_get_tensors_;
};
class GeApiStub1 : public ge::DefaultGeApiStub {
 public:
  std::unique_ptr<GeApi> NewSession(const map<ge::AscendString, ge::AscendString> &options) override {
    return MakeUnique<llm::CacheEngineGeApi>();
  }
};
}  // namespace
class LLMDataDistV2STest : public ::testing::Test {
 protected:
  // 在测试类中设置一些准备工作，如果需要的话
  void SetUp() override {
    llm::GeApi::instance_ = MakeUnique<GeApiStub>();
    ASSERT_TRUE(llm::GeApi::instance_ != nullptr);
    backup_operator_creators_v2_ = OperatorFactoryImpl::operator_creators_v2_;
    RegisterOpCreatorV2("FlowNode", {"x"}, {"y"}, {});
    RegisterOpCreatorV2("Data", {"x"}, {"y"}, {});
  }
  // 在测试类中进行清理工作，如果需要的话
  void TearDown() override {
    OperatorFactoryImpl::operator_creators_v2_ = std::move(backup_operator_creators_v2_);
  }

  static void RegisterOpCreatorV2(const std::string &op_type, const std::vector<std::string> &input_names,
                                  const std::vector<std::string> &output_names,
                                  const std::vector<std::string> &tag_names) {
    OpCreatorV2 op_creator_v2 = [op_type, input_names, output_names,
                                 tag_names](const ge::AscendString &name) -> Operator {
      auto op_desc = std::make_shared<OpDesc>(name.GetString(), op_type);
      for (const auto &tensor_name : input_names) {
        op_desc->AppendIrInput(tensor_name, {});
      }
      for (const auto &tensor_name : output_names) {
        op_desc->AppendIrOutput(tensor_name, {});
      }
      for (const auto &tag_name : tag_names) {
        op_desc->AppendIrAttrName(tag_name);
      }
      op_desc->SetOpEngineName(PNE_ID_NPU);
      return OpDescUtils::CreateOperatorFromOpDesc(op_desc);
    };
    OperatorFactoryImpl::RegisterOperatorCreator(op_type, op_creator_v2);
  }

  static std::map<ge::AscendString, ge::AscendString> GetOptions(const std::string &role,
                                                                 const std::string &deploy_cluster_info) {
    char_t numa_config_path[4096];
    if (role == "Prompt") {
      (void)mmRealPath("../tests/st/testcase/llm_datadist/json_file/numa_config_prompt.json", numa_config_path, 4096);
    } else {
      (void)mmRealPath("../tests/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path, 4096);
    }
    GELOGI("numa_config_path:%s", numa_config_path);
    std::map<ge::AscendString, ge::AscendString> options = {
        {"ge.socVersion", "Ascend910B1"},
        {"ge.graphRunMode", "0"},
        {llm::LLM_OPTION_RUN_MODE, "CacheEngine"},
        {llm::LLM_OPTION_ROLE, role.c_str()},
        {llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_info.c_str()},
        {"RESOURCE_CONFIG_PATH", numa_config_path},
    };
    return options;
  }

  static std::shared_ptr<std::map<std::string, OpCreatorV2>> backup_operator_creators_v2_;
};

std::shared_ptr<std::map<std::string, OpCreatorV2>> LLMDataDistV2STest::backup_operator_creators_v2_;

TEST_F(LLMDataDistV2STest, Prompt) {
  uint64_t prompt_cluster_id = 0U;
  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMDataDist 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\", "
      "\"0:0:1:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000},{\"ip\":176163329,\"port\":6000}]}";
  auto llm_options = GetOptions("Prompt", deploy_cluster_path);
  // for dynamic shape test

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMDataDist llm_engine(prompt_cluster_id);
  EXPECT_EQ(llm_engine.LLMDataDistInitialize(llm_options), ge::SUCCESS);

  std::vector<ge::Status> rets;
  std::vector<llm::ClusterInfo> clusters;
  llm::ClusterInfo cluster_info;
  llm::IpInfo ip_info;
  cluster_info.local_ip_infos = {ip_info, ip_info};
  cluster_info.remote_ip_infos = {ip_info, ip_info};
  clusters.emplace_back(cluster_info);

  llm::CacheDesc kv_desc{};
  kv_desc.num_tensors = 80;
  kv_desc.data_type = ge::DT_FLOAT16;
  kv_desc.shape = {1, 256};
  llm::Cache cached_tensors;
  std::vector<llm::CacheKey> cache_keys;
  cache_keys.emplace_back(llm::CacheKey{0, 1, 0});
  EXPECT_EQ(llm_engine.AllocateCache(kv_desc, cached_tensors, cache_keys), ge::SUCCESS);
  EXPECT_EQ(llm_engine.DeallocateCache(cached_tensors.cache_id), ge::SUCCESS);
  EXPECT_EQ(llm_engine.UnlinkClusters(clusters, rets), ge::SUCCESS);
}

TEST_F(LLMDataDistV2STest, Decoder) {
  setenv("HCCL_RDMA_TC", "236", 1);
  setenv("HCCL_RDMA_SL", "5", 1);
  uint64_t prompt_cluster_id = 0U;
  std::string model_name = "model_" + std::to_string(0);
  // 测试 LLMDataDist 类的初始化
  std::vector<int64_t> dim{8192, 8192};
  std::string deploy_cluster_path =
      "{\"cluster_id\":0,\"logic_device_id\":[\"0:0:0:0\", "
      "\"0:0:1:0\"],\"listen_ip_info\":[{\"ip\":176163329,\"port\":6000},{\"ip\":176163329,\"port\":6000}]}";
  auto llm_options = GetOptions("Decoder", deploy_cluster_path);
  llm_options["llm.BufPoolCfg"] = "{\"buf_cfg\":[{\"total_size\":2097152,\"blk_size\":256,\"max_buf_size\":8192}]}";
  // for dynamic shape test

  char_t flow_func_workspace[4096];
  (void)realpath("../runtime/llm_datadist/flow_func/", flow_func_workspace);
  setenv("LLM_ENGINE_WORKSPACE", flow_func_workspace, 1);
  llm::LLMDataDist llm_engine(prompt_cluster_id);
  EXPECT_EQ(llm_engine.LLMDataDistInitialize(llm_options), ge::SUCCESS);

  std::vector<ge::Status> rets;
  std::vector<llm::ClusterInfo> clusters;
  llm::ClusterInfo cluster_info;
  llm::IpInfo ip_info;
  cluster_info.local_ip_infos = {ip_info, ip_info};
  cluster_info.remote_ip_infos = {ip_info, ip_info};
  clusters.emplace_back(cluster_info);
  EXPECT_EQ(llm_engine.LinkClusters(clusters, rets), ge::SUCCESS);

  llm::CacheDesc tmp_kv_desc{};
  tmp_kv_desc.num_tensors = 80;
  tmp_kv_desc.data_type = ge::DT_FLOAT16;
  tmp_kv_desc.shape = {1, 256};
  llm::Cache tmp_cached_tensors;
  llm::CacheKey cache_key{prompt_cluster_id, 1, 0};

  llm::CacheDesc kv_desc{};
  kv_desc.num_tensors = 80;
  kv_desc.data_type = ge::DT_FLOAT16;
  kv_desc.shape = {4, 256};
  llm::Cache cached_tensors;

  EXPECT_EQ(llm_engine.AllocateCache(tmp_kv_desc, tmp_cached_tensors, {}), ge::SUCCESS);
  EXPECT_EQ(llm_engine.AllocateCache(kv_desc, cached_tensors, {}), ge::SUCCESS);
  llm::PullCacheParam pull_cache_param{};
  pull_cache_param.prompt_blocks = {0LU, 1LU};
  pull_cache_param.decoder_blocks = {2LU, 3LU};
  EXPECT_EQ(llm_engine.PullCache(tmp_cached_tensors.cache_id, cache_key, pull_cache_param), ge::SUCCESS);

  // test pull by cache id
  llm::CacheKey cache_key_by_id{};
  cache_key_by_id.prompt_cluster_id = 0;
  cache_key_by_id.prompt_cache_id = cached_tensors.cache_id;
  cache_key_by_id.prompt_batch_index = 0;
  EXPECT_EQ(llm_engine.PullCache(cached_tensors.cache_id, cache_key_by_id, {}), ge::SUCCESS);

  llm::CopyCacheParam copy_cache_param{};
  copy_cache_param.src_cache_id = tmp_cached_tensors.cache_id;
  copy_cache_param.dst_cache_id = cached_tensors.cache_id;
  copy_cache_param.dst_batch_index = 1;
  copy_cache_param.copy_block_infos = {{0, 2}, {1, 3}};
  EXPECT_EQ(llm_engine.CopyCache(copy_cache_param), ge::SUCCESS);
  std::vector<ge::Tensor> output_tensors;
  EXPECT_EQ(llm_engine.GetCacheTensors(cached_tensors.cache_id, output_tensors, 0), ge::SUCCESS);
  EXPECT_EQ(output_tensors.size(), 2U);
  EXPECT_EQ(llm_engine.DeallocateCache(tmp_cached_tensors.cache_id), ge::SUCCESS);
  EXPECT_EQ(llm_engine.DeallocateCache(cached_tensors.cache_id), ge::SUCCESS);
  EXPECT_EQ(llm_engine.UnlinkClusters(clusters, rets), ge::SUCCESS);
  unsetenv("HCCL_RDMA_TC");
  unsetenv("HCCL_RDMA_SL");
}

TEST_F(LLMDataDistV2STest, RunModel) {
  auto bs = 2;
  auto seq_len = 256;
  std::vector<std::vector<int64_t>> input_shapes{
      {bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  std::vector<DataType> input_dtypes{DT_INT32, DT_INT32, DT_FLOAT, DT_INT32, DT_BOOL, DT_INT32};

  LlmEngineOptionBuilder builder;
  auto options = builder.InputShapes(input_shapes)
                     .InputDataTypes(input_dtypes)
                     .InputBatchDimIndices({0, 1, 0, 0, -1, 0})
                     .BatchMode("manual")
                     .Role(llm::RoleType::PROMPT)
                     .Build();
  options[llm::LLM_OPTION_RUN_MODE] = "CacheEngine";
  llm::LLMDataDist llm_engine(1);

  uint64_t model_id = 0;
  llm_engine.AddLLMModel(builder.GetModelTypeToModelBufferDatas().at(llm::LLM_MODEL_TYPE_INFERENCE), options, model_id);
  EXPECT_EQ(model_id, 0U);
  ASSERT_EQ(llm_engine.LLMDataDistInitialize(options), SUCCESS);
  llm_engine.AddLLMModel(builder.GetModelTypeToModelBufferDatas().at(llm::LLM_MODEL_TYPE_INFERENCE), options, model_id);
  EXPECT_EQ(model_id, 1U);

  llm::CacheDesc kv_desc{};
  kv_desc.num_tensors = 80;
  kv_desc.data_type = ge::DT_FLOAT16;
  kv_desc.shape = {2, 128};
  llm::Cache cache;
  EXPECT_EQ(llm_engine.AllocateCache(kv_desc, cache), SUCCESS);

  auto inputs = LlmEngineRequestBuilder::BuildInputTensors(input_shapes, input_dtypes);
  auto llm_reqs = LlmEngineRequestBuilder::BuildLlmReqs({1, 2}, {100, 200});
  std::map<int32_t, std::vector<ge::Tensor>> device_id_to_inputs;
  device_id_to_inputs[0] = inputs;
  device_id_to_inputs[1] = inputs;
  std::vector<ge::Tensor> outputs;
  EXPECT_EQ(llm_engine.RunModelDistribute(device_id_to_inputs, outputs), ge::SUCCESS);
}

TEST_F(LLMDataDistV2STest, SafeFinalize) {
  auto api_stub = new ge::DefaultGeApiStub();
  llm::GeApi::instance_.reset(api_stub);

  ge::LlmEngineOptionBuilder builder;
  auto options = builder.Role(llm::RoleType::DECODER).NumStages(1).Build();
  llm::LLMDataDist llm_engine(0);
  EXPECT_EQ(llm_engine.LLMDataDistInitialize(options), ge::SUCCESS);
  // Finalize by LLM
  llm_engine.LLMDataDistFinalize();
  EXPECT_EQ(llm_engine.LLMDataDistInitialize(options), ge::SUCCESS);

  // mock 存在其他组件的session
  auto sess = llm::GeApi::GetInstance().NewSession({});
  // 不调用GEFinalize
  llm_engine.LLMDataDistFinalize();
  // 其他组件释放session
  sess.reset();
  // 当前session数为0, 不调用GEFinalize
  llm::GeApi::GetInstance().SafeFinalize();
}

TEST_F(LLMDataDistV2STest, SwitchRoleFailed_OptionNotEnabled) {
  ge::LlmEngineOptionBuilder builder;
  auto options = builder.Role(llm::RoleType::DECODER).NumStages(1).Build();
  llm::LLMDataDist llm_engine(0);
  options[llm::LLM_OPTION_ROLE] = "Mix";
  EXPECT_EQ(llm_engine.LLMDataDistInitialize(options), ge::SUCCESS);
  EXPECT_NE(llm_engine.SwitchRole("Decoder", {}), ge::SUCCESS);
}

TEST_F(LLMDataDistV2STest, SwitchRoleFailed_LackRequiredOption) {
  ge::LlmEngineOptionBuilder builder;
  auto options = builder.Role(llm::RoleType::DECODER).NumStages(1).Build();
  llm::LLMDataDist llm_engine(0);
  options[llm::LLM_OPTION_ROLE] = "Mix";
  options[llm::LLM_OPTION_ENABLE_SWITCH_ROLE] = "1";
  EXPECT_EQ(llm_engine.LLMDataDistInitialize(options), ge::SUCCESS);
  EXPECT_NE(llm_engine.SwitchRole("Prompt", {}), ge::SUCCESS);
}

TEST_F(LLMDataDistV2STest, SwitchRoleSuccess) {
  ge::LlmEngineOptionBuilder builder;
  auto options = builder.Role(llm::RoleType::DECODER).NumStages(1).Build();
  llm::LLMDataDist llm_engine(0);
  options[llm::LLM_OPTION_ROLE] = "Mix";
  options[llm::LLM_OPTION_ENABLE_SWITCH_ROLE] = "1";
  EXPECT_EQ(llm_engine.LLMDataDistInitialize(options), ge::SUCCESS);
  EXPECT_EQ(llm_engine.SwitchRole("Decoder", {}), ge::SUCCESS);
  std::map<std::string, std::string> switch_options;
  switch_options["llm.ListenIp"] = "0";
  switch_options["llm.ListenPort"] = "0";
  EXPECT_EQ(llm_engine.SwitchRole("Prompt", switch_options), ge::SUCCESS);
  EXPECT_EQ(llm_engine.SwitchRole("Mix", {}), ge::SUCCESS);
  EXPECT_EQ(llm_engine.SwitchRole("Prompt", switch_options), ge::SUCCESS);
  EXPECT_EQ(llm_engine.SwitchRole("Decoder", {}), ge::SUCCESS);
}

TEST_F(LLMDataDistV2STest, Init_WithDeviceIdAndRankId) {
  ge::LlmEngineOptionBuilder builder;
  llm::LLMDataDist llm_engine(0);
  std::map<AscendString, AscendString> options {
      {OPTION_EXEC_DEVICE_ID, "1"},
      {OPTION_EXEC_RANK_ID, "1"},
      {llm::LLM_OPTION_ROLE, "Decoder"},
      {llm::LLM_OPTION_CLUSTER_INFO, R"({"cluster_id": 0, "logic_device_id": ["0:0:0:0"]})"},
  };
  EXPECT_EQ(llm_engine.LLMDataDistInitialize(options), ge::SUCCESS);
}

TEST_F(LLMDataDistV2STest, Init_WithDeviceId) {
  ge::LlmEngineOptionBuilder builder;
  llm::LLMDataDist llm_engine(0);
  std::map<AscendString, AscendString> options {
      {OPTION_EXEC_DEVICE_ID, "1"},
      {llm::LLM_OPTION_ROLE, "Decoder"},
      {llm::LLM_OPTION_CLUSTER_INFO, R"({"cluster_id": 0, "logic_device_id": ["0:0:0:0"]})"},
  };
  EXPECT_EQ(llm_engine.LLMDataDistInitialize(options), ge::SUCCESS);
}

TEST_F(LLMDataDistV2STest, SwapBlocks) {
  llm::GeApi::instance_.reset(new GeApiStub1());
  ge::LlmEngineOptionBuilder builder;
  auto options = builder.Role(llm::RoleType::PROMPT).NumStages(1).Build();

  options.emplace(ge::OPTION_EXEC_RANK_ID, "1");
  llm::LLMDataDist llm_engine(0);
  EXPECT_EQ(llm_engine.LLMDataDistInitialize(options), ge::SUCCESS);

  llm::CacheDesc kv_desc{};
  kv_desc.num_tensors = 80;
  kv_desc.data_type = ge::DT_FLOAT16;
  kv_desc.shape = {10, 128};

  llm::CacheKey cache_key{};
  cache_key.prompt_cluster_id = 0;
  cache_key.req_id = 1;
  cache_key.model_id = 0;

  llm::Cache cached_tensors;
  EXPECT_EQ(llm_engine.AllocateCache(kv_desc, cached_tensors, {cache_key}), ge::SUCCESS);
  EXPECT_EQ(cached_tensors.cache_id, 1);
  EXPECT_EQ(cached_tensors.per_device_tensor_addrs.size(), 1U);

  llm::Cache cached_tensors_2;
  EXPECT_EQ(llm_engine.AllocateCache(kv_desc, cached_tensors_2), ge::SUCCESS);
  EXPECT_EQ(cached_tensors_2.cache_id, 2);

  std::vector<std::pair<int64_t, int64_t>> block_mapping{{3, 4}, {0, 0}, {1, 1}, {2, 2}, {5, 6}, {6, 7}, {9, 9}};
  // swap in
  EXPECT_EQ(llm_engine.SwapBlocks(cached_tensors, cached_tensors_2, 128, 0, block_mapping), ge::SUCCESS);
  // swap out
  EXPECT_EQ(llm_engine.SwapBlocks(cached_tensors_2, cached_tensors, 128, 1, block_mapping), ge::SUCCESS);

  // test deallocate success
  EXPECT_EQ(llm_engine.DeallocateCache(cached_tensors.cache_id), ge::SUCCESS);
  EXPECT_EQ(llm_engine.DeallocateCache(cached_tensors_2.cache_id), ge::SUCCESS);
  llm::GeApi::instance_.reset(new GeApiStub());
}

TEST_F(LLMDataDistV2STest, Init_Failed) {
  ge::LlmEngineOptionBuilder builder;
  llm::LLMDataDist llm_engine(0);
  std::map<AscendString, AscendString> options {
      {OPTION_EXEC_DEVICE_ID, "1"},
      {OPTION_EXEC_RANK_ID, "1"},
      {llm::LLM_OPTION_ROLE, "Decoder"},
  };
  EXPECT_EQ(llm_engine.LLMDataDistInitialize(options), ge::LLM_PARAM_INVALID);
}

}  // namespace ge

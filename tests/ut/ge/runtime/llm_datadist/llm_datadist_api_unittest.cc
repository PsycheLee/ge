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

#include "llm_engine_test_helper.h"
#include "llm_datadist/llm_datadist.h"
#include "common/llm_ge_api.h"
#include "cache_engine_stubs.h"
#include "graph/ge_local_context.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/operator_factory_impl.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_adapter.h"
#include "slog/toolchain/slog.h"
#include "depends/mmpa/src/mmpa_stub.h"

using namespace std;
using namespace ge;
using namespace ::testing;
using ::testing::Invoke;
using ::testing::Mock;
namespace llm_datadist {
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
      GELOGE(ge::FAILED, "invalid indices: %s", ge::ToString(indices).c_str());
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
    return ge::MakeUnique<llm::CacheEngineGeApi>();
  }
};
}  // namespace
class LlmDataDistUTest : public ::testing::Test {
 protected:
  // 在测试类中设置一些准备工作，如果需要的话
  void SetUp() override {
    llm::GeApi::instance_ = ge::MakeUnique<GeApiStub>();
    ASSERT_TRUE(llm::GeApi::instance_ != nullptr);
    backup_operator_creators_v2_ = ge::OperatorFactoryImpl::operator_creators_v2_;
    RegisterOpCreatorV2("FlowNode", {"x"}, {"y"}, {});
    RegisterOpCreatorV2("Data", {"x"}, {"y"}, {});
  }
  // 在测试类中进行清理工作，如果需要的话
  void TearDown() override {
    ge::OperatorFactoryImpl::operator_creators_v2_ = std::move(backup_operator_creators_v2_);
  }

  static void RegisterOpCreatorV2(const std::string &op_type, const std::vector<std::string> &input_names,
                                  const std::vector<std::string> &output_names,
                                  const std::vector<std::string> &tag_names) {
    ge::OpCreatorV2 op_creator_v2 = [op_type, input_names, output_names,
        tag_names](const ge::AscendString &name) -> ge::Operator {
      auto op_desc = std::make_shared<ge::OpDesc>(name.GetString(), op_type);
      for (const auto &tensor_name : input_names) {
        op_desc->AppendIrInput(tensor_name, {});
      }
      for (const auto &tensor_name : output_names) {
        op_desc->AppendIrOutput(tensor_name, {});
      }
      for (const auto &tag_name : tag_names) {
        op_desc->AppendIrAttrName(tag_name);
      }
      op_desc->SetOpEngineName(ge::PNE_ID_NPU);
      return ge::OpDescUtils::CreateOperatorFromOpDesc(op_desc);
    };
    ge::OperatorFactoryImpl::RegisterOperatorCreator(op_type, op_creator_v2);
  }

  static std::map<ge::AscendString, ge::AscendString> GetOptions(const std::string &role,
                                                                 const std::string &deploy_cluster_info) {
    char_t numa_config_path[4096];
    if (role == "Prompt") {
      (void) mmRealPath("../tests/st/testcase/llm_datadist/json_file/numa_config_prompt.json", numa_config_path, 4096);
    } else {
      (void) mmRealPath("../tests/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path, 4096);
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

  static std::shared_ptr<std::map<std::string, ge::OpCreatorV2>> backup_operator_creators_v2_;
};

std::shared_ptr<std::map<std::string, ge::OpCreatorV2>> LlmDataDistUTest::backup_operator_creators_v2_;

TEST_F(LlmDataDistUTest, InitializeSuccess) {
  LlmDataDist llm_datadist(0, LlmRole::kMix);
  std::map<AscendString, AscendString> options;
  options[llm_datadist::OPTION_DEVICE_ID] = "1";
  EXPECT_EQ(llm_datadist.Initialize(options), SUCCESS);
  llm_datadist.Finalize();

  options[OPTION_BUF_POOL_CFG] = R"({
"buf_cfg":[{"total_size":2097152,"blk_size":256,"max_buf_size":8192}],
"buf_pool_size": 1024
})";
  EXPECT_EQ(llm_datadist.Initialize(options), SUCCESS);
  llm_datadist.Finalize();

  options[OPTION_BUF_POOL_CFG] = R"({
"buf_pool_size": 1024
})";
  EXPECT_EQ(llm_datadist.Initialize(options), SUCCESS);
  llm_datadist.Finalize();

  options[OPTION_BUF_POOL_CFG] = R"({
"buf_cfg":[{"total_size":2097152,"blk_size":256,"max_buf_size":8192}]
})";
  EXPECT_EQ(llm_datadist.Initialize(options), SUCCESS);
  llm_datadist.Finalize();
}

TEST_F(LlmDataDistUTest, InitializeFailed_ErrorDeviceId) {
  LlmDataDist llm_datadist(0, LlmRole::kMix);
  std::map<AscendString, AscendString> options;
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);

  options[llm_datadist::OPTION_DEVICE_ID] = "";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);

  options[llm_datadist::OPTION_DEVICE_ID] = "a";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);

  options[llm_datadist::OPTION_DEVICE_ID] = "-1";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);

  options[llm_datadist::OPTION_DEVICE_ID] = std::to_string(UINT32_MAX).c_str();
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);
}

TEST_F(LlmDataDistUTest, InitializeFailed_ErrorBufCfg) {
  LlmDataDist llm_datadist(0, LlmRole::kMix);
  std::map<AscendString, AscendString> options;
  options[llm_datadist::OPTION_DEVICE_ID] = "1";
  options[OPTION_BUF_POOL_CFG] = "";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);
  options[OPTION_BUF_POOL_CFG] = R"({})";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);
  options[OPTION_BUF_POOL_CFG] = R"({invalid json})";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);
  options[OPTION_BUF_POOL_CFG] = R"({
"buf_pool_size": 111111111111111111111111111111111111
})";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);
  options[OPTION_BUF_POOL_CFG] = R"({
"buf_pool_size": -1
})";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);
  options[OPTION_BUF_POOL_CFG] = R"({
"buf_pool_size": 0
})";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);
  options[OPTION_BUF_POOL_CFG] = R"({
"buf_pool_size": ""
})";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);
  options[OPTION_BUF_POOL_CFG] = R"({
"buf_pool_size": "1"
})";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);
}

TEST_F(LlmDataDistUTest, InitializeFailed_ErrorListenIpInfo) {
  LlmDataDist llm_datadist(0, LlmRole::kPrompt);
  std::map<AscendString, AscendString> options;
  options[llm_datadist::OPTION_DEVICE_ID] = "1";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);
  options[llm_datadist::OPTION_LISTEN_IP_INFO] = "";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);
  options[llm_datadist::OPTION_LISTEN_IP_INFO] = "127.0.0.1";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);
  options[llm_datadist::OPTION_LISTEN_IP_INFO] = "127.0.1:26000";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);
  options[llm_datadist::OPTION_LISTEN_IP_INFO] = "256.0.0.1:26000";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);
  options[llm_datadist::OPTION_LISTEN_IP_INFO] = "a.a.a.a:26000";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);
  options[llm_datadist::OPTION_LISTEN_IP_INFO] = "127.0.0.1:-1";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);
  options[llm_datadist::OPTION_LISTEN_IP_INFO] = "127.0.0.1:";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);
  options[llm_datadist::OPTION_LISTEN_IP_INFO] = "127.0.0.1:a";
  EXPECT_EQ(llm_datadist.Initialize(options), LLM_PARAM_INVALID);
}

TEST_F(LlmDataDistUTest, Prompt) {
  uint64_t prompt_cluster_id = 0U;
  LlmDataDist llm_datadist(prompt_cluster_id, LlmRole::kPrompt);
  std::map<AscendString, AscendString> options;
  options[llm_datadist::OPTION_DEVICE_ID] = "1";
  options[llm_datadist::OPTION_LISTEN_IP_INFO] = "127.0.0.1:26000";
  options[OPTION_BUF_POOL_CFG] = R"({
"buf_cfg":[{"total_size":2097152,"blk_size":256,"max_buf_size":8192}],
"buf_pool_size": 1024
})";
  EXPECT_EQ(llm_datadist.Initialize(options), SUCCESS);

  std::vector<ge::Status> rets;
  std::vector<llm_datadist::ClusterInfo> clusters;
  llm_datadist::ClusterInfo cluster_info;
  llm_datadist::IpInfo ip_info;
  ip_info.ip = "127.0.0.1";
  cluster_info.local_ip_infos = {ip_info};
  cluster_info.remote_ip_infos = {ip_info};
  clusters.emplace_back(cluster_info);

  CacheDesc kv_desc{};
  kv_desc.num_tensors = 80;
  kv_desc.data_type = DT_FLOAT16;
  kv_desc.shape = {1, 256};
  Cache cached_tensors;
  std::vector<llm::CacheKey> cache_keys;
  cache_keys.emplace_back(llm::CacheKey{0, 1, 0});
  EXPECT_EQ(llm_datadist.AllocateCache(kv_desc, cached_tensors), ge::SUCCESS);
  EXPECT_EQ(llm_datadist.DeallocateCache(cached_tensors.cache_id), ge::SUCCESS);
  EXPECT_EQ(llm_datadist.UnlinkLlmClusters(clusters, rets), ge::SUCCESS);
  llm_datadist.Finalize();
}

TEST_F(LlmDataDistUTest, Decoder) {
  setenv("HCCL_RDMA_TC", "236", 1);
  setenv("HCCL_RDMA_SL", "5", 1);
  uint64_t prompt_cluster_id = 0U;
  LlmDataDist llm_datadist(prompt_cluster_id, LlmRole::kDecoder);
  std::map<AscendString, AscendString> options;
  options[llm_datadist::OPTION_DEVICE_ID] = "1";
  options["llm.BufPoolCfg"] = R"({
"buf_pool_size": 1024
})";
  EXPECT_EQ(llm_datadist.Initialize(options), SUCCESS);

  std::vector<ge::Status> rets;
  std::vector<ClusterInfo> clusters;
  ClusterInfo cluster_info;
  IpInfo ip_info;
  ip_info.ip = "127.0.0.1";
  cluster_info.local_ip_infos = {ip_info};
  cluster_info.remote_ip_infos = {ip_info};
  clusters.emplace_back(cluster_info);
  EXPECT_EQ(llm_datadist.LinkLlmClusters(clusters, rets), ge::SUCCESS);

  CacheDesc tmp_kv_desc{};
  tmp_kv_desc.num_tensors = 80;
  tmp_kv_desc.data_type = DT_FLOAT16;
  tmp_kv_desc.shape = {1, 256};
  Cache tmp_cached_tensors;
  CacheIndex cache_key{prompt_cluster_id, 1, 0};

  CacheDesc kv_desc{};
  kv_desc.num_tensors = 80;
  kv_desc.data_type = DT_FLOAT16;
  kv_desc.shape = {4, 256};
  Cache cached_tensors;

  EXPECT_EQ(llm_datadist.AllocateCache(tmp_kv_desc, tmp_cached_tensors), ge::SUCCESS);
  EXPECT_EQ(llm_datadist.AllocateCache(kv_desc, cached_tensors), ge::SUCCESS);
  llm::PullCacheParam pull_cache_param{};
  pull_cache_param.prompt_blocks = {0LU, 1LU};
  pull_cache_param.decoder_blocks = {2LU, 3LU};
  EXPECT_EQ(llm_datadist.PullKvBlocks(cache_key,
                                      tmp_cached_tensors,
                                      pull_cache_param.prompt_blocks,
                                      pull_cache_param.decoder_blocks), ge::SUCCESS);

  // test pull by cache id
  CacheIndex cache_key_by_id{};
  cache_key_by_id.cluster_id = 0;
  cache_key_by_id.cache_id = cached_tensors.cache_id;
  cache_key_by_id.batch_index = 0;
  EXPECT_EQ(llm_datadist.PullKvCache(cache_key_by_id, cached_tensors), ge::SUCCESS);
  EXPECT_EQ(llm_datadist.DeallocateCache(tmp_cached_tensors.cache_id), ge::SUCCESS);
  EXPECT_EQ(llm_datadist.DeallocateCache(cached_tensors.cache_id), ge::SUCCESS);
  EXPECT_EQ(llm_datadist.UnlinkLlmClusters(clusters, rets), ge::SUCCESS);
  unsetenv("HCCL_RDMA_TC");
  unsetenv("HCCL_RDMA_SL");
  llm_datadist.Finalize();
}

TEST_F(LlmDataDistUTest, CopyKvCaches) {
  uint64_t prompt_cluster_id = 0U;
  LlmDataDist llm_datadist(prompt_cluster_id, LlmRole::kDecoder);
  std::map<AscendString, AscendString> options;
  options[llm_datadist::OPTION_DEVICE_ID] = "1";
  options["llm.BufPoolCfg"] = R"({
"buf_pool_size": 1024
})";
  EXPECT_EQ(llm_datadist.Initialize(options), SUCCESS);

  CacheDesc kv_desc{};
  kv_desc.num_tensors = 80;
  kv_desc.data_type = DT_INT32;
  kv_desc.shape = {4, 16};
  Cache src_cache;
  src_cache.cache_desc = kv_desc;
  src_cache.cache_desc.placement = CachePlacement::kHost;
  Cache dst_cache;
  dst_cache.cache_desc = kv_desc;
  auto src_buffers = std::vector<std::vector<int32_t>>(80, std::vector<int32_t>(4 * 16));
  auto dst_buffers = std::vector<std::vector<int32_t>>(80, std::vector<int32_t>(4 * 16));
  for (uint32_t i = 0; i < src_cache.cache_desc.num_tensors; ++i) {
    src_cache.tensor_addrs.emplace_back(reinterpret_cast<uintptr_t>(src_buffers[i].data()));
    dst_cache.tensor_addrs.emplace_back(reinterpret_cast<uintptr_t>(dst_buffers[i].data()));
  }

  std::iota(src_buffers[0].begin(), src_buffers[0].end(), 0);
  EXPECT_EQ(llm_datadist.CopyKvCache(src_cache, dst_cache, 0, 1), ge::LLM_PARAM_INVALID);
  src_cache.cache_desc.placement = CachePlacement::kDevice;
  EXPECT_EQ(llm_datadist.CopyKvCache(src_cache, dst_cache, 0, 1), ge::SUCCESS);
  dst_cache.cache_desc.placement = CachePlacement::kHost;
  EXPECT_EQ(llm_datadist.CopyKvCache(src_cache, dst_cache, 2, 3), ge::SUCCESS);
  std::vector<int32_t> expected =
      {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
       0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
       32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47};
  EXPECT_EQ(dst_buffers[0], expected);
  llm_datadist.Finalize();
}

TEST_F(LlmDataDistUTest, CopyKvBlocks) {
  uint64_t prompt_cluster_id = 0U;
  LlmDataDist llm_datadist(prompt_cluster_id, LlmRole::kDecoder);
  std::map<AscendString, AscendString> options;
  options[llm_datadist::OPTION_DEVICE_ID] = "1";
  options["llm.BufPoolCfg"] = R"({
"buf_pool_size": 1024
})";
  EXPECT_EQ(llm_datadist.Initialize(options), SUCCESS);

  CacheDesc kv_desc{};
  kv_desc.num_tensors = 80;
  kv_desc.data_type = DT_INT32;
  kv_desc.shape = {4, 16};
  Cache src_cache;
  src_cache.cache_desc = kv_desc;
  Cache dst_cache;
  dst_cache.cache_desc = kv_desc;
  auto src_buffers = std::vector<std::vector<int32_t>>(80, std::vector<int32_t>(4 * 16));
  auto dst_buffers = std::vector<std::vector<int32_t>>(80, std::vector<int32_t>(4 * 16));
  for (uint32_t i = 0; i < src_cache.cache_desc.num_tensors; ++i) {
    src_cache.tensor_addrs.emplace_back(reinterpret_cast<uintptr_t>(src_buffers[i].data()));
    dst_cache.tensor_addrs.emplace_back(reinterpret_cast<uintptr_t>(dst_buffers[i].data()));
  }

  std::iota(src_buffers[0].begin(), src_buffers[0].end(), 0);
  EXPECT_EQ(llm_datadist.CopyKvBlocks(src_cache,
                                      dst_cache,
                                      {0, 2},
                                      {{1, 3}}), ge::SUCCESS);
  std::vector<int32_t> expected =
      {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
       0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
       32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47};
  EXPECT_EQ(dst_buffers[0], expected);

  src_cache.cache_desc.placement = CachePlacement::kHost;  // SwapIn
  std::iota(src_buffers[1].begin(), src_buffers[1].end(), 0);
  EXPECT_EQ(llm_datadist.CopyKvBlocks(src_cache,
                                      dst_cache,
                                      {0, 2},
                                      {{1, 3}}), ge::SUCCESS);
  EXPECT_EQ(dst_buffers[1], expected);

  src_cache.cache_desc.placement = CachePlacement::kDevice;  // SwapIn
  dst_cache.cache_desc.placement = CachePlacement::kDevice;  // SwapOut
  std::iota(src_buffers[2].begin(), src_buffers[2].end(), 0);
  EXPECT_EQ(llm_datadist.CopyKvBlocks(src_cache,
                                      dst_cache,
                                      {0, 2},
                                      {{1, 3}}), ge::SUCCESS);
  EXPECT_EQ(dst_buffers[2], expected);
  llm_datadist.Finalize();
}

TEST_F(LlmDataDistUTest, SwitchRoleFailed_OptionNotEnabled) {
  std::map<AscendString, AscendString> options;
  options[llm_datadist::OPTION_DEVICE_ID] = "1";
  LlmDataDist llm_datadist(0, LlmRole::kMix);
  EXPECT_EQ(llm_datadist.Initialize(options), ge::SUCCESS);
  EXPECT_NE(llm_datadist.SetRole(LlmRole::kDecoder, {}), ge::SUCCESS);
}

TEST_F(LlmDataDistUTest, SwitchRoleFailed_LackRequiredOption) {
  LlmDataDist llm_datadist(0, LlmRole::kMix);
  std::map<AscendString, AscendString> options;
  options[llm_datadist::OPTION_DEVICE_ID] = "1";
  options[llm_datadist::OPTION_ENABLE_SET_ROLE] = "1";
  EXPECT_EQ(llm_datadist.Initialize(options), ge::SUCCESS);
  EXPECT_NE(llm_datadist.SetRole(LlmRole::kPrompt, {}), ge::SUCCESS);
}

TEST_F(LlmDataDistUTest, SwitchRoleSuccess) {
  LlmDataDist llm_datadist(0, LlmRole::kMix);
  std::map<AscendString, AscendString> options;
  options[llm_datadist::OPTION_DEVICE_ID] = "1";
  options[llm::LLM_OPTION_ENABLE_SWITCH_ROLE] = "1";
  EXPECT_EQ(llm_datadist.Initialize(options), ge::SUCCESS);
  EXPECT_EQ(llm_datadist.SetRole(LlmRole::kDecoder, {}), ge::SUCCESS);
  std::map<AscendString, AscendString> switch_options;
  switch_options[llm_datadist::OPTION_LISTEN_IP_INFO] = "127.0.0.1:26001";
  EXPECT_EQ(llm_datadist.SetRole(LlmRole::kPrompt, switch_options), ge::SUCCESS);
  EXPECT_EQ(llm_datadist.SetRole(LlmRole::kMix, {}), ge::SUCCESS);
  EXPECT_EQ(llm_datadist.SetRole(LlmRole::kPrompt, switch_options), ge::SUCCESS);
  EXPECT_EQ(llm_datadist.SetRole(LlmRole::kDecoder, {}), ge::SUCCESS);
}

TEST_F(LlmDataDistUTest, NotInitialized) {
  CacheDesc kv_desc{};
  kv_desc.num_tensors = 80;
  kv_desc.data_type = DT_INT32;
  kv_desc.shape = {4, 16};
  Cache cache{};
  LlmDataDist llm_datadist(0, LlmRole::kMix);
  EXPECT_EQ(llm_datadist.SetRole(LlmRole::kDecoder, {}), FAILED);
  EXPECT_EQ(llm_datadist.AllocateCache(kv_desc, cache), FAILED);
}

TEST_F(LlmDataDistUTest, RepeatInitialized) {
  LlmDataDist llm_datadist(0, LlmRole::kMix);
  std::map<AscendString, AscendString> options;
  options[llm_datadist::OPTION_DEVICE_ID] = "1";
  options[llm::LLM_OPTION_ENABLE_SWITCH_ROLE] = "1";
  EXPECT_EQ(llm_datadist.Initialize(options), ge::SUCCESS);
  EXPECT_EQ(llm_datadist.Initialize(options), ge::SUCCESS);
  llm_datadist.Finalize();
  EXPECT_EQ(llm_datadist.Initialize(options), ge::SUCCESS);
  llm_datadist.Finalize();
}

TEST_F(LlmDataDistUTest, StatusCodes) {
  EXPECT_EQ(LLM_SUCCESS, ge::SUCCESS);
  EXPECT_EQ(LLM_FAILED, ge::FAILED);
  EXPECT_EQ(LLM_KV_CACHE_NOT_EXIST, ge::LLM_KV_CACHE_NOT_EXIST);
  EXPECT_EQ(LLM_PARAM_INVALID, ge::LLM_PARAM_INVALID);
  EXPECT_EQ(LLM_NOT_YET_LINK, ge::LLM_NOT_YET_LINK);
  EXPECT_EQ(LLM_ALREADY_LINK, ge::LLM_ALREADY_LINK);
  EXPECT_EQ(LLM_LINK_FAILED, ge::LLM_LINK_FAILED);
  EXPECT_EQ(LLM_UNLINK_FAILED, ge::LLM_UNLINK_FAILED);
  EXPECT_EQ(LLM_NOTIFY_PROMPT_UNLINK_FAILED, ge::LLM_NOTIFY_PROMPT_UNLINK_FAILED);
  EXPECT_EQ(LLM_CLUSTER_NUM_EXCEED_LIMIT, ge::LLM_CLUSTER_NUM_EXCEED_LIMIT);
  EXPECT_EQ(LLM_PROCESSING_LINK, ge::LLM_PROCESSING_LINK);
  EXPECT_EQ(LLM_DEVICE_OUT_OF_MEMORY, ge::LLM_DEVICE_OUT_OF_MEMORY);
  EXPECT_EQ(LLM_EXIST_LINK, ge::LLM_EXIST_LINK);
  EXPECT_EQ(LLM_FEATURE_NOT_ENABLED, ge::LLM_FEATURE_NOT_ENABLED);
  EXPECT_EQ(LLM_TIMEOUT, ge::LLM_TIMEOUT);
  EXPECT_EQ(LLM_LINK_BUSY, ge::LLM_LINK_BUSY);
}
}  // namespace llm_datadist

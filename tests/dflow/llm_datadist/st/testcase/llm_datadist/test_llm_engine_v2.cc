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
#include "dlog_pub.h"
#include "depends/mmpa/src/mmpa_stub.h"
#include "llm_engine_test_helper.h"
#include "common/mem_utils.h"
#include "llm_test_helper.h"
#include "common/llm_inner_types.h"

using namespace std;
using namespace ::testing;
using ::testing::Invoke;
using ::testing::Mock;
namespace ge {
namespace {
const std::string PNE_ID_NPU = "NPU";
constexpr uint32_t kPromptTransferFuncIndex = 6U;
constexpr uint64_t kBlockMemSize = 512U;
constexpr uintptr_t kDstKeyAddr = 0x3000U;
constexpr uintptr_t kDstValueAddr = 0x4000U;
constexpr int64_t kDefaultDstCacheId = -1L;
constexpr uint64_t kDefaultTensorNumPerLayer = 2U;

struct CapturedTransferReq {
  int64_t cache_id = -1L;
  uint64_t src_batch_index = 0U;
  uint64_t src_layer_index = 0U;
  uint64_t dst_cluster_id = 0U;
  uint64_t dst_key_addr = 0U;
  uint64_t dst_value_addr = 0U;
  uint64_t block_len = 0U;
  uint32_t block_count = 0U;
  uint32_t prompt_block_count = 0U;
  int64_t dst_cache_id = -1L;
  uint64_t dst_batch_index = 0U;
  uint64_t dst_layer_index = 0U;
  uint64_t tensor_num_per_layer = 0U;
  std::vector<uint64_t> block_indices;
};

class GeApiStub1 : public ge::DefaultGeApiStub {
 public:
  std::unique_ptr<GeApi> NewSession(const map<ge::AscendString, ge::AscendString> &options) override {
    return llm::MakeUnique<llm::CacheEngineGeApi>();
  }
};

class TransferCacheGeApiStub : public llm::CacheEngineGeApi {
 public:
  static void ClearCapturedReqs() {
    captured_reqs_.clear();
  }

  static const std::vector<CapturedTransferReq> &GetCapturedReqs() {
    return captured_reqs_;
  }

  std::unique_ptr<llm::GeApi> NewSession(const map<ge::AscendString, ge::AscendString> &options) override {
    return llm::MakeUnique<TransferCacheGeApiStub>();
  }

  ge::Status FeedDataFlowGraph(uint32_t graph_id,
                               const std::vector<uint32_t> &indices,
                               const std::vector<ge::Tensor> &inputs,
                               const ge::DataFlowInfo &info,
                               int32_t timeout) override {
    if (!indices.empty() && indices.front() == kPromptTransferFuncIndex && !inputs.empty()) {
      const auto *req_info = reinterpret_cast<const llm::TransferKvReqInfo *>(inputs.front().GetData());
      CapturedTransferReq captured_req{};
      captured_req.cache_id = req_info->cache_id;
      captured_req.src_batch_index = req_info->src_batch_index;
      captured_req.src_layer_index = req_info->src_layer_index;
      captured_req.dst_cluster_id = req_info->dst_cluster_id;
      captured_req.dst_key_addr = req_info->dst_key_addr;
      captured_req.dst_value_addr = req_info->dst_value_addr;
      captured_req.block_len = req_info->block_len;
      captured_req.block_count = req_info->block_count;
      captured_req.prompt_block_count = req_info->prompt_block_count;
      captured_req.dst_cache_id = req_info->dst_cache_id;
      captured_req.dst_batch_index = req_info->dst_batch_index;
      captured_req.dst_layer_index = req_info->dst_layer_index;
      captured_req.tensor_num_per_layer = req_info->tensor_num_per_layer;
      const auto block_index_count = req_info->block_count + req_info->prompt_block_count;
      captured_req.block_indices.assign(req_info->block_indices, req_info->block_indices + block_index_count);
      captured_reqs_.emplace_back(std::move(captured_req));
    }
    return llm::CacheEngineGeApi::FeedDataFlowGraph(graph_id, indices, inputs, info, timeout);
  }

 private:
  static std::vector<CapturedTransferReq> captured_reqs_;
};

std::vector<CapturedTransferReq> TransferCacheGeApiStub::captured_reqs_;

llm::TransferBlockConfig BuildTransferBlockConfig() {
  llm::TransferBlockConfig block_config{};
  block_config.block_mem_size = kBlockMemSize;
  block_config.src_blocks = {1U, 2U};
  block_config.dst_blocks = {3U, 4U};
  return block_config;
}

llm::TransferCacheConfig BuildDirectAddrConfig(int64_t src_cache_id) {
  llm::TransferCacheConfig config{};
  config.src_cache_id = src_cache_id;
  config.batch_index = 1U;
  config.layer_index = 2U;
  config.dst_addrs = {kDstKeyAddr, kDstValueAddr};
  config.cluster_id = 3U;
  config.dst_cache_id = 4L;
  config.dst_batch_index = 2U;
  config.dst_layer_index = 3U;
  config.type = 0U;
  return config;
}

llm::TransferCacheConfig BuildCacheConfig(int64_t src_cache_id) {
  llm::TransferCacheConfig config{};
  config.src_cache_id = src_cache_id;
  config.batch_index = 2U;
  config.layer_index = 5U;
  config.cluster_id = 6U;
  config.dst_cache_id = 7L;
  config.dst_batch_index = 3U;
  config.dst_layer_index = 8U;
  config.tensor_num_per_layer = 4U;
  config.type = 1U;
  return config;
}

void ExpectDirectAddrReq(const CapturedTransferReq &req,
                         int64_t src_cache_id,
                         const llm::TransferCacheConfig &config,
                         const llm::TransferBlockConfig &block_config) {
  EXPECT_EQ(req.cache_id, src_cache_id);
  EXPECT_EQ(req.src_batch_index, config.batch_index);
  EXPECT_EQ(req.src_layer_index, config.layer_index);
  EXPECT_EQ(req.dst_cluster_id, config.cluster_id);
  EXPECT_EQ(req.dst_key_addr, static_cast<uint64_t>(kDstKeyAddr));
  EXPECT_EQ(req.dst_value_addr, static_cast<uint64_t>(kDstValueAddr));
  EXPECT_EQ(req.block_len, kBlockMemSize);
  EXPECT_EQ(req.block_count, static_cast<uint32_t>(block_config.dst_blocks.size()));
  EXPECT_EQ(req.prompt_block_count, static_cast<uint32_t>(block_config.src_blocks.size()));
  EXPECT_EQ(req.dst_cache_id, kDefaultDstCacheId);
  EXPECT_EQ(req.dst_batch_index, config.dst_batch_index);
  EXPECT_EQ(req.dst_layer_index, config.dst_layer_index);
  EXPECT_EQ(req.tensor_num_per_layer, kDefaultTensorNumPerLayer);
  EXPECT_EQ(req.block_indices, (std::vector<uint64_t>{3U, 4U, 1U, 2U}));
}

void ExpectCacheReq(const CapturedTransferReq &req, int64_t src_cache_id, const llm::TransferCacheConfig &config) {
  EXPECT_EQ(req.cache_id, src_cache_id);
  EXPECT_EQ(req.src_batch_index, config.batch_index);
  EXPECT_EQ(req.src_layer_index, config.layer_index);
  EXPECT_EQ(req.dst_cluster_id, config.cluster_id);
  EXPECT_EQ(req.dst_key_addr, 0U);
  EXPECT_EQ(req.dst_value_addr, 0U);
  EXPECT_EQ(req.block_len, 0U);
  EXPECT_EQ(req.block_count, 0U);
  EXPECT_EQ(req.prompt_block_count, 0U);
  EXPECT_EQ(req.dst_cache_id, config.dst_cache_id);
  EXPECT_EQ(req.dst_batch_index, config.dst_batch_index);
  EXPECT_EQ(req.dst_layer_index, config.dst_layer_index);
  EXPECT_EQ(req.tensor_num_per_layer, config.tensor_num_per_layer);
  EXPECT_TRUE(req.block_indices.empty());
}

void ExpectCapturedDirectAddrReqs(size_t expected_count,
                                  int64_t src_cache_id,
                                  const llm::TransferCacheConfig &config,
                                  const llm::TransferBlockConfig &block_config) {
  ASSERT_EQ(TransferCacheGeApiStub::GetCapturedReqs().size(), expected_count);
  for (const auto &req : TransferCacheGeApiStub::GetCapturedReqs()) {
    ExpectDirectAddrReq(req, src_cache_id, config, block_config);
  }
}

void ExpectCapturedCacheReqs(size_t expected_count, int64_t src_cache_id, const llm::TransferCacheConfig &config) {
  ASSERT_EQ(TransferCacheGeApiStub::GetCapturedReqs().size(), expected_count);
  for (const auto &req : TransferCacheGeApiStub::GetCapturedReqs()) {
    ExpectCacheReq(req, src_cache_id, config);
  }
}

std::map<AscendString, AscendString> BuildSpmdPromptOptions() {
  return {
      {OPTION_EXEC_DEVICE_ID, "1"},
      {OPTION_EXEC_RANK_ID, "1"},
      {llm::LLM_OPTION_ROLE, "Prompt"},
      {llm::LLM_OPTION_CLUSTER_INFO,
       R"({"cluster_id":0,"logic_device_id":["0:0:0:0"],"listen_ip_info":[{"ip":176163329,"port":6000}]})"},
  };
}
}  // namespace
class LLMDataDistV2STest : public ::testing::Test {
 protected:
  // 在测试类中设置一些准备工作，如果需要的话
  void SetUp() override {
    llm::GeApi::instance_ = llm::MakeUnique<llm::CacheEngineGeApi>();
    ASSERT_TRUE(llm::GeApi::instance_ != nullptr);
  }
  // 在测试类中进行清理工作，如果需要的话
  void TearDown() override {
  }

  static std::map<ge::AscendString, ge::AscendString> GetOptions(const std::string &role,
                                                                 const std::string &deploy_cluster_info) {
    char_t numa_config_path[4096];
    if (role == "Prompt") {
      (void)mmRealPath("../tests/dflow/llm_datadist/st/testcase/llm_datadist/json_file/numa_config_prompt.json", numa_config_path, 4096);
    } else {
      (void)mmRealPath("../tests/dflow/llm_datadist/st/testcase/llm_datadist/json_file/numa_config_decoder.json", numa_config_path, 4096);
    }
    LLMLOGI("numa_config_path:%s", numa_config_path);
    std::map<ge::AscendString, ge::AscendString> options = {
        {"ge.socVersion", "TestSocType2"},
        {"ge.graphRunMode", "0"},
        {llm::LLM_OPTION_ROLE, role.c_str()},
        {llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_info.c_str()},
        {"RESOURCE_CONFIG_PATH", numa_config_path},
    };
    return options;
  }
};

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
  (void)realpath("../dflow/llm_datadist/flow_func/", flow_func_workspace);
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
  EXPECT_EQ(llm_engine.UnlinkClusters(clusters, rets, 1), ge::SUCCESS);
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
  (void)realpath("../dflow/llm_datadist/flow_func/", flow_func_workspace);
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
  EXPECT_EQ(llm_engine.LinkClusters(clusters, rets, 1), ge::SUCCESS);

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
  EXPECT_EQ(llm_engine.UnlinkClusters(clusters, rets, 1), ge::SUCCESS);
  unsetenv("HCCL_RDMA_TC");
  unsetenv("HCCL_RDMA_SL");
}

TEST_F(LLMDataDistV2STest, TransferCache) {
  TransferCacheGeApiStub::ClearCapturedReqs();
  llm::GeApi::instance_.reset(new TransferCacheGeApiStub());
  llm::LLMDataDist llm_engine(0U);
  ASSERT_EQ(llm_engine.LLMDataDistInitialize(BuildSpmdPromptOptions()), ge::SUCCESS);

  llm::CacheDesc kv_desc{};
  kv_desc.num_tensors = 80U;
  kv_desc.data_type = ge::DT_FLOAT16;
  kv_desc.shape = {4, 256};
  llm::Cache src_cache;
  ASSERT_EQ(llm_engine.AllocateCache(kv_desc, src_cache), ge::SUCCESS);
  const auto device_count = src_cache.per_device_tensor_addrs.size();
  ASSERT_EQ(device_count, 1U);

  const auto direct_addr_config = BuildDirectAddrConfig(src_cache.cache_id);
  const auto block_config = BuildTransferBlockConfig();
  EXPECT_EQ(llm_engine.TransferCache(1U, direct_addr_config, block_config), ge::SUCCESS);
  ExpectCapturedDirectAddrReqs(device_count, src_cache.cache_id, direct_addr_config, block_config);

  TransferCacheGeApiStub::ClearCapturedReqs();
  const auto cache_config = BuildCacheConfig(src_cache.cache_id);
  EXPECT_EQ(llm_engine.TransferCache(2U, cache_config, {}), ge::SUCCESS);
  ExpectCapturedCacheReqs(device_count, src_cache.cache_id, cache_config);

  EXPECT_EQ(llm_engine.DeallocateCache(src_cache.cache_id), ge::SUCCESS);
  llm::GeApi::instance_.reset(new llm::CacheEngineGeApi());
}

TEST_F(LLMDataDistV2STest, SafeFinalize) {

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
  llm::GeApi::instance_.reset(new llm::CacheEngineGeApi());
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

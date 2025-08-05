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

#include "llm_datadist/llm_datadist.h"
#include "llm_datadist/llm_error_codes.h"
#include "slog/toolchain/slog.h"
#include "depends/mmpa/src/mmpa_stub.h"
#include "depends/llm_datadist/src/data_cache_engine_test_helper.h"

using namespace std;
using namespace ge;
using namespace ::testing;
using ::testing::Invoke;
using ::testing::Mock;

namespace llm {
class HcclApiPrepareStub : public HcclApiStub {
  public:
  MOCK_METHOD3(HcclCommPrepare, HcclResult(HcclComm, HcclPrepareConfig *, int32_t));
};
}
namespace llm_datadist {
class LlmDataDistSTest : public ::testing::Test {
 protected:
  // 在测试类中设置一些准备工作，如果需要的话
  void SetUp() override {
    llm::MockMmpaForHcclApi::Install();
  }
  // 在测试类中进行清理工作，如果需要的话
  void TearDown() override {
    llm::HcclAdapter::GetInstance().Finalize();
    llm::MockMmpaForHcclApi::Reset();
  }
};

TEST_F(LlmDataDistSTest, RegisterKvCache) {
  uint64_t prompt_cluster_id = 0U;
  LlmDataDist llm_datadist(prompt_cluster_id, LlmRole::kDecoder);
  std::map<AscendString, AscendString> options;
  options[llm_datadist::OPTION_DEVICE_ID] = "1";
  options["llm.LocalCommRes"] = "mock";

  EXPECT_EQ(llm_datadist.Initialize(options), SUCCESS);

  CacheDesc kv_desc{};
  kv_desc.num_tensors = 10;
  kv_desc.data_type = DT_INT32;
  kv_desc.shape = {4, 16};
  std::vector<uint64_t> tensor_addrs;
  auto buffers = std::vector<std::vector<int32_t>>(10, std::vector<int32_t>(4 * 16));
  for (uint32_t i = 0; i < kv_desc.num_tensors; ++i) {
    tensor_addrs.emplace_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(buffers[i].data())));
  }

  std::iota(buffers[0].begin(), buffers[0].end(), 0);
  RegisterCfg cfg{};
  int64_t cache_id = 0;
  EXPECT_EQ(llm_datadist.RegisterKvCache(kv_desc, tensor_addrs, cfg, cache_id), ge::SUCCESS);
  llm_datadist.Finalize();
}

TEST_F(LlmDataDistSTest, UnregisterKvCache) {
  uint64_t prompt_cluster_id = 0U;
  LlmDataDist llm_datadist(prompt_cluster_id, LlmRole::kDecoder);
  std::map<AscendString, AscendString> options;
  options[llm_datadist::OPTION_DEVICE_ID] = "1";

  options["llm.LocalCommRes"] = "mock";

  EXPECT_EQ(llm_datadist.Initialize(options), SUCCESS);

  int64_t cache_id = 0;
  EXPECT_EQ(llm_datadist.UnregisterKvCache(cache_id), ge::SUCCESS);
  llm_datadist.Finalize();
}

TEST_F(LlmDataDistSTest, LinkAndUnlinkLlmClustersA2) {
  uint64_t prompt_cluster_id = 1U;
  LlmDataDist llm_datadist_p(prompt_cluster_id, LlmRole::kPrompt);
  std::map<AscendString, AscendString> options_p;
  options_p[llm_datadist::OPTION_LISTEN_IP_INFO] = "127.0.0.1:26000";
  options_p[llm_datadist::OPTION_DEVICE_ID] = "0";
  options_p["llm.LocalCommRes"] = R"(
    {
      "server_count": "1",
      "server_list": [{
        "device": [{
          "device_id": "0",
          "device_ip": "1.1.1.1"
        }],
        "server_id": "127.0.0.1"
      }],
      "status": "completed",
      "version": "1.0"
    }
    )";

  EXPECT_EQ(llm_datadist_p.Initialize(options_p), SUCCESS);

  uint64_t decode_cluster_id = 2U;
  LlmDataDist llm_datadist_d(decode_cluster_id, LlmRole::kDecoder);
  std::map<AscendString, AscendString> options_d;
  options_d[llm_datadist::OPTION_DEVICE_ID] = "1";
  options_d["llm.LocalCommRes"] = R"(
    {
      "server_count": "1",
      "server_list": [{
        "device": [{
          "device_id": "1",
          "device_ip": "1.1.1.2"
        }],
        "server_id": "127.0.0.1"
      }],
      "status": "completed",
      "version": "1.0"
    }
    )";

  EXPECT_EQ(llm_datadist_d.Initialize(options_d), SUCCESS);
  ClusterInfo cluster_info;
  IpInfo ip_info;
  ip_info.ip = "127.0.0.1";
  ip_info.port = 26000;
  cluster_info.local_ip_infos = {ip_info};
  cluster_info.remote_ip_infos = {ip_info};
  std::vector<ge::Status> rets;
  EXPECT_EQ(llm_datadist_d.LinkLlmClusters({cluster_info}, rets), ge::SUCCESS);
  EXPECT_EQ(llm_datadist_d.UnlinkLlmClusters({cluster_info}, rets), ge::SUCCESS);
  llm_datadist_p.Finalize();
  llm_datadist_d.Finalize();
}

TEST_F(LlmDataDistSTest, LinkAndUnlinkLlmClustersA3) {
  uint64_t prompt_cluster_id = 1U;
  LlmDataDist llm_datadist_p(prompt_cluster_id, LlmRole::kPrompt);
  std::map<AscendString, AscendString> options_p;
  options_p[llm_datadist::OPTION_LISTEN_IP_INFO] = "127.0.0.1:26000";
  options_p[llm_datadist::OPTION_DEVICE_ID] = "0";
  options_p["llm.LocalCommRes"] = R"(
    {
      "server_count": "1",
      "server_list": [{
        "device": [{
          "device_id": "0",
          "super_device_id": "0",
          "device_ip": "1.1.1.1"
        }],
        "server_id": "127.0.0.1"
      }],
      "super_pod_list": [
      {
          "super_pod_id": "0",
          "server_list": [
          {"server_id": "127.0.0.1"}]
      }],
      "status": "completed",
      "version": "1.2"
    }
    )";

  EXPECT_EQ(llm_datadist_p.Initialize(options_p), SUCCESS);

  uint64_t decode_cluster_id = 2U;
  LlmDataDist llm_datadist_d(decode_cluster_id, LlmRole::kDecoder);
  std::map<AscendString, AscendString> options_d;
  options_d[llm_datadist::OPTION_DEVICE_ID] = "1";
  options_d["llm.LocalCommRes"] = R"(
    {
      "server_count": "1",
      "server_list": [{
        "device": [{
          "device_id": "1",
          "super_device_id": "1",
          "device_ip": "1.1.1.1"
        }],
        "server_id": "127.0.0.1"
      }],
      "super_pod_list": [
      {
          "super_pod_id": "0",
          "server_list": [
          {"server_id": "127.0.0.1"}]
      }],
      "status": "completed",
      "version": "1.2"
    }
    )";

  EXPECT_EQ(llm_datadist_d.Initialize(options_d), SUCCESS);
  ClusterInfo cluster_info;
  IpInfo ip_info;
  ip_info.ip = "127.0.0.1";
  ip_info.port = 26000;
  cluster_info.local_ip_infos = {ip_info};
  cluster_info.remote_ip_infos = {ip_info};
  std::vector<ge::Status> rets;
  EXPECT_EQ(llm_datadist_d.LinkLlmClusters({cluster_info}, rets), ge::SUCCESS);
  EXPECT_EQ(llm_datadist_d.UnlinkLlmClusters({cluster_info}, rets), ge::SUCCESS);
  llm_datadist_p.Finalize();
  llm_datadist_d.Finalize();
}

TEST_F(LlmDataDistSTest, MultiLinkAndUnlink) {
  uint64_t prompt_cluster_id = 1U;
  LlmDataDist llm_datadist_p(prompt_cluster_id, LlmRole::kPrompt);
  std::map<AscendString, AscendString> options_p;
  options_p[llm_datadist::OPTION_LISTEN_IP_INFO] = "127.0.0.1:26000";
  options_p[llm_datadist::OPTION_DEVICE_ID] = "0";
  options_p["llm.LocalCommRes"] = R"(
    {
      "server_count": "1",
      "server_list": [{
        "device": [{
          "device_id": "0",
          "device_ip": "1.1.1.1"
        }],
        "server_id": "127.0.0.1"
      }],
      "status": "completed",
      "version": "1.0"
    }
    )";
  EXPECT_EQ(llm_datadist_p.Initialize(options_p), SUCCESS);

  uint64_t decode_cluster_id = 2U;
  LlmDataDist llm_datadist_d(decode_cluster_id, LlmRole::kDecoder);
  std::map<AscendString, AscendString> options_d;
  options_d[llm_datadist::OPTION_DEVICE_ID] = "1";
  options_d[llm_datadist::OPTION_LISTEN_IP_INFO] = "127.0.0.1:26001";
  options_d["llm.LocalCommRes"] = R"(
    {
      "server_count": "1",
      "server_list": [{
        "device": [{
          "device_id": "1",
          "device_ip": "1.1.1.2"
        }],
        "server_id": "127.0.0.1"
      }],
      "status": "completed",
      "version": "1.0"
    }
    )";
  EXPECT_EQ(llm_datadist_d.Initialize(options_d), SUCCESS);

  uint64_t prompt2_cluster_id = 3U;
  LlmDataDist llm_datadist_p2(prompt2_cluster_id, LlmRole::kPrompt);
  std::map<AscendString, AscendString> options_p2;
  options_p2[llm_datadist::OPTION_DEVICE_ID] = "2";
  options_p2["llm.LocalCommRes"] = R"(
    {
      "server_count": "1",
      "server_list": [{
        "device": [{
          "device_id": "2",
          "device_ip": "1.1.1.3"
        }],
        "server_id": "127.0.0.1"
      }],
      "status": "completed",
      "version": "1.0"
    }
    )";
  EXPECT_EQ(llm_datadist_p2.Initialize(options_p2), SUCCESS);

  // d1 -> p0
  ClusterInfo cluster_info;
  IpInfo ip_info;
  ip_info.ip = "127.0.0.1";
  ip_info.port = 26000;
  cluster_info.local_ip_infos = {ip_info};
  cluster_info.remote_ip_infos = {ip_info};
  std::vector<ge::Status> rets;
  EXPECT_EQ(llm_datadist_d.LinkLlmClusters({cluster_info}, rets), ge::SUCCESS);
  // p2 -> d1
  ClusterInfo cluster_info2;
  IpInfo ip_info2;
  ip_info2.ip = "127.0.0.1";
  ip_info2.port = 26001;
  cluster_info2.local_ip_infos = {ip_info2};
  cluster_info2.remote_ip_infos = {ip_info2};
  EXPECT_EQ(llm_datadist_p2.LinkLlmClusters({cluster_info2}, rets), ge::SUCCESS);
  EXPECT_EQ(llm_datadist_d.UnlinkLlmClusters({cluster_info}, rets), ge::SUCCESS);
  EXPECT_EQ(llm_datadist_p2.UnlinkLlmClusters({cluster_info2}, rets), ge::SUCCESS);
  llm_datadist_p.Finalize();
  llm_datadist_p2.Finalize();
  llm_datadist_d.Finalize();
}

TEST_F(LlmDataDistSTest, LinkLlmClustersFailed) {
  auto hccl_stub = std::make_unique<llm::HcclApiPrepareStub>();
  EXPECT_CALL(*hccl_stub, HcclCommPrepare).WillRepeatedly(Return(HCCL_E_TIMEOUT));
  llm::HcclApiStub::SetStub(std::move(hccl_stub));

  uint64_t prompt_cluster_id = 1U;
  LlmDataDist llm_datadist_p(prompt_cluster_id, LlmRole::kPrompt);
  std::map<AscendString, AscendString> options_p;
  options_p[llm_datadist::OPTION_LISTEN_IP_INFO] = "127.0.0.1:26000";
  options_p[llm_datadist::OPTION_DEVICE_ID] = "0";
  options_p["llm.LocalCommRes"] = R"(
    {
      "server_count": "1",
      "server_list": [{
        "device": [{
          "device_id": "0",
          "device_ip": "1.1.1.1"
        }],
        "server_id": "127.0.0.1"
      }],
      "status": "completed",
      "version": "1.0"
    }
    )";

  EXPECT_EQ(llm_datadist_p.Initialize(options_p), SUCCESS);

  uint64_t decode_cluster_id = 2U;
  LlmDataDist llm_datadist_d(decode_cluster_id, LlmRole::kDecoder);
  std::map<AscendString, AscendString> options_d;
  options_d[llm_datadist::OPTION_DEVICE_ID] = "1";
  options_d["llm.LocalCommRes"] = R"(
    {
      "server_count": "1",
      "server_list": [{
        "device": [{
          "device_id": "1",
          "device_ip": "1.1.1.2"
        }],
        "server_id": "127.0.0.1"
      }],
      "status": "completed",
      "version": "1.0"
    }
    )";

  EXPECT_EQ(llm_datadist_d.Initialize(options_d), SUCCESS);
  ClusterInfo cluster_info;
  IpInfo ip_info;
  ip_info.ip = "127.0.0.1";
  ip_info.port = 26000;
  cluster_info.local_ip_infos = {ip_info};
  cluster_info.remote_ip_infos = {ip_info};
  std::vector<ge::Status> rets;
  EXPECT_EQ(llm_datadist_d.LinkLlmClusters({cluster_info}, rets), ge::LLM_TIMEOUT);
  llm_datadist_p.Finalize();
  llm_datadist_d.Finalize();
}

TEST_F(LlmDataDistSTest, LocalCommResSwitchRoleSuccess) {
  LlmDataDist llm_datadist(0, LlmRole::kMix);
  std::map<AscendString, AscendString> options;
  options[llm_datadist::OPTION_DEVICE_ID] = "1";
  options["llm.LocalCommRes"] = R"(
    {
      "server_count": "1",
      "server_list": [{
        "device": [{
          "device_id": "0",
          "device_ip": "1.1.1.1"
        }],
        "server_id": "127.0.0.1"
      }],
      "status": "completed",
      "version": "1.0"
    }
    )";
  EXPECT_EQ(llm_datadist.Initialize(options), ge::SUCCESS);
  EXPECT_EQ(llm_datadist.SetRole(LlmRole::kDecoder, {}), ge::SUCCESS);
  std::map<AscendString, AscendString> switch_options;
  switch_options[llm_datadist::OPTION_LISTEN_IP_INFO] = "127.0.0.1:26001";
  EXPECT_EQ(llm_datadist.SetRole(LlmRole::kPrompt, switch_options), ge::SUCCESS);
  // listen same port
  EXPECT_EQ(llm_datadist.SetRole(LlmRole::kDecoder, switch_options), ge::SUCCESS);
  EXPECT_EQ(llm_datadist.SetRole(LlmRole::kMix, {}), ge::SUCCESS);
  EXPECT_EQ(llm_datadist.SetRole(LlmRole::kPrompt, switch_options), ge::SUCCESS);
  EXPECT_EQ(llm_datadist.SetRole(LlmRole::kPrompt), ge::SUCCESS);  // close listen
  EXPECT_EQ(llm_datadist.SetRole(LlmRole::kDecoder, switch_options), ge::SUCCESS); // decode listen
  EXPECT_EQ(llm_datadist.SetRole(LlmRole::kDecoder), ge::SUCCESS); // close listen
  llm_datadist.Finalize();
}

TEST_F(LlmDataDistSTest, AllocateCacheNotSupported) {
  uint64_t prompt_cluster_id = 0U;
  LlmDataDist llm_datadist(prompt_cluster_id, LlmRole::kPrompt);
  std::map<AscendString, AscendString> options;
  options[llm_datadist::OPTION_DEVICE_ID] = "1";
  options["llm.LocalCommRes"] = "mock";
  EXPECT_EQ(llm_datadist.Initialize(options), SUCCESS);

  CacheDesc kv_desc{};
  kv_desc.num_tensors = 80;
  kv_desc.data_type = DT_FLOAT16;
  kv_desc.shape = {1, 256};
  Cache cached_tensors;
  EXPECT_EQ(llm_datadist.AllocateCache(kv_desc, cached_tensors), ge::UNSUPPORTED);
  EXPECT_EQ(llm_datadist.DeallocateCache(0), ge::UNSUPPORTED);
  llm_datadist.Finalize();
}

TEST_F(LlmDataDistSTest, CopyCacheNotSupported) {
  uint64_t prompt_cluster_id = 0U;
  LlmDataDist llm_datadist(prompt_cluster_id, LlmRole::kDecoder);
  std::map<AscendString, AscendString> options;
  options[llm_datadist::OPTION_DEVICE_ID] = "1";
  options["llm.LocalCommRes"] = "mock";

  EXPECT_EQ(llm_datadist.Initialize(options), SUCCESS);

  CacheDesc kv_desc{};
  kv_desc.num_tensors = 10;
  kv_desc.data_type = DT_INT32;
  kv_desc.shape = {4, 16};
  std::vector<uint64_t> tensor_addrs;

  auto buffers = std::vector<std::vector<int32_t>>(10, std::vector<int32_t>(4 * 16));
  for (uint32_t i = 0; i < kv_desc.num_tensors; ++i) {
    tensor_addrs.emplace_back(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(buffers[i].data())));
  }

  std::iota(buffers[0].begin(), buffers[0].end(), 0);
  RegisterCfg cfg{};
  int64_t cache_id1 = 0;
  int64_t cache_id2 = 0;
  EXPECT_EQ(llm_datadist.RegisterKvCache(kv_desc, tensor_addrs, cfg, cache_id1), ge::SUCCESS);
  EXPECT_EQ(llm_datadist.RegisterKvCache(kv_desc, tensor_addrs, cfg, cache_id2), ge::SUCCESS);
  Cache src_cache{};
  src_cache.cache_id = cache_id1;
  src_cache.cache_desc = kv_desc;
  src_cache.tensor_addrs = tensor_addrs;
  Cache dst_cache{};
  dst_cache.cache_id = cache_id2;
  dst_cache.cache_desc = kv_desc;
  dst_cache.tensor_addrs = tensor_addrs;
  EXPECT_EQ(llm_datadist.CopyKvCache(src_cache, dst_cache, 0, 1), ge::UNSUPPORTED);
  EXPECT_EQ(llm_datadist.CopyKvBlocks(src_cache, dst_cache, {0}, {{0}}), ge::UNSUPPORTED);
  llm_datadist.Finalize();
}
}  // namespace llm_datadist

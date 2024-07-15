/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <vector>
#include <string>
#include <map>
#include <runtime_stub.h>
#include "framework/common/debug/ge_log.h"
#include "pne/pne_model.h"
#include "common/subprocess/subprocess_manager.h"
#include "deploy/execfwk/builtin_proxy_client.h"
#include "depends/mmpa/src/mmpa_stub.h"
#include "deploy/flowrm/tsd_client.h"
#include "inc/common/util/sanitizer_options.h"

namespace ge {

namespace {
class MockMmpa : public MmpaStubApiGe {
 public:
  void *DlSym(void *handle, const char *func_name) override {
    std::cout << "func name:" << func_name << " begin to stub\n";
    if (std::string(func_name) == "TsdFileLoad") {
      return (void *) &TsdFileLoad;
    } else if (std::string(func_name) == "TsdFileUnLoad") {
      return (void *) &TsdFileUnLoad;
    } else if (std::string(func_name) == "TsdGetProcListStatus") {
      return (void *) &TsdGetProcListStatus;
    } else if (std::string(func_name) == "TsdProcessOpen") {
      return (void *) &TsdProcessOpen;
    } else if (std::string(func_name) == "ProcessCloseSubProcList") {
      return (void *) &ProcessCloseSubProcList;
    } else if (std::string(func_name) == "TsdCapabilityGet") {
      return (void *) &TsdCapabilityGet;
    }
    std::cout << "func name:" << func_name << " not stub\n";
    return (void *) 0xFFFFFFFF;
  }

  void *DlOpen(const char *fileName, int32_t mode) override {
    return (void *) 0xFFFFFFFF;
  }

  int32_t DlClose(void *handle) override {
    return 0L;
  }
};

class MockRuntime : public RuntimeStub {
 public:
  rtError_t rtMemQueueDeQueue(int32_t device, uint32_t qid, void **mbuf) override {
    return 0;
  }

  rtError_t rtMbufGetBuffAddr(rtMbufPtr_t mbuf, void **databuf) override {
    *databuf = data_;
    return 0;
  }

  rtError_t rtMbufGetBuffSize(rtMbufPtr_t mbuf, uint64_t *size) override {
    *size = 0;
    return 0;
  }

 private:
  uint8_t data_[128] = {};
};
}  // namespace

class BuiltinProxyClientTest : public testing::Test {
 protected:
  void SetUp() override {
    MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
    TsdClient::GetInstance().Initialize();
  }
  void TearDown() override {
    TsdClient::GetInstance().Finalize();
    RuntimeStub::Reset();
    MmpaStub::GetInstance().Reset();
  }
};

TEST_F(BuiltinProxyClientTest, TestInitAndFinalize) {
  auto mock_runtime = std::make_shared<MockRuntime>();
  RuntimeStub::SetInstance(mock_runtime);

  BuiltinProxyClient client(0);
  EXPECT_EQ(client.Initialize(), SUCCESS);
  EXPECT_EQ(client.Finalize(), SUCCESS);
}

TEST_F(BuiltinProxyClientTest, TestLoadAndUnloadStaticModel) {
  auto mock_runtime = std::make_shared<MockRuntime>();
  RuntimeStub::SetInstance(mock_runtime);
  BuiltinProxyClient client(0);
  EXPECT_EQ(client.Initialize(), SUCCESS);
  deployer::ExecutorRequest_BatchLoadModelMessage request;
  request.set_root_model_id(0);
  request.set_graph_id(0);
  auto model_info = request.add_models();
  model_info->set_root_model_id(0);
  model_info->set_model_id(0);
  model_info->set_model_path("a/b/c");
  model_info->set_is_dynamic(false);
  model_info->set_replica_num(1);
  model_info->set_replica_idx(0);
  QueueAttrs in_queue_0 = {.queue_id = 0, .device_type = CPU, .device_id = 0};
  QueueAttrs in_queue_1 = {.queue_id = 1, .device_type = CPU, .device_id = 0};
  QueueAttrs in_queue_2 = {.queue_id = 2, .device_type = CPU, .device_id = 0};
  std::vector<QueueAttrs> input_queues = {in_queue_0, in_queue_1, in_queue_2};
  QueueAttrs out_queue_0 = {.queue_id = 3, .device_type = CPU, .device_id = 0};
  QueueAttrs out_queue_1 = {.queue_id = 4, .device_type = CPU, .device_id = 0};
  QueueAttrs out_queue_2 = {.queue_id = UINT32_MAX, .device_type = CPU, .device_id = 0};
  std::vector<QueueAttrs> output_queues = {out_queue_0, out_queue_1, out_queue_2};
  for (const auto &queue : input_queues) {
    auto *queue_def = model_info->mutable_model_queues_attrs()->mutable_input_queues_attrs()->Add();
    queue_def->set_queue_id(queue.queue_id);
    queue_def->set_device_type(queue.device_type);
    queue_def->set_device_id(queue.device_id);
  }
  for (const auto &queue : output_queues) {
    auto *queue_def = model_info->mutable_model_queues_attrs()->mutable_output_queues_attrs()->Add();
    queue_def->set_queue_id(queue.queue_id);
    queue_def->set_device_type(queue.device_type);
    queue_def->set_device_id(queue.device_id);
  }
  {
    // client在加载和卸载模型时会SendReques,放入Queue中的Mbuf未被Consumer取出
    DT_ALLOW_LEAKS_GUARD(LoadAndUnloadModelLeaks);
    EXPECT_EQ(client.LoadModel(request), SUCCESS);
    EXPECT_EQ(client.UnloadModel(0), SUCCESS);
  }

  EXPECT_EQ(client.Finalize(), SUCCESS);
}

TEST_F(BuiltinProxyClientTest, TestLoadAndUnloadDynamicModel) {
  auto mock_runtime = std::make_shared<MockRuntime>();
  RuntimeStub::SetInstance(mock_runtime);
  BuiltinProxyClient client(0);
  EXPECT_EQ(client.Initialize(), SUCCESS);
  deployer::ExecutorRequest_BatchLoadModelMessage request;
  request.set_root_model_id(0);
  request.set_graph_id(0);
  auto model_info = request.add_models();
  model_info->set_root_model_id(0);
  model_info->set_model_id(0);
  model_info->set_model_path("a/b/c");
  model_info->set_is_dynamic(true);
  model_info->set_replica_num(1);
  model_info->set_replica_idx(0);
  QueueAttrs in_queue_0 = {.queue_id = 0, .device_type = CPU, .device_id = 0};
  QueueAttrs in_queue_1 = {.queue_id = 1, .device_type = CPU, .device_id = 0};
  QueueAttrs in_queue_2 = {.queue_id = 2, .device_type = CPU, .device_id = 0};
  std::vector<QueueAttrs> input_queues = {in_queue_0, in_queue_1, in_queue_2};
  QueueAttrs out_queue_0 = {.queue_id = 3, .device_type = CPU, .device_id = 0};
  QueueAttrs out_queue_1 = {.queue_id = 4, .device_type = CPU, .device_id = 0};
  QueueAttrs out_queue_2 = {.queue_id = 5, .device_type = CPU, .device_id = 0};
  std::vector<QueueAttrs> output_queues = {out_queue_0, out_queue_1, out_queue_2};
  for (const auto &queue : input_queues) {
    auto *queue_def = model_info->mutable_model_queues_attrs()->mutable_input_queues_attrs()->Add();
    queue_def->set_queue_id(queue.queue_id);
    queue_def->set_device_type(queue.device_type);
    queue_def->set_device_id(queue.device_id);
  }
  for (const auto &queue : output_queues) {
    auto *queue_def = model_info->mutable_model_queues_attrs()->mutable_output_queues_attrs()->Add();
    queue_def->set_queue_id(queue.queue_id);
    queue_def->set_device_type(queue.device_type);
    queue_def->set_device_id(queue.device_id);
  }
  {
    // rtMemQueueEnQueueBuff打桩造成泄漏
    DT_ALLOW_LEAKS_GUARD(rtMemQueueEnQueueBuffLeak);
    EXPECT_EQ(client.LoadModel(request), SUCCESS);
    EXPECT_EQ(client.UnloadModel(0), SUCCESS);
  }
  EXPECT_EQ(client.Finalize(), SUCCESS);
}
}  // namespace ge


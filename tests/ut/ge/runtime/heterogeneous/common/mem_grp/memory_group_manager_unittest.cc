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
#include "runtime/rt.h"
#include "depends/runtime/src/runtime_stub.h"
#include "graph/ge_local_context.h"

#include "macro_utils/dt_public_scope.h"
#include "common/mem_grp/memory_group_manager.h"
#include "macro_utils/dt_public_unscope.h"

using namespace std;
using namespace ::testing;

namespace ge {
class UtMemoryGroupManager : public testing::Test {
 public:
  UtMemoryGroupManager() {}
 protected:
  void SetUp() override {}
  void TearDown() override {
    ge::MemoryGroupManager::GetInstance().Finalize();
  }
};

class MockRuntime : public RuntimeStub {
 public:
  MOCK_METHOD3(rtMemGrpCacheAlloc, int32_t(const char *, int32_t, const rtMemGrpCacheAllocPara *));
};


TEST_F(UtMemoryGroupManager, run_MemGrpCreate) {
  std::string group_name = "DM_QS_GROUP";
  EXPECT_EQ(ge::MemoryGroupManager::GetInstance().MemGrpCreate(group_name), ge::SUCCESS);
}

TEST_F(UtMemoryGroupManager, run_MemGrpCreateFailed) {
  std::string group_name = "DN_QS_GROUP";
  EXPECT_NE(ge::MemoryGroupManager::GetInstance().MemGrpCreate(group_name), ge::SUCCESS);
}

TEST_F(UtMemoryGroupManager, run_MemGrpAddProc) {
  std::string group_name = "DM_QS_GROUP";
  EXPECT_EQ(ge::MemoryGroupManager::GetInstance().MemGrpAddProc(group_name, 0, true, true), ge::SUCCESS);
}

TEST_F(UtMemoryGroupManager, run_MemGrpAddProcError) {
  std::string group_name = "DM_QS_GROUP";
  EXPECT_NE(ge::MemoryGroupManager::GetInstance().MemGrpAddProc(group_name, -1, true, true), ge::SUCCESS);
}

TEST_F(UtMemoryGroupManager, run_MemGrpAddProcFailed) {
  std::string group_name = "DN_QS_GROUP";
  EXPECT_EQ(ge::MemoryGroupManager::GetInstance().MemGrpAddProc(group_name, 0, true, true), ge::SUCCESS);
}

TEST_F(UtMemoryGroupManager, run_cpu_InitializeSuccess) {
  NodeConfig node_config = {};
  DeviceConfig device_config = {};
  device_config.device_type = CPU;
  device_config.device_id = 0;
  node_config.device_list.emplace_back(device_config);
  auto ret = ge::MemoryGroupManager::GetInstance().MemGroupInit(node_config, "DM_QS_GROUP");
  ASSERT_EQ(ret, SUCCESS);
}

TEST_F(UtMemoryGroupManager, run_npu_InitializeSuccess) {
  NodeConfig node_config = {};
  DeviceConfig device_config = {};
  device_config.device_type = NPU;
  device_config.device_id = 0;
  node_config.device_list.emplace_back(device_config);
  device_config.device_id = 1;
  node_config.device_list.emplace_back(device_config);
  auto ret = ge::MemoryGroupManager::GetInstance().MemGroupInit(node_config, "DM_QS_GROUP");
  ASSERT_EQ(ret, SUCCESS);
}

TEST_F(UtMemoryGroupManager, run_MemGroupCacheAlloc) {
  auto runtime_stub = std::make_shared<MockRuntime>();
  RuntimeStub::SetInstance(runtime_stub);
  EXPECT_CALL(*runtime_stub, rtMemGrpCacheAlloc).WillRepeatedly(Return(SUCCESS));
  std::string group_name = "DM_QS_GROUP";
  ge::MemoryGroupManager group_manager;
  auto ret = group_manager.MemGroupCacheAlloc(group_name, 1);
  ASSERT_EQ(ret, SUCCESS);
  RuntimeStub::Reset();
}

TEST_F(UtMemoryGroupManager, run_MemGroupCacheAllocFailed) {
  auto runtime_stub = std::make_shared<MockRuntime>();
  RuntimeStub::SetInstance(runtime_stub);
  EXPECT_CALL(*runtime_stub, rtMemGrpCacheAlloc).WillRepeatedly(Return(FAILED));
  std::string group_name = "DM_QS_GROUP";
  ge::MemoryGroupManager group_manager;
  auto ret = group_manager.MemGroupCacheAlloc(group_name, 1);
  ASSERT_EQ(ret, FAILED);
  RuntimeStub::Reset();
}

TEST_F(UtMemoryGroupManager, run_RemoteMemGroupSuccess) {
  ge::MemoryGroupManager group_manager;
  auto group_name = group_manager.GetRemoteMemGroupName(0);
  auto ret = group_manager.RemoteMemGrpAddProc(0, group_name, 111, false, true);
  ASSERT_EQ(ret, SUCCESS);

  auto old_session = GetThreadLocalContext().GetAllSessionOptions();
  std::map<std::string, std::string> session_options;
  GetThreadLocalContext().SetGlobalOption(session_options);
  ret = group_manager.SetRemoteGroupCacheConfig();
  ASSERT_EQ(ret, SUCCESS);

  session_options["ge.flowGraphMemMaxSize"] = std::to_string(UINT32_MAX);
  GetThreadLocalContext().SetGlobalOption(session_options);
  ret = group_manager.SetRemoteGroupCacheConfig();
  ASSERT_EQ(ret, SUCCESS);

  session_options["ge.flowGraphMemMaxSize"] = "";
  GetThreadLocalContext().SetGlobalOption(session_options);
  ret = group_manager.SetRemoteGroupCacheConfig();
  ASSERT_NE(ret, SUCCESS);

  session_options["ge.flowGraphMemMaxSize"] = "99999999999999999999";
  GetThreadLocalContext().SetGlobalOption(session_options);
  ret = group_manager.SetRemoteGroupCacheConfig();
  ASSERT_NE(ret, SUCCESS);
  GetThreadLocalContext().SetGlobalOption(old_session);
}

TEST_F(UtMemoryGroupManager, run_RemoteMemGroupMultiPoolTest) {
  ge::MemoryGroupManager group_manager;
  auto old_session = GetThreadLocalContext().GetAllSessionOptions();
  std::map<std::string, std::string> session_options;
  // one pool with alloc limit
  session_options["ge.flowGraphMemMaxSize"] =
      std::to_string(15 * 1024 * 1024 * 1024UL) + ":" + std::to_string(10 * 1024 * 1024);
  GetThreadLocalContext().SetGlobalOption(session_options);
  auto ret = group_manager.SetRemoteGroupCacheConfig();
  ASSERT_EQ(ret, SUCCESS);

  // one pool with alloc limit 0
  session_options["ge.flowGraphMemMaxSize"] = std::to_string(15 * 1024 * 1024 * 1024UL) + ":0";
  GetThreadLocalContext().SetGlobalOption(session_options);
  ret = group_manager.SetRemoteGroupCacheConfig();
  ASSERT_EQ(ret, SUCCESS);

  // one pool with alloc limit too small(less than 1024)
  session_options["ge.flowGraphMemMaxSize"] = std::to_string(15 * 1024 * 1024 * 1024UL) + ":1023";
  GetThreadLocalContext().SetGlobalOption(session_options);
  ret = group_manager.SetRemoteGroupCacheConfig();
  ASSERT_NE(ret, SUCCESS);

  // 2 pools both with alloc limit
  session_options["ge.flowGraphMemMaxSize"] =
      std::to_string(15 * 1024 * 1024 * 1024UL) + ":" + std::to_string(10 * 1024 * 1024) + "," +
      std::to_string(2 * 1024 * 1024 * 1024UL) + ":" + std::to_string(2 * 1024 * 1024);
  GetThreadLocalContext().SetGlobalOption(session_options);
  ret = group_manager.SetRemoteGroupCacheConfig();
  ASSERT_EQ(ret, SUCCESS);

  // 2 pools one with alloc limit
  session_options["ge.flowGraphMemMaxSize"] = std::to_string(15 * 1024 * 1024 * 1024UL) + "," +
                                              std::to_string(2 * 1024 * 1024 * 1024UL) + ":" +
                                              std::to_string(2 * 1024 * 1024);
  GetThreadLocalContext().SetGlobalOption(session_options);
  ret = group_manager.SetRemoteGroupCacheConfig();
  ASSERT_EQ(ret, SUCCESS);

  // 2 over max memory
  session_options["ge.flowGraphMemMaxSize"] = std::to_string(200 * 1024 * 1024 * 1024UL) + "," +
                                              std::to_string(200 * 1024 * 1024 * 1024UL) + ":" +
                                              std::to_string(20 * 1024 * 1024);
  GetThreadLocalContext().SetGlobalOption(session_options);
  ret = group_manager.SetRemoteGroupCacheConfig();
  ASSERT_NE(ret, SUCCESS);
  GetThreadLocalContext().SetGlobalOption(old_session);
}
}

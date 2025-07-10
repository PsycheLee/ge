/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <vector>

#include "plugin/graph_optimize/aoe_graph_optimize_handle_factory.h"
#include "dflow/compiler/partition/parallel_partition/parallel_option_parser.h"
#include "framework/common/op/ge_op_utils.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "common/util/mem_utils.h"
#include "depends/mmpa/src/mmpa_stub.h"
#include "graph/ge_local_context.h"

using namespace std;
using namespace testing;

namespace ge {
namespace {
void *mock_handle = reinterpret_cast<void *>(0xFFFFFFFF);
constexpr const char_t kLoadShardedGraphAndRun[] = "load_sharded_graph_and_run";
constexpr const char_t kSearchStrategy[] = "search_strategy";
constexpr const char_t kSearchAndShardGraph[] = "search_and_shard_graph";

Status GenCustomDeployPlan(const std::map<std::string, std::string> &, GraphParallelOption &,
                                 ComputeGraphPtr &) {
  return SUCCESS;
}

Status GenDeployPlan(const std::map<std::string, std::string> &, GraphParallelOption &,
                     ComputeGraphPtr &) {
  return SUCCESS;
}

Status GraphSlicingFunc(const ComputeGraphPtr &) {
  return SUCCESS;
}

Status GenCustomPipelineDeployPlan(const std::map<std::string, std::string> &, GraphParallelOption &,
                                   ComputeGraphPtr &) {
  return SUCCESS;
}

Status EngineParallelSlicing(const ComputeGraphPtr &, const EngineParallelOption &) {
  return SUCCESS;
}

Status SuspendGraphSlicing(ComputeGraphPtr &) {
  return SUCCESS;
}

class MockMmpa : public MmpaStubApiGe {
 public:
  void *DlSym(void *handle, const char *func_name) override {
    if (std::string(func_name) == "SuspendGraphSlicing") {
      return (void *) &SuspendGraphSlicing;
    }
    if (std::string(func_name) == "GenCustomDeployPlan") {
      return (void *) &GenCustomDeployPlan;
    }
    if (std::string(func_name) == "GenDeployPlan") {
      return (void *) &GenDeployPlan;
    }
    if (std::string(func_name) == "GraphSlicingImplement") {
      return (void *) &GraphSlicingFunc;
    }
    if (std::string(func_name) == "GenCustomPipelineDeployPlan") {
      return (void *) &GenCustomPipelineDeployPlan;
    }
    if (std::string(func_name) == "EngineParallelSlicing") {
      return (void *) &EngineParallelSlicing;
    }
    return dlsym(handle, func_name);
  }

  int32_t RealPath(const char *path, char *real_path, int32_t real_path_len) override {
    strncpy(real_path, path, real_path_len);
    return EN_OK;
  }

  void *DlOpen(const char *file_name, int32_t mode) override {
    if (std::string(file_name) == "libauto_deploy.so") {
      return (void *) mock_handle;
    }
    return dlopen(file_name, mode);
  }

  int32_t DlClose(void *handle) override {
    if (handle == mock_handle) {
      return 0;
    }
    return dlclose(handle);
  }
};

class MockMmpaErr : public MockMmpa {
 public:
  void *DlOpen(const char *file_name, int32_t mode) override {
    return nullptr;
  }
};


class AoeGraphOptimizeHandleFactoryTest : public testing::Test {
 protected:
  void SetUp() {
    MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  }
  void TearDown() {
    MmpaStub::GetInstance().Reset();
  }
};
}  // namespace

TEST_F(AoeGraphOptimizeHandleFactoryTest, LoadShardGraphAndRunSuccess) {
  auto func = AoeGraphOptimizeHandleFactory().GetGraphOptimizeFunc(kLoadShardedGraphAndRun);
  ASSERT_TRUE(func != nullptr);
  std::map<std::string, std::string> option;
  auto org_graph_options = GetThreadLocalContext().GetAllGraphOptions();
  GraphParallelOption graph_options;
  std::string dir;
  ComputeGraphPtr graph = ge::MakeShared<ComputeGraph>("test");
  EXPECT_EQ(func(option, graph_options, graph), SUCCESS);
  std::string single_stream;
  EXPECT_EQ(GetThreadLocalContext().GetOption(ENABLE_SINGLE_STREAM, single_stream), GRAPH_PARAM_INVALID);
  EXPECT_NE(single_stream, "true");
  GetThreadLocalContext().SetGraphOption(org_graph_options);

  EXPECT_EQ(AttrUtils::SetBool(graph, "_shard_suspend_graph", true), true);
  EXPECT_EQ(func(option, graph_options, graph), SUCCESS);
  EXPECT_EQ(GetThreadLocalContext().GetOption(ENABLE_SINGLE_STREAM, single_stream), GRAPH_SUCCESS);
  EXPECT_EQ(single_stream, "true");
  GetThreadLocalContext().SetGraphOption(org_graph_options);
}

TEST_F(AoeGraphOptimizeHandleFactoryTest, DefaultInteractiveSuccess) {
  auto func = AoeGraphOptimizeHandleFactory::GetInstance().GetGraphOptimizeFunc("");
  ASSERT_TRUE(func != nullptr);
  std::map<std::string, std::string> option;
  GraphParallelOption graph_options;
  ComputeGraphPtr graph;
  std::string dir;
  EXPECT_EQ(func(option, graph_options, graph), SUCCESS);
}

TEST_F(AoeGraphOptimizeHandleFactoryTest, SearchStrategySuccess) {
  auto func = AoeGraphOptimizeHandleFactory().GetGraphOptimizeFunc(kSearchStrategy);
  ASSERT_TRUE(func != nullptr);
  std::map<std::string, std::string> option;
  GraphParallelOption graph_options;
  ComputeGraphPtr graph;
  std::string dir;
  EXPECT_EQ(func(option, graph_options, graph), SUCCESS);
}

TEST_F(AoeGraphOptimizeHandleFactoryTest, SearchAndShardGraphSuccess) {
  auto func = AoeGraphOptimizeHandleFactory().GetGraphOptimizeFunc(kSearchAndShardGraph);
  ASSERT_TRUE(func != nullptr);
  std::map<std::string, std::string> option;
  GraphParallelOption graph_options;
  ComputeGraphPtr graph;
  std::string dir;
  EXPECT_EQ(func(option, graph_options, graph), SUCCESS);
}

TEST_F(AoeGraphOptimizeHandleFactoryTest, GetGraphOptimizeFuncFailed) {
  auto func = AoeGraphOptimizeHandleFactory().GetGraphOptimizeFunc("no_func");
  ASSERT_TRUE(func == nullptr);
}
} // namespace ge

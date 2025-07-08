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

#include "framework/common/op/ge_op_utils.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "macro_utils/dt_public_scope.h"
#include "dflow/compiler/partition/parallel_partition/parallel_option_parser.h"
#include "plugin/graph_optimize/aoe_graph_optimize_plugin.h"
#include "macro_utils/dt_public_unscope.h"
#include "depends/mmpa/src/mmpa_stub.h"

using namespace std;
using namespace testing;

namespace ge {
namespace {
void *mock_handle = reinterpret_cast<void *>(0xFFFFFFFF);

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


class AoeGraphOptimizePluginTest : public testing::Test {
 protected:
  void SetUp() {
    MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  }
  void TearDown() {
    MmpaStub::GetInstance().Reset();
  }
};
}  // namespace

TEST_F(AoeGraphOptimizePluginTest, GraphSlicingSuccess) {
  auto graph = std::make_shared<ComputeGraph>("graph");
  EXPECT_EQ(AoeGraphOptimizePlugin().GraphSlicing(graph), SUCCESS);
}

TEST_F(AoeGraphOptimizePluginTest, GenCustomTensorDeployPlanSuccess) {
  auto graph = std::make_shared<ComputeGraph>("graph");
  GraphParallelOption graph_parallel_option;
  EXPECT_EQ(AoeGraphOptimizePlugin().GenCustomDeployPlan({}, graph_parallel_option, graph), SUCCESS);
}

TEST_F(AoeGraphOptimizePluginTest, GenCustomPipelineDeployPlanSuccess) {
  auto graph = std::make_shared<ComputeGraph>("graph");
  GraphParallelOption graph_parallel_option;
  EXPECT_EQ(AoeGraphOptimizePlugin().GenCustomPipelineDeployPlan({}, graph_parallel_option, graph), SUCCESS);
}

TEST_F(AoeGraphOptimizePluginTest, GenDeployPlanSuccess) {
  auto graph = std::make_shared<ComputeGraph>("graph");
  GraphParallelOption graph_parallel_option;
  EXPECT_EQ(AoeGraphOptimizePlugin().GenDeployPlan({}, graph_parallel_option, graph), SUCCESS);
}

TEST_F(AoeGraphOptimizePluginTest, SuspendGraphSlicingSuccess) {
  auto graph = std::make_shared<ComputeGraph>("graph");
  EXPECT_EQ(AoeGraphOptimizePlugin().SuspendGraphSlicing(graph), SUCCESS);
}

TEST_F(AoeGraphOptimizePluginTest, SuspendGraphSlicingFailed) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpaErr>());
  auto graph = std::make_shared<ComputeGraph>("graph");
  EXPECT_EQ(AoeGraphOptimizePlugin().SuspendGraphSlicing(graph), SUCCESS);
}

TEST_F(AoeGraphOptimizePluginTest, EngineParallelSlicingSuccess) {
  auto graph = std::make_shared<ComputeGraph>("graph");
  EngineParallelOption tmp;
  EXPECT_EQ(AoeGraphOptimizePlugin().EngineParallelSlicing(graph, tmp), SUCCESS);
}
} // namespace ge

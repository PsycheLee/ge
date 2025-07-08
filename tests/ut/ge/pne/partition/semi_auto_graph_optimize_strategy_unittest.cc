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
#include "graph/parallelism/tensor_parallel_attrs.h"
#include "macro_utils/dt_public_scope.h"
#include "plugin/graph_optimize/graph_optimize_o1_strategy.h"
#include "plugin/graph_optimize/graph_optimize_o2_strategy.h"
#include "dflow/compiler/partition/parallel_partition/parallel_option_parser.h"
#include "plugin/graph_optimize/semi_auto_graph_optimize_strategy.h"
#include "common/plugin/plugin_caller.h"
#include "macro_utils/dt_public_unscope.h"
#include "depends/mmpa/src/mmpa_stub.h"

using namespace std;
using namespace testing;

namespace ge {
namespace {
void *mock_handle = reinterpret_cast<void *>(0xFFFFFFFF);;

Status MdeGraphParallelOptimize(const std::map<std::string, std::string> &options,
                                GraphParallelOption &graph_parallel_option,
                                ComputeGraphPtr &compute_graph) {
  return SUCCESS;
}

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

Status SuspendGraphSlicing(ComputeGraphPtr &) {
  return SUCCESS;
}

class MockMmpa : public MmpaStubApiGe {
 public:
  void *DlSym(void *handle, const char *func_name) override {
    if (std::string(func_name) == "MdeParallelOptimize") {
      return (void *) &MdeGraphParallelOptimize;
    }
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
    return dlsym(handle, func_name);
  }

  int32_t RealPath(const char *path, char *real_path, int32_t real_path_len) override {
    strncpy(real_path, path, real_path_len);
    return EN_OK;
  }

  void *DlOpen(const char *file_name, int32_t mode) override {
    if (std::string(file_name) == "libmdat.so") {
      return (void *) mock_handle;
    }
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


class SemiAutoGraphOptimizeStrategyTest : public testing::Test {
 protected:
  void SetUp() {
    MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  }
  void TearDown() {
    MmpaStub::GetInstance().Reset();
  }
};
}  // namespace

TEST_F(SemiAutoGraphOptimizeStrategyTest, CreateO1OptimizeStrategySuccess) {
  auto graph_parallel_option = ParallelOptionParser::Instance().GetGraphParallelOption();
  auto graph = std::make_shared<ComputeGraph>("graph");
  const auto &instance = SemiAutoGraphOptimizeStrategy::Create("O1");
  ASSERT_NE(instance, nullptr);
}

TEST_F(SemiAutoGraphOptimizeStrategyTest, CreateDefaultOptimizeStrategySuccess) {
  auto graph_parallel_option = ParallelOptionParser::Instance().GetGraphParallelOption();
  auto graph = std::make_shared<ComputeGraph>("graph");
  const auto &instance = SemiAutoGraphOptimizeStrategy::Create("");
  ASSERT_NE(instance, nullptr);
}

TEST_F(SemiAutoGraphOptimizeStrategyTest, CreateO2OptimizeStrategySuccess) {
  auto graph = std::make_shared<ComputeGraph>("graph");
  const auto &instance = SemiAutoGraphOptimizeStrategy::Create("O2");
  ASSERT_NE(instance, nullptr);
  MmpaStub::GetInstance().Reset();
}

TEST_F(SemiAutoGraphOptimizeStrategyTest, CreateUnsupportOptimizeStrategySuccess) {
  auto graph_parallel_option = ParallelOptionParser::Instance().GetGraphParallelOption();
  auto graph = std::make_shared<ComputeGraph>("graph");
  const auto &instance = SemiAutoGraphOptimizeStrategy::Create("Unsupport");
  EXPECT_EQ(instance, nullptr);
}


TEST_F(SemiAutoGraphOptimizeStrategyTest, OptimizeO1StrategyInferInitGraphSuccess) {
  auto graph_parallel_option = ParallelOptionParser::Instance().GetGraphParallelOption();
  auto graph = std::make_shared<ComputeGraph>("graph");
  const auto &instance = SemiAutoGraphOptimizeStrategy::Create("O1");
  ASSERT_NE(instance, nullptr);
  EXPECT_EQ(instance->InferInitGraph(graph_parallel_option, graph), SUCCESS);
}

TEST_F(SemiAutoGraphOptimizeStrategyTest, OptimizeO1StrategyParallelOptimizeSuccess) {
  auto graph_parallel_option = ParallelOptionParser::Instance().GetGraphParallelOption();
  std::map<tp::DeviceIndex, std::vector<int32_t>> result;
  for (int32_t j = 0; j < 4; ++j) {
    result[tp::DeviceIndex{"NPU", std::vector<int32_t>{0, 0, j}}] = {0, 0, j, 0};
    result[tp::DeviceIndex{"HOST_CPU", std::vector<int32_t>{0, 0, j}}] = {0, 0, j, 0};
  }
  auto graph = std::make_shared<ComputeGraph>("graph");
  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, result);
  const auto &instance = SemiAutoGraphOptimizeStrategy::Create("O1");
  ASSERT_NE(instance, nullptr);
  std::string unused;
  EXPECT_EQ(instance->ParallelOptimize({}, graph_parallel_option, graph), SUCCESS);
}

TEST_F(SemiAutoGraphOptimizeStrategyTest, OptimizeO2StrategyParallelOptimizeSuccess) {
  auto graph_parallel_option = ParallelOptionParser::Instance().GetGraphParallelOption();
  auto graph = std::make_shared<ComputeGraph>("graph");
  const auto &instance = SemiAutoGraphOptimizeStrategy::Create("O2");
  ASSERT_NE(instance, nullptr);
  std::string unused;
  EXPECT_EQ(instance->ParallelOptimize({}, graph_parallel_option, graph), SUCCESS);
}

TEST_F(SemiAutoGraphOptimizeStrategyTest, OptimizeO2StrategyInferInitGraphSuccess) {
  auto graph_parallel_option = ParallelOptionParser::Instance().GetGraphParallelOption();
  auto graph = std::make_shared<ComputeGraph>("graph");
  const auto &instance = SemiAutoGraphOptimizeStrategy::Create("O2");
  ASSERT_NE(instance, nullptr);
  EXPECT_EQ(instance->InferInitGraph(graph_parallel_option, graph), SUCCESS);
}

TEST_F(SemiAutoGraphOptimizeStrategyTest, OptimizeO2StrategyPipelineOptimizeSuccess) {
  auto graph_parallel_option = ParallelOptionParser::Instance().GetGraphParallelOption();
  auto graph = std::make_shared<ComputeGraph>("graph");
  const auto &instance = SemiAutoGraphOptimizeStrategy::Create("O2");
  ASSERT_NE(instance, nullptr);
  EXPECT_EQ(instance->PipelineOptimize({}, graph_parallel_option, graph), SUCCESS);
}

TEST_F(SemiAutoGraphOptimizeStrategyTest, PluginLoaderRepeatLoad) {
  PluginCaller plugin("libmdat.so");
  plugin.UnloadLib();
  EXPECT_EQ(plugin.LoadLib(), SUCCESS);
  EXPECT_EQ(plugin.LoadLib(), SUCCESS);
}
} // namespace ge

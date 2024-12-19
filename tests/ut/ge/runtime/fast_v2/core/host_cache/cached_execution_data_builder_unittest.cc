/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "core/executor/host_cache/execution_data/cached_execution_data_builder.h"
#include "core/executor/host_cache/execution_data/execution_data_with_cache.h"
#include <gtest/gtest.h>
#include "common/bg_test.h"
#include "common/exe_graph.h"
#include "common/share_graph.h"
#include "faker/exe_graph_model_level_data_faker.h"
#include "faker/global_data_faker.h"
#include "stub/gert_runtime_stub.h"

#include "exe_graph/runtime/context_extend.h"
#include "lowering/graph_converter.h"

namespace gert {
namespace {
ge::FastNode* FindData(const ge::ExecuteGraphPtr &graph, int64_t index) {
  for (const auto &node : graph->GetAllNodes()) {
    if (node->GetType() == "Data") {
      int64_t feed_index = std::numeric_limits<int64_t>::min();
      ge::AttrUtils::GetInt(node->GetOpDescPtr(), "index", feed_index);
      if (feed_index == index) {
        return node;
      }
    }
  }
  return nullptr;
}

/*
 *         NetOutput
 *      /   |    \    \
 *  Foo0   Bar0  Foo1  Bar1   dummy
 *     |     /      |   /       |
 *SplitTensor0   SplitTensor1---
 *   |               |          |
 * data0            data1-------
 */
bg::ExeGraph BuildGraph1() {
  auto data0 = bg::ValueHolder::CreateFeed(0);
  auto data1 = bg::ValueHolder::CreateFeed(1);
  auto splitTensor0s = bg::ValueHolder::CreateDataOutput("SplitDataTensor", {data0}, 2U);
  auto splitTensor1s = bg::ValueHolder::CreateDataOutput("SplitDataTensor", {data1}, 2U);

  auto foo0 = bg::ValueHolder::CreateSingleDataOutput("foo0", {splitTensor0s[0]});
  auto foo1 = bg::ValueHolder::CreateSingleDataOutput("foo1", {splitTensor1s[0]});

  auto bar0 = bg::ValueHolder::CreateSingleDataOutput("bar0", {splitTensor0s[1]});
  auto bar1 = bg::ValueHolder::CreateSingleDataOutput("bar1", {splitTensor1s[1]});

  auto dummy = bg::ValueHolder::CreateSingleDataOutput("dummy", {data1});
  bg::ValueHolder::AddDependency(splitTensor0s[0], dummy);
  bg::ValueHolder::AddDependency(dummy, foo0);

  auto main_frame = bg::ValueHolder::PopGraphFrame({foo0, bar0, foo1, bar1}, {}, "NetOutput");
  auto root_frame = bg::ValueHolder::PopGraphFrame();

  return bg::ExeGraph(root_frame->GetExecuteGraph());
}
}  // namespace
class CachedExecutionDataBuilderUT : public bg::BgTestAutoCreate3StageFrame {};

/*
 *         NetOutput
 *      /   |    \    \
 *  Foo0   Bar0  Foo1  Bar1
 *     |     /      |   /
 *SplitTensor0   SplitTensor1
 *   |               |     
 * data0            data1
 * 
 * 若executor_type为host_cache，
 */
TEST_F(CachedExecutionDataBuilderUT, CachedExecutionData_Ok) {
  setenv("HOST_CACHE_CAPACITY", "20", 1);
  auto exe_graph = BuildGraph1();
  auto mld = ExeGraphModelLevelDataFaker(exe_graph.GetMainGraph()->shared_from_this()).Build();
  GertRuntimeStub stub;
  stub.GetKernelStub().AllKernelRegisteredAndSuccess();

  ExeGraphExecutor executor;

  ASSERT_EQ(GraphExecutorBuilder({reinterpret_cast<ContinuousBuffer *>(mld.compute_node_info.get()),
                                  reinterpret_cast<ContinuousBuffer *>(mld.kernel_extend_info.get())},
                                 exe_graph.GetMainGraph()->shared_from_this(), &mld.symbols_to_value)
                .Build(ExecutorType::kHostCache, executor),
            ge::GRAPH_SUCCESS);

  auto execution_data_with_cm = reinterpret_cast<const CachedExecutionDataWithCM *>(executor.GetExecutionData());
  ASSERT_NE(execution_data_with_cm, nullptr);

  auto execution_data = execution_data_with_cm->cache_ed.topo_ed;

  auto foo0 = ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph.GetMainGraph().get(), "foo0");
  auto foo1 = ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph.GetMainGraph().get(), "foo1");
  auto bar0 = ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph.GetMainGraph().get(), "bar0");
  auto bar1 = ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph.GetMainGraph().get(), "bar1");
  auto data0 = FindData(exe_graph.GetMainGraph(), 0);
  auto data1 = FindData(exe_graph.GetMainGraph(), 1);
  auto netoutput = ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph.GetMainGraph().get(), "NetOutput");
  ASSERT_NE(foo0, nullptr);
  ASSERT_NE(foo1, nullptr);
  ASSERT_NE(bar0, nullptr);
  ASSERT_NE(bar1, nullptr);
  ASSERT_NE(data0, nullptr);
  ASSERT_NE(data1, nullptr);
  ASSERT_NE(netoutput, nullptr);

  std::vector<std::string> expect_exe_node_seq = {"SplitDataTensor", "SplitDataTensor", "foo0", "foo1", "bar0", "bar1", "dummy"};
  ASSERT_EQ(execution_data.base_ed.node_num, expect_exe_node_seq.size());
  // check topo seq
  for (size_t i = 0; i < execution_data.base_ed.node_num; ++i) {
    EXPECT_STREQ(static_cast<const KernelExtendInfo *>(execution_data.base_ed.nodes[i]->context.kernel_extend_info)->GetKernelType(),
               expect_exe_node_seq[i].c_str());
  }

  // check indgree
  std::vector<int32_t> expect_exe_node_indegree = {0, 0, 2, 1, 1, 1, 1};
  for (size_t i = 0; i < execution_data.base_ed.node_num; ++i) {
    EXPECT_EQ(execution_data.node_indegrees[i], expect_exe_node_indegree[i]);
    EXPECT_EQ(execution_data.node_indegrees_backup[i], expect_exe_node_indegree[i]);
  }

  // check start nodes
  ASSERT_EQ(execution_data.start_num, 2U);
  //ASSERT_EQ(execution_data.start_nodes[0], execution_data.base_ed.nodes[0]);

  // check frozen indegree
  auto cached_execution_data = execution_data_with_cm->cache_ed;
  std::vector<int32_t> expect_node_frozen_indegree = {0, 0, 2, 0, 1, 1, 1};
  for (size_t i = 0; i < execution_data.base_ed.node_num; ++i) {
    EXPECT_EQ(cached_execution_data.node_frozen_indegrees[i], expect_node_frozen_indegree[i]);
  }
  // check cache id
  EXPECT_EQ(cached_execution_data.cache_id, __UINT32_MAX__);

  // check cache capacity
  EXPECT_EQ(execution_data_with_cm->cache_capacity, 21);

  // check runtime_cache_module can work
 
  unsetenv("HOST_CACHE_CAPACITY");
}
TEST_F(CachedExecutionDataBuilderUT, CacheCapacityEnv_not_ok) {
  // 1. env not exist
  auto exe_graph = BuildGraph1();
  auto mld = ExeGraphModelLevelDataFaker(exe_graph.GetMainGraph()).Build();
  GertRuntimeStub stub;
  stub.GetKernelStub().AllKernelRegisteredAndSuccess();

  ExeGraphExecutor executor;

  ASSERT_EQ(GraphExecutorBuilder({reinterpret_cast<ContinuousBuffer *>(mld.compute_node_info.get()),
                                  reinterpret_cast<ContinuousBuffer *>(mld.kernel_extend_info.get())},
                                 exe_graph.GetMainGraph(), &mld.symbols_to_value)
                .Build(ExecutorType::kHostCache, executor),
            ge::PARAM_INVALID);
  // 2. env not integer
  setenv("HOST_CACHE_CAPACITY", "aa", 1);
  ASSERT_EQ(GraphExecutorBuilder({reinterpret_cast<ContinuousBuffer *>(mld.compute_node_info.get()),
                                  reinterpret_cast<ContinuousBuffer *>(mld.kernel_extend_info.get())},
                                 exe_graph.GetMainGraph(), &mld.symbols_to_value)
                .Build(ExecutorType::kHostCache, executor),
            ge::PARAM_INVALID);
  // 3. env is 0
  setenv("HOST_CACHE_CAPACITY", "0", 1);
  ASSERT_EQ(GraphExecutorBuilder({reinterpret_cast<ContinuousBuffer *>(mld.compute_node_info.get()),
                                  reinterpret_cast<ContinuousBuffer *>(mld.kernel_extend_info.get())},
                                 exe_graph.GetMainGraph(), &mld.symbols_to_value)
                .Build(ExecutorType::kHostCache, executor),
            ge::PARAM_INVALID);
  unsetenv("HOST_CACHE_CAPACITY");
}
}  // namespace gert
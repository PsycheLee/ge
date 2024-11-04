/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "core/executor/host_cache/cache_module/graph_execution_cache_module.h"
#include "common/share_graph.h"
#include "runtime/model_v2_executor.h"
#include "lowering/model_converter.h"
#include "lowering/graph_converter.h"
#include "faker/global_data_faker.h"
#include "faker/fake_value.h"
#include "common/checker.h"

using namespace ge;
namespace gert {
namespace {
constexpr size_t kArgCount = static_cast<size_t>(ExecuteArgIndex::kNum);
std::vector<std::shared_ptr<ModelV2Executor>> CreateExecutors(size_t executor_num) {
  auto graph = ShareGraph::BuildReshapeGraph();
  graph->TopologicalSorting();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).Build();
  ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
  model_desc_holder.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
  auto graph_convert = GraphConverter().SetModelDescHolder(&model_desc_holder);
  auto exe_graph = graph_convert.ConvertComputeGraphToExecuteGraph(graph, global_data);

  std::vector<std::shared_ptr<ModelV2Executor>> executor_vec;
  std::unique_ptr<ModelV2Executor>model_executor;
  for (size_t i = 0U; i < executor_num; ++i) {
    model_executor = ModelV2Executor::Create(exe_graph, root_model);
    executor_vec.emplace_back(std::move(model_executor));
  }
  return executor_vec;
}
std::vector<shared_ptr<CachedExecutionData>> CreateCachedExecutionDatas(
    const std::vector<std::shared_ptr<ModelV2Executor>> &model_executors, std::vector<FakeTensors> &inputs_list) {
  std::vector<shared_ptr<CachedExecutionData>> cached_ed_vec;
  for (size_t i = 0U; i < model_executors.size(); ++i) {
    auto main_executor = model_executors[i]->GetExeGraphExecutor(SubExeGraphType::kMainExeGraph);

    main_executor->SpecifyInputs(reinterpret_cast<void *const *>(inputs_list[i].GetTensorList()), 0,
                                 inputs_list[i].size());

    auto main_ed = main_executor->GetExecutionData();
    auto topo_ed = std::make_unique<TopologicalExecutionData>();
    topo_ed->base_ed = *static_cast<const SequentialExecutionData *>(main_ed);

    auto cached_ed = std::make_shared<CachedExecutionData>();
    *cached_ed = {*topo_ed, static_cast<UINT32>(KInvalidCacheItemId), nullptr};
    cached_ed_vec.emplace_back(std::move(cached_ed));
  }
  return cached_ed_vec;
}
std::vector<gert::Shape> GetShapesFromExecutionData(const CachedExecutionData *ed) {
  std::vector<gert::Shape> shapes;
  auto input_values = ed->topo_ed.base_ed.input_values;
  auto input_num = ed->topo_ed.base_ed.input_num - kArgCount;
  for (size_t input_idx = 0U; input_idx < input_num; ++input_idx) {
    auto tensor = reinterpret_cast<gert::Chain *>(input_values[input_idx])->GetPointer<gert::Tensor>();
    shapes.push_back(tensor->GetStorageShape());
  }
  return shapes;
}
}
class GraphExecutionCacheModuleUT : public testing::Test {};

TEST_F(GraphExecutionCacheModuleUT, GetFreeCachedExecutionData_GetFirstFreeExecutionData_InitBy2ExecutionData) {
  TopologicalExecutionData topo_ed{};
  CachedExecutionData ed1{topo_ed, 1, nullptr};
  CachedExecutionData ed2{topo_ed, 2, nullptr};
  auto eds = new CachedExecutionData *[2];
  eds[0] = &ed1;
  eds[1] = &ed2;
  GraphExecutionCacheModule cm;
  cm.Initialize(eds, 2);
  auto free_ed = cm.GetFreeCachedExecutionData();
  EXPECT_EQ(free_ed, &ed1);
  cm.Finalize();
  delete []eds;
}

TEST_F(GraphExecutionCacheModuleUT, GetFreeCachedExecutionData_GetFirstFreeExecutionData_InitBy2Data) {
  size_t ed_num = 2U;
  auto model_executors = CreateExecutors(ed_num);
  std::vector<FakeTensors> inputs_vec;
  for (size_t i = 0U; i < ed_num; ++i) {
    std::initializer_list<int64_t> input_shape{static_cast<int64_t>(i + 1), 2048};
    auto inputs = FakeTensors(input_shape, 1U + kArgCount);
    inputs_vec.emplace_back(std::move(inputs));
  }
  auto cached_ed_vec = CreateCachedExecutionDatas(model_executors, inputs_vec);
  std::unique_ptr<CachedExecutionData*[]> cached_eds(new CachedExecutionData*[cached_ed_vec.size()]());
  for (size_t i = 0U; i < cached_ed_vec.size(); ++i) {
    cached_eds[i] = cached_ed_vec[i].get();
  }

  GraphExecutionCacheModule cm;
  cm.Initialize(cached_eds.get(), ed_num);
  auto free_ed = cm.GetFreeCachedExecutionData();
  EXPECT_EQ(free_ed, cached_eds[0]);
}

TEST_F(GraphExecutionCacheModuleUT, FindCache_GetNullptr_NoDataCached) {
  size_t ed_num = 2U;
  auto model_executors = CreateExecutors(ed_num);
  std::vector<FakeTensors> inputs_vec;
  for (size_t i = 0U; i < ed_num; ++i) {
    std::initializer_list<int64_t> input_shape{static_cast<int64_t>(i + 1), 2048};
    auto inputs = FakeTensors(input_shape, 1U);
    inputs_vec.emplace_back(std::move(inputs));
  }
  auto cached_ed_vec = CreateCachedExecutionDatas(model_executors, inputs_vec);
  std::unique_ptr<CachedExecutionData*[]> cached_eds(new CachedExecutionData*[cached_ed_vec.size()]());
  for (size_t i = 0U; i < cached_ed_vec.size(); ++i) {
    cached_eds[i] = cached_ed_vec[i].get();
  }

  GraphExecutionCacheModule cm;
  cm.Initialize(cached_eds.get(), ed_num);
  auto free_ed = cm.GetFreeCachedExecutionData();
  EXPECT_EQ(free_ed, cached_eds[0]);

  auto ed = cm.FindCache(free_ed);
  EXPECT_EQ(ed, nullptr);
}

TEST_F(GraphExecutionCacheModuleUT, AddCache_Failed_AddCacheOnce) {
  size_t ed_num = 2U;
  auto model_executors = CreateExecutors(ed_num);
  std::vector<FakeTensors> inputs_vec;
  for (size_t i = 0U; i < ed_num; ++i) {
    std::initializer_list<int64_t> input_shape{static_cast<int64_t>(i + 1), 2048};
    auto inputs = FakeTensors(input_shape, 1U);
    inputs_vec.emplace_back(std::move(inputs));
  }
  auto cached_ed_vec = CreateCachedExecutionDatas(model_executors, inputs_vec);
  std::unique_ptr<CachedExecutionData*[]> cached_eds(new CachedExecutionData*[cached_ed_vec.size()]());
  for (size_t i = 0U; i < cached_ed_vec.size(); ++i) {
    cached_eds[i] = cached_ed_vec[i].get();
  }

  GraphExecutionCacheModule cm;
  cm.Initialize(cached_eds.get(), ed_num);
  auto free_ed = cm.GetFreeCachedExecutionData();
  EXPECT_EQ(free_ed, cached_eds[0]);

  auto ret = cm.AddCache(free_ed);
  EXPECT_EQ(ret, ge::FAILED);
}

TEST_F(GraphExecutionCacheModuleUT, AddCache_1Fail2Success_AddCache3Times) {
  size_t ed_num = 2U;
  auto model_executors = CreateExecutors(ed_num);
  std::vector<FakeTensors> inputs_vec;
  for (size_t i = 0U; i < ed_num; ++i) {
    std::initializer_list<int64_t> input_shape{static_cast<int64_t>(i + 1), 2048};
    auto inputs = FakeTensors(input_shape, 1U);
    inputs_vec.emplace_back(std::move(inputs));
  }
  auto cached_ed_vec = CreateCachedExecutionDatas(model_executors, inputs_vec);
  std::unique_ptr<CachedExecutionData*[]> cached_eds(new CachedExecutionData*[cached_ed_vec.size()]());
  for (size_t i = 0U; i < cached_ed_vec.size(); ++i) {
    cached_eds[i] = cached_ed_vec[i].get();
  }

  GraphExecutionCacheModule cm;
  cm.Initialize(cached_eds.get(), ed_num);
  auto free_ed = cm.GetFreeCachedExecutionData();
  EXPECT_EQ(free_ed, cached_eds[0]);

  auto ret = cm.AddCache(free_ed);
  EXPECT_EQ(ret, ge::FAILED);
  ret = cm.AddCache(free_ed);
  EXPECT_EQ(ret, ge::SUCCESS);
  ret = cm.AddCache(free_ed);
  EXPECT_EQ(ret, ge::SUCCESS);
}

TEST_F(GraphExecutionCacheModuleUT, FindCache_GetMatchedCacheItem_FindAfterAdd) {
  size_t ed_num = 2U;
  auto model_executors = CreateExecutors(ed_num);
  std::vector<FakeTensors> inputs_vec;
  for (size_t i = 0U; i < ed_num; ++i) {
    std::initializer_list<int64_t> input_shape{static_cast<int64_t>(i + 1), 2048};
    auto inputs = FakeTensors(input_shape, 1U);
    inputs_vec.emplace_back(std::move(inputs));
  }
  auto cached_ed_vec = CreateCachedExecutionDatas(model_executors, inputs_vec);
  std::unique_ptr<CachedExecutionData*[]> cached_eds(new CachedExecutionData*[cached_ed_vec.size()]());
  for (size_t i = 0U; i < cached_ed_vec.size(); ++i) {
    cached_eds[i] = cached_ed_vec[i].get();
  }

  GraphExecutionCacheModule cm;
  cm.Initialize(cached_eds.get(), ed_num);
  auto free_ed = cm.GetFreeCachedExecutionData();
  EXPECT_EQ(free_ed, cached_eds[0]);

  auto find_ed = cm.FindCache(free_ed);
  EXPECT_EQ(find_ed, nullptr);

  auto ret = cm.AddCache(free_ed);
  EXPECT_EQ(ret, ge::FAILED);
  ret = cm.AddCache(free_ed);
  EXPECT_EQ(ret, ge::SUCCESS);

  find_ed = cm.FindCache(free_ed);
  ASSERT_NE(find_ed, nullptr);
  EXPECT_EQ(find_ed->cache_id, 0);
  EXPECT_EQ(GetShapesFromExecutionData(find_ed), GetShapesFromExecutionData(free_ed));
}

TEST_F(GraphExecutionCacheModuleUT, GetFreeCachedExecutionData_GetSecondData_GetAfterAddCacheTwice) {
  size_t ed_num = 2U;
  auto model_executors = CreateExecutors(ed_num);
  std::vector<FakeTensors> inputs_vec;
  for (size_t i = 0U; i < ed_num; ++i) {
    std::initializer_list<int64_t> input_shape{static_cast<int64_t>(i + 1), 2048};
    auto inputs = FakeTensors(input_shape, 1U);
    inputs_vec.emplace_back(std::move(inputs));
  }
  auto cached_ed_vec = CreateCachedExecutionDatas(model_executors, inputs_vec);
  std::unique_ptr<CachedExecutionData*[]> cached_eds(new CachedExecutionData*[cached_ed_vec.size()]());
  for (size_t i = 0U; i < cached_ed_vec.size(); ++i) {
    cached_eds[i] = cached_ed_vec[i].get();
  }

  GraphExecutionCacheModule cm;
  cm.Initialize(cached_eds.get(), ed_num);
  auto free_ed = cm.GetFreeCachedExecutionData();
  EXPECT_EQ(free_ed, cached_eds[0]);

  auto ret = cm.AddCache(free_ed);
  EXPECT_EQ(ret, ge::FAILED);
  ret = cm.AddCache(free_ed);
  EXPECT_EQ(ret, ge::SUCCESS);

  free_ed = cm.GetFreeCachedExecutionData();
  EXPECT_EQ(free_ed, cached_eds[1]);
}

TEST_F(GraphExecutionCacheModuleUT, DoAging_GetAgingData_GetAfterDoAging) {
  size_t ed_num = 2U;
  auto model_executors = CreateExecutors(ed_num);
  std::vector<FakeTensors> inputs_vec;
  for (size_t i = 0U; i < ed_num; ++i) {
    std::initializer_list<int64_t> input_shape{static_cast<int64_t>(i + 1), 2048};
    auto inputs = FakeTensors(input_shape, 1U);
    inputs_vec.emplace_back(std::move(inputs));
  }
  auto cached_ed_vec = CreateCachedExecutionDatas(model_executors, inputs_vec);
  std::unique_ptr<CachedExecutionData*[]> cached_eds(new CachedExecutionData*[cached_ed_vec.size()]());
  for (size_t i = 0U; i < cached_ed_vec.size(); ++i) {
    cached_eds[i] = cached_ed_vec[i].get();
  }

  GraphExecutionCacheModule cm;
  cm.Initialize(cached_eds.get(), ed_num);
  auto free_ed = cm.GetFreeCachedExecutionData();
  EXPECT_EQ(free_ed, cached_eds[0]);

  auto ret = cm.AddCache(free_ed);
  EXPECT_EQ(ret, ge::FAILED);
  ret = cm.AddCache(free_ed);
  EXPECT_EQ(ret, ge::SUCCESS);

  free_ed = cm.GetFreeCachedExecutionData();
  EXPECT_EQ(free_ed, cached_eds[1]);
  sleep(1);
  ret = cm.AddCache(free_ed);
  EXPECT_EQ(ret, ge::FAILED);
  ret = cm.AddCache(free_ed);  // Trigger DoAging after this time AddCache
  EXPECT_EQ(ret, ge::SUCCESS);

  free_ed = cm.GetFreeCachedExecutionData();
  EXPECT_EQ(free_ed, cached_eds[0]);
}
}  // namespace gert

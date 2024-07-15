/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <iostream>
#include "faker/fake_value.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_dump_utils.h"
#include "common/share_graph.h"
#include "lowering/graph_converter.h"
#include "faker/global_data_faker.h"
#include "runtime/model_v2_executor.h"
#include "common/bg_test.h"
#include "runtime/dev.h"
#include "kernel/memory/caching_mem_allocator.h"
#include "stub/gert_runtime_stub.h"
#include "faker/ge_model_builder.h"
#include "lowering/model_converter.h"
#include "mmpa/mmpa_api.h"
#include "securec.h"
#include "graph/operator_reg.h"
#include "graph/utils/op_desc_utils.h"
#include "framework/common/ge_types.h"
#include "runtime/gert_api.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "op_impl/sequence_op_impl.h"
#include "faker/aicpu_taskdef_faker.h"

using namespace ge;
namespace gert {
class AicpuGraphExecutorWithKernelUnitTest : public bg::BgTest {
 protected:
  void SetUp() override {
    bg::BgTest::SetUp();
    rtSetDevice(0);
  }
};

TEST_F(AicpuGraphExecutorWithKernelUnitTest, SplitToSequence_ExecuteSuccess) {
  DEF_GRAPH(g1) {
    CHAIN(NODE("x", "Data")->NODE("splitToSequence", "SplitToSequence")->NODE("NetOutput", "NetOutput"));
    CHAIN(NODE("split", "Data")->EDGE(0, 1)->NODE("splitToSequence", "SplitToSequence"));
  };
  auto graph = ToComputeGraph(g1);

  auto data1 = graph->FindNode("x");
  AttrUtils::SetInt(data1->GetOpDesc(), "index", 0);
  SetOpInfo(data1->GetOpDesc(), ge::FORMAT_ND, DT_INT8, {2, 6});

  auto data2 = graph->FindNode("split");
  AttrUtils::SetInt(data2->GetOpDesc(), "index", 1);
  SetOpInfo(data2->GetOpDesc(), ge::FORMAT_ND, DT_INT32, {2});

  auto splitToSequence = graph->FindNode("splitToSequence");
  splitToSequence->GetOpDesc()->MutableAllInputName() = {{"x", 0}, {"split", 1}};
  SetOpInfo(splitToSequence->GetOpDesc(), ge::FORMAT_ND, DT_INT32, {2});
  AttrUtils::SetInt(splitToSequence->GetOpDesc(), "axis", 1);
  AttrUtils::SetInt(splitToSequence->GetOpDesc(), "keep_dims", 1);

  auto noutput = graph->FindNode("NetOutput");
  gert::SetOpInfo(noutput->GetOpDesc(), ge::FORMAT_ND, DT_INT64, {-1, -1, 3, 4});

  graph->FindNode("NetOutput")->GetOpDesc()->SetSrcName({"splitToSequence"});
  graph->FindNode("NetOutput")->GetOpDesc()->SetSrcIndex({0});

  graph->TopologicalSorting();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).Build();
  ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
  model_desc_holder.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
  auto graph_convert = GraphConverter().SetModelDescHolder(&model_desc_holder);
  auto exe_graph = graph_convert.ConvertComputeGraphToExecuteGraph(graph, global_data);
  ASSERT_NE(exe_graph, nullptr);
  ASSERT_EQ(3, exe_graph->GetDirectNodesSize());
  ge::DumpGraph(exe_graph.get(), "E2EAddSplitGraph");

  auto model_executor = ModelV2Executor::Create(exe_graph, root_model);
  ASSERT_NE(model_executor, nullptr);
  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  memory::CachingMemAllocator allocator(0, RT_MEMORY_HBM);
  Shape x_shape({2,6});
  auto x_block = allocator.Malloc(100);
  vector<int8_t> x_val = {1,2,3,4,5,6,7,8,9,10,11,12};
  rtMemcpy(x_block->GetAddr(), 12, x_val.data(), 12, RT_MEMCPY_HOST_TO_DEVICE);

  Shape split_shape({2});
  auto split_block = allocator.Malloc(100);
  vector<int32_t> split_val = {4,2};
  rtMemcpy(split_block->GetAddr(), 8, split_val.data(), 8, RT_MEMCPY_HOST_TO_DEVICE);

  int64_t handle = 0;
  auto outputs = FakeTensors({}, 1, &handle);
  auto i0 = FakeValue<Tensor>(
      Tensor{{{2,6}, {2,6}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, kOnDeviceHbm, ge::DT_INT8, x_block->GetAddr()});
  auto i1 = FakeValue<Tensor>(
      Tensor{{{2}, {2}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, kOnDeviceHbm, ge::DT_INT32, split_block->GetAddr()});
  auto inputs = std::vector<Tensor *>({i0.holder.get(), i1.holder.get()});

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.data(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);
  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  x_block->Free();
  split_block->Free();
  allocator.Finalize();
  rtStreamDestroy(stream);
}

TEST_F(AicpuGraphExecutorWithKernelUnitTest, Aicpu_DTSTRING_ExecuteSuccess) {
  auto graph = ShareGraph::AicpuOpWithDTSTRINGGraph();
  graph->TopologicalSorting();
  GeModelBuilder builder(graph);
  AiCpuCCTaskDefFaker aicpu_task_def_faker;
  aicpu_task_def_faker.SetNeedMemcpy(false);
  auto ge_root_model = builder.AddTaskDef("AsString", aicpu_task_def_faker).BuildGeRootModel();

  bg::ValueHolder::PopGraphFrame();  // 不需要BgTest自带的Frame
  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);
  ASSERT_EQ(3, exe_graph->GetDirectNodesSize());
  auto model_executor = ModelV2Executor::Create(exe_graph, ge_root_model);
  ASSERT_NE(model_executor, nullptr);
  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  auto outputs = FakeTensors({16}, 1);
  auto inputs = FakeTensors({16}, 2);

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(), outputs.GetTensorList(),
                                    outputs.size()),
            ge::GRAPH_SUCCESS);
  ASSERT_EQ(outputs.at(0).GetShapeSize(), 16);
  rtStreamDestroy(stream);
}
}  // namespace gert

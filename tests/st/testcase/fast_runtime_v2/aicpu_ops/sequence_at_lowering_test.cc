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

using namespace ge;
namespace gert {
class AicpuGraphExecutorWithKernelUnitTest : public bg::BgTest {
 protected:
  void SetUp() override {
    bg::BgTest::SetUp();
    rtSetDevice(0);
  }
};

TEST_F(AicpuGraphExecutorWithKernelUnitTest, SequenceAt_ExecuteSuccess) {
  DEF_GRAPH(g1) {
    CHAIN(NODE("handle", "Data")->NODE("SequenceAt", "SequenceAt")->NODE("NetOutput", "NetOutput"));
    CHAIN(NODE("index", "Data")->EDGE(0, 1)->NODE("SequenceAt", "SequenceAt"));
  };
  auto graph = ToComputeGraph(g1);

  auto data1 = graph->FindNode("handle");
  AttrUtils::SetInt(data1->GetOpDesc(), "index", 0);
  SetOpInfo(data1->GetOpDesc(), ge::FORMAT_ND, DT_RESOURCE, {});

  auto data2 = graph->FindNode("index");
  AttrUtils::SetInt(data2->GetOpDesc(), "index", 1);
  SetOpInfo(data2->GetOpDesc(), ge::FORMAT_ND, DT_INT64, {});

  auto SequenceAt = graph->FindNode("SequenceAt");
  SequenceAt->GetOpDesc()->MutableAllInputName() = {{"handle", 0}, {"index", 1}};
  SetOpInfo(SequenceAt->GetOpDesc(), ge::FORMAT_ND, DT_INT64, {});

  auto noutput = graph->FindNode("NetOutput");
  gert::SetOpInfo(noutput->GetOpDesc(), ge::FORMAT_ND, DT_INT64, {-1});

  graph->FindNode("NetOutput")->GetOpDesc()->SetSrcName({"SequenceAt"});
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
  ge::DumpGraph(exe_graph.get(), "E2EAddSequenceAtGraph");

  auto model_executor = ModelV2Executor::Create(exe_graph, root_model);
  ASSERT_NE(model_executor, nullptr);
  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  auto allocator = memory::CachingMemAllocator::GetAllocator();
  auto mem_block = allocator->Malloc(20);
  auto outputs = FakeTensors({20}, 1, mem_block->GetAddr());
  outputs.GetTensorList()[0]->MutableTensorData().SetPlacement(kOnHost);

  auto i0 = FakeValue<Tensor>(Tensor{{{1}, {1}},
                                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                     kOnHost,
                                     ge::DT_RESOURCE,
                                     mem_block->GetAddr()});
  auto i1 = FakeValue<Tensor>(Tensor{{{1}, {1}},
                                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                     kOnHost,
                                     ge::DT_INT64,
                                     mem_block->GetAddr()});
  auto inputs = std::vector<Tensor *>({i0.holder.get(), i1.holder.get()});

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));    

  auto ret = model_executor->Execute({i3.value}, inputs.data(), inputs.size(),
                          reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size());
  std::cout << "SequenceAt ret = " << ret << std::endl;
  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  rtStreamDestroy(stream);
  mem_block->Free();
}


}  // namespace gert

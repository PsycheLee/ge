/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "faker/fake_value.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils_ex.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/graph_dump_utils.h"
#include "common/share_graph.h"
#include "lowering/graph_converter.h"
#include "faker/global_data_faker.h"
#include "runtime/model_v2_executor.h"
#include "common/bg_test.h"
#include "runtime/dev.h"
#include "kernel/memory/caching_mem_allocator.h"
#include "stub/gert_runtime_stub.h"
#include "op_impl/dynamic_rnn_impl.h"
#include "op_impl/data_flow_op_impl.h"
#include "register/op_impl_registry.h"

#include "securec.h"
#include "graph/operator_reg.h"
#include "graph/utils/op_desc_utils.h"

#include "check/executor_statistician.h"
#include "graph_builder/bg_infer_shape_range.h"
#include "common/helper/model_parser_base.h"
#include "graph/manager/graph_var_manager.h"
#include "faker/rt2_var_manager_faker.h"
#include "graph/manager/memory_manager.h"
#include "graph/manager/mem_manager.h"
#include "depends/runtime/src/runtime_stub.h"

using namespace ge;
namespace gert {
class StaticCompiledGraphTest : public bg::BgTest {
 protected:
  void SetUp() override {
    bg::BgTest::SetUp();
    rtSetDevice(0);
  }
  void TearDown() override {
    Test::TearDown();
    while (bg::ValueHolder::PopGraphFrame() != nullptr) {}
  }
};
TEST_F(StaticCompiledGraphTest, KnownSubgraph_ExecuteSuccess) {
  auto graph = ShareGraph::BuildWithKnownSubgraph();
  GertRuntimeStub stub;
  const auto back_options = ge::GetThreadLocalContext().GetAllGlobalOptions();
  auto new_options = back_options;
  new_options["ge.exec.frozenInputIndexes"] = "0;1";
  ge::GetThreadLocalContext().SetGlobalOption(new_options);  graph->TopologicalSorting();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto faker = GlobalDataFaker(root_model);
  auto global_data = faker.FakeWithoutHandleAiCore("Conv2d", false).Build();

  ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
  model_desc_holder.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
  auto graph_convert = GraphConverter().SetModelDescHolder(&model_desc_holder);
  auto exe_graph = graph_convert.ConvertComputeGraphToExecuteGraph(graph, global_data);
  ASSERT_NE(exe_graph, nullptr);
  ge::DumpGraph(exe_graph.get(), "E2EKnownSubgraphGraph");

  ASSERT_EQ(3, exe_graph->GetDirectNodesSize());

  auto model_executor = ModelV2Executor::Create(exe_graph, root_model);
  ASSERT_NE(model_executor, nullptr);
  auto ess = StartExecutorStatistician(model_executor);
  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  auto allocator = memory::CachingMemAllocator::GetAllocator();
  // pre alloc 1G memory
  auto mem_block = allocator->Malloc(2 * 2048);
  memset_s(const_cast<void *>(mem_block->GetAddr()), mem_block->GetSize(), 0, 2048 * 2);

  auto outputs = FakeTensors({2, 2}, 3, mem_block->GetAddr());
  auto inputs = FakeTensors({2, 2}, 1);

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

  ess->Clear();
  stub.GetSlogStub().SetLevel(DLOG_INFO);
  stub.GetSlogStub().Clear();
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);
  stub.GetSlogStub().FindLogEndswith(1, "CopyOutputData:base");
  ASSERT_TRUE(stub.GetSlogStub().FindInfoLogRegex("inputs address and size") != -1);
  ASSERT_TRUE(stub.GetSlogStub().FindInfoLogRegex("outputs address and size") != -1);

  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("PartitionedCall", "DavinciModelExecute"), 1);
  ASSERT_EQ(model_executor->ExecuteSync(inputs.GetTensorList(), inputs.size(),
                                        reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);
  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);

  rtStreamDestroy(stream);
  mem_block->Free();
  ge::GetThreadLocalContext().SetGlobalOption(back_options);
}

TEST_F(StaticCompiledGraphTest, KnownSubgraph_WithVariable_And_SubMemInfo_ExecuteSuccess) {
  auto graph = ShareGraph::BuildWithKnownSubgraph();

  auto parent_node = graph->FindNode(ge::PARTITIONEDCALL);
  auto sub_graph = ge::NodeUtils::GetSubgraph(*parent_node, 0U);
  ASSERT_NE(sub_graph, nullptr);
  // const --> Variable
  auto const1 = sub_graph->FindNode("const1");
  auto op_desc = const1->GetOpDesc();
  ge::OpDescUtilsEx::SetType(op_desc, "Variable");
  ge::TensorUtils::SetSize(*op_desc->MutableOutputDesc(0), 64);
  op_desc->SetOutputOffset({137438959572U});

  UtestRt2VarManager manager;
  Rt2VarManagerFaker rt2_var_manager_faker(manager);
  rt2_var_manager_faker.AddVar("const1", {2, 2});

  GertRuntimeStub fakeRuntime;
  graph->TopologicalSorting();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto faker = GlobalDataFaker(root_model);
  auto global_data = faker.FakeWithoutHandleAiCore("Conv2d", false).EnableSubMemInfo().Build();
  const uint64_t session_id = 1U;

  ge::VarManager::Instance(session_id)->Init(0, session_id, 0, 0);
  ge::VarManager::Instance(session_id)->SetVarMemLogicBase(137438959572U);
  VarManager::Instance(session_id)->SetAllocatedGraphId("const1", sub_graph->GetGraphID());

  ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
  model_desc_holder.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
  auto graph_convert = GraphConverter().SetModelDescHolder(&model_desc_holder);
  auto exe_graph = graph_convert.ConvertComputeGraphToExecuteGraph(graph, global_data);
  ASSERT_NE(exe_graph, nullptr);
  ge::DumpGraph(exe_graph.get(), "E2EKnownSubgraphGraph");

  ASSERT_EQ(3, exe_graph->GetDirectNodesSize());

  auto model_executor = ModelV2Executor::Create(exe_graph, root_model);
  ASSERT_NE(model_executor, nullptr);
  auto ess = StartExecutorStatistician(model_executor);

  auto rt_session = gert::RtSession(session_id);
  gert::OuterWeightMem weight = {nullptr, 0U};
  rt_session.SetVarManager(static_cast<RtVarManager *>(&manager));
  ModelLoadArg load_arg(&rt_session, weight);
  EXPECT_EQ(model_executor->Load(nullptr, load_arg), ge::GRAPH_SUCCESS);

  auto allocator = memory::CachingMemAllocator::GetAllocator();
  auto mem_block = allocator->Malloc(2048 * 2);
  memset_s(const_cast<void *>(mem_block->GetAddr()), mem_block->GetSize(), 0, 2048 * 2);

  auto outputs = FakeTensors({2, 2}, 3, mem_block->GetAddr());
  auto inputs = FakeTensors({2, 2}, 1);

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

  ess->Clear();
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("PartitionedCall", "DavinciModelExecute"), 1);
  ASSERT_EQ(model_executor->ExecuteSync(inputs.GetTensorList(), inputs.size(),
                                        reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);
  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);

  rtStreamDestroy(stream);
  mem_block->Free();
  VarManager::Instance(session_id)->FreeVarMemory();
}

/**
 * 用例描述: partitioned_call子图中的嵌套子图，内部子图父节点直连NetOutput
 *
 * 预置条件：
 * 1. 构造包含partitioned_call子图嵌套静态子图的计算图
 *
 * 测试步骤：
 * 1. 构造包含静态子图嵌套静态子图的计算图
 * 2. 转换为执行图
 *
 * 预期结果：
 * 1. 执行成功
 * 2. 根据日志校验静态子图的输出内存复用情况
 */
TEST_F(StaticCompiledGraphTest, KnownSubgraph_ExecuteSuccess_WithNestingSubGraph) {
  auto graph = ShareGraph::BuildWithNestingKnownSubgraph();
  GertRuntimeStub stub;
  graph->TopologicalSorting();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto faker = GlobalDataFaker(root_model);
  auto global_data = faker.FakeWithoutHandleAiCore("Conv2d", false).Build();

  stub.GetSlogStub().Clear();
  ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
  model_desc_holder.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
  auto graph_convert = GraphConverter().SetModelDescHolder(&model_desc_holder);
  auto exe_graph = graph_convert.ConvertComputeGraphToExecuteGraph(graph, global_data);
  ASSERT_NE(exe_graph, nullptr);
  stub.GetSlogStub().FindErrorLogEndsWith("Reuse info of static graph g2: outputs num: 3, no reuse outputs: [0, ], reuse outputs: [(1->0), (2->0), ], reuse inputs: [], reference outputs: []");
}

TEST_F(StaticCompiledGraphTest, MultiKnownSubgraph_ReuseStream_LoadSuccess) {
  g_runtime_stub_mock = "rtSupportModelStreamReuse";
  auto graph = ShareGraph::BuildWithMulitKnownSubgraphs();
  GertRuntimeStub stub;
  graph->TopologicalSorting();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto faker = GlobalDataFaker(root_model);
  auto global_data = faker.FakeWithoutHandleAiCore("Conv2d", false).Build();
  ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
  model_desc_holder.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
  auto graph_convert = GraphConverter().SetModelDescHolder(&model_desc_holder);
  auto exe_graph = graph_convert.ConvertComputeGraphToExecuteGraph(graph, global_data);
  ASSERT_NE(exe_graph, nullptr);

  auto model_executor = ModelV2Executor::Create(exe_graph, root_model);
  ASSERT_NE(model_executor, nullptr);
  (void)StartExecutorStatistician(model_executor);
  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);
  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  g_runtime_stub_mock = "";
}

TEST_F(StaticCompiledGraphTest, KnownSubgraph_WithGlobalWorkspace_ExecuteSuccess) {
  ge::GetThreadLocalContext().SetGraphOption({{"ge.exec.static_model_addr_fixed", "1"}});
  auto graph = ShareGraph::BuildWithKnownSubgraph();
  GertRuntimeStub stub;
  graph->TopologicalSorting();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto faker = GlobalDataFaker(root_model);
  auto global_data = faker.FakeWithoutHandleAiCore("Conv2d", false).Build();

  ModelDescHolder model_desc_holder;
  model_desc_holder.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
  auto graph_convert = GraphConverter().SetModelDescHolder(&model_desc_holder);
  global_data.SetStaicModelWsSize(0U);
  auto exe_graph = graph_convert.ConvertComputeGraphToExecuteGraph(graph, global_data);
  ASSERT_NE(exe_graph, nullptr);

  ASSERT_EQ(3, exe_graph->GetDirectNodesSize());

  auto model_executor = ModelV2Executor::Create(exe_graph, root_model);
  ASSERT_NE(model_executor, nullptr);
  auto ess = StartExecutorStatistician(model_executor);
  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("PartitionedCall", "DavinciModelCreateV2"), 1);

  auto allocator = memory::CachingMemAllocator::GetAllocator();
  // pre alloc 1G memory
  auto mem_block = allocator->Malloc(2048 * 2);
  memset_s(const_cast<void *>(mem_block->GetAddr()), mem_block->GetSize(), 0, 2048 * 2);

  auto outputs = FakeTensors({2, 2}, 3, mem_block->GetAddr());
  auto inputs = FakeTensors({2, 2}, 1);

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

  ess->Clear();
  stub.GetSlogStub().SetLevel(DLOG_INFO);
  stub.GetSlogStub().Clear();
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);
  stub.GetSlogStub().FindLogEndswith(1, "CopyOutputData:base");
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("PartitionedCall", "DavinciModelExecute"), 1);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("PartitionedCall", "DavinciModelUpdateWorkspaces"), 0);
  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);

  rtStreamDestroy(stream);
  mem_block->Free();
  ge::GetThreadLocalContext().SetGraphOption({{}});
}
}  // namespace gert

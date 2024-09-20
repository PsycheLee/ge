/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "common/bg_test.h"
#include "common/share_graph.h"
#include "faker/aicore_taskdef_faker.h"
#include "faker/hccl_taskdef_faker.h"
#include "faker/aicpu_taskdef_faker.h"
#include "faker/fake_value.h"
#include "faker/ge_model_builder.h"
#include "stub/gert_runtime_stub.h"
#include "framework/common/types.h"
#include "lowering/model_converter.h"
#include "aicpu/common/aicpu_task_struct.h"
#include "depends/profiler/src/profiling_test_util.h"
#include "faker/global_data_faker.h"
#include "lowering/graph_converter.h"
#include "runtime/model_v2_executor.h"
#include "common/global_variables/diagnose_switch.h"
#include "macro_utils/dt_public_scope.h"
#include "subscriber/dumper/executor_dumper.h"
#include "graph/utils/graph_dump_utils.h"
#include "engine/ffts_plus/converter/sgt_plugin_manager.h"
#include "graph_tuner/rt2_src/graph_tunner_rt2_stub.h"
#include "macro_utils/dt_public_unscope.h"
#include "framework/ge_runtime_stub/include/common/dump_checker.h"
#include "engine/ffts_plus/converter/ffts_plus_proto_transfer.h"
#include "faker/kernel_run_context_facker.h"

namespace gert {
class DynamicShapeDumpST : public bg::BgTest {
  void SetUp() {}
 public:
  void BuildSingleOpExecutor(std::unique_ptr<ModelV2Executor> &model_executor, LoweringOption option={}) {
    while (bg::ValueHolder::PopGraphFrame() != nullptr) {}
    auto graph = ShareGraph::BuildSingleNodeGraph();
    graph->TopologicalSorting();
    GeModelBuilder builder(graph);
    auto add_node = graph->FindFirstNodeMatchType("Add");
    ge::AttrUtils::SetBool(add_node->GetOpDesc(), ge::GLOBALWORKSPACE_TYPE, true);
    ge::AttrUtils::SetInt(add_node->GetOpDesc(), ge::ATTR_NAME_IMPLY_TYPE, 1);
    auto ge_root_model = builder.AddTaskDef("Add", AiCoreTaskDefFaker("AddStubBin").WithHandle()).BuildGeRootModel();
    auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model, option, nullptr, nullptr, nullptr);
    ASSERT_NE(exe_graph, nullptr);
    ASSERT_EQ(3, exe_graph->GetDirectNodesSize());
    GertRuntimeStub fakeRuntime;
    fakeRuntime.GetKernelStub().StubTiling();
    ge::AttrUtils::SetBool(graph,  ge::ATTR_SINGLE_OP_SCENE, true);
    ge::ModelData model_data{};
    ge_root_model->SetModelName("test_model");
    model_data.om_name = "test";
    model_executor = ModelV2Executor::Create(exe_graph, model_data, ge_root_model);
    ASSERT_NE(model_executor, nullptr);
    // turn off profiling to prevent other cases from being affected
    ge::diagnoseSwitch::DisableProfiling();
  }

  void BuildHcclSingleOpExecutor(std::unique_ptr<ModelV2Executor> &model_executor, LoweringOption option={}) {
    while (bg::ValueHolder::PopGraphFrame() != nullptr) {}
    auto graph = ShareGraph::BuildSingleNodeGraph();
    graph->TopologicalSorting();
    GeModelBuilder builder(graph);
    auto ge_root_model = builder.AddTaskDef("Add", AiCoreTaskDefFaker("AddStubBin").WithHandle()).BuildGeRootModel();
    auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model, option, nullptr, nullptr, nullptr);
    ASSERT_NE(exe_graph, nullptr);
    ASSERT_EQ(3, exe_graph->GetDirectNodesSize());
    GertRuntimeStub fakeRuntime;
    fakeRuntime.GetKernelStub().StubTiling();
    ge::AttrUtils::SetBool(graph,  ge::ATTR_SINGLE_OP_SCENE, true);
    ge::ModelData model_data{};
    ge_root_model->SetModelName("test_model");
    model_data.om_name = "test";
    model_executor = ModelV2Executor::Create(exe_graph, model_data, ge_root_model);
    auto execution_data = reinterpret_cast<const ExecutionData *>(model_executor->GetExeGraphExecutor(kMainExeGraph)->GetExecutionData());
    for (size_t i = 0UL; i < execution_data->base_ed.node_num; ++i) {
      auto kernel_extend_info = const_cast<KernelExtendInfo *>(reinterpret_cast<const KernelExtendInfo *>(
        execution_data->base_ed.nodes[i]->context.kernel_extend_info));
      if (IsAiCoreLaunchNode(kernel_extend_info->GetKernelType())) {
        dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
        GELOGI("[Dumper] SetKernelType LaunchHcomKernel");
        dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);
        kernel_extend_info->SetKernelType("LaunchHcomKernel");
      }
    }
    ASSERT_NE(model_executor, nullptr);
    // turn off profiling to prevent other cases from being affected
    ge::diagnoseSwitch::DisableProfiling();
  }
  
  void BuildAclnnSingleOpExecutor(std::unique_ptr<ModelV2Executor> &model_executor, LoweringOption option={}) {
    while (bg::ValueHolder::PopGraphFrame() != nullptr) {}
    auto graph = ShareGraph::BuildSingleNodeGraph();
    graph->TopologicalSorting();
    GeModelBuilder builder(graph);
    auto add_node = graph->FindFirstNodeMatchType("Add");
    ge::AttrUtils::SetBool(add_node->GetOpDesc(), ge::GLOBALWORKSPACE_TYPE, true);
    ge::AttrUtils::SetInt(add_node->GetOpDesc(), ge::ATTR_NAME_IMPLY_TYPE, 1);
    auto ge_root_model = builder.AddTaskDef("Add", AiCoreTaskDefFaker("AddStubBin").WithHandle()).BuildGeRootModel();
    auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model, option, nullptr, nullptr, nullptr);
    ASSERT_NE(exe_graph, nullptr);
    ASSERT_EQ(3, exe_graph->GetDirectNodesSize());
    GertRuntimeStub fakeRuntime;
    fakeRuntime.GetKernelStub().StubTiling();
    ge::AttrUtils::SetBool(graph,  ge::ATTR_SINGLE_OP_SCENE, true);
    ge::ModelData model_data{};
    ge_root_model->SetModelName("test_model");
    model_data.om_name = "test";
    model_executor = ModelV2Executor::Create(exe_graph, model_data, ge_root_model);
    auto execution_data = reinterpret_cast<const ExecutionData *>(model_executor->GetExeGraphExecutor(kMainExeGraph)->GetExecutionData());
    for (size_t i = 0UL; i < execution_data->base_ed.node_num; ++i) {
      const_cast<KernelExtendInfo *>(reinterpret_cast<const KernelExtendInfo *>(
        execution_data->base_ed.nodes[i]->context.kernel_extend_info))->SetKernelType("ExecuteOpFunc");
    }
    ASSERT_NE(model_executor, nullptr);
    // turn off profiling to prevent other cases from being affected
    ge::diagnoseSwitch::DisableProfiling();
  }

  void BuildWorkSpaceExecutor(std::unique_ptr<ModelV2Executor> &model_executor) {
    const auto SetUnknownOpKernelForNoTiling = [](const ge::ComputeGraph::Vistor<ge::NodePtr> &all_nodes) {
      for (const auto &node : all_nodes) {
        const auto op_desc = node->GetOpDesc();
        auto type = op_desc->GetType();
        if (op_desc->GetType() == ge::ADD) {
          op_desc->SetOpKernelLibName("aicpu_ascend_kernel");
          op_desc->SetWorkspace(vector<int64_t>{32});
          std::vector<int64_t> tvm_workspace_memory_type = {ge::AicpuWorkSpaceType::CUST_LOG};
          ge::AttrUtils::SetListInt(op_desc, ge::ATTR_NAME_AICPU_WORKSPACE_TYPE, tvm_workspace_memory_type);
          op_desc->SetWorkspaceBytes(vector<int64_t>{32});
        }
      }
    };

    auto graph = ShareGraph::BuildSingleNodeGraph();
    graph->TopologicalSorting();
    SetUnknownOpKernelForNoTiling(graph->GetAllNodes());
    GeModelBuilder builder(graph);
    AiCpuCCTaskDefFaker aicpu_task_def_faker;
    auto ge_root_model = builder.AddTaskDef("Add", aicpu_task_def_faker.SetNeedMemcpy(true)).BuildGeRootModel();

    bg::ValueHolder::PopGraphFrame();  // 不需要BgTest自带的Frame
    auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
    ASSERT_NE(exe_graph, nullptr);
    ASSERT_EQ(3, exe_graph->GetDirectNodesSize());
    ge::DumpGraph(exe_graph.get(), "E2EAddGraph");

    model_executor = ModelV2Executor::Create(exe_graph, ge_root_model);
    ASSERT_NE(model_executor, nullptr);
    // turn off profiling to prevent other cases from being affected
    ge::diagnoseSwitch::DisableProfiling();
  }

  void BuildGraphExecutor(std::unique_ptr<ModelV2Executor> &model_executor, LoweringOption option={}) {
    while (bg::ValueHolder::PopGraphFrame() != nullptr) {}
    auto graph = ShareGraph::BuildTwoAddNodeGraph();
    graph->TopologicalSorting();
    GeModelBuilder builder(graph);
    auto add_node = graph->FindFirstNodeMatchType("Add");
    ge::AttrUtils::SetBool(add_node->GetOpDesc(), ge::GLOBALWORKSPACE_TYPE, true);
    ge::AttrUtils::SetInt(add_node->GetOpDesc(), ge::ATTR_NAME_IMPLY_TYPE, 1);
    auto ge_root_model = builder.AddTaskDef("Add", AiCoreTaskDefFaker("AddStubBin").WithHandle()).BuildGeRootModel();
    auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model, option, nullptr, nullptr, nullptr);
    ASSERT_NE(exe_graph, nullptr);
    ASSERT_EQ(3, exe_graph->GetDirectNodesSize());
    GertRuntimeStub fakeRuntime;
    fakeRuntime.GetKernelStub().StubTiling();
    ge::ModelData model_data{};
    ge_root_model->SetModelName("test_model");
    model_data.om_name = "test";
    model_executor = ModelV2Executor::Create(exe_graph, model_data, ge_root_model);
    ASSERT_NE(model_executor, nullptr);
    // turn off profiling to prevent other cases from being affected
    ge::diagnoseSwitch::DisableProfiling();
  }

  void BuildHcclGraphExecutor(std::unique_ptr<ModelV2Executor> &model_executor, LoweringOption option={}) {
    while (bg::ValueHolder::PopGraphFrame() != nullptr) {}
    auto graph = ShareGraph::BuildTwoAddNodeGraph();
    graph->TopologicalSorting();
    GeModelBuilder builder(graph);
    auto ge_root_model = builder.AddTaskDef("Add", AiCoreTaskDefFaker("AddStubBin").WithHandle()).BuildGeRootModel();
    auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model, option, nullptr, nullptr, nullptr);
    ASSERT_NE(exe_graph, nullptr);
    ASSERT_EQ(3, exe_graph->GetDirectNodesSize());
    GertRuntimeStub fakeRuntime;
    fakeRuntime.GetKernelStub().StubTiling();
    ge::ModelData model_data{};
    ge_root_model->SetModelName("test_model");
    model_data.om_name = "test";
    model_executor = ModelV2Executor::Create(exe_graph, model_data, ge_root_model);
    auto execution_data = reinterpret_cast<const ExecutionData *>(model_executor->GetExeGraphExecutor(kMainExeGraph)->GetExecutionData());
    for (size_t i = 0UL; i < execution_data->base_ed.node_num; ++i) {
      auto kernel_extend_info = const_cast<KernelExtendInfo *>(reinterpret_cast<const KernelExtendInfo *>(
        execution_data->base_ed.nodes[i]->context.kernel_extend_info));
      if (IsAiCoreLaunchNode(kernel_extend_info->GetKernelType())) {
        dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
        GELOGI("[Dumper] SetKernelType LaunchHcomKernel");
        dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);
        kernel_extend_info->SetKernelType("LaunchHcomKernel");
      }
    }
    ASSERT_NE(model_executor, nullptr);
    // turn off profiling to prevent other cases from being affected
    ge::diagnoseSwitch::DisableProfiling();
  }

  void BuildAclnnGraphOpExecutor(std::unique_ptr<ModelV2Executor> &model_executor, LoweringOption option={}) {
    while (bg::ValueHolder::PopGraphFrame() != nullptr) {}
    auto graph = ShareGraph::BuildTwoAddNodeGraph();
    graph->TopologicalSorting();
    GeModelBuilder builder(graph);
    auto add_node = graph->FindFirstNodeMatchType("Add");
    ge::AttrUtils::SetBool(add_node->GetOpDesc(), ge::GLOBALWORKSPACE_TYPE, true);
    ge::AttrUtils::SetInt(add_node->GetOpDesc(), ge::ATTR_NAME_IMPLY_TYPE, 1);
    auto ge_root_model = builder.AddTaskDef("Add", AiCoreTaskDefFaker("AddStubBin").WithHandle()).BuildGeRootModel();
    auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model, option, nullptr, nullptr, nullptr);
    ASSERT_NE(exe_graph, nullptr);
    ASSERT_EQ(3, exe_graph->GetDirectNodesSize());
    GertRuntimeStub fakeRuntime;
    fakeRuntime.GetKernelStub().StubTiling();
    ge::ModelData model_data{};
    ge_root_model->SetModelName("test_model");
    model_data.om_name = "test";
    model_executor = ModelV2Executor::Create(exe_graph, model_data, ge_root_model);
    auto execution_data = reinterpret_cast<const ExecutionData *>(model_executor->GetExeGraphExecutor(kMainExeGraph)->GetExecutionData());
    for (size_t i = 0UL; i < execution_data->base_ed.node_num; ++i) {
      const_cast<KernelExtendInfo *>(reinterpret_cast<const KernelExtendInfo *>(
        execution_data->base_ed.nodes[i]->context.kernel_extend_info))->SetKernelType("ExecuteOpFunc");
    }
    ASSERT_NE(model_executor, nullptr);
    // turn off profiling to prevent other cases from being affected
    ge::diagnoseSwitch::DisableProfiling();
  }

 protected:
  void TearDown() {
    ge::diagnoseSwitch::MutableProfiling().SetEnableFlag(0);
    ge::diagnoseSwitch::MutableDumper().SetEnableFlag(0);
    GlobalDumper::GetInstance()->ClearInnerExceptionDumpers();
    GlobalProfilingWrapper::GetInstance()->Free();
    ge::DumpManager::GetInstance().RemoveDumpProperties(ge::kInferSessionId); // need clear otherwise can not emplace
  }
};

TEST_F(DynamicShapeDumpST, Dynamic_OverflowDump_Graph) {
  ge::diagnoseSwitch::EnableOverflowDump();
  mmSetEnv("SYNCSTREAM_OVERFLOW_RET", "aicore", 1);  // for rtStreamSynchronizeWithTimeout stub
  ge::DumpProperties dump_properties;
  dump_properties.InitInferOpDebug(); // open debug dump
  dump_properties.SetDumpMode("all");
  ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
  ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsOpDebugOpen(), true);

  std::unique_ptr<ModelV2Executor> model_executor;
  BuildGraphExecutor(model_executor);
  RtSession rt_session(ge::kInferSessionId);
  rtStream_t stream;
  auto dump_checker_stub = std::make_shared<ge::DumpCheckRuntimeStub>();
  ge::RuntimeStub::SetInstance(dump_checker_stub);
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  EXPECT_EQ(model_executor->Load({i3.value}, {&rt_session}), ge::GRAPH_SUCCESS);
  auto mem_block_1 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto mem_block_2 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto outputs = FakeTensors({2048}, 1, (void *)mem_block_1.get());
  auto inputs = FakeTensors({2048}, 2, (void *)mem_block_2.get());

  ASSERT_NE(model_executor->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
            reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()), ge::GRAPH_SUCCESS);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);

  // check dump task
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 3U);
  EXPECT_TRUE(dump_checker_stub->GetDumpChecker().CheckOpMappingInfoClear());
  dump_checker_stub->GetDumpChecker().ClearAllOpMappingInfos();

  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
            reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()), ge::GRAPH_SUCCESS);
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 3U);
  EXPECT_TRUE(dump_checker_stub->GetDumpChecker().CheckOpMappingInfoClear());

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableDumper();
  rtStreamDestroy(stream);
  ge::RuntimeStub::Reset();
  unsetenv("SYNCSTREAM_OVERFLOW_RET");
}

TEST_F(DynamicShapeDumpST, Dynamic_OverflowDump_SingleOp) {
  ge::diagnoseSwitch::EnableOverflowDump();
  mmSetEnv("SYNCSTREAM_OVERFLOW_RET", "aicore", 1);  // for rtStreamSynchronizeWithTimeout stub
  ge::DumpProperties dump_properties;
  dump_properties.InitInferOpDebug(); // open debug dump
  dump_properties.SetDumpMode("all");
  ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
  ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsOpDebugOpen(), true);

  std::unique_ptr<ModelV2Executor> model_executor;
  BuildSingleOpExecutor(model_executor);
  RtSession rt_session(ge::kInferSessionId);
  rtStream_t stream;
  auto dump_checker_stub = std::make_shared<ge::DumpCheckRuntimeStub>();
  ge::RuntimeStub::SetInstance(dump_checker_stub);
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  EXPECT_EQ(model_executor->Load({i3.value}, {&rt_session}), ge::GRAPH_SUCCESS);
  auto mem_block_1 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto mem_block_2 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto outputs = FakeTensors({2048}, 1, (void *)mem_block_1.get());
  auto inputs = FakeTensors({2048}, 2, (void *)mem_block_2.get());

  ASSERT_NE(model_executor->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);

  // check dump task
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 2U);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableDumper();
  rtStreamDestroy(stream);
  ge::RuntimeStub::Reset();
  unsetenv("SYNCSTREAM_OVERFLOW_RET");
}

TEST_F(DynamicShapeDumpST, Dynamic_OverflowDump_Hccl_Graph) {
  ge::diagnoseSwitch::EnableOverflowDump();
  mmSetEnv("SYNCSTREAM_OVERFLOW_RET", "aicore", 1);  // for rtStreamSynchronizeWithTimeout stub
  ge::DumpProperties dump_properties;
  dump_properties.InitInferOpDebug(); // open debug dump
  dump_properties.SetDumpMode("all");
  ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
  ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsOpDebugOpen(), true);

  std::unique_ptr<ModelV2Executor> model_executor;
  BuildHcclGraphExecutor(model_executor);
  RtSession rt_session(ge::kInferSessionId);
  rtStream_t stream;
  auto dump_checker_stub = std::make_shared<ge::DumpCheckRuntimeStub>();
  ge::RuntimeStub::SetInstance(dump_checker_stub);
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  EXPECT_EQ(model_executor->Load({i3.value}, {&rt_session}), ge::GRAPH_SUCCESS);
  auto mem_block_1 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto mem_block_2 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto outputs = FakeTensors({2048}, 1, (void *)mem_block_1.get());
  auto inputs = FakeTensors({2048}, 2, (void *)mem_block_2.get());

  ASSERT_NE(model_executor->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);

  // check dump task
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 1U);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableDumper();
  rtStreamDestroy(stream);
  ge::RuntimeStub::Reset();
  unsetenv("SYNCSTREAM_OVERFLOW_RET");
}

TEST_F(DynamicShapeDumpST, Dynamic_OverflowDump_Hccl_SingleOp) {
  ge::diagnoseSwitch::EnableOverflowDump();
  mmSetEnv("SYNCSTREAM_OVERFLOW_RET", "aicore", 1);  // for rtStreamSynchronizeWithTimeout stub
  ge::DumpProperties dump_properties;
  dump_properties.InitInferOpDebug(); // open debug dump
  dump_properties.SetDumpMode("all");
  ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
  ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsOpDebugOpen(), true);

  std::unique_ptr<ModelV2Executor> model_executor;
  BuildHcclSingleOpExecutor(model_executor);
  RtSession rt_session(ge::kInferSessionId);
  rtStream_t stream;
  auto dump_checker_stub = std::make_shared<ge::DumpCheckRuntimeStub>();
  ge::RuntimeStub::SetInstance(dump_checker_stub);
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  EXPECT_EQ(model_executor->Load({i3.value}, {&rt_session}), ge::GRAPH_SUCCESS);
  auto mem_block_1 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto mem_block_2 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto outputs = FakeTensors({2048}, 1, (void *)mem_block_1.get());
  auto inputs = FakeTensors({2048}, 2, (void *)mem_block_2.get());

  ASSERT_NE(model_executor->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);

  // check dump task
  // 暂不支持Hccl算子的溢出检测，所以仅有1个OpDebug任务
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 1U);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableDumper();
  rtStreamDestroy(stream);
  ge::RuntimeStub::Reset();
  unsetenv("SYNCSTREAM_OVERFLOW_RET");
}

TEST_F(DynamicShapeDumpST, Dynamic_OverflowDump_Aclnn_Graph) {
  ge::diagnoseSwitch::EnableOverflowDump();
  mmSetEnv("SYNCSTREAM_OVERFLOW_RET", "aicore", 1);  // for rtStreamSynchronizeWithTimeout stub
  ge::DumpProperties dump_properties;
  dump_properties.InitInferOpDebug(); // open debug dump
  dump_properties.SetDumpMode("all");
  ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
  ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsOpDebugOpen(), true);

  std::unique_ptr<ModelV2Executor> model_executor;
  BuildAclnnGraphOpExecutor(model_executor);
  RtSession rt_session(ge::kInferSessionId);
  rtStream_t stream;
  auto dump_checker_stub = std::make_shared<ge::DumpCheckRuntimeStub>();
  ge::RuntimeStub::SetInstance(dump_checker_stub);
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  EXPECT_EQ(model_executor->Load({i3.value}, {&rt_session}), ge::GRAPH_SUCCESS);
  auto mem_block_1 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto mem_block_2 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto outputs = FakeTensors({2048}, 1, (void *)mem_block_1.get());
  auto inputs = FakeTensors({2048}, 2, (void *)mem_block_2.get());

  ASSERT_NE(model_executor->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);

  // check dump task
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 3U);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableDumper();
  rtStreamDestroy(stream);
  ge::RuntimeStub::Reset();
  unsetenv("SYNCSTREAM_OVERFLOW_RET");
}

TEST_F(DynamicShapeDumpST, Dynamic_OverflowDump_Aclnn_SingleOP) {
  ge::diagnoseSwitch::EnableOverflowDump();
  mmSetEnv("SYNCSTREAM_OVERFLOW_RET", "aicore", 1);  // for rtStreamSynchronizeWithTimeout stub
  ge::DumpProperties dump_properties;
  dump_properties.InitInferOpDebug(); // open debug dump
  dump_properties.SetDumpMode("all");
  ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
  ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsOpDebugOpen(), true);

  std::unique_ptr<ModelV2Executor> model_executor;
  BuildAclnnSingleOpExecutor(model_executor);
  RtSession rt_session(ge::kInferSessionId);
  rtStream_t stream;
  auto dump_checker_stub = std::make_shared<ge::DumpCheckRuntimeStub>();
  ge::RuntimeStub::SetInstance(dump_checker_stub);
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  EXPECT_EQ(model_executor->Load({i3.value}, {&rt_session}), ge::GRAPH_SUCCESS);
  auto mem_block_1 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto mem_block_2 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto outputs = FakeTensors({2048}, 1, (void *)mem_block_1.get());
  auto inputs = FakeTensors({2048}, 2, (void *)mem_block_2.get());

  ASSERT_NE(model_executor->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);

  // check dump task
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 2U);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableDumper();
  rtStreamDestroy(stream);
  ge::RuntimeStub::Reset();
  unsetenv("SYNCSTREAM_OVERFLOW_RET");
}

TEST_F(DynamicShapeDumpST, Dynamic_OverflowDump_Ffts_Plus_Graph) {
  ge::diagnoseSwitch::EnableOverflowDump();
  ge::DumpProperties dump_properties;
  dump_properties.InitInferOpDebug(); // open debug dump
  dump_properties.SetDumpMode("all");
  ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
  ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsOpDebugOpen(), true);

  std::unique_ptr<ModelV2Executor> model_executor;
  NodeMemPara node_para;
  KernelRunContextHolder context_holder;
  rtStream_t stream_ = reinterpret_cast<void *>(0x12);
  size_t descBufLen = sizeof(rtFftsPlusComCtx_t) * static_cast<size_t>(10);
  size_t total_size = sizeof(TransTaskInfo) + descBufLen + sizeof(rtFftsPlusSqe_t);
  auto holder = ge::MakeUnique<uint8_t[]>(total_size);
  TransTaskInfo *pre_data_ptr = reinterpret_cast<TransTaskInfo *>(holder.get());
  size_t buf_offset = sizeof(rtFftsPlusSqe_t);
  pre_data_ptr->offsets[static_cast<size_t>(InfoStType::kDescBuf)] = buf_offset;
  pre_data_ptr->rt_task_info.descBufLen = descBufLen;
  pre_data_ptr->rt_task_info.descBuf = holder.get() + sizeof(TransTaskInfo);
  node_para.host_addr = pre_data_ptr;
  node_para.dev_addr = pre_data_ptr;
  uint32_t need_launch = 1;
  context_holder = KernelRunContextFaker()
                    .NodeName(std::move("test"))
                    .KernelIONum(2, 0)
                    .Inputs({reinterpret_cast<void *>(stream_), &node_para, &need_launch})
                    .KernelType("LaunchFFTSPlusTask")
                    .KernelName("LaunchFFTSPlusTask")
                    .Build();
  BuildGraphExecutor(model_executor);
  auto dumper = model_executor->GetSubscribers().MutableBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper);
  ge::Context dump_context;
  dump_context.context_id = 0;
  dump_context.thread_id = 0;
  auto &dump_unit1 = dumper->node_names_to_dump_units_["add1"];
  dump_unit1.context_list.emplace_back(dump_context);
  dump_unit1.need_overflow_dump = true;
  auto &dump_unit2 = dumper->node_names_to_dump_units_["add2"];
  dump_unit2.context_list.emplace_back(dump_context);
  dump_unit2.need_overflow_dump = true;
  auto execution_data = reinterpret_cast<const ExecutionData *>(model_executor->GetExeGraphExecutor(kMainExeGraph)->GetExecutionData());
  for (size_t i = 0UL; i < execution_data->base_ed.node_num; ++i) {
    auto kernel_extend_info = const_cast<KernelExtendInfo *>(reinterpret_cast<const KernelExtendInfo *>(
      execution_data->base_ed.nodes[i]->context.kernel_extend_info));
    if (IsAiCoreLaunchNode(kernel_extend_info->GetKernelType())) {
      dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
      GELOGI("[Dumper] SetKernelType LaunchFFTSPlusTask");
      const auto node_info = static_cast<const ComputeNodeInfo *>(execution_data->base_ed.nodes[i]->context.compute_node_info);
      memcpy(&(execution_data->base_ed.nodes[i]->context), context_holder.context,
        sizeof(KernelRunContext) + 2 * sizeof(AsyncAnyValue *));
      execution_data->base_ed.nodes[i]->context.compute_node_info = node_info;
      auto kernel_funcs = KernelRegistry::GetInstance().FindKernelFuncs("LaunchFFTSPlusTask");
      if (kernel_funcs != nullptr) {
        GELOGI("[Dumper] SetKernelFunc LaunchFFTSPlusTask, op: %s", node_info->GetNodeName());
        execution_data->base_ed.nodes[i]->func = reinterpret_cast<KernelFunc>(kernel_funcs->run_func);
      }
      dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);
    }
  }
  RtSession rt_session(ge::kInferSessionId);
  rtStream_t stream;
  auto dump_checker_stub = std::make_shared<ge::DumpCheckRuntimeStub>();
  ge::RuntimeStub::SetInstance(dump_checker_stub);
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  EXPECT_EQ(model_executor->Load({i3.value}, {&rt_session}), ge::GRAPH_SUCCESS);
  auto mem_block_1 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto mem_block_2 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto outputs = FakeTensors({2048}, 1, (void *)mem_block_1.get());
  auto inputs = FakeTensors({2048}, 2, (void *)mem_block_2.get());

  ASSERT_NE(model_executor->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);

  // check dump task
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 3U);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableDumper();
  rtStreamDestroy(stream);
  ge::RuntimeStub::Reset();
}

TEST_F(DynamicShapeDumpST, Dynamic_OverflowDump_Ffts_Plus_SingleOp) {
  ge::diagnoseSwitch::EnableOverflowDump();
  ge::DumpProperties dump_properties;
  dump_properties.InitInferOpDebug(); // open debug dump
  dump_properties.SetDumpMode("all");
  ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
  ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsOpDebugOpen(), true);

  std::unique_ptr<ModelV2Executor> model_executor;
  NodeMemPara node_para;
  KernelRunContextHolder context_holder;
  rtStream_t stream_ = reinterpret_cast<void *>(0x12);
  size_t descBufLen = sizeof(rtFftsPlusComCtx_t) * static_cast<size_t>(10);
  size_t total_size = sizeof(TransTaskInfo) + descBufLen + sizeof(rtFftsPlusSqe_t);
  auto holder = ge::MakeUnique<uint8_t[]>(total_size);
  TransTaskInfo *pre_data_ptr = reinterpret_cast<TransTaskInfo *>(holder.get());
  size_t buf_offset = sizeof(rtFftsPlusSqe_t);
  pre_data_ptr->offsets[static_cast<size_t>(InfoStType::kDescBuf)] = buf_offset;
  pre_data_ptr->rt_task_info.descBufLen = descBufLen;
  pre_data_ptr->rt_task_info.descBuf = holder.get() + sizeof(TransTaskInfo);
  node_para.host_addr = pre_data_ptr;
  node_para.dev_addr = pre_data_ptr;
  uint32_t need_launch = 1;
  context_holder = KernelRunContextFaker()
                    .NodeName(std::move("test"))
                    .KernelIONum(2, 0)
                    .Inputs({reinterpret_cast<void *>(stream_), &node_para, &need_launch})
                    .KernelType("LaunchFFTSPlusTask")
                    .KernelName("LaunchFFTSPlusTask")
                    .Build();
  BuildSingleOpExecutor(model_executor);
  auto dumper = model_executor->GetSubscribers().MutableBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper);
  auto &dump_unit = dumper->node_names_to_dump_units_["add1"];
  ge::Context dump_context;
  dump_context.context_id = 0;
  dump_context.thread_id = 0;
  dump_unit.context_list.emplace_back(dump_context);
  dump_unit.need_overflow_dump = true;
  auto execution_data = reinterpret_cast<const ExecutionData *>(model_executor->GetExeGraphExecutor(kMainExeGraph)->GetExecutionData());
  for (size_t i = 0UL; i < execution_data->base_ed.node_num; ++i) {
    auto kernel_extend_info = const_cast<KernelExtendInfo *>(reinterpret_cast<const KernelExtendInfo *>(
      execution_data->base_ed.nodes[i]->context.kernel_extend_info));
    if (IsAiCoreLaunchNode(kernel_extend_info->GetKernelType())) {
      dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
      GELOGI("[Dumper] SetKernelType LaunchFFTSPlusTask");
      const auto node_info = static_cast<const ComputeNodeInfo *>(execution_data->base_ed.nodes[i]->context.compute_node_info);
      memcpy(&(execution_data->base_ed.nodes[i]->context), context_holder.context,
        sizeof(KernelRunContext) + 2 * sizeof(AsyncAnyValue *));
      execution_data->base_ed.nodes[i]->context.compute_node_info = node_info;
      auto kernel_funcs = KernelRegistry::GetInstance().FindKernelFuncs("LaunchFFTSPlusTask");
      if (kernel_funcs != nullptr) {
        GELOGI("[Dumper] SetKernelFunc LaunchFFTSPlusTask, op: %s", node_info->GetNodeName());
        execution_data->base_ed.nodes[i]->func = reinterpret_cast<KernelFunc>(kernel_funcs->run_func);
      }
      dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);
    }
  }
  RtSession rt_session(ge::kInferSessionId);
  rtStream_t stream;
  auto dump_checker_stub = std::make_shared<ge::DumpCheckRuntimeStub>();
  ge::RuntimeStub::SetInstance(dump_checker_stub);
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  EXPECT_EQ(model_executor->Load({i3.value}, {&rt_session}), ge::GRAPH_SUCCESS);
  auto mem_block_1 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto mem_block_2 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto outputs = FakeTensors({2048}, 1, (void *)mem_block_1.get());
  auto inputs = FakeTensors({2048}, 2, (void *)mem_block_2.get());

  ASSERT_NE(model_executor->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);

  // check dump task
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 2U);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableDumper();
  rtStreamDestroy(stream);
  ge::RuntimeStub::Reset();
}

TEST_F(DynamicShapeDumpST, Dynamic_DataDump_Graph) {
  ge::diagnoseSwitch::EnableDataDump();
  ge::DumpProperties dump_properties;
  dump_properties.SetDumpStatus("on"); // open data dump
  dump_properties.SetDumpMode("all");
  dump_properties.AddPropertyValue(ge::DUMP_LAYER_OP_MODEL, {"add1", "add2"});
  ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
  ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsDumpOpen(), true);

  std::unique_ptr<ModelV2Executor> model_executor;
  BuildGraphExecutor(model_executor);
  RtSession rt_session(ge::kInferSessionId);
  rtStream_t stream;
  auto dump_checker_stub = std::make_shared<ge::DumpCheckRuntimeStub>();
  ge::RuntimeStub::SetInstance(dump_checker_stub);
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  EXPECT_EQ(model_executor->Load({i3.value}, {&rt_session}), ge::GRAPH_SUCCESS);
  auto mem_block_1 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto mem_block_2 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto outputs = FakeTensors({2048}, 1, (void *)mem_block_1.get());
  auto inputs = FakeTensors({2048}, 2, (void *)mem_block_2.get());

  ASSERT_NE(model_executor->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
            reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()), ge::GRAPH_SUCCESS);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);

  // check dump task
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 2U);
  dump_checker_stub->GetDumpChecker().ClearAllOpMappingInfos();

  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
            reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()), ge::GRAPH_SUCCESS);
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 2U);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableDumper();
  rtStreamDestroy(stream);
  ge::RuntimeStub::Reset();
}

TEST_F(DynamicShapeDumpST, Dynamic_DataDump_SingleOp) {
  ge::diagnoseSwitch::EnableDataDump();
  ge::DumpProperties dump_properties;
  dump_properties.SetDumpStatus("on"); // open data dump
  dump_properties.SetDumpMode("all");
  dump_properties.AddPropertyValue(ge::DUMP_LAYER_OP_MODEL, {"add1"});
  ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
  ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsDumpOpen(), true);

  std::unique_ptr<ModelV2Executor> model_executor;
  BuildSingleOpExecutor(model_executor);
  RtSession rt_session(ge::kInferSessionId);
  rtStream_t stream;
  auto dump_checker_stub = std::make_shared<ge::DumpCheckRuntimeStub>();
  ge::RuntimeStub::SetInstance(dump_checker_stub);
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  EXPECT_EQ(model_executor->Load({i3.value}, {&rt_session}), ge::GRAPH_SUCCESS);
  auto mem_block_1 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto mem_block_2 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto outputs = FakeTensors({2048}, 1, (void *)mem_block_1.get());
  auto inputs = FakeTensors({2048}, 2, (void *)mem_block_2.get());

  ASSERT_NE(model_executor->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);

  // check dump task
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 1U);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableDumper();
  rtStreamDestroy(stream);
  ge::RuntimeStub::Reset();
}

TEST_F(DynamicShapeDumpST, Dynamic_DataDump_Hccl_Graph) {
  ge::diagnoseSwitch::EnableDataDump();
  ge::DumpProperties dump_properties;
  dump_properties.SetDumpStatus("on"); // open data dump
  dump_properties.SetDumpMode("all");
  dump_properties.AddPropertyValue(ge::DUMP_LAYER_OP_MODEL, {"add1", "add2"});
  ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
  ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsDumpOpen(), true);

  std::unique_ptr<ModelV2Executor> model_executor;
  BuildHcclGraphExecutor(model_executor);
  RtSession rt_session(ge::kInferSessionId);
  rtStream_t stream;
  auto dump_checker_stub = std::make_shared<ge::DumpCheckRuntimeStub>();
  ge::RuntimeStub::SetInstance(dump_checker_stub);
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  EXPECT_EQ(model_executor->Load({i3.value}, {&rt_session}), ge::GRAPH_SUCCESS);
  auto mem_block_1 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto mem_block_2 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto outputs = FakeTensors({2048}, 1, (void *)mem_block_1.get());
  auto inputs = FakeTensors({2048}, 2, (void *)mem_block_2.get());

  ASSERT_NE(model_executor->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);

  // check dump task
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 4U);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableDumper();
  rtStreamDestroy(stream);
  ge::RuntimeStub::Reset();
}

TEST_F(DynamicShapeDumpST, Dynamic_DataDump_Hccl_SingleOp) {
  ge::diagnoseSwitch::EnableDataDump();
  ge::DumpProperties dump_properties;
  dump_properties.SetDumpStatus("on"); // open data dump
  dump_properties.SetDumpMode("all");
  dump_properties.AddPropertyValue(ge::DUMP_LAYER_OP_MODEL, {"add1"});
  ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
  ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsDumpOpen(), true);

  std::unique_ptr<ModelV2Executor> model_executor;
  BuildHcclSingleOpExecutor(model_executor);
  RtSession rt_session(ge::kInferSessionId);
  rtStream_t stream;
  auto dump_checker_stub = std::make_shared<ge::DumpCheckRuntimeStub>();
  ge::RuntimeStub::SetInstance(dump_checker_stub);
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  EXPECT_EQ(model_executor->Load({i3.value}, {&rt_session}), ge::GRAPH_SUCCESS);
  auto mem_block_1 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto mem_block_2 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto outputs = FakeTensors({2048}, 1, (void *)mem_block_1.get());
  auto inputs = FakeTensors({2048}, 2, (void *)mem_block_2.get());

  ASSERT_NE(model_executor->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);

  // check dump task
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 2U);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableDumper();
  rtStreamDestroy(stream);
  ge::RuntimeStub::Reset();
}

TEST_F(DynamicShapeDumpST, Dynamic_DataDump_Aclnn_Graph) {
  ge::diagnoseSwitch::EnableDataDump();
  ge::DumpProperties dump_properties;
  dump_properties.SetDumpStatus("on"); // open data dump
  dump_properties.SetDumpMode("all");
  dump_properties.AddPropertyValue(ge::DUMP_LAYER_OP_MODEL, {"add1", "add2"});
  ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
  ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsDumpOpen(), true);

  std::unique_ptr<ModelV2Executor> model_executor;
  BuildAclnnGraphOpExecutor(model_executor);
  RtSession rt_session(ge::kInferSessionId);
  rtStream_t stream;
  auto dump_checker_stub = std::make_shared<ge::DumpCheckRuntimeStub>();
  ge::RuntimeStub::SetInstance(dump_checker_stub);
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  EXPECT_EQ(model_executor->Load({i3.value}, {&rt_session}), ge::GRAPH_SUCCESS);
  auto mem_block_1 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto mem_block_2 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto outputs = FakeTensors({2048}, 1, (void *)mem_block_1.get());
  auto inputs = FakeTensors({2048}, 2, (void *)mem_block_2.get());

  ASSERT_NE(model_executor->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);

  // check dump task
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 2U);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableDumper();
  rtStreamDestroy(stream);
  ge::RuntimeStub::Reset();
}

TEST_F(DynamicShapeDumpST, Dynamic_DataDump_Aclnn_SingleOp) {
  ge::diagnoseSwitch::EnableDataDump();
  ge::DumpProperties dump_properties;
  dump_properties.SetDumpStatus("on"); // open data dump
  dump_properties.SetDumpMode("all");
  dump_properties.AddPropertyValue(ge::DUMP_LAYER_OP_MODEL, {"add1", "add2"});
  ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
  ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsDumpOpen(), true);

  std::unique_ptr<ModelV2Executor> model_executor;
  BuildAclnnSingleOpExecutor(model_executor);
  RtSession rt_session(ge::kInferSessionId);
  rtStream_t stream;
  auto dump_checker_stub = std::make_shared<ge::DumpCheckRuntimeStub>();
  ge::RuntimeStub::SetInstance(dump_checker_stub);
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  EXPECT_EQ(model_executor->Load({i3.value}, {&rt_session}), ge::GRAPH_SUCCESS);
  auto mem_block_1 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto mem_block_2 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto outputs = FakeTensors({2048}, 1, (void *)mem_block_1.get());
  auto inputs = FakeTensors({2048}, 2, (void *)mem_block_2.get());

  ASSERT_NE(model_executor->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);

  // check dump task
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 1U);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableDumper();
  rtStreamDestroy(stream);
  ge::RuntimeStub::Reset();
}

TEST_F(DynamicShapeDumpST, Dynamic_DataDump_Ffts_Plus_Graph) {
  ge::diagnoseSwitch::EnableDataDump();
  ge::DumpProperties dump_properties;
  dump_properties.SetDumpStatus("on"); // open data dump
  dump_properties.SetDumpMode("all");
  dump_properties.AddPropertyValue(ge::DUMP_LAYER_OP_MODEL, {"add1", "add2"});
  ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
  ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsDumpOpen(), true);

  std::unique_ptr<ModelV2Executor> model_executor;
  NodeMemPara node_para;
  KernelRunContextHolder context_holder;
  rtStream_t stream_ = reinterpret_cast<void *>(0x12);
  size_t descBufLen = sizeof(rtFftsPlusComCtx_t) * static_cast<size_t>(10);
  size_t total_size = sizeof(TransTaskInfo) + descBufLen + sizeof(rtFftsPlusSqe_t);
  auto holder = ge::MakeUnique<uint8_t[]>(total_size);
  TransTaskInfo *pre_data_ptr = reinterpret_cast<TransTaskInfo *>(holder.get());
  size_t buf_offset = sizeof(rtFftsPlusSqe_t);
  pre_data_ptr->offsets[static_cast<size_t>(InfoStType::kDescBuf)] = buf_offset;
  pre_data_ptr->rt_task_info.descBufLen = descBufLen;
  pre_data_ptr->rt_task_info.descBuf = holder.get() + sizeof(TransTaskInfo);
  node_para.host_addr = pre_data_ptr;
  node_para.dev_addr = pre_data_ptr;
  uint32_t need_launch = 1;
  context_holder = KernelRunContextFaker()
                    .NodeName(std::move("test"))
                    .KernelIONum(2, 0)
                    .Inputs({reinterpret_cast<void *>(stream_), &node_para, &need_launch})
                    .KernelType("LaunchFFTSPlusTask")
                    .KernelName("LaunchFFTSPlusTask")
                    .Build();
  BuildGraphExecutor(model_executor);
  auto dumper = model_executor->GetSubscribers().MutableBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper);
  ge::Context dump_context;
  dump_context.context_id = 0;
  dump_context.thread_id = 0;
  auto &dump_unit1 = dumper->node_names_to_dump_units_["add1"];
  dump_unit1.context_list.emplace_back(dump_context);
  auto &dump_unit2 = dumper->node_names_to_dump_units_["add2"];
  dump_unit2.context_list.emplace_back(dump_context);
  auto execution_data = reinterpret_cast<const ExecutionData *>(model_executor->GetExeGraphExecutor(kMainExeGraph)->GetExecutionData());
  for (size_t i = 0UL; i < execution_data->base_ed.node_num; ++i) {
    auto kernel_extend_info = const_cast<KernelExtendInfo *>(reinterpret_cast<const KernelExtendInfo *>(
      execution_data->base_ed.nodes[i]->context.kernel_extend_info));
    if (IsAiCoreLaunchNode(kernel_extend_info->GetKernelType())) {
      dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
      GELOGI("[Dumper] SetKernelType LaunchFFTSPlusTask");
      const auto node_info = static_cast<const ComputeNodeInfo *>(execution_data->base_ed.nodes[i]->context.compute_node_info);
      memcpy(&(execution_data->base_ed.nodes[i]->context), context_holder.context,
        sizeof(KernelRunContext) + 2 * sizeof(AsyncAnyValue *));
      execution_data->base_ed.nodes[i]->context.compute_node_info = node_info;
      auto kernel_funcs = KernelRegistry::GetInstance().FindKernelFuncs("LaunchFFTSPlusTask");
      if (kernel_funcs != nullptr) {
        GELOGI("[Dumper] SetKernelFunc LaunchFFTSPlusTask, op: %s", node_info->GetNodeName());
        execution_data->base_ed.nodes[i]->func = reinterpret_cast<KernelFunc>(kernel_funcs->run_func);
      }
      dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);
    }
  }
  RtSession rt_session(ge::kInferSessionId);
  rtStream_t stream;
  auto dump_checker_stub = std::make_shared<ge::DumpCheckRuntimeStub>();
  ge::RuntimeStub::SetInstance(dump_checker_stub);
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  EXPECT_EQ(model_executor->Load({i3.value}, {&rt_session}), ge::GRAPH_SUCCESS);
  auto mem_block_1 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto mem_block_2 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto outputs = FakeTensors({2048}, 1, (void *)mem_block_1.get());
  auto inputs = FakeTensors({2048}, 2, (void *)mem_block_2.get());

  ASSERT_NE(model_executor->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);

  // check dump task
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 2U);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableDumper();
  rtStreamDestroy(stream);
  ge::RuntimeStub::Reset();
}

TEST_F(DynamicShapeDumpST, Dynamic_DataDump_Ffts_Plus_SingleOp) {
  ge::diagnoseSwitch::EnableDataDump();
  ge::DumpProperties dump_properties;
  dump_properties.SetDumpStatus("on"); // open data dump
  dump_properties.SetDumpMode("all");
  dump_properties.AddPropertyValue(ge::DUMP_LAYER_OP_MODEL, {"add1"});
  ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
  ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsDumpOpen(), true);

  std::unique_ptr<ModelV2Executor> model_executor;
  NodeMemPara node_para;
  KernelRunContextHolder context_holder;
  rtStream_t stream_ = reinterpret_cast<void *>(0x12);
  size_t descBufLen = sizeof(rtFftsPlusComCtx_t) * static_cast<size_t>(10);
  size_t total_size = sizeof(TransTaskInfo) + descBufLen + sizeof(rtFftsPlusSqe_t);
  auto holder = ge::MakeUnique<uint8_t[]>(total_size);
  TransTaskInfo *pre_data_ptr = reinterpret_cast<TransTaskInfo *>(holder.get());
  size_t buf_offset = sizeof(rtFftsPlusSqe_t);
  pre_data_ptr->offsets[static_cast<size_t>(InfoStType::kDescBuf)] = buf_offset;
  pre_data_ptr->rt_task_info.descBufLen = descBufLen;
  pre_data_ptr->rt_task_info.descBuf = holder.get() + sizeof(TransTaskInfo);
  node_para.host_addr = pre_data_ptr;
  node_para.dev_addr = pre_data_ptr;
  uint32_t need_launch = 1;
  context_holder = KernelRunContextFaker()
                    .NodeName(std::move("test"))
                    .KernelIONum(2, 0)
                    .Inputs({reinterpret_cast<void *>(stream_), &node_para, &need_launch})
                    .KernelType("LaunchFFTSPlusTask")
                    .KernelName("LaunchFFTSPlusTask")
                    .Build();
  BuildSingleOpExecutor(model_executor);
  auto dumper = model_executor->GetSubscribers().MutableBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper);
  auto &dump_unit = dumper->node_names_to_dump_units_["add1"];
  ge::Context dump_context;
  dump_context.context_id = 0;
  dump_context.thread_id = 0;
  dump_unit.context_list.emplace_back(dump_context);
  auto execution_data = reinterpret_cast<const ExecutionData *>(model_executor->GetExeGraphExecutor(kMainExeGraph)->GetExecutionData());
  for (size_t i = 0UL; i < execution_data->base_ed.node_num; ++i) {
    auto kernel_extend_info = const_cast<KernelExtendInfo *>(reinterpret_cast<const KernelExtendInfo *>(
      execution_data->base_ed.nodes[i]->context.kernel_extend_info));
    if (IsAiCoreLaunchNode(kernel_extend_info->GetKernelType())) {
      dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
      GELOGI("[Dumper] SetKernelType LaunchFFTSPlusTask");
      const auto node_info = static_cast<const ComputeNodeInfo *>(execution_data->base_ed.nodes[i]->context.compute_node_info);
      memcpy(&(execution_data->base_ed.nodes[i]->context), context_holder.context,
        sizeof(KernelRunContext) + 2 * sizeof(AsyncAnyValue *));
      execution_data->base_ed.nodes[i]->context.compute_node_info = node_info;
      auto kernel_funcs = KernelRegistry::GetInstance().FindKernelFuncs("LaunchFFTSPlusTask");
      if (kernel_funcs != nullptr) {
        GELOGI("[Dumper] SetKernelFunc LaunchFFTSPlusTask, op: %s", node_info->GetNodeName());
        execution_data->base_ed.nodes[i]->func = reinterpret_cast<KernelFunc>(kernel_funcs->run_func);
      }
      dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);
    }
  }
  RtSession rt_session(ge::kInferSessionId);
  rtStream_t stream;
  auto dump_checker_stub = std::make_shared<ge::DumpCheckRuntimeStub>();
  ge::RuntimeStub::SetInstance(dump_checker_stub);
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  EXPECT_EQ(model_executor->Load({i3.value}, {&rt_session}), ge::GRAPH_SUCCESS);
  auto mem_block_1 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto mem_block_2 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto outputs = FakeTensors({2048}, 1, (void *)mem_block_1.get());
  auto inputs = FakeTensors({2048}, 2, (void *)mem_block_2.get());

  ASSERT_NE(model_executor->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
                                    reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);

  // check dump task
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 1U);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableDumper();
  rtStreamDestroy(stream);
  ge::RuntimeStub::Reset();
}
TEST_F(DynamicShapeDumpST, Dynamic_WatchDump_Graph) {
  ge::diagnoseSwitch::EnableDataDump();
  ge::DumpProperties dump_properties;
  dump_properties.SetDumpStatus("on"); // open data dump
  dump_properties.SetDumpMode("all");
  dump_properties.AddPropertyValue(ge::DUMP_LAYER_OP_MODEL, {"add1"});
  dump_properties.AddPropertyValue(ge::DUMP_WATCHER_MODEL, {"add2"});
  ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
  ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsDumpOpen(), true);

  std::unique_ptr<ModelV2Executor> model_executor;
  BuildGraphExecutor(model_executor);
  RtSession rt_session(ge::kInferSessionId);
  rtStream_t stream;
  auto dump_checker_stub = std::make_shared<ge::DumpCheckRuntimeStub>();
  ge::RuntimeStub::SetInstance(dump_checker_stub);
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  EXPECT_EQ(model_executor->Load({i3.value}, {&rt_session}), ge::GRAPH_SUCCESS);
  auto mem_block_1 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto mem_block_2 = std::unique_ptr<uint8_t[]>(new uint8_t[2048 * 4]);
  auto outputs = FakeTensors({2048}, 1, (void *)mem_block_1.get());
  auto inputs = FakeTensors({2048}, 2, (void *)mem_block_2.get());

  ASSERT_NE(model_executor->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
  dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(),
            reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()), ge::GRAPH_SUCCESS);
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);

  // check dump task
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 0U);
  dump_checker_stub->GetDumpChecker().ClearAllOpMappingInfos();

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  ge::diagnoseSwitch::DisableDumper();
  rtStreamDestroy(stream);
  ge::RuntimeStub::Reset();
}
}  // namespace gert

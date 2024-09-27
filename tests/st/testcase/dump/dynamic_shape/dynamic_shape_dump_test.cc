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
  explicit DynamicShapeDumpST() 
    : input_mem_(new uint8_t[2048 * 4]), 
      output_mem_(new uint8_t[2048 * 4]),
      inputs_({2048}, 2, input_mem_.get()),
      outputs_({2048}, 1, output_mem_.get()) {
    }

  ~DynamicShapeDumpST() {}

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
        GELOGI("[Dumper] SetKernelType LaunchHcomKernel");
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
        GELOGI("[Dumper] SetKernelType LaunchHcomKernel");
        kernel_extend_info->SetKernelType("LaunchHcomKernel");
      }
    }
    ASSERT_NE(model_executor, nullptr);
    // turn off profiling to prevent other cases from being affected
    ge::diagnoseSwitch::DisableProfiling();
  }

  void BuildAclnnGraphExecutor(std::unique_ptr<ModelV2Executor> &model_executor, LoweringOption option={}) {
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

  void SetDataDumpProperties(const std::set<std::string> &layers = {}, const std::set<std::string> &watcher = {}) {
    ge::diagnoseSwitch::EnableDataDump();
    ge::DumpProperties dump_properties;
    dump_properties.SetDumpStatus("on"); // open data dump
    dump_properties.SetDumpMode("all");
    dump_properties.SetDumpOpSwitch("on");
    if (!layers.empty()) {
      dump_properties.AddPropertyValue(ge::DUMP_LAYER_OP_MODEL, layers);
    }
    if (!watcher.empty()) {
      dump_properties.AddPropertyValue(ge::DUMP_WATCHER_MODEL, watcher);
    }
    ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
    ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsDumpOpen(), true);
    dump_checker_stub_ = std::make_shared<ge::DumpCheckRuntimeStub>();
    ge::RuntimeStub::SetInstance(dump_checker_stub_);
  }

  void SetOverFlowDumpProperties() {
    ge::diagnoseSwitch::EnableOverflowDump();
    ge::DumpProperties dump_properties;
    dump_properties.InitInferOpDebug(); // open debug dump
    dump_properties.SetDumpMode("all");
    ge::DumpManager::GetInstance().AddDumpProperties(ge::kInferSessionId, dump_properties);
    ASSERT_EQ(ge::DumpManager::GetInstance().GetDumpProperties(0).IsOpDebugOpen(), true);
    dump_checker_stub_ = std::make_shared<ge::DumpCheckRuntimeStub>();
    ge::RuntimeStub::SetInstance(dump_checker_stub_);
  }

  void LoadAndExecuteModel() {
    ASSERT_EQ(rtStreamCreate(&stream_, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
    EXPECT_EQ(model_executor_->Load({stream_}, {&rt_session_}), ge::GRAPH_SUCCESS);

    ASSERT_NE(model_executor_->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
    ASSERT_EQ(model_executor_->Execute({stream_}, inputs_.GetTensorList(), inputs_.size(),
              reinterpret_cast<Tensor **>(outputs_.GetAddrList()), outputs_.size()), ge::GRAPH_SUCCESS);
  }

  void LoadAndExecuteFftsPlusModel(const std::vector<std::string> &node_names) {
    ASSERT_EQ(rtStreamCreate(&stream_, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
    size_t descBufLen = sizeof(rtFftsPlusComCtx_t) * static_cast<size_t>(10);
    size_t total_size = sizeof(TransTaskInfo) + descBufLen + sizeof(rtFftsPlusSqe_t);
    ffts_task_info_holder_ = ge::MakeUnique<uint8_t[]>(total_size);
    TransTaskInfo *pre_data_ptr = reinterpret_cast<TransTaskInfo *>(ffts_task_info_holder_.get());
    size_t buf_offset = sizeof(rtFftsPlusSqe_t);
    pre_data_ptr->offsets[static_cast<size_t>(InfoStType::kDescBuf)] = buf_offset;
    pre_data_ptr->rt_task_info.descBufLen = descBufLen;
    pre_data_ptr->rt_task_info.descBuf = ffts_task_info_holder_.get() + sizeof(TransTaskInfo);
    ffts_node_para_.host_addr = pre_data_ptr;
    ffts_node_para_.dev_addr = pre_data_ptr;
    ffts_need_launch_ = 1;
    ffts_context_holder_ = KernelRunContextFaker()
                      .NodeName(std::move("test"))
                      .KernelIONum(2, 0)
                      .Inputs({reinterpret_cast<void *>(stream_), &ffts_node_para_, &ffts_need_launch_})
                      .KernelType("LaunchFFTSPlusTask")
                      .KernelName("LaunchFFTSPlusTask")
                      .Build();
    auto dumper = model_executor_->GetSubscribers().MutableBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper);
    ge::Context dump_context;
    dump_context.context_id = 0;
    dump_context.thread_id = 0;
    for (std::string iter : node_names) {
      dumper->node_names_to_dump_units_[iter].context_list.emplace_back(dump_context);
      dumper->node_names_to_dump_units_[iter].need_overflow_dump = true;
    }
    auto execution_data = reinterpret_cast<const ExecutionData *>(model_executor_->GetExeGraphExecutor(kMainExeGraph)->GetExecutionData());
    for (size_t i = 0UL; i < execution_data->base_ed.node_num; ++i) {
      auto kernel_extend_info = const_cast<KernelExtendInfo *>(reinterpret_cast<const KernelExtendInfo *>(
        execution_data->base_ed.nodes[i]->context.kernel_extend_info));
      if (IsAiCoreLaunchNode(kernel_extend_info->GetKernelType())) {
        GELOGI("[Dumper] SetKernelType LaunchFFTSPlusTask");
        const auto node_info = static_cast<const ComputeNodeInfo *>(execution_data->base_ed.nodes[i]->context.compute_node_info);
        memcpy(&(execution_data->base_ed.nodes[i]->context), ffts_context_holder_.context,
          sizeof(KernelRunContext) + 2 * sizeof(AsyncAnyValue *));
        execution_data->base_ed.nodes[i]->context.compute_node_info = node_info;
        auto kernel_funcs = KernelRegistry::GetInstance().FindKernelFuncs("LaunchFFTSPlusTask");
        if (kernel_funcs != nullptr) {
          GELOGI("[Dumper] SetKernelFunc LaunchFFTSPlusTask, op: %s", node_info->GetNodeName());
          execution_data->base_ed.nodes[i]->func = reinterpret_cast<KernelFunc>(kernel_funcs->run_func);
        }
      }
    }
    EXPECT_EQ(model_executor_->Load({stream_}, {&rt_session_}), ge::GRAPH_SUCCESS);
    ASSERT_NE(model_executor_->GetSubscribers().GetBuiltInSubscriber<ExecutorDumper>(BuiltInSubscriberType::kDumper), nullptr);
    ASSERT_EQ(model_executor_->Execute({stream_}, inputs_.GetTensorList(), inputs_.size(),
                                       reinterpret_cast<Tensor **>(outputs_.GetAddrList()), outputs_.size()),
                                       ge::GRAPH_SUCCESS);
  }

  void UnloadModelAndDestroyResource() {
    ASSERT_EQ(model_executor_->UnLoad(), ge::GRAPH_SUCCESS);
    ge::diagnoseSwitch::DisableDumper();
    rtStreamDestroy(stream_);
    ge::RuntimeStub::Reset();
  }

 protected:
  void TearDown() {
    ge::diagnoseSwitch::MutableProfiling().SetEnableFlag(0);
    ge::diagnoseSwitch::MutableDumper().SetEnableFlag(0);
    GlobalDumper::GetInstance()->ClearInnerExceptionDumpers();
    GlobalProfilingWrapper::GetInstance()->Free();
    ge::DumpManager::GetInstance().RemoveDumpProperties(ge::kInferSessionId); // need clear otherwise can not emplace
  }
  rtStream_t stream_;
  std::unique_ptr<ModelV2Executor> model_executor_;
  std::shared_ptr<ge::DumpCheckRuntimeStub> dump_checker_stub_;
  std::unique_ptr<uint8_t[]> input_mem_;
  std::unique_ptr<uint8_t[]> output_mem_;
  FakeTensors inputs_;
  FakeTensors outputs_;
  RtSession rt_session_{ge::kInferSessionId};
  NodeMemPara ffts_node_para_;
  KernelRunContextHolder ffts_context_holder_;
  std::unique_ptr<uint8_t[]> ffts_task_info_holder_;
  uint32_t ffts_need_launch_{0};
};

TEST_F(DynamicShapeDumpST, Dynamic_OverflowDump_Graph) {
  mmSetEnv("SYNCSTREAM_OVERFLOW_RET", "aicore", 1);  // for rtStreamSynchronizeWithTimeout stub
  SetOverFlowDumpProperties();
  BuildGraphExecutor(model_executor_);
  LoadAndExecuteModel();

  // check dump task
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 3U);
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetModelName("add1"), "test_model");
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetModelId("add1"), 0);
  EXPECT_TRUE(dump_checker_stub_->GetDumpChecker().CheckOpMappingInfoClear());
  dump_checker_stub_->GetDumpChecker().ClearAllOpMappingInfos();

  ASSERT_EQ(model_executor_->Execute({stream_}, inputs_.GetTensorList(), inputs_.size(),
            reinterpret_cast<Tensor **>(outputs_.GetAddrList()), outputs_.size()), ge::GRAPH_SUCCESS);
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 3U);
  EXPECT_TRUE(dump_checker_stub_->GetDumpChecker().CheckOpMappingInfoClear());
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetStepId(), 1U);

  UnloadModelAndDestroyResource();
  unsetenv("SYNCSTREAM_OVERFLOW_RET");
}

TEST_F(DynamicShapeDumpST, Dynamic_OverflowDump_SingleOp) {
  mmSetEnv("SYNCSTREAM_OVERFLOW_RET", "aicore", 1);  // for rtStreamSynchronizeWithTimeout stub
  SetOverFlowDumpProperties();
  BuildSingleOpExecutor(model_executor_);
  LoadAndExecuteModel();

  // check dump task
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 2U);
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetModelName("add1"), "");
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetModelId("add1"), UINT32_MAX);
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetStepId(), UINT32_MAX);

  UnloadModelAndDestroyResource();
  unsetenv("SYNCSTREAM_OVERFLOW_RET");
}

TEST_F(DynamicShapeDumpST, Dynamic_OverflowDump_Hccl_Graph) {
  mmSetEnv("SYNCSTREAM_OVERFLOW_RET", "aicore", 1);  // for rtStreamSynchronizeWithTimeout stub
  SetOverFlowDumpProperties();
  BuildHcclGraphExecutor(model_executor_);
  LoadAndExecuteModel();

  // check dump task
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 1U);

  UnloadModelAndDestroyResource();
  unsetenv("SYNCSTREAM_OVERFLOW_RET");
}

TEST_F(DynamicShapeDumpST, Dynamic_OverflowDump_Hccl_SingleOp) {
  mmSetEnv("SYNCSTREAM_OVERFLOW_RET", "aicore", 1);  // for rtStreamSynchronizeWithTimeout stub
  SetOverFlowDumpProperties();
  BuildHcclSingleOpExecutor(model_executor_);
  LoadAndExecuteModel();

  // check dump task
  // 暂不支持Hccl算子的溢出检测，所以仅有1个OpDebug任务
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 1U);

  UnloadModelAndDestroyResource();
  unsetenv("SYNCSTREAM_OVERFLOW_RET");
}

TEST_F(DynamicShapeDumpST, Dynamic_OverflowDump_Aclnn_Graph) {
  mmSetEnv("SYNCSTREAM_OVERFLOW_RET", "aicore", 1);  // for rtStreamSynchronizeWithTimeout stub
  SetOverFlowDumpProperties();
  BuildAclnnGraphExecutor(model_executor_);
  LoadAndExecuteModel();

  // check dump task
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 3U);

  UnloadModelAndDestroyResource();
  unsetenv("SYNCSTREAM_OVERFLOW_RET");
}

TEST_F(DynamicShapeDumpST, Dynamic_OverflowDump_Aclnn_SingleOP) {
  mmSetEnv("SYNCSTREAM_OVERFLOW_RET", "aicore", 1);  // for rtStreamSynchronizeWithTimeout stub
  SetOverFlowDumpProperties();
  BuildAclnnSingleOpExecutor(model_executor_);
  LoadAndExecuteModel();

  // check dump task
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 2U);

  UnloadModelAndDestroyResource();
  unsetenv("SYNCSTREAM_OVERFLOW_RET");
}

TEST_F(DynamicShapeDumpST, Dynamic_OverflowDump_Ffts_Plus_Graph) {
  SetOverFlowDumpProperties();
  BuildGraphExecutor(model_executor_);
  LoadAndExecuteFftsPlusModel({"add1", "add2"});

  // check dump task
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 3U);

  UnloadModelAndDestroyResource();
}

TEST_F(DynamicShapeDumpST, Dynamic_OverflowDump_Ffts_Plus_SingleOp) {
  SetOverFlowDumpProperties();
  BuildSingleOpExecutor(model_executor_);
  LoadAndExecuteFftsPlusModel({"add1"});

  // check dump task
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 2U);

  UnloadModelAndDestroyResource();
}

TEST_F(DynamicShapeDumpST, Dynamic_DataDump_Graph) {
  SetDataDumpProperties({"add1", "add2"});
  BuildGraphExecutor(model_executor_);
  LoadAndExecuteModel();

  // check dump task
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 2U);
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetModelName("add1"), "test_model");
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetModelId("add1"), 0);
  dump_checker_stub_->GetDumpChecker().ClearAllOpMappingInfos();

  ASSERT_EQ(model_executor_->Execute({stream_}, inputs_.GetTensorList(), inputs_.size(),
            reinterpret_cast<Tensor **>(outputs_.GetAddrList()), outputs_.size()), ge::GRAPH_SUCCESS);
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 2U);

  UnloadModelAndDestroyResource();
}

TEST_F(DynamicShapeDumpST, Dynamic_DataDump_SingleOp) {
  SetDataDumpProperties({"add1"});
  BuildSingleOpExecutor(model_executor_);
  LoadAndExecuteModel();

  // check dump task
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 1U);
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetStepId(), UINT32_MAX);

  UnloadModelAndDestroyResource();
}

TEST_F(DynamicShapeDumpST, Dynamic_DataDump_Hccl_Graph) {
  SetDataDumpProperties({"add1", "add2"});
  BuildHcclGraphExecutor(model_executor_);
  LoadAndExecuteModel();

  // check dump task
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 4U);

  UnloadModelAndDestroyResource();
}

TEST_F(DynamicShapeDumpST, Dynamic_DataDump_Hccl_SingleOp) {
  SetDataDumpProperties({"add1"});
  BuildHcclSingleOpExecutor(model_executor_);
  LoadAndExecuteModel();

  // check dump task
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 2U);

  UnloadModelAndDestroyResource();
}

TEST_F(DynamicShapeDumpST, Dynamic_DataDump_Aclnn_Graph) {
  SetDataDumpProperties({"add1", "add2"});
  BuildAclnnGraphExecutor(model_executor_);
  LoadAndExecuteModel();

  // check dump task
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 2U);
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetTaskInputSize("add1"), 2U);

  UnloadModelAndDestroyResource();
}

TEST_F(DynamicShapeDumpST, Dynamic_DataDump_Aclnn_SingleOp) {
  SetDataDumpProperties({"add1"});
  BuildAclnnSingleOpExecutor(model_executor_);
  LoadAndExecuteModel();

  // check dump task
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 1U);

  UnloadModelAndDestroyResource();
}

TEST_F(DynamicShapeDumpST, Dynamic_DataDump_Ffts_Plus_Graph) {
  SetDataDumpProperties({"add1", "add2"});
  BuildGraphExecutor(model_executor_);
  LoadAndExecuteFftsPlusModel({"add1", "add2"});

  // check dump task
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 2U);

  UnloadModelAndDestroyResource();
}

TEST_F(DynamicShapeDumpST, Dynamic_DataDump_Ffts_Plus_SingleOp) {
  SetDataDumpProperties({"add1"});
  BuildSingleOpExecutor(model_executor_);
  LoadAndExecuteFftsPlusModel({"add1"});

  // check dump task
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 1U);

  UnloadModelAndDestroyResource();
}
TEST_F(DynamicShapeDumpST, Dynamic_WatchDump_Graph) {
  SetDataDumpProperties({"add1"}, {"add2"});

  BuildGraphExecutor(model_executor_);
  LoadAndExecuteModel();

  // check dump task
  EXPECT_EQ(dump_checker_stub_->GetDumpChecker().GetLoadOpMappingInfoSize(), 0U);
  dump_checker_stub_->GetDumpChecker().ClearAllOpMappingInfos();

  UnloadModelAndDestroyResource();
}
}  // namespace gert

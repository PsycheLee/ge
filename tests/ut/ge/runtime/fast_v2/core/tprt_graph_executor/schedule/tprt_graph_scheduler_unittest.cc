/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "common/share_graph.h"
#include "faker/global_data_faker.h"
#include "lowering/graph_converter.h"
#include "runtime/model_v2_executor.h"
#include "faker/magic_ops.h"
#include "common/bg_test.h"
#include "common/model_v2_executor_test_helper.h"
#include "exe_graph/runtime/tiling_context.h"
#include "stub/gert_runtime_stub.h"
#include "framework/runtime/executor_option/multi_thread_executor_option.h"
#include "core/executor/tprt_graph/executor/schedule/tprt_graph_scheduler.h"
#include "depends/tprt/src/tprt_stub.h"
namespace {
void FakeSubscriber(int type, void *arg, ExecutorEvent event, const void *node, KernelStatus result) {
  (void)type;
  (void)arg;
  (void)event;
  (void)node;
  (void)result;
}
#define OFFSETOF(TYPE, MEMBER) ((size_t)&((TYPE *)0)->MEMBER)
class TprtTaskCtx {
 public:
  TprtTaskCtx() {}
  ~TprtTaskCtx() {}
  struct UFunc {
    UFunc() {}
    ~UFunc() {}
    uint8_t storage[tprt_auto_managed_function_storage_size];
    std::function<tprtErr_t(tprt_task_result *)> func;
  };
  UFunc ufunc;
};
std::vector<TprtTaskCtx *> g_TprtTaskCtxs;

class MockTprtAddNode : public ge::TprtStub {
  tprtErr_t tprt_task_attr_set_branch_node_num(tprt_task_attr_t *attr, uint32_t branch_node_num) override {
    branch_node_num_ = branch_node_num;
    switch_notify_cnt_++;
    return TPRT_ERROR_NONE;
  }
  tprtErr_t tprt_task_attr_set_wait_any(tprt_task_attr_t *attr) {
    wait_any_cnt_++;
    return TPRT_ERROR_NONE;
  }
 public:
  uint32_t branch_node_num_ = 0;
  uint32_t wait_any_cnt_ = 0;
  uint32_t switch_notify_cnt_ = 0;
};

class MockTprtGraphExe : public ge::TprtStub {
  tprt_node_handle_t tprt_graph_add_node_base(tprt_graph_t graph, tprt_function_header_t *func_header,
                                              const tprt_deps_t *pred_nodes, const tprt_task_attr_t *attr) override {
    TprtTaskCtx *task = nullptr;
    if (func_header != nullptr) {
      task = (TprtTaskCtx *)((uintptr_t)func_header - OFFSETOF(TprtTaskCtx, ufunc));
      new (task) TprtTaskCtx();
      g_TprtTaskCtxs.emplace_back(task);
    }
    return reinterpret_cast<tprt_node_handle_t>(task);
  }
  void *tprt_alloc_auto_managed_control_task_function_storage() override {
    TprtTaskCtx *task = new (std::nothrow) TprtTaskCtx();
    return task == nullptr ? nullptr : &task->ufunc.storage;
  }
  tprtErr_t tprt_graph_exec_sync(tprt_graph_t graph) override {
    for (auto &task : g_TprtTaskCtxs) {
      ((tprt_function_header_t *)&(task->ufunc))->exec(&(task->ufunc));
      ((tprt_function_header_t *)&(task->ufunc))->destroy(&(task->ufunc));
      delete task;
    }
    g_TprtTaskCtxs.clear();
    return TPRT_ERROR_NONE;
  }
};

class MockTprtGraphExecFailed : public ge::TprtStub {
  tprtErr_t tprt_graph_exec_sync(tprt_graph_t graph) override {
    return TPRT_ERROR_GRAPH_EXE_FAILED;
  }
  tprtErr_t tprt_graph_get_error_storage(void *graph, void **error_info) override {
    *error_info = &graph_status_;
    return TPRT_ERROR_NONE;
  }

 private:
  uint32_t graph_status_ = ge::GRAPH_PARAM_INVALID;
};
}  // namespace

namespace gert {
class TprtGraphSchedulerUT : public bg::BgTest {
  void SetUp() override {
  }
};

using namespace ge;
TEST_F(TprtGraphSchedulerUT, Prepare_Succeed_IfGraph) {
  auto compute_graph = ShareGraph::IfGraph2();
  ASSERT_NE(compute_graph, nullptr);
  compute_graph->TopologicalSorting();
  GeModelBuilder builder(compute_graph);
  auto ge_root_model = builder.BuildGeRootModel();

  GertRuntimeStub runtime_stub;
  runtime_stub.GetSlogStub().SetLevel(3);
  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 3U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  auto execution_data = ModelV2ExecutorTestHelper::GetExecutionData(model_executor.get(), kMainExeGraph);
  ASSERT_NE(execution_data, nullptr);
  TprtGraphScheduler tprt_graph_scheduler(2U);


  TprtStub::GetInstance()->SetInstance(std::make_shared<MockTprtAddNode>());
  ge::ScopeGuard guarder([]() { TprtStub::GetInstance()->Reset(); });
  EXPECT_EQ(tprt_graph_scheduler.Prepare(execution_data), ge::GRAPH_SUCCESS);
  auto MockInstance = reinterpret_cast<MockTprtAddNode *>(TprtStub::GetInstance()->GetInstance());
  EXPECT_EQ(MockInstance->branch_node_num_, 2U);
  EXPECT_EQ(MockInstance->wait_any_cnt_, 1U);
  EXPECT_EQ(MockInstance->wait_any_cnt_, 1U);
}

TEST_F(TprtGraphSchedulerUT, Schedule_Succeed_WithoutEs) {
  auto compute_graph = ShareGraph::IfGraph2();
  ASSERT_NE(compute_graph, nullptr);
  compute_graph->TopologicalSorting();
  GeModelBuilder builder(compute_graph);
  auto ge_root_model = builder.BuildGeRootModel();

  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 3U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  auto execution_data = ModelV2ExecutorTestHelper::GetExecutionData(model_executor.get(), kMainExeGraph);
  ASSERT_NE(execution_data, nullptr);
  TprtGraphScheduler tprt_graph_scheduler(2U);
  EXPECT_EQ(tprt_graph_scheduler.Prepare(execution_data), ge::GRAPH_SUCCESS);

  ASSERT_EQ(tprt_graph_scheduler.Schedule(), ge::GRAPH_SUCCESS);
}

TEST_F(TprtGraphSchedulerUT, Schedule_Failed_WithoutEs) {
  auto compute_graph = ShareGraph::IfGraph2();
  ASSERT_NE(compute_graph, nullptr);
  compute_graph->TopologicalSorting();
  GeModelBuilder builder(compute_graph);
  auto ge_root_model = builder.BuildGeRootModel();

  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 3U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  auto execution_data = ModelV2ExecutorTestHelper::GetExecutionData(model_executor.get(), kMainExeGraph);
  ASSERT_NE(execution_data, nullptr);
  TprtGraphScheduler tprt_graph_scheduler(2U);
  EXPECT_EQ(tprt_graph_scheduler.Prepare(execution_data), ge::GRAPH_SUCCESS);

  TprtStub::GetInstance()->SetInstance(std::make_shared<MockTprtGraphExecFailed>());
  ge::ScopeGuard guarder([]() { TprtStub::GetInstance()->Reset(); });
  ASSERT_EQ(tprt_graph_scheduler.Schedule(), ge::GRAPH_PARAM_INVALID);
}

TEST_F(TprtGraphSchedulerUT, Schedule_Succeed_WithEs) {
  auto compute_graph = ShareGraph::IfGraph2();
  ASSERT_NE(compute_graph, nullptr);
  compute_graph->TopologicalSorting();
  GeModelBuilder builder(compute_graph);
  auto ge_root_model = builder.BuildGeRootModel();

  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 3U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  auto execution_data = ModelV2ExecutorTestHelper::GetExecutionData(model_executor.get(), kMainExeGraph);
  ASSERT_NE(execution_data, nullptr);
  TprtGraphScheduler tprt_graph_scheduler(2U);
  EXPECT_EQ(tprt_graph_scheduler.Prepare(execution_data), ge::GRAPH_SUCCESS);

  ExecutorSubscriber es = {FakeSubscriber, nullptr};
  ASSERT_EQ(tprt_graph_scheduler.Schedule(kMainExeGraph, &es), ge::GRAPH_SUCCESS);
}

TEST_F(TprtGraphSchedulerUT, Schedule_Failed_WithEs) {
  auto compute_graph = ShareGraph::IfGraph2();
  ASSERT_NE(compute_graph, nullptr);
  compute_graph->TopologicalSorting();
  GeModelBuilder builder(compute_graph);
  auto ge_root_model = builder.BuildGeRootModel();

  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 3U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  auto execution_data = ModelV2ExecutorTestHelper::GetExecutionData(model_executor.get(), kMainExeGraph);
  ASSERT_NE(execution_data, nullptr);
  TprtGraphScheduler tprt_graph_scheduler(2U);
  EXPECT_EQ(tprt_graph_scheduler.Prepare(execution_data), ge::GRAPH_SUCCESS);

  TprtStub::GetInstance()->SetInstance(std::make_shared<MockTprtGraphExecFailed>());
  ge::ScopeGuard guarder([]() { TprtStub::GetInstance()->Reset(); });
  ExecutorSubscriber es = {FakeSubscriber, nullptr};
  ASSERT_EQ(tprt_graph_scheduler.Schedule(kMainExeGraph, &es), ge::GRAPH_PARAM_INVALID);
}

TEST_F(TprtGraphSchedulerUT, Schedule_IfGraphSucceed_WithRunKernelFunc) {
  auto compute_graph = ShareGraph::IfGraph2();
  ASSERT_NE(compute_graph, nullptr);
  compute_graph->TopologicalSorting();
  GeModelBuilder builder(compute_graph);
  auto ge_root_model = builder.BuildGeRootModel();

  GertRuntimeStub runtime_stub;
  runtime_stub.GetSlogStub().SetLevel(3);
  runtime_stub.GetKernelStub().AllKernelRegisteredAndSuccess();
  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 3U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  auto execution_data = ModelV2ExecutorTestHelper::GetExecutionData(model_executor.get(), kMainExeGraph);
  ASSERT_NE(execution_data, nullptr);
  TprtGraphScheduler tprt_graph_scheduler(2U);


  TprtStub::GetInstance()->SetInstance(std::make_shared<MockTprtGraphExe>());
  ge::ScopeGuard guarder([]() { TprtStub::GetInstance()->Reset(); });
  EXPECT_EQ(tprt_graph_scheduler.Prepare(execution_data), ge::GRAPH_SUCCESS);
  ExecutorSubscriber es = {FakeSubscriber, nullptr};
  EXPECT_EQ(tprt_graph_scheduler.Schedule(kMainExeGraph, &es), ge::GRAPH_SUCCESS);
}

TEST_F(TprtGraphSchedulerUT, Schedule_WhieGraphSucceed_WithRunKernelFunc) {
  GertRuntimeStub runtime_stub;
  runtime_stub.GetKernelStub().AllKernelRegisteredAndSuccess();
  runtime_stub.GetSlogStub().SetLevel(3);
  MagicOpFakerBuilder("LessThan_5")
      .OutputPlacement(kOnHost)
      .KernelFunc([](KernelContext *ctx) {
        auto input = ctx->GetInputPointer<TensorData>(kFkiStart + 1)->GetAddr();
        auto output = ctx->GetOutputPointer<TensorData>(1)->GetAddr();
        *static_cast<bool *>(output) = (*static_cast<int32_t *>(input) < 5);
        return ge::GRAPH_SUCCESS;
      })
      .Build(runtime_stub);

  MagicOpFakerBuilder("Add_1")
      .KernelFunc([](KernelContext *ctx) {
        auto input = ctx->GetInputPointer<TensorData>(kFkiStart + 1);
        auto tensor_data = ctx->GetOutputPointer<TensorData>(1);
        *static_cast<int32_t *>(tensor_data->GetAddr()) = *static_cast<int32_t *>(input->GetAddr()) + 1;
        tensor_data->SetPlacement(input->GetPlacement());
        tensor_data->SetSize(input->GetSize());
        return ge::GRAPH_SUCCESS;
      })
      .Build(runtime_stub);

  auto compute_graph = ShareGraph::WhileGraph2();
  compute_graph->TopologicalSorting();
  GeModelBuilder builder(compute_graph);
  auto ge_root_model = builder.BuildGeRootModel();
  bg::ValueHolder::PopGraphFrame();  // 不需要BgTest自带的Frame
  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 3U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  auto execution_data = ModelV2ExecutorTestHelper::GetExecutionData(model_executor.get(), kMainExeGraph);
  ASSERT_NE(execution_data, nullptr);

  TprtGraphScheduler tprt_graph_scheduler(2U);
  TprtStub::GetInstance()->SetInstance(std::make_shared<MockTprtGraphExe>());
  ge::ScopeGuard guarder([]() { TprtStub::GetInstance()->Reset(); });
  EXPECT_EQ(tprt_graph_scheduler.Prepare(execution_data), ge::GRAPH_SUCCESS);
  EXPECT_EQ(tprt_graph_scheduler.Schedule(), ge::GRAPH_SUCCESS);
}

TEST_F(TprtGraphSchedulerUT, Prepare_GetCurrentCtx_ByDeviceId) {
  auto compute_graph = ShareGraph::IfGraph2();
  ASSERT_NE(compute_graph, nullptr);
  compute_graph->TopologicalSorting();
  GeModelBuilder builder(compute_graph);
  auto ge_root_model = builder.BuildGeRootModel();

  GertRuntimeStub runtime_stub;
  runtime_stub.GetSlogStub().SetLevel(3);
  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 3U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  auto execution_data = ModelV2ExecutorTestHelper::GetExecutionData(model_executor.get(), kMainExeGraph);
  ASSERT_NE(execution_data, nullptr);
  TprtGraphScheduler tprt_graph_scheduler(2U);

  g_runtime_stub_mock = "rtCtxGetCurrent";
  EXPECT_EQ(tprt_graph_scheduler.Prepare(execution_data), ge::GRAPH_SUCCESS);
  g_runtime_stub_mock = "";
}

TEST_F(TprtGraphSchedulerUT, Prepare_GetCurrentCtxFailed) {
  auto compute_graph = ShareGraph::IfGraph2();
  ASSERT_NE(compute_graph, nullptr);
  compute_graph->TopologicalSorting();
  GeModelBuilder builder(compute_graph);
  auto ge_root_model = builder.BuildGeRootModel();

  GertRuntimeStub runtime_stub;
  runtime_stub.GetSlogStub().SetLevel(DLOG_WARN);
  runtime_stub.GetSlogStub().Clear();
  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 3U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  auto execution_data = ModelV2ExecutorTestHelper::GetExecutionData(model_executor.get(), kMainExeGraph);
  ASSERT_NE(execution_data, nullptr);
  TprtGraphScheduler tprt_graph_scheduler(2U);

  g_runtime_stub_mock = "rtCtxGetCurrent";
  g_runtime_stub_mock_v2 = "rtGetPriCtxByDeviceId";
  ASSERT_NE(tprt_graph_scheduler.Prepare(execution_data), ge::GRAPH_SUCCESS);
  ASSERT_NE(runtime_stub.GetSlogStub().FindLog(DLOG_WARN, "Failed to get current context"), -1);
  g_runtime_stub_mock = "";
  g_runtime_stub_mock_v2 = "";
}

TEST_F(TprtGraphSchedulerUT, Prepare_SetCurrentCtxFailed) {
  auto compute_graph = ShareGraph::IfGraph2();
  ASSERT_NE(compute_graph, nullptr);
  compute_graph->TopologicalSorting();
  GeModelBuilder builder(compute_graph);
  auto ge_root_model = builder.BuildGeRootModel();

  GertRuntimeStub runtime_stub;
  runtime_stub.GetSlogStub().Clear();
  runtime_stub.GetSlogStub().SetLevel(DLOG_WARN);
  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 3U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  auto execution_data = ModelV2ExecutorTestHelper::GetExecutionData(model_executor.get(), kMainExeGraph);
  ASSERT_NE(execution_data, nullptr);
  TprtGraphScheduler tprt_graph_scheduler(2U);

  // 设置环境变量 让rtCtxSetCurrent返回失败
  const char_t * const kEnvValue = "SET_TRANS_VAR_DATA";
  char_t npu_collect_path[MMPA_MAX_PATH] = {};
  mmRealPath(".", &npu_collect_path[0U], MMPA_MAX_PATH);
  const std::string fail_collect_path = (std::string(&npu_collect_path[0U]) + "/mock_fail");
  mmSetEnv(kEnvValue, fail_collect_path.c_str(), 1);

  ASSERT_EQ(tprt_graph_scheduler.Prepare(execution_data), ge::GRAPH_SUCCESS);
  ASSERT_NE(runtime_stub.GetSlogStub().FindLog(DLOG_WARN, "Failed to set current context"), -1);
  // 清理环境变量
  mmSetEnv(kEnvValue, "", 1);
}

}  // namespace gert
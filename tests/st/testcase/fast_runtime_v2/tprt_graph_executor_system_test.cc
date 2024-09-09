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
#include "common/share_graph.h"
#include "faker/global_data_faker.h"
#include "framework/runtime/model_v2_executor.h"
#include "framework/runtime/executor_option/multi_thread_executor_option.h"
#include "core/executor/multi_thread_topological/executor/schedule/config/task_scheduler_config.h"
#include "common/bg_test.h"
#include "runtime/dev.h"
#include "kernel/memory/caching_mem_allocator.h"
#include "stub/gert_runtime_stub.h"
#include "op_impl/data_flow_op_impl.h"
#include "lowering/model_converter.h"
#include "graph/utils/op_desc_utils.h"
#include "register/op_tiling/op_tiling_constants.h"
#include "register/kernel_registry.h"
#include "faker/magic_ops.h"
#include "depends/tprt/src/tprt_stub.h"
#include "kernel/launch_kernel/ai_core_launch_kernel.h"
#include "exe_graph/runtime/gert_tensor_data.h"

namespace gert {
namespace {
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

class MockTprtGraphAandExe : public ge::TprtStub {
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

uint32_t g_stub_output_shape[8 + 1] = {4, 1, 2, 3, 1};
ge::graphStatus StubLaunch_UpdateOutputShape(KernelContext *context) {
  auto extend_context = reinterpret_cast<ExtendedKernelContext *>(context);
  if (strcmp(extend_context->GetComputeNodeInfo()->GetNodeType(), "NonZero") != 0) {
    return ge::GRAPH_SUCCESS;
  }
  auto shape_buffer =
      context->GetInputValue<gert::GertTensorData *>(static_cast<size_t>(kernel::InputCommon::kShapeBufferAddr));
  GE_ASSERT_EOK(
      memcpy_s(shape_buffer->GetAddr(), shape_buffer->GetSize(), g_stub_output_shape, sizeof(g_stub_output_shape)));
  return ge::GRAPH_SUCCESS;
}
}  // namespace

using namespace ge;
class TprtGraphExecutorSystemTest : public bg::BgTest {
 protected:
  void SetUp() override {
    bg::BgTest::SetUp();
    rtSetDevice(0);
  }
  void TearDown() override {
    Test::TearDown();
    while (bg::ValueHolder::PopGraphFrame() != nullptr) {
    }
  }
};

const std::string TransDataStubName = "TransDataStubBin";
const std::string DynamicAtomicStubName = "DynamicAtomicBin";
const std::string DynamicRnnv3StubName = "DynamicRNNV3StubBin";

/**
 * 用例描述： 使用 tprt executor 执行图成功
 *
 * 预置条件：
 * 1. tprt 图相关接口进行打桩，接口都返回成功（st 默认使用tprt_stub中的函数）
 *
 * 测试步骤：
 * 1. 构造一张计算图
 * 2. lowering 这张图
 * 3. 构造 MultiThreadExecutorOption，executor type 为 tprt
 * 4. 创建 modelv2 executor
 * 5. 加载、执行
 *
 * 预期结果：
 * 1. modelv2 executor 执行成功
 */
TEST_F(TprtGraphExecutorSystemTest, GraphExecute_Succeed_By_TprtExecutor) {
  auto graph = ShareGraph::LstmpGraph();
  graph->TopologicalSorting();
  GeModelBuilder builder(graph);
  auto ge_root_model =
      builder
          .AddTaskDef("TransData",
                      AiCoreTaskDefFaker(TransDataStubName).AtomicStubNum(DynamicAtomicStubName).WithHandle())
          .AddTaskDef("DynamicRNNV3", AiCoreTaskDefFaker(DynamicRnnv3StubName))
          .BuildGeRootModel();

  bg::ValueHolder::PopGraphFrame();  // 不需要BgTest自带的Frame
  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  GertRuntimeStub runtime_stub;
  runtime_stub.GetSlogStub().SetLevel(3);
  runtime_stub.GetKernelStub().StubTiling();

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 3U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  auto allocator = memory::CachingMemAllocator::GetAllocator();
  auto mem_block = allocator->Malloc(2048 * 2);
  memset_s(const_cast<void *>(mem_block->GetAddr()), mem_block->GetSize(), 0, 2048 * 2);

  ASSERT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);
  auto outputs = FakeTensors({2048}, 3, const_cast<void *>(mem_block->GetAddr()));

  auto i0 = FakeValue<Tensor>(Tensor{{{2048}, {2048}},
                                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                     kOnHost,
                                     ge::DT_FLOAT16,
                                     const_cast<void *>(mem_block->GetAddr())});
  auto i1 = FakeValue<Tensor>(Tensor{{{2048}, {2048}},
                                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                     kOnHost,
                                     ge::DT_FLOAT16,
                                     const_cast<void *>(mem_block->GetAddr())});
  auto i2 = FakeValue<Tensor>(Tensor{{{2048}, {2048}},
                                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                     kOnHost,
                                     ge::DT_FLOAT16,
                                     const_cast<void *>(mem_block->GetAddr())});

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  ASSERT_EQ(model_executor->Execute({i3.value},
                                    std::vector<Tensor *>({i0.holder.get(), i1.holder.get(), i2.holder.get()}).data(),
                                    3, reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);
  ASSERT_EQ(model_executor->Execute({i3.value},
                                    std::vector<Tensor *>({i0.holder.get(), i1.holder.get(), i2.holder.get()}).data(),
                                    3, reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_SUCCESS);
  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);

  rtStreamDestroy(stream);
  mem_block->Free();
}

/**
 * 用例描述： 构建tptr 图时， thread num 小于2 导致失败
 *
 * 预置条件：
 * 1. MultiThreadExecutorOption thread num 为1
 *
 * 测试步骤：
 * 1. 构造一张计算图
 * 2. lowering这张图
 * 3. 构造 MultiThreadExecutorOption，executor type 为 tprt， thread num 为1
 * 4. 创建 modelv2 executor
 *
 * 预期结果：
 * 1. modelv2 executor 创建失败，返回为nullptr
 */

TEST_F(TprtGraphExecutorSystemTest, GraphExecute_Failed_By_ThreadNumLess2Failed) {
  auto graph = ShareGraph::LstmpGraph();
  graph->TopologicalSorting();
  GeModelBuilder builder(graph);
  auto ge_root_model =
      builder
          .AddTaskDef("TransData",
                      AiCoreTaskDefFaker(TransDataStubName).AtomicStubNum(DynamicAtomicStubName).WithHandle())
          .AddTaskDef("DynamicRNNV3", AiCoreTaskDefFaker(DynamicRnnv3StubName))
          .BuildGeRootModel();

  bg::ValueHolder::PopGraphFrame();  // 不需要BgTest自带的Frame
  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 1U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_EQ(model_executor, nullptr);
}

/**
 * 用例描述： 构建tptr 图时， add node失败，导致ModelV2Executor create 失败
 *
 * 预置条件：
 * 1. 针对tprt tprt_add_node_base 函数进行打桩，返回nullptr
 *
 * 测试步骤：
 * 1. 构造一张计算图
 * 2. lowering这张图
 * 3. 构造 MultiThreadExecutorOption，executor type 为 tprt
 * 4. 创建 modelv2 executor
 *
 * 预期结果：
 * 1. modelv2 executor 创建失败，返回为nullptr
 */

TEST_F(TprtGraphExecutorSystemTest, GraphExecute_Failed_By_TprtGraphAddNodeFailed) {
  class MockTprtAddNode : public ge::TprtStub {
    tprt_node_handle_t tprt_graph_add_node_base(tprt_graph_t graph, tprt_function_header_t *func_header,
                                          const tprt_deps_t *pred_nodes, const tprt_task_attr_t *attr) override {
      return nullptr;
    }
  };
  TprtStub::GetInstance()->SetInstance(std::make_shared<MockTprtAddNode>());
  ge::ScopeGuard guarder([]() { TprtStub::GetInstance()->Reset(); });
  auto graph = ShareGraph::LstmpGraph();
  graph->TopologicalSorting();
  GeModelBuilder builder(graph);
  auto ge_root_model =
      builder
          .AddTaskDef("TransData",
                      AiCoreTaskDefFaker(TransDataStubName).AtomicStubNum(DynamicAtomicStubName).WithHandle())
          .AddTaskDef("DynamicRNNV3", AiCoreTaskDefFaker(DynamicRnnv3StubName))
          .BuildGeRootModel();

  bg::ValueHolder::PopGraphFrame();  // 不需要BgTest自带的Frame
  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 3U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_EQ(model_executor, nullptr);
}

/**
 * 用例描述： 构建tptr 图时， add successor node 失败，导致ModelV2Executor create 失败
 *
 * 预置条件：
 * 1. 针对 tprt tprt_node_add_succ 函数进行打桩，返回 TPRT_ERROR_PARAM_INVALID 错误码
 *
 * 测试步骤：
 * 1. 构造一张计算图
 * 2. lowering这张图
 * 3. 构造 MultiThreadExecutorOption，executor type 为 tprt
 * 4. 创建 modelv2 executor
 *
 * 预期结果：
 * 1. modelv2 executor 创建失败，返回为nullptr
 */

TEST_F(TprtGraphExecutorSystemTest, GraphExecute_Failed_By_TprtGraphAddSuccFailed) {
  class MockTprtAddSucc : public ge::TprtStub {
    tprtErr_t tprt_graph_node_add_succ(tprt_graph_t graph, tprt_node_handle_t node, const tprt_deps_t *succ_nodes) override {
      return TPRT_ERROR_PARAM_INVALID;
    }
  };
  TprtStub::GetInstance()->SetInstance(std::make_shared<MockTprtAddSucc>());
  ge::ScopeGuard guarder([]() { TprtStub::GetInstance()->Reset(); });
  auto graph = ShareGraph::LstmpGraph();
  graph->TopologicalSorting();
  GeModelBuilder builder(graph);
  auto ge_root_model =
      builder
          .AddTaskDef("TransData",
                      AiCoreTaskDefFaker(TransDataStubName).AtomicStubNum(DynamicAtomicStubName).WithHandle())
          .AddTaskDef("DynamicRNNV3", AiCoreTaskDefFaker(DynamicRnnv3StubName))
          .BuildGeRootModel();

  bg::ValueHolder::PopGraphFrame();  // 不需要BgTest自带的Frame
  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 3U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_EQ(model_executor, nullptr);
}

/**
 * 用例描述： 使用 tprt executor 执行图失败， tprt将错误码透传给GE
 *
 * 预置条件：
 * 1. tprt tprt_graph_exec_sync 接口返回失败，tprt_graph_get_error_storage 设置 error info信息为 GRAPH_PARAM_INVALID
 *
 * 测试步骤：
 * 1. 构造一张计算图
 * 2. lowering 这张图
 * 3. 构造 MultiThreadExecutorOption，executor type 为 tprt
 * 4. 创建 modelv2 executor
 * 5. 加载、执行
 *
 * 预期结果：
 * 1. modelv2 executor 执行失败, 失败错误码为 GRAPH_PARAM_INVALID
 */

TEST_F(TprtGraphExecutorSystemTest, GraphExecute_Failed_By_TprtGraphExecuteFailed) {
  class MockTprtGraphExec : public ge::TprtStub {
    tprt_node_handle_t tprt_graph_add_node_base(tprt_graph_t graph, tprt_function_header_t *func_header,
                                                const tprt_deps_t *pred_nodes, const tprt_task_attr_t *attr) override {
      if (func_header != nullptr) {
        TprtTaskCtx * task = (TprtTaskCtx *)((uintptr_t)func_header - OFFSETOF(TprtTaskCtx, ufunc));
        new (task) TprtTaskCtx();
        ((tprt_function_header_t *)&(task->ufunc))->destroy(&(task->ufunc));
        delete task;
      }
      return reinterpret_cast<tprt_node_handle_t>(0X123456);
    }
    void *tprt_alloc_auto_managed_control_task_function_storage() override {
      TprtTaskCtx *task = new (std::nothrow) TprtTaskCtx();
      return task == nullptr ? nullptr : &task->ufunc.storage;
    }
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
  TprtStub::GetInstance()->SetInstance(std::make_shared<MockTprtGraphExec>());
  ge::ScopeGuard guarder([]() { TprtStub::GetInstance()->Reset(); });
  auto graph = ShareGraph::LstmpGraph();
  graph->TopologicalSorting();
  GeModelBuilder builder(graph);
  auto ge_root_model =
      builder
          .AddTaskDef("TransData",
                      AiCoreTaskDefFaker(TransDataStubName).AtomicStubNum(DynamicAtomicStubName).WithHandle())
          .AddTaskDef("DynamicRNNV3", AiCoreTaskDefFaker(DynamicRnnv3StubName))
          .BuildGeRootModel();

  bg::ValueHolder::PopGraphFrame();  // 不需要BgTest自带的Frame
  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  GertRuntimeStub runtime_stub;
  runtime_stub.GetSlogStub().SetLevel(3);
  runtime_stub.GetKernelStub().StubTiling();

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 3U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  auto allocator = memory::CachingMemAllocator::GetAllocator();
  auto mem_block = allocator->Malloc(2048 * 2);
  memset_s(const_cast<void *>(mem_block->GetAddr()), mem_block->GetSize(), 0, 2048 * 2);

  ASSERT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);
  auto outputs = FakeTensors({2048}, 3, const_cast<void *>(mem_block->GetAddr()));

  auto i0 = FakeValue<Tensor>(Tensor{{{2048}, {2048}},
                                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                     kOnHost,
                                     ge::DT_FLOAT16,
                                     const_cast<void *>(mem_block->GetAddr())});
  auto i1 = FakeValue<Tensor>(Tensor{{{2048}, {2048}},
                                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                     kOnHost,
                                     ge::DT_FLOAT16,
                                     const_cast<void *>(mem_block->GetAddr())});
  auto i2 = FakeValue<Tensor>(Tensor{{{2048}, {2048}},
                                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                     kOnHost,
                                     ge::DT_FLOAT16,
                                     const_cast<void *>(mem_block->GetAddr())});

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  ASSERT_EQ(model_executor->Execute({i3.value},
                                    std::vector<Tensor *>({i0.holder.get(), i1.holder.get(), i2.holder.get()}).data(),
                                    3, reinterpret_cast<Tensor **>(outputs.GetAddrList()), outputs.size()),
            ge::GRAPH_PARAM_INVALID);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);

  rtStreamDestroy(stream);
  mem_block->Free();
}

/**
 * 用例描述： 有If算子的图使用 tprt executor 执行成功
 *
 * 预置条件：
 * 1. tprt 图相关接口进行打桩，接口都返回成功（st 默认使用tprt_stub中的函数）
 *
 * 测试步骤：
 * 1. 构造一张带有If算子的计算图
 * 2. lowering 这张图
 * 3. 构造 MultiThreadExecutorOption，executor type 为 tprt
 * 4. 创建 modelv2 executor
 * 5. 加载、执行
 *
 * 预期结果：
 * 1. modelv2 executor 执行成功
 */
TEST_F(TprtGraphExecutorSystemTest, IfGraphExecute_Succeed_By_TprtExecutor) {
  auto compute_graph = ShareGraph::IfGraph2();
  ASSERT_NE(compute_graph, nullptr);
  compute_graph->TopologicalSorting();
  GeModelBuilder builder(compute_graph);
  auto ge_root_model = builder.BuildGeRootModel();

  GertRuntimeStub runtime_stub;
  runtime_stub.GetSlogStub().SetLevel(3);
  runtime_stub.StubByNodeTypes({"Shape", "Rank"});

  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 3U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  auto input_holder = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT).Shape({8, 3, 224, 224}).Build();
  auto pred_tensor = TensorFaker().Placement(kOnHost).DataType(ge::DT_INT32).Value<int32_t>({1}).Build();
  std::vector<Tensor *> inputs{pred_tensor.GetTensor(), input_holder.GetTensor()};
  auto output_holder = TensorFaker().Placement(kOnHost).DataType(ge::DT_INT64).Shape({8}).Build();
  std::vector<Tensor *> outputs{output_holder.GetTensor()};
  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto stream_value = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

  ASSERT_EQ(model_executor->Execute({stream_value.value}, inputs.data(), inputs.size(), outputs.data(), outputs.size()),
            ge::GRAPH_SUCCESS);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  rtStreamDestroy(stream);
}

/**
 * 用例描述： 有If算子的图使用 tprt executor 执行成功
 *
 * 预置条件：
 * 1. tprt 图相关接口进行打桩，接口都返回成功
 * 2. 针对tprt_graph_add_node_base、tprt_alloc_auto_managed_control_task_function_storage、tprt_graph_exec_sync接口进行打桩，创建一个tprt task，
 * tprt_graph_exec_sync 中执行相关task
 *
 * 测试步骤：
 * 1. 构造一张带有If算子的计算图
 * 2. lowering 这张图
 * 3. 构造 MultiThreadExecutorOption，executor type 为 tprt
 * 4. 创建 modelv2 executor
 * 5. 加载、执行
 *
 * 预期结果：
 * 1. modelv2 executor 执行成功
 */

TEST_F(TprtGraphExecutorSystemTest, IfGraphExecute_SucceedV2_By_TprtExecutor) {
  TprtStub::GetInstance()->SetInstance(std::make_shared<MockTprtGraphAandExe>());
  ge::ScopeGuard guarder([]() { TprtStub::GetInstance()->Reset(); });

  auto compute_graph = ShareGraph::IfGraph2();
  ASSERT_NE(compute_graph, nullptr);
  compute_graph->TopologicalSorting();
  GeModelBuilder builder(compute_graph);
  auto ge_root_model = builder.BuildGeRootModel();

  GertRuntimeStub runtime_stub;
  runtime_stub.GetSlogStub().SetLevel(3);
  runtime_stub.StubByNodeTypes({"Shape", "Rank"});

  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 3U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  auto input_holder = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT).Shape({8, 3, 224, 224}).Build();
  auto pred_tensor = TensorFaker().Placement(kOnHost).DataType(ge::DT_INT32).Value<int32_t>({1}).Build();
  std::vector<Tensor *> inputs{pred_tensor.GetTensor(), input_holder.GetTensor()};
  auto output_holder = TensorFaker().Placement(kOnHost).DataType(ge::DT_INT64).Shape({8}).Build();
  std::vector<Tensor *> outputs{output_holder.GetTensor()};
  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto stream_value = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

  ASSERT_EQ(model_executor->Execute({stream_value.value}, inputs.data(), inputs.size(), outputs.data(), outputs.size()),
            ge::GRAPH_SUCCESS);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  rtStreamDestroy(stream);
}

/**
 * 用例描述： 有while算子的图使用 tprt executor 执行成功
 *
 * 预置条件：
 * 1. tprt 图相关接口进行打桩，接口都返回成功（st 默认使用tprt_stub中的函数）
 *
 * 测试步骤：
 * 1. 构造一张带有while算子的计算图
 * 2. lowering 这张图
 * 3. 构造 MultiThreadExecutorOption，executor type 为 tprt
 * 4. 创建 modelv2 executor
 * 5. 加载、执行
 *
 * 预期结果：
 * 1. modelv2 executor 执行成功
 */
TEST_F(TprtGraphExecutorSystemTest, WhileGraphExecute_Succeed_By_TprtExecutor) {
  GertRuntimeStub runtime_stub;
  runtime_stub.GetSlogStub().SetLevel(3);
  MagicOpFakerBuilder("LessThan_5")
      .OutputPlacement(kOnHost)
      .KernelFunc([](KernelContext *ctx) {
        auto input = ctx->GetInputPointer<GertTensorData>(kFkiStart + 1)->GetAddr();
        auto output = ctx->GetOutputPointer<GertTensorData>(1)->GetAddr();
        *static_cast<bool *>(output) = (*static_cast<int32_t *>(input) < 5);
        return ge::GRAPH_SUCCESS;
      })
      .Build(runtime_stub);

  MagicOpFakerBuilder("Add_1")
      .KernelFunc([](KernelContext *ctx) {
        auto input = ctx->GetInputPointer<GertTensorData>(kFkiStart + 1);
        auto tensor_data = ctx->GetOutputPointer<GertTensorData>(1);
        *static_cast<int32_t *>(tensor_data->GetAddr()) = *static_cast<int32_t *>(input->GetAddr()) + 1;
        tensor_data->SetPlacement(input->GetPlacement());
        tensor_data->SetSize(input->GetSize());
        return ge::GRAPH_SUCCESS;
      })
      .Build(runtime_stub);

  for (auto &graph : {ShareGraph::WhileGraph2(), ShareGraph::WhileGraph2(true)}) {
    graph->TopologicalSorting();
    GeModelBuilder builder(graph);
    auto ge_root_model = builder.BuildGeRootModel();

    bg::ValueHolder::PopGraphFrame();  // 不需要BgTest自带的Frame
    auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
    ASSERT_NE(exe_graph, nullptr);

    auto option = MultiThreadExecutorOption(ExecutorType::kTprt,3U);
    auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
    ASSERT_NE(model_executor, nullptr);

    int32_t output = 0;
    ASSERT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);
    auto outputs = FakeTensors({}, 1, &output);

    rtStream_t stream;
    ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
    auto i1 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

    auto inputs = FakeTensors({}, 1);
    *static_cast<int32_t *>(inputs.data()[0].GetAddr()) = 0;

    ASSERT_EQ(model_executor->Execute({i1.value}, inputs.GetTensorList(), inputs.size(), outputs.GetTensorList(),
                                      outputs.size()),
              ge::GRAPH_SUCCESS);

    ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
    rtStreamDestroy(stream);
  }
}

/**
 * 用例描述： 有while算子的图使用 tprt executor 执行成功
 *
 * 预置条件：
 * 1. tprt 图相关接口进行打桩，接口都返回成功（st 默认使用tprt_stub中的函数）
 * 2. 开启ExecutorSubscriberInfo 信息（通过GertRuntimeStub设置）
 *
 * 测试步骤：
 * 1. 构造一张带有while算子的计算图
 * 2. lowering 这张图
 * 3. 构造 MultiThreadExecutorOption，executor type 为 tprt
 * 4. 创建 modelv2 executor
 * 5. 加载、执行
 *
 * 预期结果：
 * 1. modelv2 executor 执行成功
 */
TEST_F(TprtGraphExecutorSystemTest, WhileGraphExecute_SucceedV2_By_TprtExecutor) {
  TprtStub::GetInstance()->SetInstance(std::make_shared<MockTprtGraphAandExe>());
  ge::ScopeGuard guarder([]() { TprtStub::GetInstance()->Reset(); });
  GertRuntimeStub runtime_stub;
  runtime_stub.GetSlogStub().SetLevel(3);
  MagicOpFakerBuilder("LessThan_5")
      .OutputPlacement(kOnHost)
      .KernelFunc([](KernelContext *ctx) {
        auto input = ctx->GetInputPointer<GertTensorData>(kFkiStart + 1)->GetAddr();
        auto output = ctx->GetOutputPointer<GertTensorData>(1)->GetAddr();
        *static_cast<bool *>(output) = (*static_cast<int32_t *>(input) < 5);
        return ge::GRAPH_SUCCESS;
      })
      .Build(runtime_stub);

  MagicOpFakerBuilder("Add_1")
      .KernelFunc([](KernelContext *ctx) {
        auto input = ctx->GetInputPointer<GertTensorData>(kFkiStart + 1);
        auto tensor_data = ctx->GetOutputPointer<GertTensorData>(1);
        *static_cast<int32_t *>(tensor_data->GetAddr()) = *static_cast<int32_t *>(input->GetAddr()) + 1;
        tensor_data->SetPlacement(input->GetPlacement());
        tensor_data->SetSize(input->GetSize());
        return ge::GRAPH_SUCCESS;
      })
      .Build(runtime_stub);

  for (auto &graph : {ShareGraph::WhileGraph2(), ShareGraph::WhileGraph2(true)}) {
    graph->TopologicalSorting();
    GeModelBuilder builder(graph);
    auto ge_root_model = builder.BuildGeRootModel();

    bg::ValueHolder::PopGraphFrame();  // 不需要BgTest自带的Frame
    auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
    ASSERT_NE(exe_graph, nullptr);

    auto option = MultiThreadExecutorOption(ExecutorType::kTprt,3U);
    auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
    ASSERT_NE(model_executor, nullptr);

    int32_t output = 0;
    ASSERT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);
    auto outputs = FakeTensors({}, 1, &output);

    rtStream_t stream;
    ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
    auto i1 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

    auto inputs = FakeTensors({}, 1);
    *static_cast<int32_t *>(inputs.data()[0].GetAddr()) = 0;

    ASSERT_EQ(model_executor->Execute({i1.value}, inputs.GetTensorList(), inputs.size(), outputs.GetTensorList(),
                                      outputs.size()),
              ge::GRAPH_SUCCESS);

    ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
    rtStreamDestroy(stream);
  }
}

/**
 * 用例描述： 有case算子的图使用 tprt executor 执行成功
 *
 * 预置条件：
 * 1. tprt 图相关接口进行打桩，接口都返回成功（st 默认使用tprt_stub中的函数）
 *
 * 测试步骤：
 * 1. 构造一张带有case算子的计算图
 * 2. lowering 这张图
 * 3. 构造 MultiThreadExecutorOption，executor type 为 tprt
 * 4. 创建 modelv2 executor
 * 5. 加载、执行
 *
 * 预期结果：
 * 1. modelv2 executor 执行成功
 */
TEST_F(TprtGraphExecutorSystemTest, CaseGraphExecute_Succeed_By_TprtExecutor) {
  auto compute_graph = ShareGraph::CaseGraph();
  ASSERT_NE(compute_graph, nullptr);
  compute_graph->TopologicalSorting();
  GeModelBuilder builder(compute_graph);
  auto ge_root_model = builder.BuildGeRootModel();

  GertRuntimeStub runtime_stub;
  runtime_stub.GetSlogStub().SetLevel(3);
  runtime_stub.StubByNodeTypes({"Shape", "Rank", "Size"});

  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 3U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  auto input_holder = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT).Shape({8, 3, 224, 224}).Build();
  auto index_tensor = TensorFaker().Placement(kOnHost).DataType(ge::DT_INT32).Value<int32_t>({-1}).Build();
  std::vector<Tensor *> inputs{index_tensor.GetTensor(), input_holder.GetTensor()};
  auto output_holder = TensorFaker().Placement(kOnHost).DataType(ge::DT_INT64).Shape({8}).Build();
  std::vector<Tensor *> outputs{output_holder.GetTensor()};
  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto stream_value = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

  ASSERT_EQ(model_executor->Execute({stream_value.value}, inputs.data(), inputs.size(), outputs.data(), outputs.size()),
            ge::GRAPH_SUCCESS);

  ASSERT_EQ(model_executor->Execute({stream_value.value}, inputs.data(), inputs.size(), outputs.data(), outputs.size()),
            ge::GRAPH_SUCCESS);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  rtStreamDestroy(stream);
}

/**
 * 用例描述： 带有三类算子的图，launch num 和 sync stream num 配比小于10，不选择多线程执行器
 *
 * 预置条件：
 * 1. Fake NonZero算子的lowering和对应InferShapeRange等执行kernel
 *
 * 测试步骤：
 * 1. 构造一张带有三类算子的计算图
 * 2. lowering 这张图
 * 3. 构造 MultiThreadExecutorOption，executor type 为 tprt
 * 4. fake输入tensor，值为{1,2,3,4}；fake输出Tensor，shape为{8,3,224,224}
 * 5. 打桩KernelLaunch，遇到NonZero时，将shape buffer刷新为1，2，3，4
 * 6. 创建 modelv2 executor
 * 7. 加载、执行
 *
 * 预期结果：
 * 1. 选择执行器时有 modify executor type from tprt to other 打印
 * 2. 根据条件选择 sequential-executor
 * 3. 图执行成功
 */
TEST_F(TprtGraphExecutorSystemTest, ThirdClassGraphExecute_SelectOtherExecutor_WithMutilThreadOption) {
  auto graph = ShareGraph::BuildAiCoreThirdClassNodeGraph();
  graph->TopologicalSorting();
  GeModelBuilder builder(graph);
  auto ge_root_model = builder.AddTaskDef("Add", AiCoreTaskDefFaker("AddStubBin").WithHandle())
      .AddTaskDef("NonZero", AiCoreTaskDefFaker("NonZeroStubBin").WithHandle())
      .BuildGeRootModel();

  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  GertRuntimeStub runtime_stub;
  runtime_stub.GetSlogStub().SetLevel(1);
  runtime_stub.GetKernelStub().StubTiling().SetUp("LaunchKernelWithHandle", StubLaunch_UpdateOutputShape);

  auto option = MultiThreadExecutorOption(ExecutorType::kTprt, 2U);
  auto model_executor = ModelV2Executor::Create(exe_graph, option, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  ASSERT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  auto output = TensorFaker().StorageShape({8, 1, 224, 224, 16}).OriginShape({8, 3, 224, 224}).Build();
  output.GetTensor()->SetPlacement(kOnDeviceHbm);
  std::vector<Tensor *> outputs = {output.GetTensor()};
  auto inputs = FakeTensors({1, 2, 3, 4}, 2);

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(), outputs.data(), outputs.size()),
            ge::GRAPH_SUCCESS);

  ASSERT_EQ(model_executor->Execute({i3.value}, inputs.GetTensorList(), inputs.size(), outputs.data(), outputs.size()),
            ge::GRAPH_SUCCESS);

//  EXPECT_EQ(output.GetTensor()->GetOriginShape(), Shape({1, 2, 3, 1}));
//  EXPECT_EQ(output.GetTensor()->GetStorageShape(), Shape({1, 2, 3, 1}));

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  rtStreamDestroy(stream);
}
}  // namespace gert

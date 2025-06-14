/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "ge_graph_dsl/graph_dsl.h"
#include "eager_style_graph_builder/all_ops_cpp.h"
#include "eager_style_graph_builder/esb_graph.h"
#include "eager_style_graph_builder/compliant_op_desc_builder.h"
#include "graph/utils/graph_utils_ex.h"
#include "jit_execution/user_graph_ctrl.h"
#include "stub/gert_runtime_stub.h"
#include <vector>
#include "jit_share_graph.h"
#include "common/model/external_allocator_manager.h"
#include "st/stubs/utils/mock_ops_kernel_builder.h"
#include "ge_running_env/dir_env.h"
#include "faker/space_registry_faker.h"
#include "common_setup.h"
#include "ge/ge_api.h"

using namespace testing;

namespace ge {
class UserGraphControlUT : public testing::Test {
 protected:
  void SetUp() override {
    CommonSetupUtil::CommonSetup();
    gert_stub_.GetKernelStub().StubTiling();
    RuntimeStub::Install(nullptr); // gert的rts stub不能在多线程环境下工作，因此使用默认rts stub
  }
  void TearDown() override {
    CommonSetupUtil::CommonTearDown();
    gert_stub_.Clear();
  }
  gert::GertRuntimeStub gert_stub_;
};

TEST_F(UserGraphControlUT, AddGraphInstance_Success) {
  uint64_t session_id = 0;
  InnerSession inner_session(session_id, {});
  EXPECT_EQ(inner_session.Initialize(), SUCCESS);
  uint32_t user_graph_id = 0u;
  auto graph = JitShareGraph::AllNormalNodes();
  auto compute_graph = GraphUtilsEx::GetComputeGraph(*graph.get());
  CompileContext compile_context(inner_session);

  auto ctrl = MakeUnique<UserGraphControl>(user_graph_id, compute_graph, compile_context, inner_session);
  EXPECT_NE(ctrl, nullptr);
  EXPECT_EQ(ctrl->AddGraphInstance(), SUCCESS);

  EXPECT_EQ(ctrl->Finalize(), SUCCESS);
  EXPECT_EQ(inner_session.Finalize(), SUCCESS);
}

TEST_F(UserGraphControlUT, AddGraphInstance_MultiThread_Success) {
  uint64_t session_id = 0;
  InnerSession inner_session(session_id, {});
  EXPECT_EQ(inner_session.Initialize(), SUCCESS);
  uint32_t user_graph_id = 0u;
  auto graph = JitShareGraph::AllNormalNodes();
  auto compute_graph = GraphUtilsEx::GetComputeGraph(*graph.get());
  CompileContext compile_context(inner_session);

  auto ctrl = MakeUnique<UserGraphControl>(user_graph_id, compute_graph, compile_context, inner_session);
  EXPECT_NE(ctrl, nullptr);
  ThreadPool thread_pool("tset", 8);
  std::vector<std::future<Status>> futs;
  for (size_t i = 0u; i< 10; ++i) {
    auto fut = thread_pool.commit([&ctrl, this]() -> Status {
      EXPECT_EQ(ctrl->AddGraphInstance(), SUCCESS);
      return SUCCESS;
    });
    EXPECT_TRUE(fut.valid());
    futs.emplace_back(std::move(fut));
  }
  for (auto &fut : futs) {
    EXPECT_EQ(fut.get(), SUCCESS);
  }
  // todo check log

  thread_pool.Destroy();
  EXPECT_EQ(ctrl->Finalize(), SUCCESS);
  EXPECT_EQ(inner_session.Finalize(), SUCCESS);
}

TEST_F(UserGraphControlUT, RunGraphAsync_Success) {
  uint64_t session_id = 0;
  InnerSession inner_session(session_id, {});
  EXPECT_EQ(inner_session.Initialize(), SUCCESS);
  uint32_t user_graph_id = 0u;
  auto graph = JitShareGraph::AllNormalNodes();
  auto compute_graph = GraphUtilsEx::GetComputeGraph(*graph.get());
  CompileContext compile_context(inner_session);

  auto ctrl = MakeUnique<UserGraphControl>(user_graph_id, compute_graph, compile_context, inner_session);
  EXPECT_NE(ctrl, nullptr);
  EXPECT_EQ(ctrl->AddGraphInstance(), SUCCESS);

  // prepare run task
  std::vector<int64_t> shape_dim = {2, 3, 3, 2};
  TensorDesc td(Shape(shape_dim), FORMAT_NCHW, DT_FLOAT);
  td.SetOriginShape(Shape(shape_dim)); // todo check tfa set origin shape?
  Tensor tensor(td);
  std::vector<Tensor> inputs{std::move(tensor)};
  std::vector<Tensor> outputs;
  const RunAsyncCallback callback = [&](Status status, std::vector<Tensor> &outputs) {
    EXPECT_EQ(status, SUCCESS);
    EXPECT_EQ(outputs.size(), 1);
    EXPECT_EQ(outputs[0].GetTensorDesc().GetShape().GetDims(), shape_dim);
    return SUCCESS;
  };
  auto task = MakeUnique<UserGraphExecution>(user_graph_id, inputs, callback);

  ctrl->RunGraphAsync(task);

  dlog_setlevel(GE_MODULE_NAME, 1, 0);
  EXPECT_EQ(ctrl->Finalize(), SUCCESS);
  EXPECT_EQ(inner_session.Finalize(), SUCCESS);
}

TEST_F(UserGraphControlUT, RunGraphAsync_MultiThread_Success) {
  uint64_t session_id = 0;
  InnerSession inner_session(session_id, {});
  EXPECT_EQ(inner_session.Initialize(), SUCCESS);
  uint32_t user_graph_id = 0u;
  auto graph = JitShareGraph::AllNormalNodes();
  auto compute_graph = GraphUtilsEx::GetComputeGraph(*graph.get());
  CompileContext compile_context(inner_session);

  dlog_setlevel(GE_MODULE_NAME, 1, 0);
  auto ctrl = MakeUnique<UserGraphControl>(user_graph_id, compute_graph, compile_context, inner_session);
  EXPECT_NE(ctrl, nullptr);
  ThreadPool thread_pool("tset", 8);
  std::vector<std::future<Status>> futs;
  for (size_t i = 0u; i< 10; ++i) {
    auto fut = thread_pool.commit([&ctrl, this]() -> Status {
      EXPECT_EQ(ctrl->AddGraphInstance(), SUCCESS);
      return SUCCESS;
    });
    EXPECT_TRUE(fut.valid());
    futs.emplace_back(std::move(fut));
  }
  for (auto &fut : futs) {
    EXPECT_EQ(fut.get(), SUCCESS);
  }

  // prepare run task
  std::vector<int64_t> shape_dim = {2, 3, 3, 2};
  dlog_setlevel(GE_MODULE_NAME, 1, 0);
  futs.clear();
  for (size_t i = 0u; i< 10; ++i) {
    auto fut = thread_pool.commit([&user_graph_id, &ctrl, this, &shape_dim]() -> Status {
      const RunAsyncCallback callback = [&](Status status, std::vector<Tensor> &outputs) {
        EXPECT_EQ(status, SUCCESS);
        EXPECT_EQ(outputs.size(), 1);
        if (outputs.empty()) {
          return FAILED;
        }
        EXPECT_EQ(outputs[0].GetTensorDesc().GetShape().GetDims(), shape_dim);
        return SUCCESS;
      };
      TensorDesc td(Shape(shape_dim), FORMAT_NCHW, DT_FLOAT);
      td.SetOriginShape(Shape(shape_dim)); // todo check tfa set origin shape?
      Tensor tensor(td);
      std::vector<Tensor> inputs{tensor};
      std::vector<Tensor> outputs;
      auto task = MakeUnique<UserGraphExecution>(user_graph_id, inputs, callback);
      ctrl->RunGraphAsync(task);
      return SUCCESS;
    });
    EXPECT_TRUE(fut.valid());
    futs.emplace_back(std::move(fut));
  }
  for (auto &fut : futs) {
    EXPECT_EQ(fut.get(), SUCCESS);
  }

  EXPECT_EQ(ctrl->Finalize(), SUCCESS);
  EXPECT_EQ(inner_session.Finalize(), SUCCESS);
}

TEST_F(UserGraphControlUT, RunGraphAsync_StaticShape_Success) {
  uint64_t session_id = 0;
  InnerSession inner_session(session_id, {});
  EXPECT_EQ(inner_session.Initialize(), SUCCESS);
  uint32_t user_graph_id = 0u;
  auto graph = JitShareGraph::AllNormalNodesStaticShape();
  auto compute_graph = GraphUtilsEx::GetComputeGraph(*graph.get());
  CompileContext compile_context(inner_session);

  auto ctrl = MakeUnique<UserGraphControl>(user_graph_id, compute_graph, compile_context, inner_session);
  EXPECT_NE(ctrl, nullptr);
  EXPECT_EQ(ctrl->AddGraphInstance(), SUCCESS);

  // prepare run task
  std::vector<int64_t> shape_dim = {2, 3, 3, 2};
  TensorDesc td(Shape(shape_dim), FORMAT_NCHW, DT_FLOAT);
  td.SetOriginShape(Shape(shape_dim)); // todo check tfa set origin shape?
  Tensor tensor(td);
  std::vector<Tensor> inputs{std::move(tensor)};
  std::vector<Tensor> outputs;
  const RunAsyncCallback callback = [&](Status status, std::vector<Tensor> &outputs) {
    EXPECT_EQ(status, SUCCESS);
    EXPECT_EQ(outputs.size(), 1);
    EXPECT_EQ(outputs[0].GetTensorDesc().GetShape().GetDims(), shape_dim);
    return SUCCESS;
  };
  auto task = MakeUnique<UserGraphExecution>(user_graph_id, inputs, callback);

  ctrl->RunGraphAsync(task);

  dlog_setlevel(GE_MODULE_NAME, 1, 0);
  EXPECT_EQ(ctrl->Finalize(), SUCCESS);
  EXPECT_EQ(inner_session.Finalize(), SUCCESS);
}

TEST_F(UserGraphControlUT, RunGraphAsync_StaticShape_MultiThread_Success) {
  uint64_t session_id = 0;
  InnerSession inner_session(session_id, {});
  EXPECT_EQ(inner_session.Initialize(), SUCCESS);
  uint32_t user_graph_id = 0u;
  auto graph = JitShareGraph::AllNormalNodesStaticShape();
  auto compute_graph = GraphUtilsEx::GetComputeGraph(*graph.get());
  CompileContext compile_context(inner_session);

  dlog_setlevel(GE_MODULE_NAME, 1, 0);
  auto ctrl = MakeUnique<UserGraphControl>(user_graph_id, compute_graph, compile_context, inner_session);
  EXPECT_NE(ctrl, nullptr);
  ThreadPool thread_pool("tset", 8);
  std::vector<std::future<Status>> futs;
  for (size_t i = 0u; i< 10; ++i) {
    auto fut = thread_pool.commit([&ctrl, this]() -> Status {
      EXPECT_EQ(ctrl->AddGraphInstance(), SUCCESS);
      return SUCCESS;
    });
    EXPECT_TRUE(fut.valid());
    futs.emplace_back(std::move(fut));
  }
  for (auto &fut : futs) {
    EXPECT_EQ(fut.get(), SUCCESS);
  }

  // prepare run task
  std::vector<int64_t> shape_dim = {2, 3, 3, 2};
  dlog_setlevel(GE_MODULE_NAME, 1, 0);
  futs.clear();
  for (size_t i = 0u; i < 10; ++i) {
    auto fut = thread_pool.commit([&user_graph_id, &ctrl, this, &shape_dim]() -> Status {
      const RunAsyncCallback callback = [&](Status status, std::vector<Tensor> &outputs) {
        EXPECT_EQ(status, SUCCESS);
        EXPECT_EQ(outputs.size(), 1);
        if (outputs.empty()) {
          return FAILED;
        }
        EXPECT_EQ(outputs[0].GetTensorDesc().GetShape().GetDims(), shape_dim);
        return SUCCESS;
      };
      TensorDesc td(Shape(shape_dim), FORMAT_NCHW, DT_FLOAT);
      td.SetOriginShape(Shape(shape_dim)); // todo check tfa set origin shape?
      Tensor tensor(td);
      std::vector<Tensor> inputs{tensor};
      std::vector<Tensor> outputs;
      auto task = MakeUnique<UserGraphExecution>(user_graph_id, inputs, callback);
      ctrl->RunGraphAsync(task);
      return SUCCESS;
    });
    EXPECT_TRUE(fut.valid());
    futs.emplace_back(std::move(fut));
  }
  for (auto &fut : futs) {
    EXPECT_EQ(fut.get(), SUCCESS);
  }

  EXPECT_EQ(ctrl->Finalize(), SUCCESS);
  EXPECT_EQ(inner_session.Finalize(), SUCCESS);
}

}  // namespace ge
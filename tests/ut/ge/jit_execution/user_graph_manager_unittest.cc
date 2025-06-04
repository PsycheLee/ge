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
#include "jit_execution/user_graphs_manager.h"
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
class UserGraphsManagerlUT : public testing::Test {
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

TEST_F(UserGraphsManagerlUT, AddGraph_RemoveGraph_Success) {
  uint64_t session_id = 0;
  InnerSession inner_session(session_id, {});
  EXPECT_EQ(inner_session.Initialize(), SUCCESS);
  UserGraphsManager user_graph_manager(inner_session);

  uint32_t user_graph_id = 0u;
  auto graph = JitShareGraph::AllNormalNodes();
  auto compute_graph = GraphUtilsEx::GetComputeGraph(*graph.get());
  const std::map<std::string, std::string> options;
  EXPECT_EQ(user_graph_manager.AddGraph(user_graph_id, *graph, options), SUCCESS);
  EXPECT_EQ(user_graph_manager.BuildGraph(user_graph_id, {}), SUCCESS);
  EXPECT_FALSE(user_graph_manager.IsGraphNeedRebuild(user_graph_id));
  EXPECT_EQ(user_graph_manager.RemoveGraph(user_graph_id), SUCCESS);

  EXPECT_EQ(user_graph_manager.Finalize(), SUCCESS);
  EXPECT_EQ(inner_session.Finalize(), SUCCESS);
}
TEST_F(UserGraphsManagerlUT, AddGraph_Twice_Success) {
  uint64_t session_id = 0;
  InnerSession inner_session(session_id, {});
  EXPECT_EQ(inner_session.Initialize(), SUCCESS);
  UserGraphsManager user_graph_manager(inner_session);

  uint32_t user_graph_id = 0u;
  auto graph = JitShareGraph::AllNormalNodes();
  auto compute_graph = GraphUtilsEx::GetComputeGraph(*graph.get());
  const std::map<std::string, std::string> options;
  EXPECT_EQ(user_graph_manager.AddGraph(user_graph_id, *graph, options), SUCCESS);
  EXPECT_EQ(user_graph_manager.AddGraph(user_graph_id, *graph, options), SUCCESS);
  EXPECT_EQ(user_graph_manager.BuildGraph(user_graph_id, {}), SUCCESS);
  EXPECT_FALSE(user_graph_manager.IsGraphNeedRebuild(user_graph_id));
  EXPECT_EQ(user_graph_manager.RemoveGraph(user_graph_id), SUCCESS);

  EXPECT_EQ(user_graph_manager.Finalize(), SUCCESS);
  EXPECT_EQ(inner_session.Finalize(), SUCCESS);
}

TEST_F(UserGraphsManagerlUT, RemoveGraph_NotExist) {
  uint64_t session_id = 0;
  InnerSession inner_session(session_id, {});
  EXPECT_EQ(inner_session.Initialize(), SUCCESS);
  UserGraphsManager user_graph_manager(inner_session);

  EXPECT_EQ(user_graph_manager.RemoveGraph(0), FAILED);

  EXPECT_EQ(user_graph_manager.Finalize(), SUCCESS);
  EXPECT_EQ(inner_session.Finalize(), SUCCESS);
}

TEST_F(UserGraphsManagerlUT, RunGraphAsync_Success) {
  uint64_t session_id = 0;
  InnerSession inner_session(session_id, {});
  EXPECT_EQ(inner_session.Initialize(), SUCCESS);
  UserGraphsManager user_graph_manager(inner_session);

  uint32_t user_graph_id = 0u;
  auto graph = JitShareGraph::AllNormalNodes();
  auto compute_graph = GraphUtilsEx::GetComputeGraph(*graph.get());
  const std::map<std::string, std::string> options;
  EXPECT_EQ(user_graph_manager.AddGraph(user_graph_id, *graph, options), SUCCESS);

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
  EXPECT_EQ(user_graph_manager.RunGraphAsync(user_graph_id, inputs, callback), SUCCESS);
  EXPECT_EQ(user_graph_manager.RemoveGraph(user_graph_id), SUCCESS);

  EXPECT_EQ(user_graph_manager.Finalize(), SUCCESS);
  EXPECT_EQ(inner_session.Finalize(), SUCCESS);
}

TEST_F(UserGraphsManagerlUT, IsGraphNeedRebuild_False) {
  uint64_t session_id = 0;
  InnerSession inner_session(session_id, {});
  EXPECT_EQ(inner_session.Initialize(), SUCCESS);
  UserGraphsManager user_graph_manager(inner_session);

  uint32_t user_graph_id = 0u;
  auto graph = JitShareGraph::AllNormalNodes();
  auto compute_graph = GraphUtilsEx::GetComputeGraph(*graph.get());
  const std::map<std::string, std::string> options;
  EXPECT_EQ(user_graph_manager.AddGraph(user_graph_id, *graph, options), SUCCESS);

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
  EXPECT_EQ(user_graph_manager.RunGraphAsync(user_graph_id, inputs, callback), SUCCESS);
  // graph is built, no need build
  EXPECT_FALSE(user_graph_manager.IsGraphNeedRebuild(user_graph_id));

  EXPECT_EQ(user_graph_manager.RemoveGraph(user_graph_id), SUCCESS);
  
  // graph is not exist, need rebuild
  EXPECT_TRUE(user_graph_manager.IsGraphNeedRebuild(user_graph_id));
  EXPECT_EQ(user_graph_manager.Finalize(), SUCCESS);
  EXPECT_EQ(inner_session.Finalize(), SUCCESS);
}
}  // namespace ge
/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "ge_graph_dsl/graph_dsl.h"
#include "ut/ge/test_tools_task_info.h"

#include "macro_utils/dt_public_scope.h"
#include "graph/build/stream/logical_stream_allocator.h"
#include "graph/build/stream/assign_sub_stream_pass.h"
#include "graph/ge_local_context.h"
#include "macro_utils/dt_public_unscope.h"
#include "graph/debug/ge_attr_define.h"
#include "framework/common/ge_types.h"
#include "external/ge/ge_api_types.h"

using namespace std;

namespace ge {
class UtestAssignSubStreamPass : public testing::Test {
 protected:
  void SetUp() {
    ge::GetThreadLocalContext().SetSessionOption({});
  }
  void TearDown() {
  }
};
namespace {
void MakeFftsGraph(ComputeGraphPtr &root_graph, ComputeGraphPtr &ffts_graph, uint32_t thread_mode = kManualThread) {
  int64_t max_size = 1;
  GeTensorDesc tensor_desc(GeShape(), FORMAT_ND, DT_INT64);
  GeTensorPtr const_tensor = MakeShared<GeTensor>(tensor_desc, reinterpret_cast<uint8_t *>(&max_size), sizeof(int64_t));
  const auto const_op = OP_CFG(CONSTANTOP).OutCnt(1).Weight(const_tensor);

  DEF_GRAPH(g1) {
    CHAIN(NODE("_arg_0", DATA)->NODE("PartitionedCall_0", PARTITIONEDCALL)->NODE(NODE_NAME_NET_OUTPUT, NETOUTPUT));
    CHAIN(NODE("_arg_1", DATA)->NODE("PartitionedCall_0"));
    CHAIN(NODE("weight", const_op)->NODE("PartitionedCall_0"));
  };
  root_graph = ToComputeGraph(g1);

  DEF_GRAPH(g2) {
    const auto data_0 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 0);
    const auto data_1 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 1);
    const auto data_2 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 2);
    const auto conv_0 = OP_CFG(CONV2D).Attr(ATTR_NAME_THREAD_MODE, thread_mode);
    const auto relu_0 = OP_CFG(RELU).Attr(ATTR_NAME_THREAD_MODE, thread_mode);
    const auto gather_0 = OP_CFG(GATHERV2).Attr(ATTR_NAME_THREAD_MODE, thread_mode);
    const auto relu_1 = OP_CFG(RELU).Attr(ATTR_NAME_THREAD_MODE, thread_mode);
    CHAIN(NODE("sgt_graph/_arg_0", data_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Conv2D", conv_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Relu0", relu_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Gather", gather_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Node_Output", NETOUTPUT));
    CHAIN(NODE("sgt_graph/_arg_1", data_1)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Relu1", relu_1)
              ->EDGE(0, 1)
              ->NODE("sgt_graph/Node_Output", NETOUTPUT));
    CHAIN(NODE("sgt_graph/_arg_1", data_1)->EDGE(0, 1)->NODE("sgt_graph/Conv2D", conv_0));
    CHAIN(NODE("sgt_graph/_arg_2", data_2)->EDGE(0, 2)->NODE("sgt_graph/Conv2D", conv_0));
  };
  ffts_graph = ToComputeGraph(g2);
  AddFftsPartitionedCall(root_graph, "PartitionedCall_0", ffts_graph);
  root_graph->TopologicalSorting();
}
};  // namespace

TEST_F(UtestAssignSubStreamPass, test_Run_With_Normal_SubGraph) {
  AssignSubStreamPass assign_sub_stream_pass;
  ComputeGraphPtr compute_graph_ptr = std::make_shared<ComputeGraph>("Test");
  LogicalStreamPass::Context context;
  EXPECT_EQ(assign_sub_stream_pass.Run(compute_graph_ptr, {}, context), SUCCESS);
  EXPECT_EQ(assign_sub_stream_pass.execute_mode_, AssignSubStreamPass::ExecuteMode::kInvalidMode);
}

TEST_F(UtestAssignSubStreamPass, test_GetExecuteModeInnerThread) {
  AssignSubStreamPass assign_sub_stream_pass;
  {
    ComputeGraphPtr root_graph;
    ComputeGraphPtr ffts_sub_graph;
    MakeFftsGraph(root_graph, ffts_sub_graph, kAutoThread);
    EXPECT_EQ(assign_sub_stream_pass.GetExecuteModeInnerThread(ffts_sub_graph), SUCCESS);
    // default parallel
    EXPECT_EQ(assign_sub_stream_pass.execute_mode_, AssignSubStreamPass::ExecuteMode::kParallel);
  }
  {
    ComputeGraphPtr root_graph;
    ComputeGraphPtr ffts_sub_graph;
    MakeFftsGraph(root_graph, ffts_sub_graph, kManualThread);
    std::map<std::string, std::string> options;
    options[MEMORY_OPTIMIZATION_POLICY] = kMemoryPriority;
    ge::GetThreadLocalContext().SetSessionOption(options);
    EXPECT_EQ(assign_sub_stream_pass.GetExecuteModeInnerThread(ffts_sub_graph), SUCCESS);
    // strict serial when memory priority
    EXPECT_EQ(assign_sub_stream_pass.execute_mode_, AssignSubStreamPass::ExecuteMode::kStrictSerial);
  }
  {
    ComputeGraphPtr root_graph;
    ComputeGraphPtr ffts_sub_graph;
    MakeFftsGraph(root_graph, ffts_sub_graph, kManualThread);
    std::map<std::string, std::string> options;
    options[MEMORY_OPTIMIZATION_POLICY] = "invalid";
    ge::GetThreadLocalContext().SetSessionOption(options);
    EXPECT_EQ(assign_sub_stream_pass.GetExecuteModeInnerThread(ffts_sub_graph), FAILED);
  }
}

TEST_F(UtestAssignSubStreamPass, test_SetExecuteInfo_StrictSerial) {
  AssignSubStreamPass assign_sub_stream_pass;
  assign_sub_stream_pass.execute_mode_ = AssignSubStreamPass::ExecuteMode::kStrictSerial;
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_sub_graph;
  MakeFftsGraph(root_graph, ffts_sub_graph, kAutoThread);
  EXPECT_EQ(assign_sub_stream_pass.SetExecuteInfo(ffts_sub_graph), SUCCESS);
  EXPECT_EQ(assign_sub_stream_pass.sub_stream_id_, 0);  // 1 graph, 1 sub stream
}

TEST_F(UtestAssignSubStreamPass, test_SetExecuteInfo_PartialSerial) {
  AssignSubStreamPass assign_sub_stream_pass;
  assign_sub_stream_pass.execute_mode_ = AssignSubStreamPass::ExecuteMode::kPartialSerial;
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_sub_graph;
  MakeFftsGraph(root_graph, ffts_sub_graph);
  EXPECT_EQ(assign_sub_stream_pass.SetExecuteInfo(ffts_sub_graph), SUCCESS);
  EXPECT_EQ(assign_sub_stream_pass.sub_stream_id_, 3);  // 3 branches, 3 sub stream
}
}  // namespace ge

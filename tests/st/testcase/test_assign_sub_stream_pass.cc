/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "external/ge/ge_api.h"

#include "ge_graph_dsl/graph_dsl.h"
#include "ge_graph_dsl/assert/graph_assert.h"
#include "ut/ge/test_tools_task_info.h"
#include <set>

#include "macro_utils/dt_public_scope.h"
#include "compiler/graph/build/stream/logical_stream_allocator.h"
#include "compiler/graph/build/stream/assign_sub_stream_pass.h"
#include "graph/ge_local_context.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/debug/ge_attr_define.h"
#include "framework/common/ge_types.h"
#include "macro_utils/dt_public_unscope.h"

using namespace std;
using namespace testing;
using namespace ge;
using namespace std;

namespace ge {
class TestAssignSubStreamPass : public testing::Test {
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
    const auto partition_call_root = OP_CFG(PARTITIONEDCALL).InCnt(3).OutCnt(2).Build("PartitionedCall_0");
    const auto net_output_root = OP_CFG(NETOUTPUT).InCnt(2).OutCnt(2).Build("Node_Output");
    CHAIN(NODE("_arg_0", DATA)->NODE(partition_call_root)->EDGE(0, 0)->NODE(net_output_root));
    CHAIN(NODE("_arg_1", DATA)->NODE(partition_call_root)->EDGE(1, 1)->NODE(net_output_root));
    CHAIN(NODE("weight", const_op)->NODE(partition_call_root));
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
    const auto net_output_subgraph = OP_CFG(NETOUTPUT).InCnt(2).OutCnt(2).Build("sgt_graph/Node_Output");
    CHAIN(NODE("sgt_graph/_arg_0", data_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Conv2D", conv_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Relu0", relu_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Gather", gather_0)
              ->EDGE(0, 0)
              ->NODE(net_output_subgraph));
    CHAIN(NODE("sgt_graph/_arg_1", data_1)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Relu1", relu_1)
              ->EDGE(0, 1)
              ->NODE(net_output_subgraph));
    CHAIN(NODE("sgt_graph/_arg_1", data_1)->EDGE(0, 1)->NODE("sgt_graph/Conv2D", conv_0));
    CHAIN(NODE("sgt_graph/_arg_2", data_2)->EDGE(0, 2)->NODE("sgt_graph/Conv2D", conv_0));

    for (size_t i = 0U; i < net_output_subgraph->GetInputsSize(); ++i) {
      AttrUtils::SetInt(net_output_subgraph->MutableInputDesc(i), ATTR_NAME_PARENT_NODE_INDEX, i);
    }
  };
  ffts_graph = ToComputeGraph(g2);
  AddFftsPartitionedCall(root_graph, "PartitionedCall_0", ffts_graph);
  root_graph->TopologicalSorting();
}

void MakeNormalGraph(ComputeGraphPtr &root_graph) {
  int64_t max_size = 1;
  GeTensorDesc tensor_desc(GeShape(), FORMAT_ND, DT_INT64);
  GeTensorPtr const_tensor = MakeShared<GeTensor>(tensor_desc, reinterpret_cast<uint8_t *>(&max_size), sizeof(int64_t));
  const auto const_op = OP_CFG(CONSTANTOP).OutCnt(1).Weight(const_tensor);

  DEF_GRAPH(g1) {
    const auto partition_call_root = OP_CFG(PARTITIONEDCALL).InCnt(3).OutCnt(2).Build("PartitionedCall_0");
    const auto net_output_root = OP_CFG(NETOUTPUT).InCnt(2).OutCnt(2).Build("Node_Output");
    CHAIN(NODE("_arg_0", DATA)->NODE(partition_call_root)->EDGE(0, 0)->NODE(net_output_root));
    CHAIN(NODE("_arg_1", DATA)->NODE(partition_call_root)->EDGE(1, 1)->NODE(net_output_root));
    CHAIN(NODE("weight", const_op)->NODE(partition_call_root));
  };
  root_graph = ToComputeGraph(g1);

  auto data0 = root_graph->FindNode("_arg_0");
  std::vector<char> tmp_data0(20U, 0x16U);
  const auto cust_kernel0 = MakeShared<OpKernelBin>(data0->GetOpDesc()->GetName(), std::move(tmp_data0));
  data0->GetOpDesc()->SetExtAttr(OP_EXTATTR_CUSTAICPU_KERNEL, cust_kernel0);

  auto data1 = root_graph->FindNode("_arg_1");
  std::vector<char> tmp_data1(20U, 0x16U);
  const auto cust_kernel1 = MakeShared<OpKernelBin>(data0->GetOpDesc()->GetName(), std::move(tmp_data1));
  data1->GetOpDesc()->SetExtAttr(OP_EXTATTR_CUSTAICPU_KERNEL, cust_kernel1);
  root_graph->TopologicalSorting();
}

std::set<int64_t> GetSubStreamId(const ComputeGraphPtr &graph) {
  std::set<int64_t> sub_streams;
  for (const auto &node : graph->GetDirectNode()) {
    int64_t sub_stream_id;
    if (!ge::AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_SUB_STREAM_ID, sub_stream_id)) {
      GELOGE(FAILED, "op %s has no sub stream id to %ld", node->GetName().c_str(), sub_stream_id);
      return {};
    }
    sub_streams.emplace(sub_stream_id);
  }
  return sub_streams;
}
};  // namespace

TEST_F(TestAssignSubStreamPass, test_SetExecuteInfo_Invalid) {
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_sub_graph;
  MakeFftsGraph(root_graph, ffts_sub_graph, kAutoThread);
  std::map<std::string, std::string> options;
  options.emplace(MEMORY_OPTIMIZATION_POLICY, "invalid");
  Session session(options);
  session.AddGraph(1, GraphUtilsEx::CreateGraphFromComputeGraph(root_graph), options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  EXPECT_NE(ret, SUCCESS);
}

TEST_F(TestAssignSubStreamPass, test_SetExecuteInfo_StrictSerial) {
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_sub_graph;
  MakeFftsGraph(root_graph, ffts_sub_graph, kAutoThread);
  std::map<std::string, std::string> options;
  options.emplace(MEMORY_OPTIMIZATION_POLICY, kMemoryPriority);
  Session session(options);
  DUMP_GRAPH_WHEN("AfterAssignedLogicalStreams");
  session.AddGraph(1, GraphUtilsEx::CreateGraphFromComputeGraph(root_graph), options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  EXPECT_EQ(ret, SUCCESS);
  CHECK_GRAPH(AfterAssignedLogicalStreams) {
    auto sub_streams = GetSubStreamId(graph->GetSubgraph(ffts_sub_graph->GetName()));
    // 1 graph, 1 sub stream
    EXPECT_EQ(sub_streams.size(), 1U);
    EXPECT_EQ(*sub_streams.begin(), 0);
  };
}

TEST_F(TestAssignSubStreamPass, test_cust_aicpu_same_name_error) {
  ComputeGraphPtr root_graph;
  MakeNormalGraph(root_graph);
  std::map<std::string, std::string> options;
  options.emplace(MEMORY_OPTIMIZATION_POLICY, kMemoryPriority);
  Session session(options);
  session.AddGraph(1, GraphUtilsEx::CreateGraphFromComputeGraph(root_graph), options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  EXPECT_NE(ret, SUCCESS);
}
}  // namespace ge

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dump/utils/dump_test_fixture.h"
#include "dump/utils/dump_session_wrapper.h"
#include "dump/utils/dump_config_builder.h"
#include "ut/ge/test_tools_task_info.h"

#include "engine/aicore/fe_rt2_common.h"

using namespace ge;
using StaticShapeDumpST = DumpST<false>;

namespace ge {
extern void SetAicAivOpKernel(const ComputeGraphPtr &, const std::string, TBEKernelStore *);
}

namespace {
Status GenerateTaskForHccl(const Node &node, RunContext &, std::vector<domi::TaskDef> &tasks) {
  domi::TaskDef task_def;
  task_def.set_type(RT_MODEL_TASK_HCCL);
  task_def.set_stream_id(0);
  auto &kernel_hccl_def = *task_def.mutable_kernel_hccl();
  auto op_desc = node.GetOpDesc();
  kernel_hccl_def.set_hccl_type(op_desc->GetTypePtr());
  kernel_hccl_def.set_op_index(op_desc->GetId());
  tasks.emplace_back(task_def);
  return SUCCESS;
}

//             (0,0)
//   +-----------------------------------------------+
//   |                                               v
// +---------+  (0,0)   +---------------+  (0,1)   +--------+  (0,0)   +-----------+
// | _data_0 | -------> | _all_reduce_0 | -------> | _add_0 | -------> | _output_0 |
// +---------+          +---------------+          +--------+          +-----------+
//                        ^
//                        | (0,1)
//                        |
//                      +---------------+
//                      |    _data_1    |
//                      +---------------+
GraphAndIoNum BuildGraph_HcclAdd() {
  MockForGenerateTask("ops_kernel_info_hccl", GenerateTaskForHccl);

  auto data_0 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0)
                            .TensorDesc(FORMAT_ND, DT_FLOAT, {kTensorDim}).Build("_data_0");
  auto data_1 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1)
                            .TensorDesc(FORMAT_ND, DT_BOOL, {1}).Build("_data_1");
  auto hcom_0 = OP_CFG(HCOMALLREDUCE).InCnt(2).OutCnt(2)
                                     .Attr(HCOM_ATTR_REDUCE_TYPE, "sum")
                                     .Attr(HCOM_ATTR_ROOT_RANK, 0)
                                     .Build("_all_reduce_0");
  auto add_0 = OP_CFG(ADD).InCnt(2).OutCnt(1)
                          .TensorDesc(FORMAT_NCHW, DT_FLOAT, {kTensorDim}).Build("_add_0");
  auto output_0 = OP_CFG(NETOUTPUT).Build("_output_0");
  DEF_GRAPH(hccl_add) {
    CHAIN(NODE(data_0)->EDGE(0, 0)->NODE(hcom_0));
    CHAIN(NODE(data_1)->EDGE(0, 1)->NODE(hcom_0));
    CHAIN(NODE(data_0)->EDGE(0, 0)->NODE(add_0));
    CHAIN(NODE(hcom_0)->EDGE(0, 1)->NODE(add_0));
    CHAIN(NODE(add_0)->NODE(output_0));
  };

  auto graph = ToComputeGraph(hccl_add);
  graph->SetGraphUnknownFlag(false);
  return { graph, 2, 1 };
}

Status GenerateTaskForFftsPartitionedCall(const Node &node, RunContext &, std::vector<domi::TaskDef> &tasks) {
  bool ffts_subgraph = false;
  if (node.GetType() != PARTITIONEDCALL ||
      !AttrUtils::GetBool(node.GetOpDesc(), ATTR_NAME_FFTS_PLUS_SUB_GRAPH, ffts_subgraph) || !ffts_subgraph) {
    return SUCCESS;
  }

  auto ffts_plus_graph = node.GetOwnerComputeGraph()->GetSubgraph("callee");
  domi::TaskDef task_def;
  InitFftsplusTaskDef(ffts_plus_graph, task_def);
  auto &ffts_plus_task_def = *task_def.mutable_ffts_plus_task();
  ffts_plus_task_def.set_addr_size(1000);
  auto &aic_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic_ctx_def, "sgt/_conv_0", true);
  auto &aicpu_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicpuCtxDef(ffts_plus_graph, aicpu_ctx_def, "sgt/_add_0");
  auto &aicpu_ctx_def_relu = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicpuFwkCtxDef(ffts_plus_graph, aicpu_ctx_def_relu, "sgt/_relu_0");
  tasks.emplace_back(task_def);
  return SUCCESS;
}

//                      +- - - - - - - - - - - - - - - - - - - +
//                      ' _call_0:                             '
//                      '                                      '
// +---------+  (0,0)   ' +-----------+            # = = = = # '
// | _data_0 | -------> ' |           | ---------- " callee  " '
// +---------+          ' |           |            # = = = = # '
//                      ' |  _call_0  |                        '
//                      ' |           |  - - - - - - - - - - - +
// +---------+  (0,2)   ' |           | '  (0,1)   +---------+
// | _data_2 | -------> ' |           | ' <------- | _data_1 |
// +---------+          ' +-----------+ '          +---------+
//                      '               '
//                      +- - - - - - - -+
//                          |
//                          | (0,0)
//                          v
//                        +-----------+
//                        | _output_0 |
//                        +-----------+
//
// +-------------+  (0,0)   +-------------+  (0,0)   +-------------+  (0,0)   +-------------+  (0,0)   +---------------+
// | sgt/_data_0 | -------> | sgt/_conv_0 | -------> | sgt/_add_0  | -------> | sgt/_relu_0 | -------> | sgt/_output_0 |
// +-------------+          +-------------+          +-------------+          +-------------+          +---------------+
//                            ^                        ^
//                            | (0,1)                  | (0,1)
//                            |                        |
//                          +-------------+          +-------------+
//                          | sgt/_data_1 |          | sgt/_data_2 |
//                          +-------------+          +-------------+
GraphAndIoNum BuildGraph_Ffts() {
  MockForGenerateTask("DNN_VM_GE_LOCAL_OP_STORE", GenerateTaskForFftsPartitionedCall);

  auto data_0 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_PARENT_NODE_INDEX, 0)
                            .TensorDesc(FORMAT_ND, DT_FLOAT, {kTensorDim}).Build("sgt/_data_0");
  auto data_1 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_PARENT_NODE_INDEX, 1)
                            .TensorDesc(FORMAT_ND, DT_FLOAT, {kTensorDim}).Build("sgt/_data_1");
  auto data_2 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_PARENT_NODE_INDEX, 2)
                            .TensorDesc(FORMAT_ND, DT_FLOAT, {kTensorDim}).Build("sgt/_data_2");
  auto conv_0 = OP_CFG(CONV2D).InCnt(2).OutCnt(1)
                              .Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM))
                              .Attr(ATTR_NAME_CUBE_VECTOR_CORE_TYPE, "AIC")
                              .Attr(TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF")
                              .Attr(gert::kContextIdList, std::vector<int64_t>({0, 1, 2, 3}))
                              .TensorDesc(FORMAT_ND, DT_FLOAT, {kTensorDim}).Build("sgt/_conv_0");
  auto add_0 = OP_CFG(ADD).InCnt(2).OutCnt(1)
                           .Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::AI_CPU))
                           .TensorDesc(FORMAT_ND, DT_FLOAT, {kTensorDim}).Build("sgt/_add_0");
  auto relu_0 = OP_CFG(RELU).InCnt(1).OutCnt(1)
                            .Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::AI_CPU))
                            .TensorDesc(FORMAT_ND, DT_FLOAT, {kTensorDim}).Build("sgt/_relu_0");
  auto output_0 = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1)
                                   .InputAttr(0, ATTR_NAME_PARENT_NODE_INDEX, 0).Build("sgt/_output_0");
  DEF_GRAPH(callee) {
    CHAIN(NODE(data_0)->EDGE(0, 0)->NODE(conv_0));
    CHAIN(NODE(data_1)->EDGE(0, 1)->NODE(conv_0));
    CHAIN(NODE(conv_0)->EDGE(0, 0)->NODE(add_0));
    CHAIN(NODE(data_2)->EDGE(0, 1)->NODE(add_0));
    CHAIN(NODE(add_0)->NODE(relu_0)->NODE(output_0));
  };

  auto root_data_0 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0)
                                 .TensorDesc(FORMAT_ND, DT_FLOAT, {kTensorDim}).Build("_data_0");
  auto root_data_1 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1)
                                 .TensorDesc(FORMAT_ND, DT_FLOAT, {kTensorDim}).Build("_data_1");
  auto root_data_2 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 2)
                                 .TensorDesc(FORMAT_ND, DT_FLOAT, {kTensorDim}).Build("_data_2");
  auto root_call_0 = OP_CFG(PARTITIONEDCALL).InCnt(3).OutCnt(1)
                                            .Attr(ATTR_NAME_FFTS_PLUS_SUB_GRAPH, true)
                                            .Attr(ATTR_NAME_COMPOSITE_ENGINE_KERNEL_LIB_NAME, "DNN_VM_GE_LOCAL_OP_STORE")
                                            .TensorDesc(FORMAT_ND, DT_FLOAT, {kTensorDim}).Build("_call_0");
  auto root_output_0 = OP_CFG(NETOUTPUT).Build("_output_0");
  root_call_0->SetOpKernelLibName("DNN_VM_GE_LOCAL_OP_STORE");
  DEF_GRAPH(caller) {
    CHAIN(NODE(root_data_0)->EDGE(0, 0)->NODE(root_call_0, callee));
    CHAIN(NODE(root_data_1)->EDGE(0, 1)->NODE(root_call_0, callee));
    CHAIN(NODE(root_data_2)->EDGE(0, 2)->NODE(root_call_0, callee));
    CHAIN(NODE(root_call_0, callee)->NODE(root_output_0));
  };

  auto graph = ToComputeGraph(caller);
  graph->SetGraphUnknownFlag(false);
  SetAicAivOpKernel(graph->GetSubgraph("callee"), "sgt/_conv_0", nullptr);
  return { graph, 3, 1 };
}
} // namespace anonymous

TEST_F(StaticShapeDumpST, Static_DataDump_Hccl_Graph) {
  auto config = DataDumpConfigBuilder();
  config.Commit();
  SessionWrapper wrapper(BuildGraph_HcclAdd());

  wrapper.Run();
  wrapper.Finalize();
  EXPECT_EQ(checker_->GetLoadOpMappingInfoSize(), 3UL);
  EXPECT_TRUE(checker_->CheckOpMappingInfoClear());
}

TEST_F(StaticShapeDumpST, Static_DataDump_Graph) {
  auto config = DataDumpConfigBuilder();
  config.Commit();
  SessionWrapper wrapper(BuildGraph_OneAdd(false));

  wrapper.Run();
  EXPECT_EQ(checker_->GetLoadOpMappingInfoSize(), 1UL);

  wrapper.Run();
  wrapper.Finalize();
  EXPECT_EQ(checker_->GetUnLoadOpMappingInfoSize(), 1UL);
  EXPECT_TRUE(checker_->CheckOpMappingInfoClear());
  EXPECT_EQ(checker_->GetStepId(), 1U);
}

TEST_F(StaticShapeDumpST, Static_DataDump_Ffts_Plus_Graph) {
  auto config = DataDumpConfigBuilder().Data("stats")
                                       .ModelConfig({"sgt/_add_0", "sgt/_relu_0"});
  config.Commit();
  SessionWrapper wrapper(BuildGraph_Ffts());

  wrapper.Run();
  EXPECT_EQ(checker_->GetLoadOpMappingInfoSize(), 1UL);
  EXPECT_EQ(checker_->GetDumpData("sgt/_add_0"), toolkit::aicpu::dump::DumpData::STATS_DUMP_DATA);
}

TEST_F(StaticShapeDumpST, Static_OverflowDump_Hccl_Graph) {
  auto config = OverflowDumpConfigBuilder();
  config.Commit();
  SessionWrapper wrapper(BuildGraph_HcclAdd());

  wrapper.Run();
  wrapper.Finalize();
  EXPECT_EQ(checker_->GetLoadOpMappingInfoSize(), 1UL);
  EXPECT_TRUE(checker_->CheckOpMappingInfoClear());
}

TEST_F(StaticShapeDumpST, Static_OverflowDump_Graph) {
  auto config = OverflowDumpConfigBuilder();
  config.Commit();
  SessionWrapper wrapper(BuildGraph_OneAdd(false));

  wrapper.Run();
  wrapper.Finalize();
  EXPECT_EQ(checker_->GetLoadOpMappingInfoSize(), 1UL);
  EXPECT_TRUE(checker_->CheckOpMappingInfoClear());
}

TEST_F(StaticShapeDumpST, Static_OverflowDump_Ffts_Plus_Graph) {
  auto config = OverflowDumpConfigBuilder();
  config.Commit();
  SessionWrapper wrapper(BuildGraph_Ffts());

  wrapper.Run();
  EXPECT_EQ(checker_->GetLoadOpMappingInfoSize(), 1UL);
}

TEST_F(StaticShapeDumpST, Static_DataDump_Hccl_Graph_In_Watcher_Mode) {
  auto config = DataDumpConfigBuilder().ModelConfig({"_add_0"}, {"_all_reduce_0"});
  config.Commit();
  SessionWrapper wrapper(BuildGraph_HcclAdd());

  wrapper.Run();
  wrapper.Finalize();
  EXPECT_EQ(checker_->GetLoadOpMappingInfoSize(), 1UL);
  EXPECT_TRUE(checker_->CheckOpMappingInfoClear());
}

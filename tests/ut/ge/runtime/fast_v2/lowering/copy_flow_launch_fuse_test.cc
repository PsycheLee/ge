/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "lowering/pass/copy_flow_launch_fuse.h"
#include <gtest/gtest.h>
#include "engine/gelocal/inputs_converter.h"
#include "graph/utils/execute_graph_adapter.h"
#include "graph/utils/execute_graph_utils.h"
#include "graph/utils/fast_node_utils.h"
#include "graph/utils/graph_dump_utils.h"
#include "exe_graph/lowering/value_holder.h"
#include "exe_graph/lowering/exe_graph_attrs.h"
#include "exe_graph/runtime/tiling_context.h"
#include "common/summary_checker.h"
#include "common/topo_checker.h"
#include "common/bg_test.h"
#include "graph/ge_context.h"
#include "graph/ge_local_context.h"

namespace gert {
namespace bg {
LowerResult LoweringNetOutput(ge::FastNode *const node, const LowerInput &lower_input);

class CopyFlowLaunchFuseUT : public BgTestAutoCreateFrame {};
namespace {
std::vector<ValueHolderPtr> CreateLaunchKernelWithFlagCommonInputs() {
  std::vector<ValueHolderPtr> inputs = {
      ValueHolder::CreateFeed(0),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
  };

  return inputs;
}

std::vector<ValueHolderPtr> CreateTiling() {
  std::vector<ValueHolderPtr> inputs = {
      ValueHolder::CreateFeed(0),
      ValueHolder::CreateFeed(0),
      ValueHolder::CreateFeed(0),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
  };
  return ValueHolder::CreateDataOutput("Tiling", inputs, TilingContext::kOutputNum);
};

std::vector<ValueHolderPtr> CreateTilingMemCheck() {
  std::vector<ValueHolderPtr> inputs = {
      ValueHolder::CreateFeed(0),
      ValueHolder::CreateFeed(0),
      ValueHolder::CreateFeed(0),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
  };
  auto tiling_ret = ValueHolder::CreateDataOutput("Tiling", inputs, TilingContext::kOutputNum);
  int64_t known_worspace = 5;
  tiling_ret[TilingContext::kOutputWorkspace] = ValueHolder::CreateSingleDataOutput(
      "TilingAppendWorkspace", {tiling_ret[TilingContext::kOutputWorkspace],
      ValueHolder::CreateConst(&known_worspace, sizeof(known_worspace))});
  std::vector<ValueHolderPtr> input_vec;
  input_vec.emplace_back(tiling_ret[TilingContext::kOutputTilingData]);
  input_vec.emplace_back(tiling_ret[TilingContext::kOutputWorkspace]);
  tiling_ret[TilingContext::kOutputWorkspace] =
      ValueHolder::CreateSingleDataOutput("TilingAppendMemCheck", input_vec);
  return tiling_ret;
};

ValueHolderPtr CreateAllocBatchHbm() {
  std::vector<ValueHolderPtr> inputs = {
      ValueHolder::CreateFeed(0),
      ValueHolder::CreateFeed(0),
  };
  return ValueHolder::CreateSingleDataOutput("AllocBatchHbm", inputs);
}
std::vector<ValueHolderPtr> CreateLaunchKernelWithHandleCommonInputs() {
  auto tiling_out = CreateTiling();
  std::vector<ValueHolderPtr> inputs = {
      ValueHolder::CreateFeed(0),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      tiling_out[1],
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      tiling_out[0],
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
  };
  return inputs;
}

std::vector<ValueHolderPtr> CreateLaunchKernelWithHandleCommonInputsMemCheck() {
  auto tiling_out = CreateTilingMemCheck();
  std::vector<ValueHolderPtr> inputs = {
      ValueHolder::CreateFeed(0),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      tiling_out[1],
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      tiling_out[0],
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
  };
  return inputs;
}

ValueHolderPtr CreateMakeSureTensorAtDevice() {
  auto data = ValueHolder::CreateFeed(0);
  auto dt_holder = ValueHolder::CreateConst("Hello", 5, true);
  auto calc_tensor_size_from_storage =
      ValueHolder::CreateSingleDataOutput("CalcTensorSizeFromStorage", {dt_holder, data});

  auto split_outputs = ValueHolder::CreateDataOutput("SplitTensor", {}, 2);
  std::vector<ValueHolderPtr> copy_inputs = {
      ValueHolder::CreateFeed(0), ValueHolder::CreateSingleDataOutput("InnerData", {}),
      split_outputs[1],           calc_tensor_size_from_storage,
      split_outputs[0],           ValueHolder::CreateSingleDataOutput("InnerData", {})};
  auto make_sure_tensor_at_device = ValueHolder::CreateSingleDataOutput("MakeSureTensorAtDevice", copy_inputs);

  ValueHolder::CreateVoidGuarder("FreeMemory", make_sure_tensor_at_device, {});

  return make_sure_tensor_at_device;
}

ValueHolderPtr CreateCopyH2D() {
  auto data = ValueHolder::CreateFeed(0);
  auto dt_holder = ValueHolder::CreateConst("Hello", 5, true);
  auto calc_tensor_size_from_storage =
      ValueHolder::CreateSingleDataOutput("CalcTensorSizeFromStorage", {dt_holder, data});

  auto split_outputs = ValueHolder::CreateDataOutput("SplitTensor", {}, 2);
  std::vector<ValueHolderPtr> copy_inputs = {
      ValueHolder::CreateFeed(0), ValueHolder::CreateSingleDataOutput("InnerData", {}),
      split_outputs[1],           calc_tensor_size_from_storage,
      split_outputs[0],           ValueHolder::CreateSingleDataOutput("InnerData", {})};
  auto copy_h2d = ValueHolder::CreateSingleDataOutput("CopyH2D", copy_inputs);

  ValueHolder::CreateVoidGuarder("FreeMemory", copy_h2d, {});

  return copy_h2d;
}
}  // namespace

/*
 *before HostInputsProcFuse pass:
 *                 netoutput
 *                    |
 *           LaunchKernelWithFlag
 *           /                  \
 *  MakeSureTensorAtDevice     data2
 *        |
 * CalTensorSizeFromStorage
 *        |
 *    SplitTensor
 *        |
 *      data1
 *
 *
 * after HostInputsProcFuse pass:
 *                  netoutput
 *                      |
 *            LaunchKernelWithFlag
 *                 /           \
 *         CopyFlowLaunch      data2
 *              /
 * CalTensorSizeFromStorage
 *        |
 *    SplitTensor
 *        |
 *      data1
 *
 */

TEST_F(CopyFlowLaunchFuseUT, TestLaunchKernelWithFlag_1H1D_MakeSureTensorAtDevice) {
  auto make_sure_tensor_at_device = CreateMakeSureTensorAtDevice();
  auto launch_kernel_inputs = CreateLaunchKernelWithFlagCommonInputs();
  launch_kernel_inputs.emplace_back(make_sure_tensor_at_device);
  launch_kernel_inputs.emplace_back(CreateAllocBatchHbm());
  auto launch_kernel = ValueHolder::CreateSingleDataOutput("LaunchKernelWithFlag", launch_kernel_inputs);

  auto op_desc = launch_kernel->GetFastNode()->GetOpDescBarePtr();
  auto td = op_desc->MutableOutputDesc(0);
  ge::AttrUtils::SetStr(td, kRefFromNode, "AllocLaunchArg");
  ge::AttrUtils::SetInt(td, kRefFromIndex, 1);
  auto frame = ValueHolder::PopGraphFrame({launch_kernel}, {});
  ASSERT_NE(frame, nullptr);
  auto graph = frame->GetExecuteGraph();
  ASSERT_NE(graph, nullptr);

  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 1},
                                        {"CalcTensorSizeFromStorage", 1},
                                        {"Const", 1},
                                        {"MakeSureTensorAtDevice", 1},
                                        {"Data", 5},
                                        {"FreeMemory", 1},
                                        {"InnerData", 10},
                                        {"LaunchKernelWithFlag", 1},
                                        {"SplitTensor", 1},
                                        {"NetOutput", 1}}),
            "success");

  bool changed = false;
  EXPECT_EQ(CopyFlowLaunchFuse().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_EQ(changed, true);
  ASSERT_NE(graph, nullptr);
  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 1},
                                        {"CalcTensorSizeFromStorage", 1},
                                        {"Const", 3},
                                        {"CopyFlowLaunch", 1},
                                        {"Data", 5},
                                        {"FreeMemory", 1},
                                        {"InnerData", 10},
                                        {"LaunchKernelWithFlag", 1},
                                        {"SplitTensor", 1},
                                        {"NetOutput", 1}}),
            "success");

  std::string ref_node_name;
  int32_t ref_index;
  auto copy_flow_launch_nodes = ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyFlowLaunch");
  for (auto &node : copy_flow_launch_nodes) {
    auto tmp_op_desc = node->GetOpDescBarePtr();
    EXPECT_EQ(ge::AttrUtils::GetStr(tmp_op_desc->GetOutputDesc(0), kRefFromNode, ref_node_name), true);
    EXPECT_EQ(ge::AttrUtils::GetInt(tmp_op_desc->GetOutputDesc(0), kRefFromIndex, ref_index), true);
    EXPECT_EQ(ref_node_name, "AllocLaunchArg");
    EXPECT_EQ(ref_index, 1);
  }
}

/*
 *                 netoutput
 *                    |
 *           LaunchKernelWithFlag
 *           /                  \
 * MakeSureTensorAtDevice  MakeSureTensorAtDevice
 *        |                             |
 * CalTensorSizeFromStorage      CalTensorSizeFromStorage
 *        |                             |
 *    SplitTensor                    SplitTensor
 *        |                             |
 *      data1                         data2
 *
 *
 * after HostInputsProcFuse pass:
 *                  netoutput
 *                      |
 *            LaunchKernelWithFlag
 *                      |
 *                CopyFlowLaunch
 *              /                \
 * CalTensorSizeFromStorage  CalTensorSizeFromStorage
 *        |                             |
 *    SplitTensor                    SplitTensor
 *        |                             |
 *      data1                         data2
 *
 */
TEST_F(CopyFlowLaunchFuseUT, TestLaunchKernelWithFlag_2H1D) {
  auto launch_kernel_inputs = CreateLaunchKernelWithFlagCommonInputs();
  launch_kernel_inputs.emplace_back(CreateMakeSureTensorAtDevice());
  launch_kernel_inputs.emplace_back(CreateAllocBatchHbm());
  launch_kernel_inputs.emplace_back(CreateMakeSureTensorAtDevice());
  auto launch_kernel = ValueHolder::CreateSingleDataOutput("LaunchKernelWithFlag", launch_kernel_inputs);

  auto op_desc = launch_kernel->GetFastNode()->GetOpDescBarePtr();
  auto td = op_desc->MutableOutputDesc(0);
  ge::AttrUtils::SetStr(td, kRefFromNode, "AllocLaunchArg");
  ge::AttrUtils::SetInt(td, kRefFromIndex, 1);
  auto frame = ValueHolder::PopGraphFrame({launch_kernel}, {});
  ASSERT_NE(frame, nullptr);
  auto graph = frame->GetExecuteGraph();
  ASSERT_NE(graph, nullptr);

  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 1},
                                        {"CalcTensorSizeFromStorage", 2},
                                        {"Const", 2},
                                        {"MakeSureTensorAtDevice", 2},
                                        {"Data", 7},
                                        {"FreeMemory", 2},
                                        {"InnerData", 12},
                                        {"LaunchKernelWithFlag", 1},
                                        {"SplitTensor", 2},
                                        {"NetOutput", 1}}),
            "success");

  bool changed = false;
  EXPECT_EQ(CopyFlowLaunchFuse().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_EQ(changed, true);
  ASSERT_NE(graph, nullptr);
  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 1},
                                        {"CalcTensorSizeFromStorage", 2},
                                        {"Const", 4},
                                        {"CopyFlowLaunch", 1},
                                        {"Data", 7},
                                        {"FreeMemory", 2},
                                        {"InnerData", 12},
                                        {"LaunchKernelWithFlag", 1},
                                        {"SplitTensor", 2},
                                        {"NetOutput", 1}}),
            "success");

  std::string ref_node_name;
  int32_t ref_index;
  auto copy_flow_launch_nodes = ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyFlowLaunch");
  for (auto &node : copy_flow_launch_nodes) {
    auto tmp_op_desc = node->GetOpDescBarePtr();
    EXPECT_EQ(ge::AttrUtils::GetStr(tmp_op_desc->GetOutputDesc(0), kRefFromNode, ref_node_name), true);
    EXPECT_EQ(ge::AttrUtils::GetInt(tmp_op_desc->GetOutputDesc(0), kRefFromIndex, ref_index), true);
    EXPECT_EQ(ref_node_name, "AllocLaunchArg");
    EXPECT_EQ(ref_index, 1);
  }
}

/*
 *before HostInputsProcFuse pass:
 *                 netoutput
 *                    |
 *           LaunchKernelWithHandle
 *           /                  \
 *  MakeSureTensorAtDevice     data2
 *        |
 * CalTensorSizeFromStorage
 *        |
 *    SplitTensor
 *        |
 *      data1
 *
 *
 * after HostInputsProcFuse pass:
 *                  netoutput
 *                      |
 *            LaunchKernelWithHandle
 *                   /        \
 *          CopyFlowLaunch   data2
 *              /
 * CalTensorSizeFromStorage
 *        |
 *    SplitTensor
 *        |
 *      data1
 *
 */
TEST_F(CopyFlowLaunchFuseUT, TestLaunchKernelWithHandle_1H1D) {
  auto make_sure_tensor_at_device = CreateMakeSureTensorAtDevice();
  auto launch_kernel_inputs = CreateLaunchKernelWithHandleCommonInputs();
  launch_kernel_inputs.emplace_back(make_sure_tensor_at_device);
  launch_kernel_inputs.emplace_back(CreateAllocBatchHbm());
  auto launch_kernel = ValueHolder::CreateSingleDataOutput("LaunchKernelWithHandle", launch_kernel_inputs);
  auto launch_op_desc = launch_kernel->GetFastNode()->GetOpDescBarePtr();
  auto td = launch_op_desc->MutableOutputDesc(0);
  ge::AttrUtils::SetStr(td, kRefFromNode, "AllocLaunchArg");
  ge::AttrUtils::SetInt(td, kRefFromIndex, 1);
  auto frame = ValueHolder::PopGraphFrame({launch_kernel}, {});
  ASSERT_NE(frame, nullptr);
  auto graph = frame->GetExecuteGraph();
  ASSERT_NE(graph, nullptr);

  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 1},
                                        {"CalcTensorSizeFromStorage", 1},
                                        {"Const", 1},
                                        {"MakeSureTensorAtDevice", 1},
                                        {"Data", 8},
                                        {"FreeMemory", 1},
                                        {"InnerData", 13},
                                        {"LaunchKernelWithHandle", 1},
                                        {"SplitTensor", 1},
                                        {"Tiling", 1},
                                        {"NetOutput", 1}}),
            "success");

  bool changed = false;
  EXPECT_EQ(CopyFlowLaunchFuse().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_EQ(changed, true);
  ASSERT_NE(graph, nullptr);
  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 1},
                                        {"CalcTensorSizeFromStorage", 1},
                                        {"Const", 3},
                                        {"CopyFlowLaunch", 1},
                                        {"Data", 8},
                                        {"FreeMemory", 1},
                                        {"InnerData", 13},
                                        {"LaunchKernelWithHandle", 1},
                                        {"SplitTensor", 1},
                                        {"Tiling", 1},
                                        {"NetOutput", 1}}),
            "success");

  std::string ref_node_name;
  int32_t ref_index;
  auto copy_flow_launch_nodes = ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyFlowLaunch");
  for (auto &node : copy_flow_launch_nodes) {
    auto op_desc = node->GetOpDescBarePtr();
    EXPECT_EQ(ge::AttrUtils::GetStr(op_desc->GetOutputDesc(0), kRefFromNode, ref_node_name), true);
    EXPECT_EQ(ge::AttrUtils::GetInt(op_desc->GetOutputDesc(0), kRefFromIndex, ref_index), true);
    EXPECT_EQ(ref_node_name, "AllocLaunchArg");
    EXPECT_EQ(ref_index, 1);
    FastNodeTopoChecker topo_checker(node);
    EXPECT_EQ(topo_checker.InChecker().CtrlFromByType("Tiling").Result(), "success");
  }
}

/*
 *                netoutput
 *                    |
 *           LaunchKernelWithHandle
 *           /                 \
 * MakeSureTensorAtDevice  MakeSureTensorAtDevice
 *        |                             |
 * CalTensorSizeFromStorage      CalTensorSizeFromStorage
 *        |                             |
 *    SplitTensor                    SplitTensor
 *        |                             |
 *      data1                         data2
 *
 *  after HostInputsProcFuse pass:
 *                netoutput
 *                    |
 *           LaunchKernelWithHandle
 *                    |
 *               CopyFlowLaunch
 *             /               \
 * CalTensorSizeFromStorage  CalTensorSizeFromStorage
 *          |                      |
 *       SplitTensor        SplitTensor
 *          |                      |
 *         data1                 data2
 *
 *
 */
TEST_F(CopyFlowLaunchFuseUT, TestLaunchKernelWithHandle_2H1D) {
  auto launch_kernel_inputs = CreateLaunchKernelWithHandleCommonInputs();
  launch_kernel_inputs.emplace_back(CreateMakeSureTensorAtDevice());
  launch_kernel_inputs.emplace_back(CreateMakeSureTensorAtDevice());
  launch_kernel_inputs.emplace_back(CreateAllocBatchHbm());

  auto launch_kernel = ValueHolder::CreateSingleDataOutput("LaunchKernelWithHandle", launch_kernel_inputs);

  auto launch_op_desc = launch_kernel->GetFastNode()->GetOpDescBarePtr();
  auto td = launch_op_desc->MutableOutputDesc(0);
  ge::AttrUtils::SetStr(td, kRefFromNode, "AllocLaunchArg");
  ge::AttrUtils::SetInt(td, kRefFromIndex, 1);
  auto frame = ValueHolder::PopGraphFrame({launch_kernel}, {});
  ASSERT_NE(frame, nullptr);
  auto graph = frame->GetExecuteGraph();
  ASSERT_NE(graph, nullptr);

  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 1},
                                        {"CalcTensorSizeFromStorage", 2},
                                        {"Const", 2},
                                        {"MakeSureTensorAtDevice", 2},
                                        {"Data", 10},
                                        {"FreeMemory", 2},
                                        {"InnerData", 15},
                                        {"LaunchKernelWithHandle", 1},
                                        {"SplitTensor", 2},
                                        {"Tiling", 1},
                                        {"NetOutput", 1}}),
            "success");

  bool changed = false;
  EXPECT_EQ(CopyFlowLaunchFuse().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_EQ(changed, true);
  ASSERT_NE(graph, nullptr);
  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 1},
                                        {"CalcTensorSizeFromStorage", 2},
                                        {"Const", 4},
                                        {"CopyFlowLaunch", 1},
                                        {"Data", 10},
                                        {"FreeMemory", 2},
                                        {"InnerData", 15},
                                        {"LaunchKernelWithHandle", 1},
                                        {"SplitTensor", 2},
                                        {"Tiling", 1},
                                        {"NetOutput", 1}}),
            "success");

  std::string ref_node_name;
  int32_t ref_index;
  auto copy_flow_launch_nodes = ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyFlowLaunch");
  for (auto &node : copy_flow_launch_nodes) {
    auto op_desc = node->GetOpDescBarePtr();
    EXPECT_EQ(ge::AttrUtils::GetStr(op_desc->GetOutputDesc(0), kRefFromNode, ref_node_name), true);
    EXPECT_EQ(ge::AttrUtils::GetInt(op_desc->GetOutputDesc(0), kRefFromIndex, ref_index), true);
    EXPECT_EQ(ref_node_name, "AllocLaunchArg");
    EXPECT_EQ(ref_index, 1);
    FastNodeTopoChecker topo_checker(node);
    EXPECT_EQ(topo_checker.InChecker().CtrlFromByType("Tiling").Result(), "success");
  }
}
/*
 * before HostInputsProcFuse pass:
 *             netoutput
 *               /
 *              /
 *  LaunchKernelWithHandle2
 *            \            ...  ...
 *   FreeMem   \          LaunchKernelWithHandle1         FreeMem
 *         \    \          /                \             /
 *          MakeSureTensorAtDevice  MakeSureTensorAtDevice
 *                      |                          |
 *         CalTensorSizeFromStorage  CalTensorSizeFromStorage
 *                      |                          |
 *                 SplitTensor                SplitTensor
 *                      |                          |
 *                    data1                      data2
 *
 *  after HostInputsProcFuse pass:
 *             netoutput
 *               /
 *              /
 *  LaunchKernelWithHandle2
 *           \                        ...  ...
 *  FreeMem   \               FreeMem  LaunchKernel1   FreeMem
 *      \      \                  \      |  |        /
 *       CopyFlowLaunch              CopyFlowLaunch
 *                \                /            |
 *           CalTensorSizeFromStorage   CalTensorSizeFromStorage
 *                      |                          |
 *                 SplitTensor                SplitTensor
 *                      |                          |
 *                    data1                      data2
 *
 */
TEST_F(CopyFlowLaunchFuseUT, TestLaunchKernelWithHandle_2LaunchKernel) {
  auto launch_kernel_inputs1 = CreateLaunchKernelWithHandleCommonInputs();
  auto make_sure_tensor_at_device1 = CreateMakeSureTensorAtDevice();
  launch_kernel_inputs1.emplace_back(make_sure_tensor_at_device1);
  launch_kernel_inputs1.emplace_back(CreateAllocBatchHbm());
  auto launch_kernel1 = ValueHolder::CreateSingleDataOutput("LaunchKernelWithHandle", launch_kernel_inputs1);
  auto launch_kernel1_op_desc = launch_kernel1->GetFastNode()->GetOpDescBarePtr();
  auto launch_kernel1_td = launch_kernel1_op_desc->MutableOutputDesc(0);
  ge::AttrUtils::SetStr(launch_kernel1_td, kRefFromNode, "AllocLaunchArg");
  ge::AttrUtils::SetInt(launch_kernel1_td, kRefFromIndex, 1);

  auto launch_kernel_inputs2 = CreateLaunchKernelWithHandleCommonInputs();
  launch_kernel_inputs2.emplace_back(CreateMakeSureTensorAtDevice());
  launch_kernel_inputs2.emplace_back(CreateAllocBatchHbm());
  launch_kernel_inputs2.emplace_back(make_sure_tensor_at_device1);
  launch_kernel_inputs2.emplace_back(launch_kernel1);
  auto launch_kernel2 = ValueHolder::CreateSingleDataOutput("LaunchKernelWithHandle", launch_kernel_inputs2);

  auto op_desc = launch_kernel2->GetFastNode()->GetOpDescBarePtr();
  auto td = op_desc->MutableOutputDesc(0);
  ge::AttrUtils::SetStr(td, kRefFromNode, "AllocLaunchArg");
  ge::AttrUtils::SetInt(td, kRefFromIndex, 1);
  auto frame = ValueHolder::PopGraphFrame({launch_kernel2}, {});
  ASSERT_NE(frame, nullptr);
  auto graph = frame->GetExecuteGraph();
  ASSERT_NE(graph, nullptr);
  ge::DumpGraph(graph.get(), "testzxx");
  EXPECT_EQ(graph->TopologicalSorting(), ge::GRAPH_SUCCESS);

  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 2},
                                        {"CalcTensorSizeFromStorage", 2},
                                        {"Const", 2},
                                        {"MakeSureTensorAtDevice", 2},
                                        {"Data", 16},
                                        {"FreeMemory", 2},
                                        {"InnerData", 26},
                                        {"LaunchKernelWithHandle", 2},
                                        {"SplitTensor", 2},
                                        {"Tiling", 2},
                                        {"NetOutput", 1}}),
            "success");

  bool changed = false;
  EXPECT_EQ(CopyFlowLaunchFuse().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_EQ(changed, true);
  ASSERT_NE(graph, nullptr);
  ge::DumpGraph(graph.get(), "AFTER TOPO");
  EXPECT_EQ(graph->TopologicalSorting(), ge::GRAPH_SUCCESS);
  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 2},
                                        {"CalcTensorSizeFromStorage", 2},
                                        {"Const", 6},
                                        {"CopyFlowLaunch", 2},
                                        {"Data", 16},
                                        {"FreeMemory", 3},
                                        {"InnerData", 26},
                                        {"LaunchKernelWithHandle", 2},
                                        {"SplitTensor", 2},
                                        {"Tiling", 2},
                                        {"NetOutput", 1}}),
            "success");

  std::string ref_node_name;
  int32_t ref_index;
  auto copy_flow_launch_nodes = ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyFlowLaunch");
  for (auto &node : copy_flow_launch_nodes) {
    auto temp_op_desc = node->GetOpDescBarePtr();
    EXPECT_EQ(ge::AttrUtils::GetStr(temp_op_desc->GetOutputDesc(0), kRefFromNode, ref_node_name), true);
    EXPECT_EQ(ge::AttrUtils::GetInt(temp_op_desc->GetOutputDesc(0), kRefFromIndex, ref_index), true);
    EXPECT_EQ(ref_node_name, "AllocLaunchArg");
    EXPECT_EQ(ref_index, 1);
    FastNodeTopoChecker topo_checker(node);
    EXPECT_EQ(topo_checker.InChecker().CtrlFromByType("Tiling").Result(), "success");
  }

  FastNodeTopoChecker topo_checker1(launch_kernel1);
  EXPECT_EQ(topo_checker1.ConnectFromByType({"MakeSureTensorAtDevice"}), false);
  EXPECT_EQ(topo_checker1.StrictConnectFrom({
                {"Data", 0},
                {"InnerData", 0},
                {"Tiling", 1},
                {"InnerData", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"Tiling", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"CopyFlowLaunch", 1},  // copy flow
                {"AllocBatchHbm", 0},
            }),
            "success");

  FastNodeTopoChecker topo_checker2(launch_kernel2);
  EXPECT_EQ(topo_checker2.StrictConnectFrom({
                {"Data", 0},
                {"InnerData", 0},
                {"Tiling", 1},
                {"InnerData", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"Tiling", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"CopyFlowLaunch", 1},  // copy flow
                {"AllocBatchHbm", 0},
                {"CopyFlowLaunch", 2},  // copy flow
                {"LaunchKernelWithHandle", 0},
            }),
            "success");
}

/*
 * before HostInputsProcFuse pass:
 *             netoutput
 *               /
 *              /
 *  LaunchKernelWithHandle1                   LaunchKernelWithHandle3
 *            \            ...  ...                /
 *   FreeMem   \     LaunchKernelWithHandle2      /
 *         \    \          /                     /
 *                MakeSureTensorAtDevice
 *                      |
 *            CalTensorSizeFromStorage
 *                      |
 *                 SplitTensor
 *                      |
 *                    data1
 *
 *  after HostInputsProcFuse pass:
 *             netoutput
 *               /
 *              /
 *  LaunchKernelWithHandle1
 *           \                        ...  ...
 *  FreeMem   \          FreeMem  LaunchKernel2      FreeMem  LaunchKernel3
 *      \      \             \      |                \      |
 *       CopyFlowLaunch      CopyFlowLaunch       CopyFlowLaunch
 *                     \           /             /
 *                      CalTensorSizeFromStorage
 *                          |
 *                 SplitTensor
 *                      |
 *                    data1
 *
 */
TEST_F(CopyFlowLaunchFuseUT, TestLaunchKernelWithHandle_3LaunchKernel) {
  auto launch_kernel_inputs1 = CreateLaunchKernelWithHandleCommonInputs();
  auto make_sure_tensor_at_device1 = CreateMakeSureTensorAtDevice();
  launch_kernel_inputs1.emplace_back(make_sure_tensor_at_device1);
  launch_kernel_inputs1.emplace_back(CreateAllocBatchHbm());
  auto launch_kernel1 = ValueHolder::CreateSingleDataOutput("LaunchKernelWithHandle", launch_kernel_inputs1);
  auto launch_kernel1_op_desc = launch_kernel1->GetFastNode()->GetOpDescBarePtr();
  auto launch_kernel1_td = launch_kernel1_op_desc->MutableOutputDesc(0);
  ge::AttrUtils::SetStr(launch_kernel1_td, kRefFromNode, "AllocLaunchArg");
  ge::AttrUtils::SetInt(launch_kernel1_td, kRefFromIndex, 1);

  auto launch_kernel_inputs2 = CreateLaunchKernelWithHandleCommonInputs();
  launch_kernel_inputs2.emplace_back(make_sure_tensor_at_device1);
  launch_kernel_inputs2.emplace_back(CreateAllocBatchHbm());
  auto launch_kernel2 = ValueHolder::CreateSingleDataOutput("LaunchKernelWithHandle", launch_kernel_inputs2);
  auto op_desc = launch_kernel2->GetFastNode()->GetOpDescBarePtr();
  auto td = op_desc->MutableOutputDesc(0);
  ge::AttrUtils::SetStr(td, kRefFromNode, "AllocLaunchArg");
  ge::AttrUtils::SetInt(td, kRefFromIndex, 1);

  auto launch_kernel_inputs3 = CreateLaunchKernelWithHandleCommonInputs();
  launch_kernel_inputs3.emplace_back(make_sure_tensor_at_device1);
  launch_kernel_inputs3.emplace_back(CreateAllocBatchHbm());
  auto launch_kernel3 = ValueHolder::CreateSingleDataOutput("LaunchKernelWithHandle", launch_kernel_inputs3);
  auto op_desc3 = launch_kernel3->GetFastNode()->GetOpDescBarePtr();
  auto td3 = op_desc3->MutableOutputDesc(0);
  ge::AttrUtils::SetStr(td3, kRefFromNode, "AllocLaunchArg");
  ge::AttrUtils::SetInt(td3, kRefFromIndex, 1);

  auto frame = ValueHolder::PopGraphFrame({launch_kernel3}, {});
  ASSERT_NE(frame, nullptr);
  auto graph = frame->GetExecuteGraph();
  ASSERT_NE(graph, nullptr);

  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 3},
                                        {"CalcTensorSizeFromStorage", 1},
                                        {"Const", 1},
                                        {"MakeSureTensorAtDevice", 1},
                                        {"Data", 20},
                                        {"FreeMemory", 1},
                                        {"InnerData", 35},
                                        {"LaunchKernelWithHandle", 3},
                                        {"SplitTensor", 1},
                                        {"Tiling", 3},
                                        {"NetOutput", 1}}),
            "success");

  bool changed = false;
  EXPECT_EQ(CopyFlowLaunchFuse().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_EQ(changed, true);
  ASSERT_NE(graph, nullptr);
  const auto back_options = ge::GetThreadLocalContext().GetAllGlobalOptions();
  auto new_options = back_options;
  new_options["ge.topoSortingMode"] = "0";  // BFS
  ge::GetThreadLocalContext().SetGlobalOption(new_options);
  EXPECT_EQ(graph->TopologicalSorting(), ge::GRAPH_SUCCESS);

  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 3},
                                        {"CalcTensorSizeFromStorage", 1},
                                        {"Const", 7},
                                        {"CopyFlowLaunch", 3},
                                        {"Data", 20},
                                        {"FreeMemory", 3},
                                        {"InnerData", 35},
                                        {"LaunchKernelWithHandle", 3},
                                        {"SplitTensor", 1},
                                        {"Tiling", 3},
                                        {"NetOutput", 1}}),
            "success");

  std::string ref_node_name;
  int32_t ref_index;
  auto copy_flow_launch_nodes = ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyFlowLaunch");
  for (auto &node : copy_flow_launch_nodes) {
    auto tmp_op_desc = node->GetOpDescBarePtr();
    EXPECT_EQ(ge::AttrUtils::GetStr(tmp_op_desc->GetOutputDesc(0), kRefFromNode, ref_node_name), true);
    EXPECT_EQ(ge::AttrUtils::GetInt(tmp_op_desc->GetOutputDesc(0), kRefFromIndex, ref_index), true);
    EXPECT_EQ(ref_node_name, "AllocLaunchArg");
    EXPECT_EQ(ref_index, 1);
    FastNodeTopoChecker topo_checker(node);
    EXPECT_EQ(topo_checker.InChecker().CtrlFromByType("Tiling").Result(), "success");
  }

  FastNodeTopoChecker topo_checker1(launch_kernel1);
  EXPECT_EQ(topo_checker1.ConnectFromByType({"MakeSureTensorAtDevice"}), false);
  EXPECT_EQ(topo_checker1.StrictConnectFrom({
                {"Data", 0},
                {"InnerData", 0},
                {"Tiling", 1},
                {"InnerData", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"Tiling", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"CopyFlowLaunch", 1},  // copy flow
                {"AllocBatchHbm", 0},
            }),
            "success");

  FastNodeTopoChecker topo_checker2(launch_kernel2);
  EXPECT_EQ(topo_checker2.StrictConnectFrom({{"Data", 0},
                                             {"InnerData", 0},
                                             {"Tiling", 1},
                                             {"InnerData", 0},
                                             {"InnerData", 0},
                                             {"InnerData", 0},
                                             {"InnerData", 0},
                                             {"Tiling", 0},
                                             {"InnerData", 0},
                                             {"InnerData", 0},
                                             {"InnerData", 0},
                                             {"CopyFlowLaunch", 1},  // copy flow
                                             {"AllocBatchHbm", 0}}),
            "success");
  ge::GetThreadLocalContext().SetGlobalOption(back_options);
}

/*
 *               netoutput
 *                    |
 *          LaunchKernelWithHandle
 *                   \/
 *          MakeSureTensorAtDevice
 *                   |
 *          CalTensorSizeFromStorage
 *                   |
 *               SplitTensor
 *                   |
 *                 data1
 *
 *  after HostInputsProcFuse pass:
 *               netoutput
 *                   |
 *          LaunchKernelWithHandle
 *                   \/
 *            CopyFlowLaunch
 *                    |
 *           CalTensorSizeFromStorage
 *                    |
 *                SplitTensor
 *                    |
 *                  data1
 *
 *
 */
TEST_F(CopyFlowLaunchFuseUT, TestLaunchKernelWithHandle_2H1D_2) {
  auto launch_kernel_inputs = CreateLaunchKernelWithHandleCommonInputs();
  auto make_sure_tensor_at_device = CreateMakeSureTensorAtDevice();
  launch_kernel_inputs.emplace_back(make_sure_tensor_at_device);
  launch_kernel_inputs.emplace_back(make_sure_tensor_at_device);
  launch_kernel_inputs.emplace_back(CreateAllocBatchHbm());

  auto launch_kernel = ValueHolder::CreateSingleDataOutput("LaunchKernelWithHandle", launch_kernel_inputs);

  auto op_desc = launch_kernel->GetFastNode()->GetOpDescBarePtr();
  auto td = op_desc->MutableOutputDesc(0);
  ge::AttrUtils::SetStr(td, kRefFromNode, "AllocLaunchArg");
  ge::AttrUtils::SetInt(td, kRefFromIndex, 1);
  auto frame = ValueHolder::PopGraphFrame({launch_kernel}, {});
  ASSERT_NE(frame, nullptr);
  auto graph = frame->GetExecuteGraph();
  ASSERT_NE(graph, nullptr);

  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 1},
                                        {"CalcTensorSizeFromStorage", 1},
                                        {"Const", 1},
                                        {"MakeSureTensorAtDevice", 1},
                                        {"Data", 8},
                                        {"FreeMemory", 1},
                                        {"InnerData", 13},
                                        {"LaunchKernelWithHandle", 1},
                                        {"SplitTensor", 1},
                                        {"Tiling", 1},
                                        {"NetOutput", 1}}),
            "success");

  bool changed = false;
  EXPECT_EQ(CopyFlowLaunchFuse().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_EQ(changed, true);
  ASSERT_NE(graph, nullptr);
  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 1},
                                        {"CalcTensorSizeFromStorage", 1},
                                        {"Const", 3},
                                        {"CopyFlowLaunch", 1},
                                        {"Data", 8},
                                        {"FreeMemory", 1},
                                        {"InnerData", 13},
                                        {"LaunchKernelWithHandle", 1},
                                        {"SplitTensor", 1},
                                        {"Tiling", 1},
                                        {"NetOutput", 1}}),
            "success");

  std::string ref_node_name;
  int32_t ref_index;
  auto copy_flow_launch_nodes = ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyFlowLaunch");
  for (auto &node : copy_flow_launch_nodes) {
    auto temp_op_desc = node->GetOpDescBarePtr();
    EXPECT_EQ(ge::AttrUtils::GetStr(temp_op_desc->GetOutputDesc(0), kRefFromNode, ref_node_name), true);
    EXPECT_EQ(ge::AttrUtils::GetInt(temp_op_desc->GetOutputDesc(0), kRefFromIndex, ref_index), true);
    EXPECT_EQ(ref_node_name, "AllocLaunchArg");
    EXPECT_EQ(ref_index, 1);
    FastNodeTopoChecker topo_checker(node);
    EXPECT_EQ(topo_checker.InChecker().CtrlFromByType("Tiling").Result(), "success");
  }
}

/*
 *before HostInputsProcFuse pass:
 *                 netoutput
 *                    |
 *           LaunchKernelWithFlag
 *           /                  \
 *     CopyH2D                  data2
 *        |
 * CalTensorSizeFromStorage
 *        |
 *    SplitTensor
 *        |
 *      data1
 *
 *
 * after HostInputsProcFuse pass:
 *                  netoutput
 *                      |
 *            LaunchKernelWithFlag
 *                 /           \
 *         CopyFlowLaunch      data2
 *              /
 * CalTensorSizeFromStorage
 *        |
 *    SplitTensor
 *        |
 *      data1
 *
 */
TEST_F(CopyFlowLaunchFuseUT, TestLaunchKernelWithFlag_1H1D_H2D) {
  auto copy_h2d = CreateCopyH2D();
  auto launch_kernel_inputs = CreateLaunchKernelWithFlagCommonInputs();
  launch_kernel_inputs.emplace_back(copy_h2d);
  launch_kernel_inputs.emplace_back(CreateAllocBatchHbm());
  auto launch_kernel = ValueHolder::CreateSingleDataOutput("LaunchKernelWithFlag", launch_kernel_inputs);

  auto op_desc = launch_kernel->GetFastNode()->GetOpDescBarePtr();
  auto td = op_desc->MutableOutputDesc(0);
  ge::AttrUtils::SetStr(td, kRefFromNode, "AllocLaunchArg");
  ge::AttrUtils::SetInt(td, kRefFromIndex, 1);
  auto frame = ValueHolder::PopGraphFrame({launch_kernel}, {});
  ASSERT_NE(frame, nullptr);
  auto graph = frame->GetExecuteGraph();
  ASSERT_NE(graph, nullptr);

  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 1},
                                        {"CalcTensorSizeFromStorage", 1},
                                        {"Const", 1},
                                        {"CopyH2D", 1},
                                        {"Data", 5},
                                        {"FreeMemory", 1},
                                        {"InnerData", 10},
                                        {"LaunchKernelWithFlag", 1},
                                        {"SplitTensor", 1},
                                        {"NetOutput", 1}}),
            "success");

  bool changed = false;
  EXPECT_EQ(CopyFlowLaunchFuse().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_EQ(changed, true);
  ASSERT_NE(graph, nullptr);
  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 1},
                                        {"CalcTensorSizeFromStorage", 1},
                                        {"Const", 3},
                                        {"CopyFlowLaunch", 1},
                                        {"Data", 5},
                                        {"FreeMemory", 1},
                                        {"InnerData", 10},
                                        {"LaunchKernelWithFlag", 1},
                                        {"SplitTensor", 1},
                                        {"NetOutput", 1}}),
            "success");

  std::string ref_node_name;
  int32_t ref_index;
  auto copy_flow_launch_nodes = ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyFlowLaunch");
  for (auto &node : copy_flow_launch_nodes) {
    auto tmp_op_desc = node->GetOpDescBarePtr();
    EXPECT_EQ(ge::AttrUtils::GetStr(tmp_op_desc->GetOutputDesc(0), kRefFromNode, ref_node_name), true);
    EXPECT_EQ(ge::AttrUtils::GetInt(tmp_op_desc->GetOutputDesc(0), kRefFromIndex, ref_index), true);
    EXPECT_EQ(ref_node_name, "AllocLaunchArg");
    EXPECT_EQ(ref_index, 1);
  }
}

/*
 * before HostInputsProcFuse pass:
 *             netoutput
 *               /
 *              /
 *  LaunchKernelWithHandle2
 *            \            ...  ...
 *   FreeMem   \        LaunchKernelWithHandle1         FreeMem
 *         \    \       /                \             /
 *              CopyH2D             MakeSureTensorAtDevice
 *                 \                               |
 *         CalTensorSizeFromStorage  CalTensorSizeFromStorage
 *                      |                          |
 *                 SplitTensor                SplitTensor
 *                      |                          |
 *                    data1                      data2
 *
 *  after HostInputsProcFuse pass:
 *             netoutput
 *               /
 *              /
 *  LaunchKernelWithHandle2
 *           \                        ...  ...
 *  FreeMem   \               FreeMem  LaunchKernel1   FreeMem
 *      \      \                  \      |  |        /
 *       CopyFlowLaunch              CopyFlowLaunch
 *                \                /            |
 *           CalTensorSizeFromStorage   CalTensorSizeFromStorage
 *                      |                          |
 *                 SplitTensor                SplitTensor
 *                      |                          |
 *                    data1                      data2
 *
 */
TEST_F(CopyFlowLaunchFuseUT, TestLaunchKernelWithHandle_2LaunchKernel_H2D) {
  auto launch_kernel_inputs1 = CreateLaunchKernelWithHandleCommonInputs();
  auto copy_h2d = CreateCopyH2D();
  launch_kernel_inputs1.emplace_back(copy_h2d);
  launch_kernel_inputs1.emplace_back(CreateAllocBatchHbm());
  auto launch_kernel1 = ValueHolder::CreateSingleDataOutput("LaunchKernelWithHandle", launch_kernel_inputs1);
  auto launch_kernel1_op_desc = launch_kernel1->GetFastNode()->GetOpDescBarePtr();
  auto launch_kernel1_td = launch_kernel1_op_desc->MutableOutputDesc(0);
  ge::AttrUtils::SetStr(launch_kernel1_td, kRefFromNode, "AllocLaunchArg");
  ge::AttrUtils::SetInt(launch_kernel1_td, kRefFromIndex, 1);

  auto launch_kernel_inputs2 = CreateLaunchKernelWithHandleCommonInputs();
  launch_kernel_inputs2.emplace_back(CreateMakeSureTensorAtDevice());
  launch_kernel_inputs2.emplace_back(CreateAllocBatchHbm());
  launch_kernel_inputs2.emplace_back(copy_h2d);
  launch_kernel_inputs2.emplace_back(launch_kernel1);
  auto launch_kernel2 = ValueHolder::CreateSingleDataOutput("LaunchKernelWithHandle", launch_kernel_inputs2);

  auto op_desc = launch_kernel2->GetFastNode()->GetOpDescBarePtr();
  auto td = op_desc->MutableOutputDesc(0);
  ge::AttrUtils::SetStr(td, kRefFromNode, "AllocLaunchArg");
  ge::AttrUtils::SetInt(td, kRefFromIndex, 1);
  auto frame = ValueHolder::PopGraphFrame({launch_kernel2}, {});
  ASSERT_NE(frame, nullptr);
  auto graph = frame->GetExecuteGraph();
  ASSERT_NE(graph, nullptr);

  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 2},
                                        {"CalcTensorSizeFromStorage", 2},
                                        {"Const", 2},
                                        {"MakeSureTensorAtDevice", 1},
                                        {"CopyH2D", 1},
                                        {"Data", 16},
                                        {"FreeMemory", 2},
                                        {"InnerData", 26},
                                        {"LaunchKernelWithHandle", 2},
                                        {"SplitTensor", 2},
                                        {"Tiling", 2},
                                        {"NetOutput", 1}}),
            "success");

  bool changed = false;
  EXPECT_EQ(CopyFlowLaunchFuse().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_EQ(changed, true);
  ASSERT_NE(graph, nullptr);
  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 2},
                                        {"CalcTensorSizeFromStorage", 2},
                                        {"Const", 6},
                                        {"CopyFlowLaunch", 2},
                                        {"Data", 16},
                                        {"FreeMemory", 3},
                                        {"InnerData", 26},
                                        {"LaunchKernelWithHandle", 2},
                                        {"SplitTensor", 2},
                                        {"Tiling", 2},
                                        {"NetOutput", 1}}),
            "success");

  std::string ref_node_name;
  int32_t ref_index;
  auto copy_flow_launch_nodes = ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyFlowLaunch");
  for (auto &node : copy_flow_launch_nodes) {
    auto tmp_op_desc = node->GetOpDescBarePtr();
    EXPECT_EQ(ge::AttrUtils::GetStr(tmp_op_desc->GetOutputDesc(0), kRefFromNode, ref_node_name), true);
    EXPECT_EQ(ge::AttrUtils::GetInt(tmp_op_desc->GetOutputDesc(0), kRefFromIndex, ref_index), true);
    EXPECT_EQ(ref_node_name, "AllocLaunchArg");
    EXPECT_EQ(ref_index, 1);
    FastNodeTopoChecker topo_checker(node);
    EXPECT_EQ(topo_checker.InChecker().CtrlFromByType("Tiling").Result(), "success");
  }

  FastNodeTopoChecker topo_checker1(launch_kernel1);
  EXPECT_EQ(topo_checker1.ConnectFromByType({"MakeSureTensorAtDevice"}), false);
  EXPECT_EQ(topo_checker1.StrictConnectFrom({
                {"Data", 0},
                {"InnerData", 0},
                {"Tiling", 1},
                {"InnerData", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"Tiling", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"CopyFlowLaunch", 1},  // copy flow
                {"AllocBatchHbm", 0},
            }),
            "success");

  FastNodeTopoChecker topo_checker2(launch_kernel2);
  EXPECT_EQ(topo_checker2.StrictConnectFrom({
                {"Data", 0},
                {"InnerData", 0},
                {"Tiling", 1},
                {"InnerData", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"Tiling", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"InnerData", 0},
                {"CopyFlowLaunch", 1},  // copy flow
                {"AllocBatchHbm", 0},
                {"CopyFlowLaunch", 2},  // copy flow
                {"LaunchKernelWithHandle", 0},
            }),
            "success");
}
/*
 *before HostInputsProcFuse pass:
 *                 netoutput
 *                    |
 *           LaunchKernelWithHandle
 *           /                  \
 *  MakeSureTensorAtDevice     data2
 *        |
 * CalTensorSizeFromStorage
 *        |
 *    SplitTensor
 *        |
 *      data1
 *
 *
 * after HostInputsProcFuse pass:
 *                  netoutput
 *                      |
 *            LaunchKernelWithHandle
 *                   /        \
 *          CopyFlowLaunch   data2
 *              /
 * CalTensorSizeFromStorage
 *        |
 *    SplitTensor
 *        |
 *      data1
 *
 */
TEST_F(CopyFlowLaunchFuseUT, TestLaunchKernelWithHandle_1H1D_MEMCHECK) {
  auto make_sure_tensor_at_device = CreateMakeSureTensorAtDevice();
  auto launch_kernel_inputs = CreateLaunchKernelWithHandleCommonInputsMemCheck();
  launch_kernel_inputs.emplace_back(make_sure_tensor_at_device);
  launch_kernel_inputs.emplace_back(CreateAllocBatchHbm());
  auto launch_kernel = ValueHolder::CreateSingleDataOutput("LaunchKernelWithHandle", launch_kernel_inputs);
  auto launch_op_desc = launch_kernel->GetFastNode()->GetOpDescBarePtr();
  auto td = launch_op_desc->MutableOutputDesc(0);
  ge::AttrUtils::SetStr(td, kRefFromNode, "AllocLaunchArg");
  ge::AttrUtils::SetInt(td, kRefFromIndex, 1);
  auto frame = ValueHolder::PopGraphFrame({launch_kernel}, {});
  ASSERT_NE(frame, nullptr);
  auto graph = frame->GetExecuteGraph();
  ASSERT_NE(graph, nullptr);

  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 1},
                                        {"CalcTensorSizeFromStorage", 1},
                                        {"Const", 2},
                                        {"MakeSureTensorAtDevice", 1},
                                        {"Data", 8},
                                        {"FreeMemory", 1},
                                        {"InnerData", 13},
                                        {"LaunchKernelWithHandle", 1},
                                        {"SplitTensor", 1},
                                        {"Tiling", 1},
                                        {"TilingAppendMemCheck", 1},
                                        {"TilingAppendWorkspace", 1},
                                        {"NetOutput", 1}}),
            "success");

  bool changed = false;
  EXPECT_EQ(CopyFlowLaunchFuse().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_EQ(changed, true);
  ASSERT_NE(graph, nullptr);
  EXPECT_EQ(ExeGraphSummaryChecker(graph.get())
                .StrictDirectNodeTypes({{"AllocBatchHbm", 1},
                                        {"CalcTensorSizeFromStorage", 1},
                                        {"Const", 4},
                                        {"CopyFlowLaunch", 1},
                                        {"Data", 8},
                                        {"FreeMemory", 1},
                                        {"InnerData", 13},
                                        {"LaunchKernelWithHandle", 1},
                                        {"SplitTensor", 1},
                                        {"Tiling", 1},
                                        {"TilingAppendMemCheck", 1},
                                        {"TilingAppendWorkspace", 1},
                                        {"NetOutput", 1}}),
            "success");

  std::string ref_node_name;
  int32_t ref_index;
  auto copy_flow_launch_nodes = ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyFlowLaunch");
  for (auto &node : copy_flow_launch_nodes) {
    auto op_desc = node->GetOpDescBarePtr();
    EXPECT_EQ(ge::AttrUtils::GetStr(op_desc->GetOutputDesc(0), kRefFromNode, ref_node_name), true);
    EXPECT_EQ(ge::AttrUtils::GetInt(op_desc->GetOutputDesc(0), kRefFromIndex, ref_index), true);
    EXPECT_EQ(ref_node_name, "AllocLaunchArg");
    EXPECT_EQ(ref_index, 1);
    FastNodeTopoChecker topo_checker(node);
    EXPECT_EQ(topo_checker.InChecker().CtrlFromByType("TilingAppendMemCheck").Result(), "success");
  }
}
}  // namespace bg
}  // namespace gert
/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "test_memory_shared_graph.h"
namespace ge {
namespace block_mem_ut {
NodePtr GraphBuilder::AddNode(const std::string &name, const std::string &type, int in_cnt, int out_cnt,
                              uint32_t thread_dim, std::vector<int64_t> shape, Format format, DataType data_type) {
  auto tensor_desc = std::make_shared<GeTensorDesc>();
  tensor_desc->SetShape(GeShape(shape));
  tensor_desc->SetFormat(format);
  tensor_desc->SetDataType(data_type);
  tensor_desc->SetOriginFormat(format);
  tensor_desc->SetOriginShape(GeShape(shape));
  tensor_desc->SetOriginDataType(data_type);

  int64_t tensor_size = 0;
  TensorUtils::CalcTensorMemSize(tensor_desc->GetShape(), format, data_type, tensor_size);
  TensorUtils::SetSize(*tensor_desc, tensor_size);

  auto op_desc = std::make_shared<OpDesc>(name, type);
  for (int i = 0; i < in_cnt; ++i) {
    op_desc->AddInputDesc(tensor_desc->Clone());
  }
  for (int i = 0; i < out_cnt; ++i) {
    op_desc->AddOutputDesc(tensor_desc->Clone());
    auto output_op_desc = op_desc->MutableOutputDesc(i);
    if (thread_dim != 1U) {
      AttrUtils::SetInt(output_op_desc, ATTR_NAME_FFTS_SUB_TASK_TENSOR_SIZE, tensor_size / thread_dim);
    }
  }

  return graph_->AddNode(op_desc);
}
void GraphBuilder::AddDataEdge(const NodePtr &src_node, int src_idx, const NodePtr &dst_node, int dst_idx) {
  GraphUtils::AddEdge(src_node->GetOutDataAnchor(src_idx), dst_node->GetInDataAnchor(dst_idx));
}
void GraphBuilder::AddControlEdge(const NodePtr &src_node, const NodePtr &dst_node) {
  GraphUtils::AddEdge(src_node->GetOutControlAnchor(), dst_node->GetInControlAnchor());
}
NodePtr GraphBuilder::AddNode(const string &name, const string &type, std::initializer_list<std::string> input_names,
                              std::initializer_list<std::string> output_names, Format format, DataType data_type,
                              std::vector<int64_t> shape) {
  auto tensor_desc = std::make_shared<GeTensorDesc>();
  tensor_desc->SetShape(GeShape(shape));
  tensor_desc->SetFormat(format);
  tensor_desc->SetDataType(data_type);
  tensor_desc->SetOriginFormat(format);
  tensor_desc->SetOriginShape(GeShape(shape));
  tensor_desc->SetOriginDataType(data_type);

  auto op_desc = std::make_shared<OpDesc>(name, type);
  for (auto &input_name : input_names) {
    op_desc->AddInputDesc(input_name, tensor_desc->Clone());
  }
  for (auto &output_name :output_names) {
    op_desc->AddOutputDesc(output_name, tensor_desc->Clone());
  }

  return graph_->AddNode(op_desc);
}
/*
 *                     sub_graph
 *   partitioned_call  +---------------+
 *                     |    a          |
 *                     |    |          |
 *                     |    b          |
 *                     |    |          |
 *                     |  sub_netoutput|
 *                     +---------------+
 *
 */
ComputeGraphPtr BuildPartitionedCallSuspendOut() {
  // root graph builder
  auto root_builder = block_mem_ut::GraphBuilder("root_graph");
  const auto &partitioned_call = root_builder.AddNode("partitioned_call", PARTITIONEDCALL, 0, 1);

  const auto &root_graph = root_builder.GetGraph();

  // partitioncall_0 sub graph build
  auto sub_builder = block_mem_ut::GraphBuilder("partitioned_call_sub");
  const auto &a = sub_builder.AddNode("a", ADD, 0, 1);
  const auto &b = sub_builder.AddNode("b", ADD, 1, 1);
  const auto &sub_netoutput = sub_builder.AddNode("sub_netoutput", NETOUTPUT, 1, 1);
  sub_builder.AddDataEdge(a, 0, b, 0);
  sub_builder.AddDataEdge(b, 0, sub_netoutput, 0);

  AttrUtils::SetInt(sub_netoutput->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);

  const auto &sub_graph = sub_builder.GetGraph();
  sub_graph->SetParentNode(partitioned_call);
  sub_graph->SetParentGraph(root_graph);
  partitioned_call->GetOpDesc()->AddSubgraphName("partitioned_call_sub");
  partitioned_call->GetOpDesc()->SetSubgraphInstanceName(0, "partitioned_call_sub");

  root_graph->AddSubgraph(sub_graph->GetName(), sub_graph);
  root_graph->TopologicalSorting();
  return root_graph;
}

/*
 *                       data
 *                        |
 *                        a
 *                        |
 *                  partitioncall                 variable
 *                        |                         |
 *               -----------------------------——————
 *              |                             |                         -------------------------
 *              |                             |                        |           data           |
 *              |                         partitioncall_0--------------|             |            |
 *              |                                                      |             a            |
 *              |                                                      |        _____|_____       |
 *              |                                                      |       |           |      |
 *              |                                                      |       b           c      |
 *              |                                                      |       |___________|      |
 *              |                                                      |             |            |
 *              |                                                      |             d            |
 *              |                                                      |             |            |
 *              |                                                      |             e            |
 *              |                                                      |             |            |
 *              |                                                      |          netoutput       |
 *              |                                                       ---------------|----------
 *              |                      --------------------           -------------    |
 *              |                     |          data      |         |    data     |   |
 *              |                     |       _____|____   |         |      |      |   |
 *              |                     |      |          |  |         |      a      |   |
 *       partitioncall_1--------------|      a        case-|---------|      |      |   |
 *                                    |   ___|___          |         |      b      |   |
 *                                    |  |       |         |         |      |      |   |
 *                                    |  b       c         |         |   squeeze*  |   |
 *                                    |  |_______|         |         |      |      |   |
 *                                    |      |             |         |  netoutput  |   |
 *                                    |      d             |         |      |      |   |
 *                                    |      |             |          ------|------    |
 *                                    |      e             |                |          |
 *                                    |      |_____________|________________|          |
 *                                    |           |        |                           |
 *                                    |       netoutput    |                           |
 *                                     -----------|--------                            |
 *                                                |                                    |
 *                                                 ------------------------------------
 *                                                           |
 *                                                           c
 *                                                           |
 *                                                           d
 *                                                           |
 *                                                       netoutput
*/
ComputeGraphPtr BuildFftsGraphPartitionCall(bool auto_thread, bool inner_subgrah_reuse) {
  auto root_builder = block_mem_ut::GraphBuilder("root_graph");
  const auto &data = root_builder.AddNode("data", DATA, 0, 1);
  AttrUtils::SetInt(data->GetOpDesc(), ATTR_NAME_INDEX, 0);
  const auto &a = root_builder.AddNode("A", ADD, 1, 1, 1U, {1, 1, 448, 448});
  const auto &partitioncall = root_builder.AddNode("partitioncall", PARTITIONEDCALL, 1, 1);
  const auto &partitioncall_0 = root_builder.AddNode("partitioncall_0", PARTITIONEDCALL, 2, 1);
  const auto &partitioncall_1 = root_builder.AddNode("partitioncall_1", PARTITIONEDCALL, 1, 2);
  const auto &c = root_builder.AddNode("C", ADD, 3, 1, 1U, {1, 1, 224, 112});
  const auto &d = root_builder.AddNode("D", ADD, 1, 1);
  const auto &netout = root_builder.AddNode("NETOUTPUT", NETOUTPUT, 1, 0);
  const auto &variable = root_builder.AddNode("VARIABLE", VARIABLE, 0, 1);
  root_builder.AddDataEdge(data, 0, a, 0);
  root_builder.AddDataEdge(a, 0, partitioncall, 0);
  root_builder.AddDataEdge(partitioncall, 0, partitioncall_0, 0);
  root_builder.AddDataEdge(variable, 0, partitioncall_0, 1);
  root_builder.AddDataEdge(partitioncall, 0, partitioncall_1, 0);
  root_builder.AddDataEdge(partitioncall_0, 0, c, 0);
  root_builder.AddDataEdge(partitioncall_1, 0, c, 1);
  root_builder.AddDataEdge(partitioncall_1, 1, c, 2);
  root_builder.AddDataEdge(c, 0, d, 0);
  root_builder.AddDataEdge(d, 0, netout, 0);
  const auto &root_graph = root_builder.GetGraph();

  /**
   * 1.build partitioncall sub graph
   *       a
   *       |
   *       b
   *    /  |  \
   *   c   d   netout
   */
  auto p_sub_builder = block_mem_ut::GraphBuilder("partitioncall_sub");
  uint32_t thread_dim = 1U;
  if (auto_thread) {
    thread_dim = 8U;
  }
  const auto
      &partitioncall_data = p_sub_builder.AddNode("partitioncall_data", DATA, 1, 1, thread_dim, {1, 1, 448, 448});
  const auto &partitioncall_a = p_sub_builder.AddNode("partitioncall_A", ADD, 1, 1, thread_dim);
  const auto &partitioncall_b = p_sub_builder.AddNode("partitioncall_B", ADD, 1, 1, thread_dim);
  const auto &partitioncall_c = p_sub_builder.AddNode("partitioncall_C", ADD, 1, 1, thread_dim);
  const auto &partitioncall_d = p_sub_builder.AddNode("partitioncall_D", ADD, 1, 1, thread_dim);
  const auto &partitioncall_netoutput = p_sub_builder.AddNode("partitioncall_netoutput", NETOUTPUT, 1, 0);
  AttrUtils::SetInt(partitioncall_data->GetOpDesc(), "_parent_node_index", 0);
  AttrUtils::SetInt(partitioncall_netoutput->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);
  p_sub_builder.AddDataEdge(partitioncall_data, 0, partitioncall_a, 0);
  p_sub_builder.AddDataEdge(partitioncall_a, 0, partitioncall_b, 0);
  p_sub_builder.AddDataEdge(partitioncall_b, 0, partitioncall_c, 0);
  p_sub_builder.AddDataEdge(partitioncall_b, 0, partitioncall_d, 0);
  p_sub_builder.AddDataEdge(partitioncall_b, 0, partitioncall_netoutput, 0);
  const auto &sub_graph = p_sub_builder.GetGraph();
  sub_graph->SetParentNode(partitioncall);
  sub_graph->SetParentGraph(root_graph);
  partitioncall->GetOpDesc()->AddSubgraphName("partitioncall");
  partitioncall->GetOpDesc()->SetSubgraphInstanceName(0, "partitioncall_sub");
  AttrUtils::SetStr(partitioncall->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");
  ffts::ThreadSliceMapPtr slice_info_ptr1 = make_shared<ffts::ThreadSliceMap>();
  slice_info_ptr1->thread_mode = 1U;
  for (const auto &cur_node : sub_graph->GetDirectNode()) {
    (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 0);
    if (inner_subgrah_reuse) {
      (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_SUB_STREAM_ID, 0);
    }
    if (auto_thread) {
      slice_info_ptr1->parallel_window_size = 4U;
      slice_info_ptr1->slice_instance_num = 8U;
      (void)cur_node->GetOpDesc()->SetExtAttr(ffts::kAttrSgtStructInfo, slice_info_ptr1);
    }
  }

  /**
   * 1.build partitioncall_0 sub graph
   *         a
   *       b   c
   *         d
   *         e
   */
  auto p1_sub_builder = block_mem_ut::GraphBuilder("partitioncall_0_sub");
  if (auto_thread) {
    thread_dim = 4U;
  }
  const auto &partitioncall_0_data = p1_sub_builder.AddNode("partitioncall_0_data", DATA, 1, 1, thread_dim);
  const auto &partitioncall_0_data_1 = p1_sub_builder.AddNode("partitioncall_0_data_1", DATA, 1, 1, thread_dim);
  const auto &partitioncall_0_a = p1_sub_builder.AddNode("partitioncall_0_A", ADD, 2, 1, thread_dim);
  const auto &partitioncall_0_b = p1_sub_builder.AddNode("partitioncall_0_B", ADD, 1, 1, thread_dim);
  const auto &partitioncall_0_c = p1_sub_builder.AddNode("partitioncall_0_C", ADD, 1, 1, thread_dim);
  const auto &partitioncall_0_d = p1_sub_builder.AddNode("partitioncall_0_D", ADD, 2, 1, thread_dim);
  const auto &partitioncall_0_e = p1_sub_builder.AddNode("partitioncall_0_E", ADD, 1, 1, thread_dim);
  const auto &partitioncall_0_netoutput = p1_sub_builder.AddNode("partitioncall_0_netoutput", NETOUTPUT, 1, 0);
  AttrUtils::SetInt(partitioncall_0_data->GetOpDesc(), "_parent_node_index", 0);
  AttrUtils::SetInt(partitioncall_0_data_1->GetOpDesc(), "_parent_node_index", 1);
  AttrUtils::SetInt(partitioncall_0_netoutput->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);
  p1_sub_builder.AddDataEdge(partitioncall_0_data, 0, partitioncall_0_a, 0);
  p1_sub_builder.AddDataEdge(partitioncall_0_data_1, 0, partitioncall_0_a, 1);
  p1_sub_builder.AddDataEdge(partitioncall_0_a, 0, partitioncall_0_b, 0);
  p1_sub_builder.AddDataEdge(partitioncall_0_a, 0, partitioncall_0_c, 0);
  p1_sub_builder.AddDataEdge(partitioncall_0_b, 0, partitioncall_0_d, 0);
  p1_sub_builder.AddDataEdge(partitioncall_0_c, 0, partitioncall_0_d, 1);
  p1_sub_builder.AddDataEdge(partitioncall_0_d, 0, partitioncall_0_e, 0);
  p1_sub_builder.AddDataEdge(partitioncall_0_e, 0, partitioncall_0_netoutput, 0);
  const auto &sub_graph1 = p1_sub_builder.GetGraph();
  sub_graph1->SetParentNode(partitioncall_0);
  sub_graph1->SetParentGraph(root_graph);
  partitioncall_0->GetOpDesc()->AddSubgraphName("partitioncall_0");
  partitioncall_0->GetOpDesc()->SetSubgraphInstanceName(0, "partitioncall_0_sub");
  AttrUtils::SetStr(partitioncall_0->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");
  for (const auto &cur_node : sub_graph1->GetDirectNode()) {
    (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 1);
    if (inner_subgrah_reuse) {
      if (auto_thread) {
        ffts::ThreadSliceMapPtr slice_info_ptr2 = make_shared<ffts::ThreadSliceMap>();
        slice_info_ptr2->thread_mode = 1U;
        slice_info_ptr2->parallel_window_size = 2U;
        slice_info_ptr2->slice_instance_num = 4U;
        (void)cur_node->GetOpDesc()->SetExtAttr(ffts::kAttrSgtStructInfo, slice_info_ptr2);
      }
      if (cur_node->GetName() == "partitioncall_0_C") {
        (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_SUB_STREAM_ID, 1);
      } else {
        (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_SUB_STREAM_ID, 0);
      }
    }
  }

  // 2.build partitioncall_1 sub graph
  auto p2_sub_builder = block_mem_ut::GraphBuilder("partitioncall_1_sub");
  const auto &partitioncall_1_data = p2_sub_builder.AddNode("partitioncall_1_data", DATA, 1, 1);
  const auto &partitioncall_1_a = p2_sub_builder.AddNode("partitioncall_1_A", ADD, 1, 1);
  const auto &partitioncall_1_b = p2_sub_builder.AddNode("partitioncall_1_B", ADD, 1, 1);
  const auto &partitioncall_1_c = p2_sub_builder.AddNode("partitioncall_1_C", ADD, 1, 1);
  const auto &partitioncall_1_d = p2_sub_builder.AddNode("partitioncall_1_D", ADD, 2, 1);
  const auto &partitioncall_1_e = p2_sub_builder.AddNode("partitioncall_1_E", ADD, 1, 1);
  const auto &partitioncall_1_case = p2_sub_builder.AddNode("partitioncall_1_case", "Case", 1, 1);
  const auto &partitioncall_1_netoutput = p2_sub_builder.AddNode("partitioncall_1_netoutput", NETOUTPUT, 2, 0);
  AttrUtils::SetInt(partitioncall_1_data->GetOpDesc(), "_parent_node_index", 0);
  AttrUtils::SetInt(partitioncall_1_netoutput->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);
  AttrUtils::SetInt(partitioncall_1_netoutput->GetOpDesc()->MutableInputDesc(1), "_parent_node_index", 1);
  p2_sub_builder.AddDataEdge(partitioncall_1_data, 0, partitioncall_1_a, 0);
  p2_sub_builder.AddDataEdge(partitioncall_1_data, 0, partitioncall_1_case, 0);
  p2_sub_builder.AddDataEdge(partitioncall_1_a, 0, partitioncall_1_b, 0);
  p2_sub_builder.AddDataEdge(partitioncall_1_a, 0, partitioncall_1_c, 0);
  p2_sub_builder.AddDataEdge(partitioncall_1_b, 0, partitioncall_1_d, 0);
  p2_sub_builder.AddDataEdge(partitioncall_1_c, 0, partitioncall_1_d, 1);
  p2_sub_builder.AddDataEdge(partitioncall_1_d, 0, partitioncall_1_e, 0);
  p2_sub_builder.AddDataEdge(partitioncall_1_case, 0, partitioncall_1_netoutput, 0);
  p2_sub_builder.AddDataEdge(partitioncall_1_e, 0, partitioncall_1_netoutput, 1);
  const auto &sub_graph2 = p2_sub_builder.GetGraph();
  sub_graph2->SetParentNode(partitioncall_1);
  sub_graph2->SetParentGraph(root_graph);
  partitioncall_1->GetOpDesc()->AddSubgraphName("partitioncall_1");
  partitioncall_1->GetOpDesc()->SetSubgraphInstanceName(0, "partitioncall_1_sub");
  AttrUtils::SetStr(partitioncall_1->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");
  for (const auto &cur_node : sub_graph2->GetDirectNode()) {
    (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 2);
    if (inner_subgrah_reuse) {
      (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_SUB_STREAM_ID, 1);
      if (auto_thread) {
        ffts::ThreadSliceMapPtr slice_info_ptr3 = make_shared<ffts::ThreadSliceMap>();
        slice_info_ptr3->thread_mode = 1U;
        slice_info_ptr3->parallel_window_size = 1U;
        slice_info_ptr3->slice_instance_num = 1U;
        (void)cur_node->GetOpDesc()->SetExtAttr(ffts::kAttrSgtStructInfo, slice_info_ptr3);
      }
    }
  }

  // 2.1 build case sub graph
  auto case_sub_builder = block_mem_ut::GraphBuilder("case_sub");
  const auto &case_data = case_sub_builder.AddNode("case_data", DATA, 1, 1, thread_dim);
  AttrUtils::SetInt(case_data->GetOpDesc(), "_parent_node_index", 0);
  const auto &case_a = case_sub_builder.AddNode("CASE_A", ADD, 1, 1, thread_dim);
  const auto &case_b = case_sub_builder.AddNode("CASE_B", ADD, 1, 1, thread_dim);
  const auto &case_squeeze = case_sub_builder.AddNode("case_squeeze", SQUEEZE, 1, 1, thread_dim);
  const auto &case_netoutput = case_sub_builder.AddNode("case_netoutput", NETOUTPUT, 1, 0);
  AttrUtils::SetInt(case_netoutput->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);
  case_sub_builder.AddDataEdge(case_data, 0, case_a, 0);
  case_sub_builder.AddDataEdge(case_a, 0, case_b, 0);
  case_sub_builder.AddDataEdge(case_b, 0, case_squeeze, 0);
  case_sub_builder.AddDataEdge(case_squeeze, 0, case_netoutput, 0);
  const auto &case_sub_graph = case_sub_builder.GetGraph();
  case_sub_graph->SetParentNode(partitioncall_1_case);
  case_sub_graph->SetParentGraph(sub_graph2);
  partitioncall_1_case->GetOpDesc()->AddSubgraphName("branches");
  partitioncall_1_case->GetOpDesc()->SetSubgraphInstanceName(0, "case_sub");
  AttrUtils::SetStr(partitioncall_1_case->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");
  for (const auto &cur_node : case_sub_graph->GetDirectNode()) {
    (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 2);
    if (auto_thread) {
      ffts::ThreadSliceMapPtr slice_info_ptr2 = make_shared<ffts::ThreadSliceMap>();
      slice_info_ptr2->thread_mode = 1U;
      slice_info_ptr2->parallel_window_size = 2U;
      slice_info_ptr2->slice_instance_num = 4U;
      (void)cur_node->GetOpDesc()->SetExtAttr(ffts::kAttrSgtStructInfo, slice_info_ptr2);
    }
  }

  root_graph->AddSubgraph(case_sub_graph->GetName(), case_sub_graph);
  root_graph->AddSubgraph(sub_graph->GetName(), sub_graph);
  root_graph->AddSubgraph(sub_graph1->GetName(), sub_graph1);
  root_graph->AddSubgraph(sub_graph2->GetName(), sub_graph2);
  root_graph->TopologicalSorting();
  return root_graph;
}

/*
 *      root graph
 *         data1(0)
 *          |
 *          a(1)
 *          |            ffts+ sub graph
 *   partitioned_call(2)  +------------+
 *          |             |  data2(3)  |
 *      netoutput(8)      |    |       |
 *                        |    b(4)    |
 *                        |    |       |
 *                        |    c(5)    |
 *                        |    |       |
 *                        |    d(6)    |
 *                        |    |       |
 *                        |  Netoutput |
 *                        |    (7)     |
 *                        +------------+
 *
 */
ComputeGraphPtr BuildFftsGraphForFftsDataCannotBeChild() {
  auto root_builder = block_mem_ut::GraphBuilder("root_graph");
  const auto &data = root_builder.AddNode("data1", DATA, 0, 1);
  AttrUtils::SetInt(data->GetOpDesc(), ATTR_NAME_INDEX, 0);

  const auto &a = root_builder.AddNode("a", ADD, 1, 1, 1, {1, 1, 224, 112});
  const auto &partitioned_call = root_builder.AddNode("partitioned_call", PARTITIONEDCALL, 1, 1);
  const auto &netoutput = root_builder.AddNode("netoutput1", NETOUTPUT, 1, 0);

  root_builder.AddDataEdge(data, 0, a, 0);
  root_builder.AddDataEdge(a, 0, partitioned_call, 0);
  root_builder.AddDataEdge(partitioned_call, 0, netoutput, 0);
  const auto &root_graph = root_builder.GetGraph();
  for (const auto &cur_node : root_graph->GetDirectNode()) {
    cur_node->GetOpDesc()->SetStreamId(0);
  }

  // 1.build partitioncall sub graph
  //      data2
  //       |
  //       b
  //       |
  //       c
  //       |
  //       d
  //       |
  //     netoutput2
  auto p_sub_builder = block_mem_ut::GraphBuilder("partitioned_call_sub");

  const auto
      &data2 = p_sub_builder.AddNode("data2", DATA, 1, 1, 1, {1, 1, 224, 112});
  const auto &b = p_sub_builder.AddNode("b", ADD, 1, 1);
  const auto &c = p_sub_builder.AddNode("c", ADD, 1, 1);
  const auto &d = p_sub_builder.AddNode("d", ADD, 1, 1);
  const auto &netoutput2 = p_sub_builder.AddNode("netoutput2", NETOUTPUT, 1, 0);
  AttrUtils::SetInt(data2->GetOpDesc(), "_parent_node_index", 0);
  AttrUtils::SetInt(netoutput2->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);

  p_sub_builder.AddDataEdge(data2, 0, b, 0);
  p_sub_builder.AddDataEdge(b, 0, c, 0);
  p_sub_builder.AddDataEdge(c, 0, d, 0);
  p_sub_builder.AddDataEdge(d, 0, netoutput2, 0);

  const auto &sub_graph = p_sub_builder.GetGraph();
  sub_graph->SetParentNode(partitioned_call);
  sub_graph->SetParentGraph(root_graph);
  partitioned_call->GetOpDesc()->AddSubgraphName("partitioned_call");
  partitioned_call->GetOpDesc()->SetSubgraphInstanceName(0, "partitioned_call_sub");
  AttrUtils::SetStr(partitioned_call->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");

  for (const auto &cur_node : sub_graph->GetDirectNode()) {
    (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 0);
  }

  root_graph->AddSubgraph(sub_graph->GetName(), sub_graph);
  root_graph->TopologicalSorting();
  return root_graph;
}

/*
 *      root graph
 *         data1(0)
 *          |
 *          a(1)
 *          |            ffts+ sub graph
 *   partitioned_call(2)  +------------+
 *          |             |  data2(3)  |
 *          e(8)          |    |       |
 *          |             |    b(4)    |
 *          f(9)          |    |       |
 *          |             |    c(5)    |
 *          g(10)         |    |       |
 *          |             |    d(6)    |
 *        netoutput(11)   |    |       |
 *                        |  Netoutput |
 *                        |    (7)     |
 *                        +------------+
 *
 */
ComputeGraphPtr BuildFftsGraphForReuseDataNetoutput() {
  auto root_builder = block_mem_ut::GraphBuilder("root_graph");
  const auto &data = root_builder.AddNode("data1", DATA, 0, 1);
  AttrUtils::SetInt(data->GetOpDesc(), ATTR_NAME_INDEX, 0);

  const auto &a = root_builder.AddNode("a", ADD, 1, 1);
  const auto &partitioned_call = root_builder.AddNode("partitioned_call", PARTITIONEDCALL, 1, 1);
  const auto &e = root_builder.AddNode("e", ADD, 1, 1);
  const auto &f = root_builder.AddNode("f", ADD, 1, 1);
  const auto &g = root_builder.AddNode("g", ADD, 1, 1);
  const auto &netoutput = root_builder.AddNode("netoutput1", NETOUTPUT, 1, 0);

  root_builder.AddDataEdge(data, 0, a, 0);
  root_builder.AddDataEdge(a, 0, partitioned_call, 0);
  root_builder.AddDataEdge(partitioned_call, 0, e, 0);
  root_builder.AddDataEdge(e, 0, f, 0);
  root_builder.AddDataEdge(f, 0, g, 0);
  root_builder.AddDataEdge(g, 0, netoutput, 0);
  const auto &root_graph = root_builder.GetGraph();
  for (const auto &cur_node : root_graph->GetDirectNode()) {
    cur_node->GetOpDesc()->SetStreamId(0);
  }

  // 1.build partitioncall sub graph
  //      data2
  //       |
  //       b
  //       |
  //       c
  //       |
  //       d
  //       |
  //     netoutput2
  auto p_sub_builder = block_mem_ut::GraphBuilder("partitioned_call_sub");

  const auto
      &data2 = p_sub_builder.AddNode("data2", DATA, 1, 1);
  const auto &b = p_sub_builder.AddNode("b", ADD, 1, 1);
  const auto &c = p_sub_builder.AddNode("c", ADD, 1, 1);
  const auto &d = p_sub_builder.AddNode("d", ADD, 1, 1);
  const auto &netoutput2 = p_sub_builder.AddNode("netoutput2", NETOUTPUT, 1, 0);
  AttrUtils::SetInt(data2->GetOpDesc(), "_parent_node_index", 0);
  AttrUtils::SetInt(netoutput2->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);

  p_sub_builder.AddDataEdge(data2, 0, b, 0);
  p_sub_builder.AddDataEdge(b, 0, c, 0);
  p_sub_builder.AddDataEdge(c, 0, d, 0);
  p_sub_builder.AddDataEdge(d, 0, netoutput2, 0);

  const auto &sub_graph = p_sub_builder.GetGraph();
  sub_graph->SetParentNode(partitioned_call);
  sub_graph->SetParentGraph(root_graph);
  partitioned_call->GetOpDesc()->AddSubgraphName("partitioned_call");
  partitioned_call->GetOpDesc()->SetSubgraphInstanceName(0, "partitioned_call_sub");
  AttrUtils::SetStr(partitioned_call->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");

  for (const auto &cur_node : sub_graph->GetDirectNode()) {
    (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 0);
  }

  root_graph->AddSubgraph(sub_graph->GetName(), sub_graph);
  root_graph->TopologicalSorting();
  return root_graph;
}

/*
 *                     root graph
 *                       data1(0)
 *                        |
 *                        a(1)
 *                        |
 *                 partitioned_call1(2)
 *                   /               \
 *   partitioned_call2(8)  partitioned_call3(14)
 *                   \               /
 *                   k(20)         l(21)
 *                   \             /
 *                     netoutput(22)
 *
 *
 *                   +------------+
 *                   |  data2(3)  |
 *                   |    |       |
 *                   |    b(4)    |
 *                   |    |       |
 *                   |    c(5)    |
 *                   |    |       |
 *                   |    d(6)    |
 *                   |    |       |
 *                   |Netoutput(7)|
 *                   +------------+
 *                         |
 *                         +----------------------+
 *                         |                      |
 *                   +-------------+         +-------------+
 *                   |  data3(9)   |         |  data4(15)  |
 *                   |    |        |         |    |        |
 *                   |    e(10)    |         |    h(16)    |
 *                   |    |        |         |    |        |
 *                   |    f(11)    |         |    i(17)    |
 *                   |    |        |         |    |        |
 *                   |    g(12)    |         |    j(18)    |
 *                   |    |        |         |    |        |
 *                   |Netoutput(13)|         |Netoutput(19)|
 *                   +-------------+         +-------------+
 *  检查b和i是d的子block
 */
ComputeGraphPtr BuildFftsGraphForFftsNetoutputConnectToMultiFftsData() {
  auto root_builder = block_mem_ut::GraphBuilder("root_graph");
  const auto &data = root_builder.AddNode("data1", DATA, 0, 1);
  AttrUtils::SetInt(data->GetOpDesc(), ATTR_NAME_INDEX, 0);

  const auto &a = root_builder.AddNode("a", ADD, 1, 1);
  const auto &partitioned_call1 = root_builder.AddNode("partitioned_call1", PARTITIONEDCALL, 1, 1);
  const auto &partitioned_call2 = root_builder.AddNode("partitioned_call2", PARTITIONEDCALL, 1, 1);
  const auto &partitioned_call3 = root_builder.AddNode("partitioned_call3", PARTITIONEDCALL, 1, 1);
  const auto &k = root_builder.AddNode("k", ADD, 1, 1);
  const auto &l = root_builder.AddNode("l", ADD, 1, 1);
  const auto &netoutput = root_builder.AddNode("netoutput1", NETOUTPUT, 2, 0);

  root_builder.AddDataEdge(data, 0, a, 0);
  root_builder.AddDataEdge(a, 0, partitioned_call1, 0);
  root_builder.AddDataEdge(partitioned_call1, 0, partitioned_call2, 0);
  root_builder.AddDataEdge(partitioned_call1, 0, partitioned_call3, 0);

  root_builder.AddDataEdge(partitioned_call2, 0, k, 0);
  root_builder.AddDataEdge(partitioned_call3, 0, l, 0);
  root_builder.AddDataEdge(k, 0, netoutput, 0);
  root_builder.AddDataEdge(l, 0, netoutput, 1);
  const auto &root_graph = root_builder.GetGraph();
  for (const auto &cur_node : root_graph->GetDirectNode()) {
    cur_node->GetOpDesc()->SetStreamId(0);
  }

  // 1.build partitioncall sub graph
  //      data2
  //       |
  //       b
  //       |
  //       c
  //       |
  //       d
  //       |
  //     netoutput2
  auto p_sub_builder = block_mem_ut::GraphBuilder("partitioned_call_sub1");

  const auto
      &data2 = p_sub_builder.AddNode("data2", DATA, 1, 1);
  const auto &b = p_sub_builder.AddNode("b", ADD, 1, 1, 1, {1, 1, 224, 112});
  const auto &c = p_sub_builder.AddNode("c", ADD, 1, 1);
  const auto &d = p_sub_builder.AddNode("d", ADD, 1, 1);
  const auto &netoutput2 = p_sub_builder.AddNode("netoutput2", NETOUTPUT, 1, 0);
  AttrUtils::SetInt(data2->GetOpDesc(), "_parent_node_index", 0);
  AttrUtils::SetInt(netoutput2->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);

  p_sub_builder.AddDataEdge(data2, 0, b, 0);
  p_sub_builder.AddDataEdge(b, 0, c, 0);
  p_sub_builder.AddDataEdge(c, 0, d, 0);
  p_sub_builder.AddDataEdge(d, 0, netoutput2, 0);

  const auto &sub_graph = p_sub_builder.GetGraph();
  sub_graph->SetParentNode(partitioned_call1);
  sub_graph->SetParentGraph(root_graph);
  partitioned_call1->GetOpDesc()->AddSubgraphName("partitioned_call1");
  partitioned_call1->GetOpDesc()->SetSubgraphInstanceName(0, "partitioned_call_sub1");
  AttrUtils::SetStr(partitioned_call1->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");

  for (const auto &cur_node : sub_graph->GetDirectNode()) {
    (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 0);
  }

  // 2.build partitioncall sub graph
  //      data3
  //       |
  //       e
  //       |
  //       f
  //       |
  //       g
  //       |
  //     netoutput3
  auto p_sub_builder2 = block_mem_ut::GraphBuilder("partitioned_call_sub2");

  const auto
      &data3 = p_sub_builder2.AddNode("data3", DATA, 1, 1);
  const auto &e = p_sub_builder2.AddNode("e", ADD, 1, 1);
  const auto &f = p_sub_builder2.AddNode("f", ADD, 1, 1);
  const auto &g = p_sub_builder2.AddNode("g", ADD, 1, 1);
  const auto &netoutput3 = p_sub_builder2.AddNode("netoutput3", NETOUTPUT, 1, 0);
  AttrUtils::SetInt(data3->GetOpDesc(), "_parent_node_index", 0);
  AttrUtils::SetInt(netoutput3->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);

  p_sub_builder2.AddDataEdge(data3, 0, e, 0);
  p_sub_builder2.AddDataEdge(e, 0, f, 0);
  p_sub_builder2.AddDataEdge(f, 0, g, 0);
  p_sub_builder2.AddDataEdge(g, 0, netoutput3, 0);

  const auto &sub_graph2 = p_sub_builder2.GetGraph();
  sub_graph2->SetParentNode(partitioned_call2);
  sub_graph2->SetParentGraph(root_graph);
  partitioned_call2->GetOpDesc()->AddSubgraphName("partitioned_call2");
  partitioned_call2->GetOpDesc()->SetSubgraphInstanceName(0, "partitioned_call_sub2");
  AttrUtils::SetStr(partitioned_call2->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");

  for (const auto &cur_node : sub_graph2->GetDirectNode()) {
    (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 1);
  }

  // 3.build partitioncall sub graph
  //      data4
  //       |
  //       h
  //       |
  //       i
  //       |
  //       j
  //       |
  //     netoutput4
  auto p_sub_builder3 = block_mem_ut::GraphBuilder("partitioned_call_sub3");

  const auto
      &data4 = p_sub_builder3.AddNode("data4", DATA, 1, 1);
  const auto &h = p_sub_builder3.AddNode("h", ADD, 1, 1);
  const auto &i = p_sub_builder3.AddNode("i", ADD, 1, 1, 1, {1, 1, 224, 112});
  const auto &j = p_sub_builder3.AddNode("j", ADD, 1, 1);
  const auto &netoutput4 = p_sub_builder3.AddNode("netoutput4", NETOUTPUT, 1, 0);
  AttrUtils::SetInt(data4->GetOpDesc(), "_parent_node_index", 0);
  AttrUtils::SetInt(netoutput4->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);

  p_sub_builder3.AddDataEdge(data4, 0, h, 0);
  p_sub_builder3.AddDataEdge(h, 0, i, 0);
  p_sub_builder3.AddDataEdge(i, 0, j, 0);
  p_sub_builder3.AddDataEdge(j, 0, netoutput4, 0);

  const auto &sub_graph3 = p_sub_builder3.GetGraph();
  sub_graph3->SetParentNode(partitioned_call3);
  sub_graph3->SetParentGraph(root_graph);
  partitioned_call3->GetOpDesc()->AddSubgraphName("partitioned_call3");
  partitioned_call3->GetOpDesc()->SetSubgraphInstanceName(0, "partitioned_call_sub3");
  AttrUtils::SetStr(partitioned_call3->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");

  for (const auto &cur_node : sub_graph3->GetDirectNode()) {
    (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 2);
  }

  root_graph->AddSubgraph(sub_graph->GetName(), sub_graph);
  root_graph->AddSubgraph(sub_graph2->GetName(), sub_graph2);

  root_graph->AddSubgraph(sub_graph3->GetName(), sub_graph3);
  const auto old_global_option = GetThreadLocalContext().GetAllGlobalOptions();
  std::map<std::string, std::string> tmp_option;
  tmp_option.insert({"ge.topoSortingMode", "0"}); // BFS
  GetThreadLocalContext().SetGlobalOption(tmp_option);

  root_graph->TopologicalSorting();
  GetThreadLocalContext().SetGlobalOption(old_global_option);
  return root_graph;
}

/*
 *      root graph
 *         data1(0)
 *          |
 *          a(1)
 *          |            ffts+ sub graph
 *   partitioned_call(2)  +------------+
 *          |             |  data2(3)  |
 *          e(7)          |    |       |
 *          |             |    b(4)    |
 *        netoutput(8)    |    |       |
 *                        |    c(5)    |
 *                        |    |       |
 *                        |Netoutput(6)|
 *                        +------------+
 */
ComputeGraphPtr BuildFftsGraphForFftsNetoutputReuseFftsData() {
  auto root_builder = block_mem_ut::GraphBuilder("root_graph");
  const auto &data = root_builder.AddNode("data1", DATA, 0, 1);
  AttrUtils::SetInt(data->GetOpDesc(), ATTR_NAME_INDEX, 0);

  const auto &a = root_builder.AddNode("a", ADD, 1, 1);
  const auto &partitioned_call = root_builder.AddNode("partitioned_call", PARTITIONEDCALL, 1, 1);
  const auto &e = root_builder.AddNode("e", ADD, 1, 1);
  const auto &netoutput = root_builder.AddNode("netoutput1", NETOUTPUT, 1, 0);

  root_builder.AddDataEdge(data, 0, a, 0);
  root_builder.AddDataEdge(a, 0, partitioned_call, 0);
  root_builder.AddDataEdge(partitioned_call, 0, e, 0);
  root_builder.AddDataEdge(e, 0, netoutput, 0);
  const auto &root_graph = root_builder.GetGraph();
  for (const auto &cur_node : root_graph->GetDirectNode()) {
    cur_node->GetOpDesc()->SetStreamId(0);
  }

  // 1.build partitioncall sub graph
  //      data2
  //       |
  //       b
  //       |
  //       c
  //       |
  //     netoutput2
  auto p_sub_builder = block_mem_ut::GraphBuilder("partitioned_call_sub");

  const auto
      &data2 = p_sub_builder.AddNode("data2", DATA, 1, 1);
  const auto &b = p_sub_builder.AddNode("b", ADD, 1, 1);
  const auto &c = p_sub_builder.AddNode("c", ADD, 1, 1);
  const auto &netoutput2 = p_sub_builder.AddNode("netoutput2", NETOUTPUT, 1, 0);
  AttrUtils::SetInt(data2->GetOpDesc(), "_parent_node_index", 0);
  AttrUtils::SetInt(netoutput2->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);

  p_sub_builder.AddDataEdge(data2, 0, b, 0);
  p_sub_builder.AddDataEdge(b, 0, c, 0);
  p_sub_builder.AddDataEdge(c, 0, netoutput2, 0);

  const auto &sub_graph = p_sub_builder.GetGraph();
  sub_graph->SetParentNode(partitioned_call);
  sub_graph->SetParentGraph(root_graph);
  partitioned_call->GetOpDesc()->AddSubgraphName("partitioned_call");
  partitioned_call->GetOpDesc()->SetSubgraphInstanceName(0, "partitioned_call_sub");
  AttrUtils::SetStr(partitioned_call->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");

  for (const auto &cur_node : sub_graph->GetDirectNode()) {
    (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 0);
  }

  root_graph->AddSubgraph(sub_graph->GetName(), sub_graph);
  root_graph->TopologicalSorting();
  return root_graph;
}

/*
 *      root graph
 *         data1(0)
 *          |
 *          |
 *          |            ffts+ sub graph
 *   partitioned_call1(1) +------------+
 *          |             |  data2(2)  |
 *          |             |    |       |
 *          |             |    b(3)    |
 *   partitioned_call2(5) |    |       |
 *          |             |Netoutput(4)|
 *          g(10)         +------------+
 *          |
 *      Netoutput(11)     ffts+ sub graph
 *                         +------------+
 *                         |  data3(6)  |
 *                         |    |       |
 *                         |    f(7)    |
 *                         |    |       |
 *                         |    h(8)    |
 *                         |    |       |
 *                         |Netoutput(9)|
 *                         +------------+
 */
ComputeGraphPtr BuildFftsGraphForFftsNetoutputReuseFftsNetoutput() {
  auto root_builder = block_mem_ut::GraphBuilder("root_graph");
  const auto &data = root_builder.AddNode("data1", DATA, 0, 1);
  AttrUtils::SetInt(data->GetOpDesc(), ATTR_NAME_INDEX, 0);

  const auto &partitioned_call1 = root_builder.AddNode("partitioned_call1", PARTITIONEDCALL, 1, 1);
  const auto &partitioned_call2 = root_builder.AddNode("partitioned_call2", PARTITIONEDCALL, 1, 1);
  const auto &g = root_builder.AddNode("g", ADD, 1, 1);
  const auto &netoutput = root_builder.AddNode("netoutput1", NETOUTPUT, 1, 0);

  root_builder.AddDataEdge(data, 0, partitioned_call1, 0);
  root_builder.AddDataEdge(partitioned_call1, 0, partitioned_call2, 0);
  root_builder.AddDataEdge(partitioned_call2, 0, g, 0);
  root_builder.AddDataEdge(g, 0, netoutput, 0);
  const auto &root_graph = root_builder.GetGraph();
  for (const auto &cur_node : root_graph->GetDirectNode()) {
    cur_node->GetOpDesc()->SetStreamId(0);
  }

  ComputeGraphPtr sub_graph1;
  {
    // 1.build partitioncall sub graph
    //      data2
    //       |
    //       b
    //       |
    //       c
    //       |
    //     netoutput2
    auto p_sub_builder = block_mem_ut::GraphBuilder("partitioned_call_sub1");

    const auto
        &data2 = p_sub_builder.AddNode("data2", DATA, 1, 1);
    const auto &b = p_sub_builder.AddNode("b", ADD, 1, 1);
    const auto &netoutput2 = p_sub_builder.AddNode("netoutput2", NETOUTPUT, 1, 0);
    AttrUtils::SetInt(data2->GetOpDesc(), "_parent_node_index", 0);
    AttrUtils::SetInt(netoutput2->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);

    p_sub_builder.AddDataEdge(data2, 0, b, 0);
    p_sub_builder.AddDataEdge(b, 0, netoutput2, 0);

    sub_graph1 = p_sub_builder.GetGraph();
    sub_graph1->SetParentNode(partitioned_call1);
    sub_graph1->SetParentGraph(root_graph);
    partitioned_call1->GetOpDesc()->AddSubgraphName("partitioned_call1");
    partitioned_call1->GetOpDesc()->SetSubgraphInstanceName(0, "partitioned_call_sub1");
    AttrUtils::SetStr(partitioned_call1->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");

    for (const auto &cur_node : sub_graph1->GetDirectNode()) {
      (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 0);
    }
  }

  ComputeGraphPtr sub_graph2;
  {
    // 1.build partitioncall sub graph
    //      data2
    //       |
    //       b
    //       |
    //       c
    //       |
    //     netoutput2
    auto p_sub_builder = block_mem_ut::GraphBuilder("partitioned_call_sub2");

    const auto
        &data2 = p_sub_builder.AddNode("data3", DATA, 1, 1);
    const auto &f = p_sub_builder.AddNode("f", ADD, 1, 1);
    const auto &h = p_sub_builder.AddNode("h", ADD, 1, 1);
    const auto &netoutput3 = p_sub_builder.AddNode("netoutput3", NETOUTPUT, 1, 0);
    AttrUtils::SetInt(data2->GetOpDesc(), "_parent_node_index", 0);
    AttrUtils::SetInt(netoutput3->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);

    p_sub_builder.AddDataEdge(data2, 0, f, 0);
    p_sub_builder.AddDataEdge(f, 0, h, 0);
    p_sub_builder.AddDataEdge(h, 0, netoutput3, 0);

    sub_graph2 = p_sub_builder.GetGraph();
    sub_graph2->SetParentNode(partitioned_call2);
    sub_graph2->SetParentGraph(root_graph);
    partitioned_call2->GetOpDesc()->AddSubgraphName("partitioned_call2");
    partitioned_call2->GetOpDesc()->SetSubgraphInstanceName(0, "partitioned_call_sub2");
    AttrUtils::SetStr(partitioned_call2->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");

    for (const auto &cur_node : sub_graph2->GetDirectNode()) {
      (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 1);
    }
  }
  root_graph->AddSubgraph(sub_graph1->GetName(), sub_graph1);
  root_graph->AddSubgraph(sub_graph2->GetName(), sub_graph2);
  root_graph->TopologicalSorting();
  return root_graph;
}

//     data              +-------------------+
//      |                |       data        |
//  partitioncall---------        |          |
//      |                |        a          |
//   netoutput           |        |          |
//                       |        b          |
//                       |        |          |
//                       |     IteratorV2    |
//                       |        |          |
//                       |        c          |
//                       |        |          |
//                       |        d          |
//                       |        |          |
//                       |     netoutput     |
//                       |                   |
//                       +-------------------+
// IteratorV2 pre_reuse_flag and post_reuse_flag 都是false，表示既不能复用其他节点，也不能被其他节点复用
ComputeGraphPtr BuildFftsGraphWithPreReuseFalseNode() {
  auto root_builder = block_mem_ut::GraphBuilder("root_graph");
  const auto &data = root_builder.AddNode("data", DATA, 0, 1, 1, {1, 1, 448, 448});
  const auto &partitioncall = root_builder.AddNode("partitioncall", PARTITIONEDCALL, 1, 1, 1, {1, 1, 448, 448});
  const auto &netout = root_builder.AddNode("NETOUTPUT", NETOUTPUT, 1, 0, 1, {1, 1, 448, 448});
  root_builder.AddDataEdge(data, 0, partitioncall, 0);
  root_builder.AddDataEdge(partitioncall, 0, netout, 0);
  const auto &root_graph = root_builder.GetGraph();

  // 1.build partitioncall_0 sub graph
  //   a
  //   b
  //   IteratorV2
  //   c
  //   d
  auto p1_sub_builder = block_mem_ut::GraphBuilder("partitioncall_sub");
  const auto &partitioncall_0_data = p1_sub_builder.AddNode("partitioncall_0_data", DATA, 0, 1, 1, {1, 1, 448, 448});
  const auto &partitioncall_0_a = p1_sub_builder.AddNode("partitioncall_0_A", ADD, 1, 1, 1, {1, 1, 448, 448});
  const auto &partitioncall_0_b = p1_sub_builder.AddNode("partitioncall_0_B", ADD, 1, 1, 1, {1, 1, 448, 448});
  const auto &partitioncall_0_iter = p1_sub_builder.AddNode("partitioncall_0_Iter", "FunctionOp", 1, 1, 1, {1, 1, 448, 448});
  const auto &partitioncall_0_c = p1_sub_builder.AddNode("partitioncall_0_C", ADD, 1, 1, 1, {1, 1, 448, 448});
  const auto &partitioncall_0_d = p1_sub_builder.AddNode("partitioncall_0_D", ADD, 1, 1, 1, {1, 1, 448, 448});
  const auto &partitioncall_0_netoutput = p1_sub_builder.AddNode("partitioncall_0_netoutput", NETOUTPUT, 1, 0, 1, {1, 1, 448, 448});
  AttrUtils::SetInt(partitioncall_0_data->GetOpDesc(), "_parent_node_index", 0);
  AttrUtils::SetInt(partitioncall_0_netoutput->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);
  (void)AttrUtils::SetStr(partitioncall_0_iter->GetOpDesc(), ATTR_NAME_FRAMEWORK_ORIGINAL_TYPE, ITERATORV2);

  // workspace memory size
  partitioncall_0_a->GetOpDesc()->SetWorkspaceBytes({2, 6, 10});
  partitioncall_0_b->GetOpDesc()->SetWorkspaceBytes({2, 6, 10});
  partitioncall_0_iter->GetOpDesc()->SetWorkspaceBytes({2, 6, 10});
  partitioncall_0_c->GetOpDesc()->SetWorkspaceBytes({2, 6, 10});
  partitioncall_0_d->GetOpDesc()->SetWorkspaceBytes({2, 6, 10});
  p1_sub_builder.AddDataEdge(partitioncall_0_data, 0, partitioncall_0_a, 0);
  p1_sub_builder.AddDataEdge(partitioncall_0_a, 0, partitioncall_0_b, 0);
  p1_sub_builder.AddDataEdge(partitioncall_0_b, 0, partitioncall_0_iter, 0);
  p1_sub_builder.AddDataEdge(partitioncall_0_iter, 0, partitioncall_0_c, 0);
  p1_sub_builder.AddDataEdge(partitioncall_0_c, 0, partitioncall_0_d, 0);
  p1_sub_builder.AddDataEdge(partitioncall_0_d, 0, partitioncall_0_netoutput, 0);
  const auto &sub_graph1 = p1_sub_builder.GetGraph();
  sub_graph1->SetParentNode(partitioncall);
  sub_graph1->SetParentGraph(root_graph);
  partitioncall->GetOpDesc()->AddSubgraphName("partitioncall_0");
  partitioncall->GetOpDesc()->SetSubgraphInstanceName(0, "partitioncall_sub");
  for (const auto &cur_node : sub_graph1->GetDirectNode()) {
    (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 1);
  }
  root_graph->AddSubgraph(sub_graph1->GetName(), sub_graph1);
  root_graph->TopologicalSorting();

  return root_graph;
}

//     data
//      |
//     add
//      |                +-------------------------------+
//  partitioncall0-------| data-d-phonyconcat-netoutput  |
//      |                +-------------------------------+
//      |
//  partitioncall1-------+------------------------+
//      |                | data-a-b-c-d-netoutput |
//    netoutput          +------------------------+
//
ComputeGraphPtr BuildGraphWithTwoFftsSubGraphsWithPhonyConcat() {
  auto root_builder = block_mem_ut::GraphBuilder("root_graph");
  const auto &data = root_builder.AddNode("data", DATA, 0, 1, 1, {1, 1, 44, 448});
  const auto &add = root_builder.AddNode("add", ADD, 1, 1, 1, {1, 1, 44, 448});
  const auto &partitioncall0 = root_builder.AddNode("partitioncall0", PARTITIONEDCALL, 1, 1, 1, {1, 1, 448, 448});
  const auto &partitioncall1 = root_builder.AddNode("partitioncall1", PARTITIONEDCALL, 1, 1, 1, {1, 1, 44, 448});
  const auto &netout = root_builder.AddNode("NETOUTPUT", NETOUTPUT, 1, 0, 1, {1, 1, 44, 448});

  root_builder.AddDataEdge(data, 0, add, 0);
  root_builder.AddDataEdge(add, 0, partitioncall0, 0);
  root_builder.AddDataEdge(partitioncall0, 0, partitioncall1, 0);
  root_builder.AddDataEdge(partitioncall1, 0, netout, 0);

  const auto &root_graph = root_builder.GetGraph();

  // 1.build partitioncall_0 sub graph
  //   a
  //   b
  //   c
  //   d
  auto p0_sub_builder = block_mem_ut::GraphBuilder("partitioncall0_sub");
  const auto &partitioncall_0_data = p0_sub_builder.AddNode("partitioncall_0_data", DATA, 1, 1, 1, {1, 1, 48, 448});
  const auto &partitioncall_0_d = p0_sub_builder.AddNode("partitioncall_0_D", ADD, 1, 1, 1, {1, 1, 448, 448});
  const auto &partitioncall_0_pc = p0_sub_builder.AddNode("partitioncall_0_pc", "PhonyConcat", 1, 1, 1, {1, 1, 448, 448});
  const auto &partitioncall_0_netoutput = p0_sub_builder.AddNode("partitioncall_0_netoutput", NETOUTPUT, 1, 0, 1, {1, 1, 448, 448});
  AttrUtils::SetInt(partitioncall_0_data->GetOpDesc(), "_parent_node_index", 0);
  AttrUtils::SetInt(partitioncall_0_netoutput->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);

  // workspace memory size
  p0_sub_builder.AddDataEdge(partitioncall_0_data, 0, partitioncall_0_d, 0);
  p0_sub_builder.AddDataEdge(partitioncall_0_d, 0, partitioncall_0_pc, 0);
  p0_sub_builder.AddDataEdge(partitioncall_0_pc, 0, partitioncall_0_netoutput, 0);
  (void)AttrUtils::SetBool(partitioncall_0_pc->GetOpDesc(), ATTR_NAME_NOPADDING_CONTINUOUS_INPUT, true);
  (void)AttrUtils::SetBool(partitioncall_0_pc->GetOpDesc(), ATTR_NAME_OUTPUT_REUSE_INPUT, true);

  const auto &sub_graph0 = p0_sub_builder.GetGraph();
  sub_graph0->SetParentNode(partitioncall0);
  sub_graph0->SetParentGraph(root_graph);
  partitioncall0->GetOpDesc()->AddSubgraphName("partitioncall_0");
  partitioncall0->GetOpDesc()->SetSubgraphInstanceName(0, "partitioncall0_sub");
  for (const auto &cur_node : sub_graph0->GetDirectNode()) {
    (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 1);
  }
  AttrUtils::SetStr(partitioncall0->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");
  // FE 会将ffts+子图的父节点也设置scope id，GE获取scope id时先临时规避
  (void)ge::AttrUtils::SetInt(partitioncall0->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 1);
  root_graph->AddSubgraph(sub_graph0->GetName(), sub_graph0);

  // 1.build partitioncall_1 sub graph
  //   a
  //   b
  //   c
  //   d
  auto p1_sub_builder = block_mem_ut::GraphBuilder("partitioncall1_sub");
  const auto &partitioncall_1_data = p1_sub_builder.AddNode("partitioncall_1_data", DATA, 1, 1, 1, {1, 1, 448, 448});
  const auto &partitioncall_1_a = p1_sub_builder.AddNode("partitioncall_1_A", ADD, 1, 1, 1, {1, 1, 48, 448});
  const auto &partitioncall_1_b = p1_sub_builder.AddNode("partitioncall_1_B", ADD, 1, 1, 1, {1, 1, 48, 448});
  const auto &partitioncall_1_c = p1_sub_builder.AddNode("partitioncall_1_C", ADD, 1, 1, 1, {1, 1, 48, 448});
  const auto &partitioncall_1_d = p1_sub_builder.AddNode("partitioncall_1_D", ADD, 1, 1, 1, {1, 1, 448, 448});
  const auto &partitioncall_1_netoutput = p1_sub_builder.AddNode("partitioncall_1_netoutput", NETOUTPUT, 1, 0, 1, {1, 1, 448, 448});
  AttrUtils::SetInt(partitioncall_1_data->GetOpDesc(), "_parent_node_index", 0);
  AttrUtils::SetInt(partitioncall_1_netoutput->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);

  p1_sub_builder.AddDataEdge(partitioncall_1_data, 0, partitioncall_1_a, 0);
  p1_sub_builder.AddDataEdge(partitioncall_1_a, 0, partitioncall_1_b, 0);
  p1_sub_builder.AddDataEdge(partitioncall_1_b, 0, partitioncall_1_c, 0);
  p1_sub_builder.AddDataEdge(partitioncall_1_c, 0, partitioncall_1_d, 0);
  p1_sub_builder.AddDataEdge(partitioncall_1_d, 0, partitioncall_1_netoutput, 0);

  const auto &sub_graph1 = p1_sub_builder.GetGraph();
  sub_graph1->SetParentNode(partitioncall1);
  sub_graph1->SetParentGraph(root_graph);
  partitioncall1->GetOpDesc()->AddSubgraphName("partitioncall_1");
  partitioncall1->GetOpDesc()->SetSubgraphInstanceName(0, "partitioncall1_sub");
  for (const auto &cur_node : sub_graph1->GetDirectNode()) {
    (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 1);
  }
  AttrUtils::SetStr(partitioncall1->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");
  // FE 会将ffts+子图的父节点也设置scope id，GE获取scope id时先临时规避
  (void)ge::AttrUtils::SetInt(partitioncall1->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 1);
  root_graph->AddSubgraph(sub_graph1->GetName(), sub_graph1);

  root_graph->TopologicalSorting();

  return root_graph;
}

//     data
//      |
//     add
//      |                +-------------------+
//  partitioncall0-------| data-d-netoutput  |
//      |                +-------------------+
//      |
//  partitioncall1-------+------------------------+
//      |                | data-a-b-c-d-netoutput |
//    netoutput          +------------------------+
//
ComputeGraphPtr BuildGraphWithTwoFftsSubGraphs() {
  auto root_builder = block_mem_ut::GraphBuilder("root_graph");
  const auto &data = root_builder.AddNode("data", DATA, 0, 1, 1, {1, 1, 44, 448});
  const auto &add = root_builder.AddNode("add", ADD, 1, 1, 1, {1, 1, 44, 448});
  const auto &partitioncall0 = root_builder.AddNode("partitioncall0", PARTITIONEDCALL, 1, 1, 1, {1, 1, 448, 448});
  const auto &partitioncall1 = root_builder.AddNode("partitioncall1", PARTITIONEDCALL, 1, 1, 1, {1, 1, 44, 448});
  const auto &netout = root_builder.AddNode("NETOUTPUT", NETOUTPUT, 1, 0, 1, {1, 1, 44, 448});

  root_builder.AddDataEdge(data, 0, add, 0);
  root_builder.AddDataEdge(add, 0, partitioncall0, 0);
  root_builder.AddDataEdge(partitioncall0, 0, partitioncall1, 0);
  root_builder.AddDataEdge(partitioncall1, 0, netout, 0);

  const auto &root_graph = root_builder.GetGraph();

  // 1.build partitioncall_0 sub graph
  //   a
  //   b
  //   c
  //   d
  auto p0_sub_builder = block_mem_ut::GraphBuilder("partitioncall0_sub");
  const auto &partitioncall_0_data = p0_sub_builder.AddNode("partitioncall_0_data", DATA, 1, 1, 1, {1, 1, 48, 448});
  const auto &partitioncall_0_d = p0_sub_builder.AddNode("partitioncall_0_D", ADD, 1, 1, 1, {1, 1, 448, 448});
  const auto &partitioncall_0_netoutput = p0_sub_builder.AddNode("partitioncall_0_netoutput", NETOUTPUT, 1, 0, 1, {1, 1, 448, 448});
  AttrUtils::SetInt(partitioncall_0_data->GetOpDesc(), "_parent_node_index", 0);
  AttrUtils::SetInt(partitioncall_0_netoutput->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);

  // workspace memory size
  p0_sub_builder.AddDataEdge(partitioncall_0_data, 0, partitioncall_0_d, 0);
  p0_sub_builder.AddDataEdge(partitioncall_0_d, 0, partitioncall_0_netoutput, 0);
  const auto &sub_graph0 = p0_sub_builder.GetGraph();
  sub_graph0->SetParentNode(partitioncall0);
  sub_graph0->SetParentGraph(root_graph);
  partitioncall0->GetOpDesc()->AddSubgraphName("partitioncall_0");
  partitioncall0->GetOpDesc()->SetSubgraphInstanceName(0, "partitioncall0_sub");
  for (const auto &cur_node : sub_graph0->GetDirectNode()) {
    (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 1);
  }
  AttrUtils::SetStr(partitioncall0->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");
  // FE 会将ffts+子图的父节点也设置scope id，GE获取scope id时先临时规避
  (void)ge::AttrUtils::SetInt(partitioncall0->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 1);
  root_graph->AddSubgraph(sub_graph0->GetName(), sub_graph0);

  // 1.build partitioncall_1 sub graph
  //   a
  //   b
  //   c
  //   d
  auto p1_sub_builder = block_mem_ut::GraphBuilder("partitioncall1_sub");
  const auto &partitioncall_1_data = p1_sub_builder.AddNode("partitioncall_1_data", DATA, 1, 1, 1, {1, 1, 448, 448});
  const auto &partitioncall_1_a = p1_sub_builder.AddNode("partitioncall_1_A", ADD, 1, 1, 1, {1, 1, 48, 448});
  const auto &partitioncall_1_b = p1_sub_builder.AddNode("partitioncall_1_B", ADD, 1, 1, 1, {1, 1, 48, 448});
  const auto &partitioncall_1_c = p1_sub_builder.AddNode("partitioncall_1_C", ADD, 1, 1, 1, {1, 1, 48, 448});
  const auto &partitioncall_1_d = p1_sub_builder.AddNode("partitioncall_1_D", ADD, 1, 1, 1, {1, 1, 448, 448});
  const auto &partitioncall_1_netoutput = p1_sub_builder.AddNode("partitioncall_1_netoutput", NETOUTPUT, 1, 0, 1, {1, 1, 448, 448});
  AttrUtils::SetInt(partitioncall_1_data->GetOpDesc(), "_parent_node_index", 0);
  AttrUtils::SetInt(partitioncall_1_netoutput->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);

  p1_sub_builder.AddDataEdge(partitioncall_1_data, 0, partitioncall_1_a, 0);
  p1_sub_builder.AddDataEdge(partitioncall_1_a, 0, partitioncall_1_b, 0);
  p1_sub_builder.AddDataEdge(partitioncall_1_b, 0, partitioncall_1_c, 0);
  p1_sub_builder.AddDataEdge(partitioncall_1_c, 0, partitioncall_1_d, 0);
  p1_sub_builder.AddDataEdge(partitioncall_1_d, 0, partitioncall_1_netoutput, 0);

  const auto &sub_graph1 = p1_sub_builder.GetGraph();
  sub_graph1->SetParentNode(partitioncall1);
  sub_graph1->SetParentGraph(root_graph);
  partitioncall1->GetOpDesc()->AddSubgraphName("partitioncall_1");
  partitioncall1->GetOpDesc()->SetSubgraphInstanceName(0, "partitioncall1_sub");
  for (const auto &cur_node : sub_graph1->GetDirectNode()) {
    (void)ge::AttrUtils::SetInt(cur_node->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 1);
  }
  AttrUtils::SetStr(partitioncall1->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");
  // FE 会将ffts+子图的父节点也设置scope id，GE获取scope id时先临时规避
  (void)ge::AttrUtils::SetInt(partitioncall1->GetOpDesc(), ATTR_NAME_THREAD_SCOPE_ID, 1);
  root_graph->AddSubgraph(sub_graph1->GetName(), sub_graph1);

  root_graph->TopologicalSorting();

  return root_graph;
}


//     data
//      |
//      a (stream 0)
//      |                +---------------+
//  partitioncall0-------| data          |
//      |                |  |            |
//      c (stream 0)     |  b (stream 1) |
//      |                |  |            |
//      d (stream 0)     | netoutput1    |
//      |                +---------------+
//   netoutput
//
ComputeGraphPtr BuildSubGraphWithDiffStream() {
  auto root_builder = block_mem_ut::GraphBuilder("root_graph");
  const auto &data = root_builder.AddNode("data", DATA, 0, 1, 1, {1, 1, 44, 448});
  const auto &a = root_builder.AddNode("a", ADD, 1, 1, 1, {1, 1, 44, 448});
  const auto &partitioncall0 = root_builder.AddNode("partitioncall0", PARTITIONEDCALL, 1, 1, 1, {1, 1, 448, 448});
  const auto &c = root_builder.AddNode("c", ADD, 1, 1, 1, {1, 1, 44, 448});
  const auto &d = root_builder.AddNode("d", ADD, 1, 1, 1, {1, 1, 44, 448});
  const auto &netout = root_builder.AddNode("NETOUTPUT", NETOUTPUT, 1, 0, 1, {1, 1, 44, 448});

  root_builder.AddDataEdge(data, 0, a, 0);
  root_builder.AddDataEdge(a, 0, partitioncall0, 0);
  root_builder.AddDataEdge(partitioncall0, 0, c, 0);
  root_builder.AddDataEdge(c, 0, d, 0);
  root_builder.AddDataEdge(d, 0, netout, 0);

  const auto &root_graph = root_builder.GetGraph();
  for (auto node : root_graph->GetDirectNode()) {
    node->GetOpDesc()->SetStreamId(0);
  }
  // 1.build partitioncall_0 sub graph
  //   data
  //   b
  //   netoutput1
  auto p0_sub_builder = block_mem_ut::GraphBuilder("partitioncall0_sub");
  const auto &partitioncall_0_data = p0_sub_builder.AddNode("partitioncall_0_data", DATA, 1, 1, 1, {1, 1, 48, 448});
  const auto &b = p0_sub_builder.AddNode("b", ADD, 1, 1, 1, {1, 1, 448, 448});
  const auto &partitioncall_0_netoutput = p0_sub_builder.AddNode("partitioncall_0_netoutput", NETOUTPUT, 1, 0, 1, {1, 1, 448, 448});
  AttrUtils::SetInt(partitioncall_0_data->GetOpDesc(), "_parent_node_index", 0);
  AttrUtils::SetInt(partitioncall_0_netoutput->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);

  // workspace memory size
  p0_sub_builder.AddDataEdge(partitioncall_0_data, 0, b, 0);
  p0_sub_builder.AddDataEdge(b, 0, partitioncall_0_netoutput, 0);
  const auto &sub_graph0 = p0_sub_builder.GetGraph();
  sub_graph0->SetParentNode(partitioncall0);
  sub_graph0->SetParentGraph(root_graph);
  partitioncall0->GetOpDesc()->AddSubgraphName("partitioncall_0");
  partitioncall0->GetOpDesc()->SetSubgraphInstanceName(0, "partitioncall0_sub");
  for (auto node : sub_graph0->GetDirectNode()) {
    node->GetOpDesc()->SetStreamId(1);
  }
  root_graph->AddSubGraph(sub_graph0);
  root_graph->TopologicalSorting();
  return root_graph;
}

//     data
//      |
//  tensor_list_length DT_VARIANT 数据类型的内存不能被后面的复用
//      |
//     add1
//      |
//     add2
//      |
//     add3
//      |
//    netoutput
//
ComputeGraphPtr BuildGraphWithDtVariant() {
  auto root_builder = block_mem_ut::GraphBuilder("root_graph");
  const auto &data = root_builder.AddNode("data", DATA, 0, 1, 1, {1, 1, 44, 448});
  const auto &tensor_list_length = root_builder.AddNode("tensor_list_length", "TensorListLenght", 1, 1, 1, {1, 1, 44, 448});
  const auto &add1 = root_builder.AddNode("add1", ADD, 1, 1, 1, {1, 1, 44, 448});
  const auto &add2 = root_builder.AddNode("add2", ADD, 1, 1, 1, {1, 1, 44, 448});
  const auto &add3 = root_builder.AddNode("add3", ADD, 1, 1, 1, {1, 1, 44, 448});
  const auto &netout = root_builder.AddNode("NETOUTPUT", NETOUTPUT, 1, 0, 1, {1, 1, 44, 448});
  tensor_list_length->GetOpDescBarePtr()->MutableOutputDesc(0)->SetDataType(DT_VARIANT);

  root_builder.AddDataEdge(data, 0, tensor_list_length, 0);
  root_builder.AddDataEdge(tensor_list_length, 0, add1, 0);
  root_builder.AddDataEdge(add1, 0, add2, 0);
  root_builder.AddDataEdge(add2, 0, add3, 0);
  root_builder.AddDataEdge(add3, 0, netout, 0);
  const auto &root_graph = root_builder.GetGraph();

  root_graph->TopologicalSorting();
  return root_graph;
}
}  // namespace block_mem_ut
} // namespace ge

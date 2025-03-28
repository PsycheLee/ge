/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/checker.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/debug/ge_util.h"
#include "attribute_group/attr_group_symbolic_desc.h"
#include "attribute_group/attr_group_shape_env.h"
#include "exe_graph/lowering/kernel_run_context_builder.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/type_utils.h"
#include "graph/utils/node_utils_ex.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_type_utils.h"
#include "register/shape_inference.h"
#include "graph/ir_definitions_recover.h"
#include "graph/utils/graph_utils.h"
#include "register/op_impl_space_registry.h"

#include "utils/cg_utils.h"

#include "graph/type/tensor_type_impl.h"

#include "graph/type/sym_dtype.h"
#include "flatten_concat_pass.h"

#include <variant>
#include <type_traits>
#include <tuple>

namespace ge {
const string CONCAT = "Concat";
const string CONCATD = "ConcatD";
const string CONCATV2D = "ConcatV2D";
const string CONCATV2 = "ConcatV2";

ge::NodePtr CreateNewConcatV2D(const ComputeGraphPtr &graph, uint32_t inputcnt_per_concat, NodePtr &concat_end_node,
                               int64_t original_concatdim) {
  std::string new_concatnode_name = "Fusion_" + concat_end_node->GetName();
  auto op = ge::OperatorFactory::CreateOperator(new_concatnode_name.c_str(), "ConcatV2D");
  op.BreakConnect();
  op.DynamicInputRegister("x", inputcnt_per_concat);
  op.SetAttr("concat_dim", original_concatdim);
  op.SetAttr("N", inputcnt_per_concat);
  auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  auto new_node = graph->AddNode(op_desc);
  GELOGD("Graph_multisliceConcat_step2_Concatnotall:creat concatv2d inputCnt per Concat is %d; concat name is %s end",
         inputcnt_per_concat, new_concatnode_name);
  return new_node;
}

Status GetConcatNodeConcatDim(const NodePtr &concat_node, int64_t &node_concat_dimvalue) {
  int64_t concat_dim = 0;
  auto op_desc = concat_node->GetOpDesc();
  auto output_desc_ptr = op_desc->GetOutputDescPtr(0);
  if (output_desc_ptr->GetShape().IsUnknownDimNum()) {
    return FAILED;
  }
  auto out_dim_num = static_cast<int64_t>(output_desc_ptr->GetShape().GetDimNum());
  if ((CONCAT == concat_node->GetType()) || (CONCATV2 == concat_node->GetType())) {
    int32_t index = op_desc->GetInputIndexByName("concat_dim");
    auto op = ge::OpDescUtils::CreateOperatorFromNode(concat_node);
    const GeTensor *perm_tensor = ge::OpDescUtils::GetInputConstData(op, index);
    GE_CHECK_NOTNULL(perm_tensor);

    const auto &tensor_desc = perm_tensor->GetTensorDesc();
    GE_ASSERT_TRUE(tensor_desc.GetShape().GetShapeSize() == 1);

    if (tensor_desc.GetDataType() == DT_INT32) {
      const auto *perm_data = reinterpret_cast<const int32_t *>(perm_tensor->GetData().data());
      concat_dim = static_cast<int64_t>(perm_data[0]);
    } else if (tensor_desc.GetDataType() == DT_INT64) {
      const auto *perm_data = reinterpret_cast<const int64_t *>(perm_tensor->GetData().data());
      concat_dim = static_cast<int64_t>(perm_data[0]);
    } else {
      REPORT_CALL_ERROR("E19999", "Remove node:%s(%s)", concat_node->GetName().c_str(), concat_node->GetType().c_str());
      return GRAPH_FAILED;
    }
  } else {
    (void)ge::AttrUtils::GetInt(concat_node->GetOpDesc(), "concat_dim", concat_dim);
  }

  if (concat_dim < 0) {
    concat_dim += (out_dim_num);  // 如果拼接轴是负数，表示是倒数第N个轴，将其转变为正数的轴。
  }
  node_concat_dimvalue = concat_dim;
  return GRAPH_SUCCESS;
}

uint32_t PeerOutNodeFuseParaCal(const NodePtr &concat_node, const NodePtr &peer_out_node, int64_t original_concatdim,
                                uint32_t &concat_node_flag, std::vector<uint32_t> &concat_node_flagvec) {
  int64_t concat_dimvalue = 0;
  uint32_t peerout_node_concatnum = 1;
  if ((CONCATV2 == peer_out_node->GetType()) || (CONCATV2D == peer_out_node->GetType()) ||
      (peer_out_node->GetType() == CONCAT) || (peer_out_node->GetType() == CONCATD)) {
    auto nodeout_anchorsize = peer_out_node->GetOutDataAnchor(0)->GetPeerInDataAnchors().size();
    auto Status = GetConcatNodeConcatDim(concat_node, concat_dimvalue);
    if ((original_concatdim != concat_dimvalue) || (nodeout_anchorsize != 1) || (Status != GRAPH_SUCCESS)) {
      concat_node_flag = static_cast<uint32_t>(0);
      peerout_node_concatnum = static_cast<uint32_t>(1);
    } else {
      concat_node_flag = static_cast<uint32_t>(1);
      (void)ge::AttrUtils::GetInt(peer_out_node->GetOpDesc(), "N", peerout_node_concatnum);
    }
  }
  concat_node_flagvec.push_back(concat_node_flag);
  return static_cast<uint32_t>(peerout_node_concatnum);
}

Status ConcatNodeNeedCombineProcess(const NodePtr &in_ower_node, uint32_t &fusion_newnode_anchorIdx,
                                    std::vector<int32_t> &inputs_map, uint32_t inanchor_index_inputs_map) {
  int32_t input_index_temp;
  uint32_t indata_anchor_size = static_cast<uint32_t>(in_ower_node->GetAllInDataAnchorsSize());

  for (uint32_t index = 0; index < indata_anchor_size; index++) {
    input_index_temp = in_ower_node->GetOpDesc()->GetInputIndexByName("x" + std::to_string(index));
    if (input_index_temp == (-1)) {
      break;
    }
    inputs_map.push_back(static_cast<int32_t>(inanchor_index_inputs_map) + input_index_temp);
    fusion_newnode_anchorIdx++;
  }
  return GRAPH_SUCCESS;
}

Status ConcatNodeRealizeCombine(const ComputeGraphPtr &graph, NodePtr &concat_node, NodePtr &new_concat_node,
                                const std::vector<uint32_t> &concat_node_flagVec,
                                const std::vector<int> &input_indexs) {
  uint32_t flag_index = 0;
  uint32_t fusion_newnode_anchorIdx = 0;
  std::vector<NodePtr> new_nodes_lists;
  std::vector<NodePtr> old_nodes_lists;
  std::vector<int32_t> inputs_map;
  std::vector<int32_t> outputs_map;
  int32_t inanchor_index_inputs_map = concat_node->GetAllInDataAnchorsSize();

  old_nodes_lists.push_back(concat_node);
  new_nodes_lists.push_back(new_concat_node);
  for (auto indata_anchor_index : input_indexs) {
    auto in_ower_node = NodeUtils::GetInDataNodeByIndex(*concat_node, indata_anchor_index);
    GE_ASSERT_NOTNULL(in_ower_node);

    GELOGD("Graph_autoFuse peeroutNodeName is %s end, fusion_newnode_anchorIdx is %d", in_ower_node->GetName().c_str(),
           fusion_newnode_anchorIdx);

    if (concat_node_flagVec[flag_index] == 0) {
      inputs_map.push_back(indata_anchor_index);
      fusion_newnode_anchorIdx++;
    } else {
      GE_ASSERT_SUCCESS(
          ConcatNodeNeedCombineProcess(in_ower_node, fusion_newnode_anchorIdx, inputs_map, inanchor_index_inputs_map));
      old_nodes_lists.push_back(in_ower_node);
      inanchor_index_inputs_map += in_ower_node->GetAllInDataAnchorsSize();
    }
    flag_index++;
  }
  outputs_map.push_back(0);
  GE_CHK_STATUS(GraphUtils::ReplaceNodesDataAnchors(new_nodes_lists, old_nodes_lists, inputs_map, outputs_map));
  GE_CHK_STATUS(GraphUtils::InheritExecutionOrder(new_nodes_lists, old_nodes_lists, graph));

  for (auto node : old_nodes_lists) {
    if (graph->RemoveNode(node) != GRAPH_SUCCESS) {
      REPORT_CALL_ERROR("E19999", "Remove node:%s(%s) from graph:%s failed", new_concat_node->GetName().c_str(),
                        node->GetType().c_str(), graph->GetName().c_str());
      return GRAPH_FAILED;
    }
  }
  return GRAPH_SUCCESS;
}

Status ConcatNodeCombine(const ComputeGraphPtr &graph, NodePtr &concat_node) {
  uint32_t fusion_incount_total = 0;
  uint32_t currfuse_concatCnt = 0;
  NodePtr in_owner_node = NULL;
  NodePtr new_concat_node;
  uint32_t concat_node_Flag = 0;
  uint32_t fuse_flag = 0;
  int64_t original_concatdim = 0;

  int32_t input_index_temp;
  std::vector<int> input_indexs;
  std::vector<uint32_t> concat_node_flag_vec;
  uint32_t indata_anchor_size = concat_node->GetAllInDataAnchorsSize();

  GE_ASSERT_SUCCESS(GetConcatNodeConcatDim(concat_node, original_concatdim));

  for (uint32_t index = 0; index < indata_anchor_size; index++) {
    input_index_temp = concat_node->GetOpDesc()->GetInputIndexByName("x" + std::to_string(index));
    if (input_index_temp == (-1)) {
      break;
    }
    input_indexs.push_back(input_index_temp);
  }

  for (auto indata_anchor_index : input_indexs) {
    concat_node_Flag = 0;
    auto in_data_anchor = concat_node->GetInDataAnchor(indata_anchor_index);
    in_owner_node = in_data_anchor->GetPeerOutAnchor()->GetOwnerNode();
    currfuse_concatCnt =
        PeerOutNodeFuseParaCal(concat_node, in_owner_node, original_concatdim, concat_node_Flag, concat_node_flag_vec);
    fusion_incount_total += currfuse_concatCnt;
    fuse_flag += concat_node_Flag;
  }

  if (static_cast<int>(fuse_flag) == 0) {
    return SUCCESS;
  }

  GELOGD("Graph_multisliceConcat_CountFusionOutAnchor:split_out_name is %s;", concat_node->GetName().c_str());
  new_concat_node = CreateNewConcatV2D(graph, fusion_incount_total, concat_node, original_concatdim);
  auto result = ConcatNodeRealizeCombine(graph, concat_node, new_concat_node, concat_node_flag_vec, input_indexs);
  return result;
}

graphStatus FlattenConcatPass::Run(const ComputeGraphPtr &graph) {
  GE_CHECK_NOTNULL(graph);
  GELOGD("ConcatProBeforeAutoFuse:main func begin");

  for (auto &node : graph->GetDirectNode()) {
    if ((node->GetType() == CONCATV2) || (node->GetType() == CONCATV2D) || (node->GetType() == CONCAT) ||
        (node->GetType() == CONCATD)) {
      GELOGD("Graph_multisliceConcat_step1:node name is %s outdata anchorssize is %d", node->GetName().c_str(),
             node->GetAllInDataAnchorsSize());

      auto ret = ConcatNodeCombine(graph, node);
      if (ret != SUCCESS) {
        return FAILED;
      }
    }
  }
  return SUCCESS;
}
}  // namespace ge
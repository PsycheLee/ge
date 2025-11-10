/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "flatten_split_pass.h"
#include "common/checker.h"
#include "graph/debug/ge_util.h"
#include "graph/debug/ge_op_types.h"
#include "graph/type/tensor_type_impl.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "register/shape_inference.h"
#include "utils/cg_utils.h"
#include "utils/auto_fuse_config.h"
#include "utils/autofuse_utils.h"
#include "lowering/asc_lowerer/loop_common.h"

namespace ge {
ge::NodePtr CreateNewSplitD(const ComputeGraphPtr &graph, uint32_t output_cnt_per_split, NodePtr &split_end_node,
                               int64_t original_split_dim) {
  std::string new_split_node_name = "Fusion_" + split_end_node->GetName();
  auto op = ge::OperatorFactory::CreateOperator(new_split_node_name.c_str(), AF_SPLITD.c_str());
  op.BreakConnect();
  op.DynamicOutputRegister("y", output_cnt_per_split);
  op.SetAttr("split_dim", original_split_dim);
  op.SetAttr("num_split", output_cnt_per_split);
  auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(op);
  auto new_node = graph->AddNode(op_desc);
  GELOGD("create new split node: output count num %u; split node name is %s end",
         output_cnt_per_split, new_split_node_name.c_str());
  return new_node;
}

bool GetSplitNodeSplitDim(const NodePtr &split_node, int64_t &node_split_dim_value) {
  int64_t split_dim = 0;
  auto op_desc = split_node->GetOpDesc();
  auto input_desc_ptr = op_desc->GetInputDescPtr(0);
  if (input_desc_ptr->GetShape().IsUnknownDimNum()) {
    return false;
  }
  auto input_dim_num = static_cast<int64_t>(input_desc_ptr->GetShape().GetDimNum());
  GELOGD("shape of input dim_num of node:%s(%s) is [%ld]", split_node->GetName().c_str(), split_node->GetType().c_str(),
         input_dim_num);
  if ((AF_SPLIT == split_node->GetType()) || (AF_SPLITV == split_node->GetType())) {
    int32_t index = op_desc->GetInputIndexByName("split_dim");
    auto op = ge::OpDescUtils::CreateOperatorFromNode(split_node);
    const GeTensor *perm_tensor = ge::OpDescUtils::GetInputConstData(op, index);
    GE_WARN_ASSERT(perm_tensor != nullptr, "split dim input is not const data");

    const auto &tensor_desc = perm_tensor->GetTensorDesc();
    GE_ASSERT_TRUE((tensor_desc.GetShape().GetShapeSize() == 1) || (tensor_desc.GetShape().IsScalar()));

    if (tensor_desc.GetDataType() == DT_INT32) {
      const auto *perm_data = reinterpret_cast<const int32_t *>(perm_tensor->GetData().data());
      split_dim = static_cast<int64_t>(perm_data[0]);
    } else if (tensor_desc.GetDataType() == DT_INT64) {
      const auto *perm_data = reinterpret_cast<const int64_t *>(perm_tensor->GetData().data());
      split_dim = static_cast<int64_t>(perm_data[0]);
    } else {
      REPORT_CALL_ERROR("E19999", "Remove node:%s(%s)", split_node->GetName().c_str(), split_node->GetType().c_str());
      return false;
    }
  } else {
    (void)ge::AttrUtils::GetInt(split_node->GetOpDesc(), "split_dim", split_dim);
  }

  if (split_dim < 0) {
    split_dim += (input_dim_num);  // 如果拼接轴是负数，表示是倒数第N个轴，将其转变为正数的轴。
  }
  node_split_dim_value = split_dim;
  return true;
}

uint32_t SplitPeerInNodeFuseParaCal(const NodePtr &split_node, const NodePtr &peer_in_node, int64_t original_split_dim,
                                uint32_t &split_node_flag, std::vector<uint32_t> &split_node_flagvec) {
  int64_t split_dimvalue = 0;
  uint32_t peer_in_node_split_num = 1;
  GE_ASSERT_NOTNULL(peer_in_node);
  if (AutofuseUtils::IsSplitType(peer_in_node->GetType())) {
    auto split_dim_can_get_flag = GetSplitNodeSplitDim(peer_in_node, split_dimvalue);
    GELOGD("fuse split node info:original split dim is %d, fuse split dim is %d", original_split_dim,
           split_dimvalue);
    if ((original_split_dim != split_dimvalue) || (split_dim_can_get_flag != true)) {
      split_node_flag = static_cast<uint32_t>(0);
      peer_in_node_split_num = static_cast<uint32_t>(1);
    } else {
      split_node_flag = static_cast<uint32_t>(1);
      (void)ge::AttrUtils::GetInt(peer_in_node->GetOpDesc(), "num_split", peer_in_node_split_num);
    }
    GELOGD("fuse node %s(%s) info: split dim can get flag[%d], final split flag[%d]",
           split_node->GetName().c_str(), split_node->GetType().c_str(),
           split_dim_can_get_flag, split_node_flag);
  }
  split_node_flagvec.push_back(split_node_flag);
  return static_cast<uint32_t>(peer_in_node_split_num);
}

Status SplitNodeNeedCombineProcess(const NodePtr &out_ower_node, uint32_t &fusion_new_node_anchor_idx,
                                    std::vector<int32_t> &outputs_map, uint32_t out_anchor_index_outputs_map,
                                    std::vector<OutDataAnchorPtr> &new_split_out_data_anchors) {
  int32_t output_index_temp;
  uint32_t outdata_anchor_size = static_cast<uint32_t>(out_ower_node->GetAllOutDataAnchorsSize());

  for (uint32_t index = 0; index < outdata_anchor_size; index++) {
    output_index_temp = out_ower_node->GetOpDesc()->GetOutputIndexByName("y" + std::to_string(index));
    if (output_index_temp == (-1)) {
      break;
    }
    outputs_map.push_back(static_cast<int32_t>(out_anchor_index_outputs_map) + output_index_temp);
    new_split_out_data_anchors.push_back(out_ower_node->GetOutDataAnchor(output_index_temp));
    fusion_new_node_anchor_idx++;
  }
  return GRAPH_SUCCESS;
}

void NewSplitNodeUpdateDesc(NodePtr &split_node, NodePtr &new_split_node,
                             std::vector<OutDataAnchorPtr> &new_split_out_data_anchors) {
  uint32_t new_node_output_index = 0;
  for (const auto &out_data_anchor : new_split_out_data_anchors) {
    auto output_anchor_idx = out_data_anchor->GetIdx();
    auto output_desc_y = out_data_anchor->GetOwnerNode()->GetOpDesc()->GetOutputDesc(output_anchor_idx);
    new_split_node->GetOpDesc()->UpdateOutputDesc(new_node_output_index, output_desc_y);
    new_node_output_index++;
  }

  const auto input_desc_x = split_node->GetOpDesc()->GetInputDesc(0);
  new_split_node->GetOpDesc()->UpdateInputDesc(0, input_desc_x);
  return;
}

Status SplitNodeRealizeCombine(const ComputeGraphPtr &graph, NodePtr &split_node, NodePtr &new_split_node,
                                const std::vector<uint32_t> &split_node_flagVec,
                                const std::vector<int> &output_indexes) {
  uint32_t flag_index = 0;
  uint32_t fusion_new_node_anchor_idx = 0;
  std::vector<NodePtr> new_nodes_lists;
  std::vector<NodePtr> old_nodes_lists;
  std::vector<int32_t> inputs_map;
  std::vector<int32_t> outputs_map;
  int32_t out_anchor_index_outputs_map = split_node->GetAllOutDataAnchorsSize();
  std::vector<OutDataAnchorPtr> new_split_out_data_anchors;

  old_nodes_lists.push_back(split_node);
  new_nodes_lists.push_back(new_split_node);
  for (auto out_data_anchor_index : output_indexes) {
    auto out_anchor_owner_node_pair = NodeUtils::GetOutDataNodesWithAnchorByIndex(*split_node, out_data_anchor_index);
    auto out_owner_node = out_anchor_owner_node_pair[0].second;
    GE_ASSERT_NOTNULL(out_owner_node);
    GELOGD("split node output anchor info: peer in node name is %s, fusion new node anchor Idx is %d",
           out_owner_node->GetName().c_str(), fusion_new_node_anchor_idx);

    if (split_node_flagVec[flag_index] == 0) {
      inputs_map.push_back(out_data_anchor_index);
      new_split_out_data_anchors.push_back(split_node->GetOutDataAnchor(out_data_anchor_index));
      fusion_new_node_anchor_idx++;
    } else {
      GE_ASSERT_SUCCESS(SplitNodeNeedCombineProcess(out_owner_node, fusion_new_node_anchor_idx, outputs_map,
                                                     out_anchor_index_outputs_map, new_split_out_data_anchors));
      old_nodes_lists.push_back(out_owner_node);
      out_anchor_index_outputs_map += out_owner_node->GetAllOutDataAnchorsSize();
    }
    flag_index++;
  }
  auto desc = old_nodes_lists[0]->GetOpDesc();
  GE_ASSERT_NOTNULL(desc);
  auto input_data_index= desc->GetInputIndexByName("x");
  GE_ASSERT_TRUE(input_data_index != -1);
  auto input_op_type = old_nodes_lists[0]->GetType();
  inputs_map.push_back(input_data_index);

  GE_CHK_STATUS(GraphUtils::ReplaceNodesDataAnchors(new_nodes_lists, old_nodes_lists, inputs_map, outputs_map));
  GE_CHK_STATUS(GraphUtils::InheritExecutionOrder(new_nodes_lists, old_nodes_lists, graph));

  NewSplitNodeUpdateDesc(split_node, new_split_node, new_split_out_data_anchors);
  for (auto node : old_nodes_lists) {
    if (graph->RemoveNode(node) != GRAPH_SUCCESS) {
      REPORT_CALL_ERROR("E19999", "Remove node:%s(%s) from graph:%s failed", new_split_node->GetName().c_str(),
                        node->GetType().c_str(), graph->GetName().c_str());
      return GRAPH_FAILED;
    }
  }
  return GRAPH_SUCCESS;
}

Status SplitNodeCombine(const ComputeGraphPtr &graph, NodePtr &split_node) {
  uint32_t fusion_out_count_total = 0;
  uint32_t currfuse_split_cnt = 0;
  NodePtr out_owner_node = NULL;
  NodePtr new_split_node;
  uint32_t split_node_flag = 0;
  uint32_t fuse_flag = 0;
  int64_t original_split_dim = 0;
  int32_t output_index_temp;
  std::vector<int> output_indexes;
  std::vector<uint32_t> split_node_flag_vec;
  uint32_t outdata_anchor_size = split_node->GetAllOutDataAnchorsSize();
  std::vector<NodePtr> cycle_nodes_lists;

  if (!GetSplitNodeSplitDim(split_node, original_split_dim)) {
    return GRAPH_SUCCESS;
  }

  for (uint32_t index = 0; index < outdata_anchor_size; index++) {
    output_index_temp = split_node->GetOpDesc()->GetOutputIndexByName("y" + std::to_string(index));
    if (output_index_temp == (-1)) {
      break;
    }
    output_indexes.push_back(output_index_temp);
  }

  for (auto outdata_anchor_index : output_indexes) {
    split_node_flag = 0;
    auto out_data_anchor = split_node->GetOutDataAnchor(outdata_anchor_index);
    for (auto peer_in_data_anchor: out_data_anchor->GetPeerInDataAnchorsPtr()) {
      out_owner_node = peer_in_data_anchor->GetOwnerNode();
      currfuse_split_cnt =
          SplitPeerInNodeFuseParaCal(split_node, out_owner_node, original_split_dim, split_node_flag, split_node_flag_vec);
      GELOGD("out_owner_node: %s(%s), currfuse_split_cnt %d", out_owner_node->GetType().c_str(), out_owner_node->GetName().c_str(), currfuse_split_cnt);
      fusion_out_count_total += currfuse_split_cnt;
      fuse_flag += split_node_flag;
      if (split_node_flag != 0) {
        cycle_nodes_lists.push_back(out_owner_node);
      }
    }
  }

  if (static_cast<int>(fuse_flag) == 0 ||
      FlattenSplitPass::CanFlatten(split_node, original_split_dim, fusion_out_count_total) != ge::GRAPH_SUCCESS) {
    return SUCCESS;
  }
  /** 判断融合节点是否成环**/
  cycle_nodes_lists.push_back(split_node);
  const CycleDetectorSharedPtr cycle_detector = GraphUtils::CreateSharedCycleDetector(graph);
  bool has_cycle_flag = cycle_detector->HasDetectedCycle({cycle_nodes_lists});
  GELOGD("Cycle flag of node %s(%s), Graph %s is : %u;", split_node->GetName().c_str(), split_node->GetType().c_str(),
         graph->GetName().c_str(), has_cycle_flag);
  if (has_cycle_flag == true) {
    return SUCCESS;
  }

  GELOGD("can fuse split node info:split_node_name is %s;", split_node->GetName().c_str());
  new_split_node = CreateNewSplitD(graph, fusion_out_count_total, split_node, original_split_dim);
  auto result = SplitNodeRealizeCombine(graph, split_node, new_split_node, split_node_flag_vec, output_indexes);
  return result;
}

graphStatus FlattenSplitPass::Run(const ComputeGraphPtr &graph) {
  if (!autofuse::AutoFuseConfig::LoweringConfig().experimental_lowering_split) {
    GELOGI("you can enable split by setting AUTOFUSE_FLAGS=\"--autofuse_enable_pass=split\""
      "and unsetting AUTOFUSE_FLAGS=\"--autofuse_disable_pass=split\"");
    return ge::GRAPH_SUCCESS;
  }
  GE_CHECK_NOTNULL(graph);
  GELOGD("SplitProBeforeAutoFuse:main func begin");

  for (auto &node : graph->GetDirectNode()) {
    if (AutofuseUtils::IsSplitType(node->GetType())) {
      GELOGD("split node info: node name is %s, out data anchors size is %d", node->GetName().c_str(),
             node->GetAllOutDataAnchorsSize());
      auto ret = SplitNodeCombine(graph, node);
      if (ret != SUCCESS) {
        return FAILED;
      }
    }
  }
  return SUCCESS;
}

graphStatus FlattenSplitPass::CanFlatten(const NodePtr &node, size_t split_dim, size_t num_outputs) {
  constexpr size_t kMaxFusedOutputNum = 800;
  constexpr size_t kMaxSingleOpOutputNum = 63;
  constexpr size_t kMaxFreeSymbols = 16; // 过多的symbol会导致TilingData大小膨胀，导致编译失败。在有需求削减前，先限制
  GE_CHK_BOOL_RET_SPECIAL_STATUS(num_outputs > kMaxFusedOutputNum,
                                 ge::GRAPH_FAILED,
                                 "number of outputs(%zu) exceeds max output num(%zu), do not flatten split",
                                 num_outputs, kMaxFusedOutputNum);
  Expression split_dim_size;
  for (auto anchor: node->GetAllOutDataAnchors()) {
    std::vector<Expression> output_shape;
    GE_WARN_ASSERT(ge::loop::GetBufferShape(anchor, output_shape) == ge::GRAPH_SUCCESS);
    GE_WARN_ASSERT(split_dim < output_shape.size());
    split_dim_size = output_shape[split_dim] + split_dim_size;
  }
  // 如果FreeSymbols多，但融合完不超过单算子能处理的上限，也可以融，只是后续不Lowering
  GE_WARN_ASSERT((num_outputs <= kMaxSingleOpOutputNum) ||
      (split_dim_size.FreeSymbols().size() <= kMaxFreeSymbols),
                 "flatten split will cause too many free symbols, do not flatten split, input split dim size = %s",
                 split_dim_size.Str().get());
  return ge::GRAPH_SUCCESS;
}
}  // namespace ge
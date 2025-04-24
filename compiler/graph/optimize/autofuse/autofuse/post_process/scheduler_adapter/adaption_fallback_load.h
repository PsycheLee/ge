/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_FALLBACK_LOAD_H
#define AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_FALLBACK_LOAD_H

#include "ge_common/ge_api_types.h"
#include "graph/compute_graph.h"
#include "graph/ascendc_ir/ascendc_ir_core/ascendc_ir.h"
#include "post_process/post_process_util.h"

namespace ge {
namespace asc_adapt {
struct TensorInfo {
  std::vector<int64_t> axis;
  std::vector<ge::Expression> repeats;
  std::vector<ge::Expression> strides;
  std::vector<int64_t> broadcast_info;
  unsigned long current_topo_id;
  DataType store_dtype;
  AscNodeAttr *store_node_attr;
};

inline Status UpdateLoadNodeOutput(const NodePtr &data_node, AscTensorAttr *load_output_attr) {
  const auto data_node_opdesc = data_node->GetOpDesc();
  GE_ASSERT_NOTNULL(data_node_opdesc);
  const auto data_output_tensor_desc = data_node_opdesc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(data_output_tensor_desc);
  auto data_output_attr = data_output_tensor_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(data_output_attr);
  load_output_attr->axis = data_output_attr->axis;
  load_output_attr->repeats = data_output_attr->repeats;
  load_output_attr->strides = data_output_attr->strides;
  return SUCCESS;
}

inline NodePtr CreateBroadcastNode(AscGraph &asc_graph, const NodePtr &load_node,
                                   const std::vector<int64_t> &broadcast_info, const size_t index) {
  OpDescBuilder broadcast_op_desc_builder("Broadcast_" + std::to_string(broadcast_info.size() - 1 - index) + "_" +
                                          load_node->GetName() + "_" +
                                          std::to_string(AutofuseUtils::GenUniqueNumber()),
                                          kBroadcastType);
  broadcast_op_desc_builder.AddInput("x");
  broadcast_op_desc_builder.AddOutput("y");
  auto broadcast_op_desc = broadcast_op_desc_builder.Build();
  GE_ASSERT_NOTNULL(broadcast_op_desc);
  broadcast_op_desc->AppendIrInput("x", ge::kIrInputRequired);
  broadcast_op_desc->AppendIrOutput("y", ge::kIrOutputRequired);
  auto op = std::make_shared<Operator>(OpDescUtils::CreateOperatorFromOpDesc(broadcast_op_desc));
  GE_ASSERT_NOTNULL(op);
  return asc_graph.AddNode(*op);
}

inline Status ConnectBroadcastNode(const NodePtr &load_node, const NodePtr &b_node) {
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::ReplaceNodeDataAnchors(b_node, load_node, {}, {0}));
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(load_node->GetOutDataAnchor(0), b_node->GetInDataAnchor(0)));
  return SUCCESS;
}

inline Status ConnectBroadcastNodeToStore(const NodePtr &store_node, const NodePtr &b_node) {
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::ReplaceNodeDataAnchors(b_node, store_node, {0}, {}));
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(b_node->GetOutDataAnchor(0), store_node->GetInDataAnchor(0)));
  return SUCCESS;
}

inline void UpdateStrides(const ge::Expression repeat_old, std::vector<ge::Expression> &current_broadcast_strides,
                          int64_t axis_index) {
  // 更新高维 stride
  for (int64_t j = axis_index - 1; j >= 0; j--) {
    if (current_broadcast_strides[j] != kSymbolZero) {
      current_broadcast_strides[j] = current_broadcast_strides[j] / repeat_old;
    }
  }
}

inline Status UpdateBroadcastNodeAttrs(const NodePtr &b_node, const std::vector<int64_t> &current_broadcast_axis,
                                       std::vector<ge::Expression> &current_broadcast_repeats,
                                       std::vector<ge::Expression> &current_broadcast_strides, int64_t axis_id) {
  const auto b_opdesc = b_node->GetOpDesc();
  GE_ASSERT_NOTNULL(b_opdesc);
  const auto b_output_tensor_desc = b_opdesc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(b_output_tensor_desc);
  const auto b_o_attr = b_output_tensor_desc->GetOrCreateAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(b_o_attr);
  b_o_attr->axis = current_broadcast_axis;
  b_o_attr->repeats = current_broadcast_repeats;
  b_o_attr->strides = current_broadcast_strides;

  // Find the index in current_broadcast_axis that matches axis_id
  auto axis_it = std::find(current_broadcast_axis.begin(), current_broadcast_axis.end(), axis_id);
  GE_ASSERT_TRUE(axis_it != current_broadcast_axis.end());
  size_t axis_index = std::distance(current_broadcast_axis.begin(), axis_it);

  GE_ASSERT_TRUE(axis_index < current_broadcast_repeats.size());
  GE_ASSERT_TRUE(axis_index < current_broadcast_strides.size());
  const auto repeat_old = current_broadcast_repeats[axis_index];
  GE_ASSERT_TRUE(repeat_old != kSymbolZero);
  current_broadcast_repeats[axis_index] = kSymbolOne;
  current_broadcast_strides[axis_index] = kSymbolZero;

  UpdateStrides(repeat_old, current_broadcast_strides, axis_index);

  GELOGI("add node %s %s out tensor axis:%s repeats:%s stride:%s.", b_node->GetName().c_str(), b_node->GetType().c_str(),
         AutofuseUtils::VectorToStr(b_o_attr->axis).c_str(), AutofuseUtils::VectorToStr(b_o_attr->repeats).c_str(),
         AutofuseUtils::VectorToStr(b_o_attr->strides).c_str());
  return SUCCESS;
}

inline Status UpdateBroadcastNodeSchedInfo(const NodePtr &b_node, const std::vector<int64_t> &axis) {
  const auto b_opdesc = b_node->GetOpDesc();
  GE_ASSERT_NOTNULL(b_opdesc);
  const auto b_node_attr = b_opdesc->GetOrCreateAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(b_node_attr);
  b_node_attr->sched.axis = axis;

  GELOGI("set node %s %s sched axis is %s.", b_node->GetName().c_str(), b_node->GetType().c_str(),
         AutofuseUtils::VectorToStr(b_node_attr->sched.axis).c_str());
  return SUCCESS;
}

inline Status UpdateBroadcastNodeTopoInfo(const NodePtr &b_node, int64_t topo_id) {
  auto b_opdesc = b_node->GetOpDesc();
  GE_ASSERT_NOTNULL(b_opdesc);
  b_opdesc->SetId(topo_id);

  GELOGI("set node %s %s topo_id is %ld.", b_node->GetName().c_str(), b_node->GetType().c_str(), b_opdesc->GetId());
  return SUCCESS;
}

inline Status InsertViewOpBroadcast(AscGraph &asc_graph, const NodePtr &data_node, const NodePtr &load_node,
                                    ViewOpAttrInfo &attr_info) {
  auto &broadcast_info = attr_info.broadcast_info;
  if (broadcast_info.empty()) {
    GELOGI("node %s %s dont't need to add broadcast node in graph %s.", load_node->GetName().c_str(),
           load_node->GetType().c_str(), asc_graph.GetName().c_str());
    return SUCCESS;
  }

  GELOGI("node %s %s need to add broadcast node with axis id %s in graph %s.", load_node->GetName().c_str(),
         load_node->GetType().c_str(), AutofuseUtils::VectorToStr(broadcast_info).c_str(), asc_graph.GetName().c_str());

  const auto load_node_opdesc = load_node->GetOpDesc();
  GE_ASSERT_NOTNULL(load_node_opdesc);
  const auto load_node_attr = load_node_opdesc->GetAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(load_node_attr);

  const auto load_output_tensor_desc = load_node_opdesc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(load_output_tensor_desc);
  auto load_output_attr = load_output_tensor_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(load_output_attr);

  const auto current_broadcast_axis = load_output_attr->axis;
  auto current_broadcast_repeats = load_output_attr->repeats;
  auto current_broadcast_strides = load_output_attr->strides;

  GE_ASSERT_SUCCESS(asc_adapt::UpdateTopoId(asc_graph, load_node, broadcast_info.size()));
  auto current_topo_id = load_node_opdesc->GetId() + broadcast_info.size();
  auto load_dtype = load_output_tensor_desc->GetDataType();

  GE_ASSERT_SUCCESS(UpdateLoadNodeOutput(data_node, load_output_attr));

  for (auto index = 0U; index < broadcast_info.size(); index++) {
    const auto b_node = CreateBroadcastNode(asc_graph, load_node, broadcast_info, index);
    GE_ASSERT_NOTNULL(b_node);
    GE_ASSERT_SUCCESS(ConnectBroadcastNode(load_node, b_node));
    GE_ASSERT_SUCCESS(UpdateBroadcastNodeAttrs(b_node, current_broadcast_axis, current_broadcast_repeats,
                                               current_broadcast_strides, broadcast_info[index]));
    GE_ASSERT_SUCCESS(UpdateBroadcastNodeSchedInfo(b_node, load_node_attr->sched.axis));
    GE_ASSERT_SUCCESS(UpdateBroadcastNodeTopoInfo(b_node, current_topo_id));
    GE_ASSERT_SUCCESS(asc_adapt::FromDtypeToOtherDtype(b_node, DT_FLOAT, load_dtype)); // 默认类型是DT_FLOAT
    current_topo_id--;
  }

  return SUCCESS;
}

inline Status InsertViewOpTranspose(AscGraph &asc_graph, const NodePtr &data_node, const NodePtr &load_node,
                                    ViewOpAttrInfo &attr_info) {
  (void)asc_graph;
  (void)data_node;
  (void)load_node;
  (void)attr_info;  // 预留：后端支持transpose后适配
  return SUCCESS;
}

inline Status InsertViewOpSlice(AscGraph &asc_graph, const NodePtr &data_node, const NodePtr &load_node,
                                ViewOpAttrInfo &attr_info) {
  (void)asc_graph;
  (void)data_node;
  (void)load_node;
  (void)attr_info;  // 预留：后端支持slice后适配
  return SUCCESS;
}

// 根据反推结果进行节点插入是按照info元素反向的顺序进行的，即每一次插入节点都插入在load节点后面，预期靠后的节点先插入
inline Status InsertViewOpNodes(AscGraph &asc_graph, const NodePtr &data_node, const NodePtr &load_node,
                                ViewOpAttrInfo &attr_info) {
  GE_ASSERT_SUCCESS(InsertViewOpSlice(asc_graph, data_node, load_node, attr_info));
  GE_ASSERT_SUCCESS(InsertViewOpTranspose(asc_graph, data_node, load_node, attr_info));
  GE_ASSERT_SUCCESS(InsertViewOpBroadcast(asc_graph, data_node, load_node, attr_info));
  return SUCCESS;
}

inline Status ClearViewOpAttrInfo(ViewOpAttrInfo &attr_info) {
  attr_info.broadcast_info.clear();
  attr_info.transpose_info.clear();
  attr_info.slice_info.two_slice_node_flag = false;
  attr_info.slice_info.offset_backend = Symbol("");
  attr_info.slice_info.pre_load_offsets.clear();
  attr_info.slice_info.pre_load_strides.clear();
  attr_info.slice_info.load_offsets.clear();
  attr_info.slice_info.load_strides.clear();
  attr_info.slice_info.pre_data_strides_save.clear();
  attr_info.slice_info.pre_data_repeat_save.clear();
  attr_info.slice_info.pre_load_strides_save.clear();
  attr_info.slice_info.backend_strides.clear();
  return SUCCESS;
}

inline Status FallbackLoad(AscGraph &asc_graph, [[maybe_unused]] const NodePtr &asc_node) {
  auto autofuse_attr = BackendUtils::GetNodeAutoFuseAttr(asc_node);
  GE_ASSERT_NOTNULL(autofuse_attr);
  GE_ASSERT_SUCCESS(BackendUtils::UpdateSubgraphOutputAttr(AscGraphUtils::GetComputeGraph(asc_graph), asc_node));
  ViewOpAttrInfo attr_info;
  for (const auto &node : asc_graph.GetAllNodes()) {
    if (node->GetType() != kLoadType) {
      continue;
    }
    // Load前面为Scalar时，Scalar的tensor轴信息为空，不做处理
    NodePtr peer_out_node;
    GE_ASSERT_SUCCESS(asc_adapt::GetPeerOutNode(node, peer_out_node, 0));
    if (peer_out_node->GetType() == kScalarType) {
      continue;
    }
    const auto in_anchor = node->GetInDataAnchor(0);
    GE_ASSERT_NOTNULL(in_anchor);
    const auto out_anchor = in_anchor->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(out_anchor);
    const auto data_node = out_anchor->GetOwnerNode();
    GE_ASSERT_NOTNULL(data_node);
    GE_ASSERT_SUCCESS(BackendUtils::BackSteppingViewOp(data_node, node, attr_info));
    GE_ASSERT_SUCCESS(InsertViewOpNodes(asc_graph, data_node, node, attr_info));
    // 非Data后面的load节点需要删除，Scalar场景前面已跳过
    if (data_node->GetType() != kDataType) {
      // 非Data后面的load节点如果不需要补轴，则预期在canfuse融合，不在此处删除
      if (attr_info.broadcast_info.empty()) {
        GELOGW("node %s %s, which doesnt't need to add broadcast and is not after data in graph %s, is abnormal.",
               node->GetName().c_str(), node->GetType().c_str(), asc_graph.GetName().c_str());
      }
      GELOGI("node %s %s is not after data node in graph %s, it need to be removed.", node->GetName().c_str(),
             node->GetType().c_str(), asc_graph.GetName().c_str());
      GE_ASSERT_SUCCESS(DelNode(asc_graph, node));
    }
    GE_ASSERT_SUCCESS(ClearViewOpAttrInfo(attr_info));
  }
  // 给ascGraph的节点按照topo id排序，补轴以及后端依赖排序后的节点顺序
  asc_adapt::TopologicalSorting(AscGraphUtils::GetComputeGraph(asc_graph));
  return SUCCESS;
}

inline Status FallbackLoadToBroadcastAndTranspose(const ComputeGraphPtr &ge_or_fused_asc_backend_graph) {
  GE_ASSERT_SUCCESS(ProcessAscBackendNodes(ge_or_fused_asc_backend_graph, FallbackLoad, "fallback_load"));
  return SUCCESS;
}

inline Status CreateAndUpdateBroadcastNodeInfo(AscGraph &asc_graph, const NodePtr &node,
                                               NodePtr &connect_node, TensorInfo &tensor_info,
                                               const AscNodeAttr *store_node_attr) {
  const std::vector<int64_t> &broadcast_info = tensor_info.broadcast_info;
  GE_ASSERT_TRUE(broadcast_info.size() > 0U);
  for (auto index = broadcast_info.size(); index > 0U; index--) {
    const auto b_node = asc_adapt::CreateBroadcastNode(asc_graph, node, broadcast_info, index - 1U);
    GE_ASSERT_NOTNULL(b_node);
    GE_ASSERT_SUCCESS(asc_adapt::ConnectBroadcastNodeToStore(connect_node, b_node));
    GE_ASSERT_SUCCESS(asc_adapt::UpdateBroadcastNodeAttrs(b_node, tensor_info.axis, tensor_info.repeats,
                                                          tensor_info.strides, broadcast_info[index - 1U]));
    GE_ASSERT_SUCCESS(asc_adapt::UpdateBroadcastNodeSchedInfo(b_node, store_node_attr->sched.axis));
    GE_ASSERT_SUCCESS(asc_adapt::UpdateBroadcastNodeTopoInfo(b_node, tensor_info.current_topo_id));
    GE_ASSERT_SUCCESS(asc_adapt::FromDtypeToOtherDtype(b_node, DT_FLOAT, tensor_info.store_dtype));
    tensor_info.current_topo_id--;
    connect_node = b_node;
  }
  return SUCCESS;
}

inline Status GetTensorInfo(const NodePtr &node, asc_adapt::TensorInfo &tensor_info) {
  const auto store_node_opdesc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(store_node_opdesc);
  const auto store_node_attr = store_node_opdesc->GetAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(store_node_attr);
  tensor_info.store_node_attr = store_node_attr;

  const auto store_output_tensor_desc = store_node_opdesc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(store_output_tensor_desc);
  auto store_output_attr = store_output_tensor_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(store_output_attr);

  tensor_info.axis = store_output_attr->axis;
  tensor_info.repeats = store_output_attr->repeats;
  tensor_info.strides = store_output_attr->strides;
  tensor_info.store_dtype = store_output_tensor_desc->GetDataType();
  return SUCCESS;
}
}  // namespace asc_adapt
}  // namespace ge
#endif  // AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_FALLBACK_LOAD_H

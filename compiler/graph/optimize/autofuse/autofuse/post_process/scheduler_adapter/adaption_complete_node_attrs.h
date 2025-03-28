/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_COMPLETE_NODE_ATTRS_H
#define AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_COMPLETE_NODE_ATTRS_H
#include "common/checker.h"
#include "post_process/post_process_util.h"

namespace ge {
namespace asc_adapt {
inline Status UpdateTensorAttrsIfEmpty(const NodePtr &node, AscTensorAttr *tensor_attr) {
  GELOGD("before complete attrs: node %s %s, axis size is 0.", node->GetName().c_str(), node->GetType().c_str());
  NodePtr peer_out_node;
  GE_ASSERT_SUCCESS(asc_adapt::GetPeerOutNode(node, peer_out_node, 0));
  // 获取前驱节点的输出描述符
  GeTensorDescPtr peer_output_tensor_desc;
  GE_ASSERT_SUCCESS(asc_adapt::GetOutputTensorDesc(peer_out_node, peer_output_tensor_desc));
  const auto peer_output_attr = peer_output_tensor_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(peer_output_attr);
  tensor_attr->axis = peer_output_attr->axis;
  tensor_attr->repeats = peer_output_attr->repeats;
  tensor_attr->strides = peer_output_attr->strides;
  GELOGD("after complete attrs: node %s %s ,axis:%s, repeats:%s stride:%s.", node->GetName().c_str(),
         node->GetType().c_str(), AutofuseUtils::VectorToStr(tensor_attr->axis).c_str(),
         AutofuseUtils::VectorToStr(tensor_attr->repeats).c_str(),
         AutofuseUtils::VectorToStr(tensor_attr->strides).c_str());
  return SUCCESS;
}

inline Status UpdateTensorAttrs(const NodePtr &node, const std::vector<int64_t> axis) {
  // 获取node属性
  const auto &op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);

  // 更新output tensor desc属性
  for (size_t i = 0U; i < node->GetAllOutDataAnchorsSize(); ++i) {
    const auto output_tensor_desc = op_desc->MutableOutputDesc(i);
    auto tensor_attr = output_tensor_desc->GetAttrsGroup<AscTensorAttr>();
    GE_ASSERT_NOTNULL(tensor_attr);
    // Scalar的tensor轴信息为空，只处理axis
    if (node->GetType() == kScalarType) {
      tensor_attr->axis = axis;
      continue;
    }
    if (tensor_attr->axis.size() == 0U) {
      // 当前节点的轴信息为空，则需要根据前一个节点的轴信息进行补齐，data、load、broadcast、reduce等节点轴信息不为空
      GE_ASSERT_SUCCESS(UpdateTensorAttrsIfEmpty(node, tensor_attr));
      continue;
    }
    // 当前节点的轴信息不为空，则根据graph的轴信息进行补齐，data、load、broadcast、reduce等节点轴信息不为空
    GELOGD("before complete attrs: node %s %s, axis:%s, repeats:%s stride:%s.", node->GetName().c_str(),
           node->GetType().c_str(), AutofuseUtils::VectorToStr(tensor_attr->axis).c_str(),
           AutofuseUtils::VectorToStr(tensor_attr->repeats).c_str(),
           AutofuseUtils::VectorToStr(tensor_attr->strides).c_str());

    // 校验node轴id的size比graph轴id的size小或相等，且是graph轴id的有序子集
    GE_ASSERT_TRUE(tensor_attr->axis.size() <= axis.size());
    GE_ASSERT_TRUE(BackendUtils::CheckAxisSubsetRelation(tensor_attr->axis, axis));
    // 1. 从graph补齐轴id,repeat和stride设置为1和0，保存indexs
    // 2. 刷新所有stride为低维的stride*repeat
    // 3. 刷新indexs对应维度的stride为0
    std::vector<size_t> axis_idx_to_complete;
    for (size_t i = 0U; i < axis.size(); i++) {
      if ((i == tensor_attr->axis.size()) || (tensor_attr->axis[i] != axis[i])) {
        // 给tensor补齐一个轴
        tensor_attr->axis.insert(tensor_attr->axis.begin() + i, axis[i]);
        // 先更新repeat
        tensor_attr->repeats.insert(tensor_attr->repeats.begin() + i, kSymbolOne);
        tensor_attr->strides.insert(tensor_attr->strides.begin() + i, kSymbolZero);
      }
      if (tensor_attr->repeats[i] == kSymbolOne && tensor_attr->strides[i] == kSymbolZero) {
        axis_idx_to_complete.push_back(i);
      }
    }

    const auto axis_size = tensor_attr->strides.size();
    GE_ASSERT_TRUE(axis_size > 0);
    tensor_attr->strides[axis_size - 1] =
        tensor_attr->strides[axis_size - 1] == kSymbolZero ? kSymbolOne : tensor_attr->strides[axis_size - 1];
    for (size_t i = axis_size - 1; i > 0; i--) {
      tensor_attr->strides[i - 1] = tensor_attr->strides[i] * tensor_attr->repeats[i];
    }
    for (const auto i : axis_idx_to_complete) {
      tensor_attr->strides[i] = kSymbolZero;
    }
    GELOGD("after complete attrs: node %s %s ,axis:%s, repeats:%s stride:%s.", node->GetName().c_str(),
           node->GetType().c_str(), AutofuseUtils::VectorToStr(tensor_attr->axis).c_str(),
           AutofuseUtils::VectorToStr(tensor_attr->repeats).c_str(),
           AutofuseUtils::VectorToStr(tensor_attr->strides).c_str());
  }
  return SUCCESS;
}
inline Status CompleteNodeAttrsOnAscGraph(AscGraph &asc_graph, [[maybe_unused]] const NodePtr &asc_node) {
  std::vector<int64_t> axis;
  const auto graph_attr = AscGraphUtils::GetComputeGraph(asc_graph)->GetAttrsGroup<AscGraphAttr>();
  GE_ASSERT_NOTNULL(graph_attr);
  for (const auto &axis_info : graph_attr->axis) {
    axis.push_back(axis_info->id);
  }

  const string s_axis = AutofuseUtils::VectorToStr(axis);
  GELOGI("max sched axis %s in graph %s.", s_axis.c_str(), asc_graph.GetName().c_str());

  for (const auto &node : AscGraphUtils::GetComputeGraph(asc_graph)->GetDirectNode()) {
    if (BackendUtils::IsOutputNode(node)) {
      continue;
    }
    // 获取node属性
    const auto &op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    // TODO暂时规避，待解决attr获取问题后再放开
    auto node_attr = op_desc->GetAttrsGroup<AscNodeAttr>();
    GE_ASSERT_NOTNULL(node_attr);
    GELOGI("node %s %s before complete sched axis %s to %s in graph %s.", node->GetName().c_str(),
           node->GetType().c_str(), AutofuseUtils::VectorToStr(node_attr->sched.axis).c_str(),
           AutofuseUtils::VectorToStr(axis).c_str(), asc_graph.GetName().c_str());
    node_attr->sched.axis = axis;
    GELOGI("node %s %s after complete sched axis %s to %s in graph %s.", node->GetName().c_str(),
           node->GetType().c_str(), AutofuseUtils::VectorToStr(node_attr->sched.axis).c_str(),
           AutofuseUtils::VectorToStr(axis).c_str(), asc_graph.GetName().c_str());

    // 以sched轴刷新tensor轴
    GE_ASSERT_SUCCESS(UpdateTensorAttrs(node, axis));
  }
  return SUCCESS;
}

inline Status CompleteNodeAttrsOnAscGraphForSched(const ComputeGraphPtr &ge_or_fused_asc_backend_graph) {
  GE_ASSERT_SUCCESS(
      ProcessAscBackendNodes(ge_or_fused_asc_backend_graph, CompleteNodeAttrsOnAscGraph, "complete_attrs"));
  return SUCCESS;
}
}  // namespace asc_adapt
}  // namespace ge
#endif  // AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_COMPLETE_NODE_ATTRS_H

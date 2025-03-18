/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "adaption_improve_precision.h"
#include "common/checker.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/optimize/autofuse/utils/autofuse_utils.h"
#include "compiler/graph/optimize/autofuse/utils/autofuse_attrs.h"
#include "graph/optimize/autofuse/post_process/post_process_util.h"

namespace ge {
namespace {
static const std::unordered_map<std::string, std::string> kTypeToGroup = {
    {kCastType, kCastType}, {kLoadType, kLoadType}, {kStoreType, kStoreType}};

bool IsLowPrecisionDataType(DataType dtype) {
  return dtype == DT_FLOAT16 || dtype == DT_BF16;
}

bool IsHighPrecisionDataType(DataType dtype) {
  return dtype == DT_FLOAT;
}

bool IsFloatDataType(DataType dtype) {
  return (IsLowPrecisionDataType(dtype) || IsHighPrecisionDataType(dtype));
}

// 判断是否需要删除节点
bool ShouldDeleteCastNode(const NodePtr &node, const NodePtr &peer_in_node, const NodePtr &peer_out_node,
                          DataType peer_output_dtype, DataType output_dtype) {
  if (peer_in_node->GetType() == kStoreType) {
    if (IsHighPrecisionDataType(output_dtype) && IsLowPrecisionDataType(peer_output_dtype)) {
      return true;
    }
    GELOGD("Node %s is before Store node, and it's need to change dtype, do not del it.", node->GetName().c_str());
    return false;
  }
  if (peer_out_node->GetType() == kLoadType) {
    if (IsLowPrecisionDataType(output_dtype) && IsHighPrecisionDataType(peer_output_dtype)) {
      return true;
    }
    GELOGD("Node %s is after Load node, and it's need to change dtype, do not del it.", node->GetName().c_str());
    return false;
  }
  // 如果此cast实现的是fp32和fp16或者bf16之间的转换，则需要删除
  return IsFloatDataType(output_dtype) && IsFloatDataType(peer_output_dtype);
}

// 判断是否需要修改节点数据类型
bool ShouldChangeDataType(const NodePtr &node, const NodePtr &peer_in_node, DataType output_dtype) {
  if (peer_in_node->GetType() == kStoreType) {
    GELOGI("Node %s is before Store node, do not change dtype.", node->GetName().c_str());
    return false;
  }
  return (output_dtype == DT_FLOAT16 || output_dtype == DT_BF16);
}

Status CastNodeProc(const AscGraph &asc_graph, const NodePtr &node) {
  // 获取前驱节点
  NodePtr peer_out_node;
  GE_ASSERT_SUCCESS(asc_adapt::GetPeerOutNode(node, peer_out_node, 0));
  // 获取后驱节点
  NodePtr peer_in_node;
  GE_ASSERT_SUCCESS(asc_adapt::GetPeerInNode(node, peer_in_node, 0));

  // 获取前驱节点的输出描述符
  GeTensorDescPtr peer_output_tensor_desc;
  GE_ASSERT_SUCCESS(asc_adapt::GetOutputTensorDesc(peer_out_node, peer_output_tensor_desc));

  // 获取当前节点的输出描述符
  GeTensorDescPtr output_tensor_desc;
  GE_ASSERT_SUCCESS(asc_adapt::GetOutputTensorDesc(node, output_tensor_desc));
  const auto peer_output_dtype = peer_output_tensor_desc->GetDataType();
  const auto output_dtype = output_tensor_desc->GetDataType();
  // 判断是否需要删除节点
  if (ShouldDeleteCastNode(node, peer_in_node, peer_out_node, peer_output_dtype, output_dtype)) {
    GE_ASSERT_SUCCESS(asc_adapt::DelNode(asc_graph, node));
    GELOGI("Node %s %s is deleted.", node->GetName().c_str(), node->GetType().c_str());
    return SUCCESS;
  }

  // 判断是否需要修改节点数据类型
  if (ShouldChangeDataType(node, peer_in_node, output_dtype)) {
    output_tensor_desc->SetDataType(DT_FLOAT);
    GELOGI("Node %s %s changed dtype from %s to %s.", node->GetName().c_str(), node->GetType().c_str(),
           TypeUtils::DataTypeToSerialString(output_dtype).c_str(),
           TypeUtils::DataTypeToSerialString(output_tensor_desc->GetDataType()).c_str());
    return SUCCESS;
  }

  // 保持节点不变
  GELOGI("Node %s %s keeps dtype %s (peer out node %s %s dtype is %s).", node->GetName().c_str(),
         node->GetType().c_str(), TypeUtils::DataTypeToSerialString(output_dtype).c_str(),
         peer_out_node->GetName().c_str(), peer_out_node->GetType().c_str(),
         TypeUtils::DataTypeToSerialString(peer_output_dtype).c_str());

  return SUCCESS;
}

Status IsNeedInsertCastBeforeStore(const AscGraph &asc_graph, const NodePtr &store_node, bool &need_insert) {
  // 获取前驱节点
  NodePtr peer_out_node;
  GE_ASSERT_SUCCESS(asc_adapt::GetPeerOutNode(store_node, peer_out_node, 0));

  if (peer_out_node->GetType() == kCastType) {
    GELOGI("node %s %s in graph %s, has cast infront of it, does not need to insert cast", store_node->GetNamePtr(),
           store_node->GetTypePtr(), asc_graph.GetName().c_str());
    need_insert = false;
    return SUCCESS;
  }

  GeTensorDescPtr peer_output_tensor_desc;
  GE_ASSERT_SUCCESS(asc_adapt::GetOutputTensorDesc(peer_out_node, peer_output_tensor_desc));

  GeTensorDescPtr store_output_tensor_desc;
  GE_ASSERT_SUCCESS(asc_adapt::GetOutputTensorDesc(store_node, store_output_tensor_desc));

  // store前序节点datatype不是float（非被改为float 或者 非本身是float），不需要插cast
  if ((peer_output_tensor_desc->GetDataType() != DT_FLOAT)) {
    GELOGI(
        "node %s %s dtype is %s, it has node %s %s dtype is %s infront of it in graph %s, "
        "does not need to insert cast",
        store_node->GetNamePtr(), store_node->GetTypePtr(),
        TypeUtils::DataTypeToSerialString(store_output_tensor_desc->GetDataType()).c_str(), peer_out_node->GetNamePtr(),
        peer_out_node->GetTypePtr(), TypeUtils::DataTypeToSerialString(peer_output_tensor_desc->GetDataType()).c_str(),
        store_node->GetName().c_str());
    need_insert = false;
    return SUCCESS;
  }

  // store跟前序节点datatype一样，不需要插cast
  if ((store_output_tensor_desc->GetDataType() == peer_output_tensor_desc->GetDataType())) {
    GELOGI("node %s %s dtype is %s in graph %s, does not need to insert cast", store_node->GetNamePtr(),
           store_node->GetTypePtr(), TypeUtils::DataTypeToSerialString(store_output_tensor_desc->GetDataType()).c_str(),
           store_node->GetName().c_str());
    need_insert = false;
    return SUCCESS;
  }

  need_insert = true;
  GELOGI("node %s %s output dtype %s, need insert cast.", store_node->GetName().c_str(), store_node->GetType().c_str(),
         TypeUtils::DataTypeToSerialString(store_output_tensor_desc->GetDataType()).c_str());
  return SUCCESS;
}

NodePtr CreateCastNode(AscGraph &asc_graph, const NodePtr &node) {
  OpDescBuilder cast_op_desc_builder("Cast_" + node->GetName() + "_" + std::to_string(AutofuseUtils::GenUniqueNumber()),
                                     kCastType);
  cast_op_desc_builder.AddInput("x");
  cast_op_desc_builder.AddOutput("y");
  auto cast_op_desc = cast_op_desc_builder.Build();
  GE_ASSERT_NOTNULL(cast_op_desc);
  cast_op_desc->AppendIrInput("x", ge::kIrInputRequired);
  cast_op_desc->AppendIrOutput("y", ge::kIrOutputRequired);
  auto op = std::make_shared<Operator>(OpDescUtils::CreateOperatorFromOpDesc(cast_op_desc));
  GE_ASSERT_NOTNULL(op);
  return asc_graph.AddNode(*op);
}

Status ConstructAndInsertCastNode(AscGraph &asc_graph, const NodePtr &store_node, NodePtr &c_node) {
  c_node = CreateCastNode(asc_graph, store_node);
  GE_ASSERT_NOTNULL(c_node);
  GE_ASSERT_SUCCESS(c_node->SetOwnerComputeGraph(AscGraphUtils::GetComputeGraph(asc_graph)));
  const auto store_in_anchor = store_node->GetInDataAnchor(0);
  const auto &store_peer_anchor = store_in_anchor->GetPeerOutAnchor();
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::InsertNodeBetweenDataAnchors(store_peer_anchor, store_in_anchor, c_node));
  return SUCCESS;
}

Status UpdateNodeInfo(const AscGraph &asc_graph, const NodePtr &c_node, const NodePtr &store_node) {
  const auto c_node_attr = c_node->GetOpDesc()->GetOrCreateAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(c_node_attr);

  const auto store_node_attr = store_node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(store_node_attr);

  c_node_attr->sched.axis = store_node_attr->sched.axis;
  c_node->GetOpDesc()->SetId(store_node->GetOpDesc()->GetId());
  store_node->GetOpDesc()->SetId(store_node->GetOpDesc()->GetId() + 1);

  GELOGI("cast node %s %s sched axis %s topo id %ld in graph %s.", c_node->GetName().c_str(), c_node->GetType().c_str(),
         AutofuseUtils::VectorToStr(c_node_attr->sched.axis).c_str(), c_node->GetOpDesc()->GetId(),
         asc_graph.GetName().c_str());

  return SUCCESS;
}

Status UpdateCastNodeTensorInfo(const NodePtr &c_node, const NodePtr &node) {
  const auto node_opdesc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(node_opdesc);
  const auto output_tensor_desc = node_opdesc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(output_tensor_desc);
  const auto c_opdesc = c_node->GetOpDesc();
  GE_ASSERT_NOTNULL(c_opdesc);

  const auto c_output_tensor_desc = c_opdesc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(c_output_tensor_desc);
  const auto c_o_attr = c_output_tensor_desc->GetOrCreateAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(c_o_attr);

  const auto output_attr = output_tensor_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(output_attr);
  c_output_tensor_desc->SetDataType(node->GetType() == kStoreType ? output_tensor_desc->GetDataType() : DT_FLOAT);
  c_o_attr->axis = output_attr->axis;
  c_o_attr->repeats = output_attr->repeats;
  c_o_attr->strides = output_attr->strides;

  GELOGI("Add cast node %s %s, out tensor dtype:%s, axis:%s, repeats:%s, stride:%s.", c_node->GetName().c_str(),
         c_node->GetType().c_str(), TypeUtils::DataTypeToSerialString(c_output_tensor_desc->GetDataType()).c_str(),
         AutofuseUtils::VectorToStr(c_o_attr->axis).c_str(), AutofuseUtils::VectorToStr(c_o_attr->repeats).c_str(),
         AutofuseUtils::VectorToStr(c_o_attr->strides).c_str());
  return SUCCESS;
}

Status InsertCastToDecreasePrecision(AscGraph &asc_graph, const NodePtr &store_node) {
  bool need_insert = false;
  GE_ASSERT_SUCCESS(IsNeedInsertCastBeforeStore(asc_graph, store_node, need_insert));
  if (!need_insert) {
    return SUCCESS;
  }

  GE_ASSERT_SUCCESS(asc_adapt::UpdateTopoId(asc_graph, store_node, 1));
  NodePtr c_node = nullptr;
  GE_ASSERT_SUCCESS(ConstructAndInsertCastNode(asc_graph, store_node, c_node));
  GE_ASSERT_SUCCESS(UpdateCastNodeTensorInfo(c_node, store_node));
  GE_ASSERT_SUCCESS(UpdateNodeInfo(asc_graph, c_node, store_node));
  return SUCCESS;
}

Status InsertNodeAfterLoadNode(const NodePtr &load_node, const NodePtr &node) {
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::ReplaceNodeDataAnchors(node, load_node, {}, {0}));
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(load_node->GetOutDataAnchor(0), node->GetInDataAnchor(0)));
  return SUCCESS;
}

Status UpdateCastNodeInfo(const NodePtr &c_node, const NodePtr &load_node) {
  const auto c_opdesc = c_node->GetOpDesc();
  GE_ASSERT_NOTNULL(c_opdesc);
  const auto c_node_attr = c_opdesc->GetOrCreateAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(c_node_attr);
  const auto load_node_attr = load_node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(load_node_attr);
  c_node_attr->sched.axis = load_node_attr->sched.axis;
  c_opdesc->SetId(load_node->GetOpDesc()->GetId() + 1);

  GELOGI("Cast node %s %s sched axis %s topo id %ld.", c_node->GetName().c_str(), c_node->GetType().c_str(),
         AutofuseUtils::VectorToStr(c_node_attr->sched.axis).c_str(), c_opdesc->GetId());
  return SUCCESS;
}

Status InsertCastToIncreasePrecision(AscGraph &asc_graph, const NodePtr &load_node, bool is_need_insert_cast) {
  if (!is_need_insert_cast) {
    GELOGI(
        "Node %s %s in graph %s has cast after it, or it is not DT_FLOAT16 or DT_BF16,"
        "it doesn't need to insert cast",
        load_node->GetName().c_str(), load_node->GetName().c_str(), asc_graph.GetName().c_str());
    return SUCCESS;
  }

  GE_ASSERT_SUCCESS(asc_adapt::UpdateTopoId(asc_graph, load_node, 1));
  auto c_node = CreateCastNode(asc_graph, load_node);
  GE_ASSERT_SUCCESS(InsertNodeAfterLoadNode(load_node, c_node));
  GE_ASSERT_SUCCESS(UpdateCastNodeTensorInfo(c_node, load_node));
  GE_ASSERT_SUCCESS(UpdateCastNodeInfo(c_node, load_node));
  return SUCCESS;
}

Status IsNeedInsertCastAfterLoad(const NodePtr &node, bool &is_need_insert_cast) {
  const auto node_opdesc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(node_opdesc);
  const auto output_tensor_desc = node_opdesc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(output_tensor_desc);
  const auto attr = output_tensor_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(attr);
  const auto out_anchor = node->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(out_anchor);
  const auto peer_in_anchor = out_anchor->GetPeerInDataAnchors().at(0);
  GE_ASSERT_NOTNULL(peer_in_anchor);
  const auto peer_in_node = peer_in_anchor->GetOwnerNode();
  if (peer_in_node->GetType() == kCastType ||
      !(output_tensor_desc->GetDataType() == DT_FLOAT16 || output_tensor_desc->GetDataType() == DT_BF16)) {
    GELOGI("node %s %s output dtype %s, does't need change from DT_FLOAT16 or DT_BF16 to DT_FLOAT.",
           node->GetName().c_str(), node->GetType().c_str(),
           TypeUtils::DataTypeToSerialString(output_tensor_desc->GetDataType()).c_str());
    return SUCCESS;
  }
  is_need_insert_cast = true;
  GELOGI("node %s %s output dtype %s, need insert cast.", node->GetName().c_str(), node->GetType().c_str(),
         TypeUtils::DataTypeToSerialString(output_tensor_desc->GetDataType()).c_str());
  return SUCCESS;
}

Status ImprovePrecision(AscGraph &asc_graph, [[maybe_unused]] const NodePtr &asc_node) {
  std::unordered_map<std::string, std::vector<NodePtr>> type_to_nodes;
  for (const auto &node : AscGraphUtils::GetComputeGraph(asc_graph)->GetDirectNode()) {
    // 输入和Output不需要升精度处理
    auto node_type = node->GetType();
    if (BackendUtils::IsOutputNode(node) || BackendUtils::IsInputNode(node) || node_type == kScalarType) {
      continue;
    }
    // 获取当前节点的输出描述符
    GeTensorDescPtr output_tensor_desc;
    GE_ASSERT_SUCCESS(asc_adapt::GetOutputTensorDesc(node, output_tensor_desc));

    GELOGI("To find node to change precision, current node(%s), type:%s, dtype:%s in graph %s.",
           node->GetName().c_str(), node->GetType().c_str(),
           TypeUtils::DataTypeToSerialString(output_tensor_desc->GetDataType()).c_str(), asc_graph.GetName().c_str());
    auto it = kTypeToGroup.find(node_type);
    const std::string &group_name = (it != kTypeToGroup.end()) ? it->second : "Other";
    type_to_nodes[group_name].push_back(node);
  }
  for (const auto &node : type_to_nodes[kCastType]) {
    GE_ASSERT_SUCCESS(CastNodeProc(asc_graph, node));
  }
  for (const auto &node : type_to_nodes[kLoadType]) {
    bool is_need_insert_cast = false;
    GE_ASSERT_SUCCESS(IsNeedInsertCastAfterLoad(node, is_need_insert_cast));
    GE_ASSERT_SUCCESS(InsertCastToIncreasePrecision(asc_graph, node, is_need_insert_cast));
  }
  for (const auto &node : type_to_nodes["Other"]) {
    GE_ASSERT_SUCCESS(asc_adapt::FromDtypeToOtherDtype(node, DT_BF16, DT_FLOAT));
    GE_ASSERT_SUCCESS(asc_adapt::FromDtypeToOtherDtype(node, DT_FLOAT16, DT_FLOAT));
  }
  for (const auto &node : type_to_nodes[kStoreType]) {
    GE_ASSERT_SUCCESS(InsertCastToDecreasePrecision(asc_graph, node));
  }
  return SUCCESS;
}
}  // namespace

Status PrecisionImprover::ImprovePrecisionToFp32(const ComputeGraphPtr &ge_or_fused_asc_backend_graph) {
  GE_ASSERT_SUCCESS(
      asc_adapt::ProcessAscBackendNodes(ge_or_fused_asc_backend_graph, ImprovePrecision, "improve_precision"));
  return SUCCESS;
}
}  // namespace ge

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/modify_value_reshard_task_handler.h"
#include "framework/common/debug/log.h"
#include "framework/common/types.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include "common/fp16_t.h"

namespace ge {
namespace tp {
namespace {
template<typename T1, typename T2>
Status ConvertAndSetTensorValue(const std::vector<T1> &from_value, GeTensor &ge_tensor) {
  std::vector<T2> to_value;
  std::transform(from_value.cbegin(), from_value.cend(), std::back_inserter(to_value), [](T1 val) {
    return static_cast<T2>(val);
  });
  GE_CHK_GRAPH_STATUS_RET(ge_tensor.SetData(PtrToPtr<T2, uint8_t>(to_value.data()),
                                            sizeof(to_value[0]) * to_value.size()),
                          "Failed to set tensor data");
  return SUCCESS;
}
}  // namespace
Status ModifyValueReshardTaskHandler::HandleReshardTask() {
  const auto &task_info = context_->GetCommTask()->modify_value_reshard_task;
  GE_CHECK_NOTNULL(task_info, "modify_value_reshard_task not set");
  const auto &src_output_tensor_desc = context_->GetSrcTensorDesc();
  GE_CHECK_NOTNULL(src_output_tensor_desc, "Failed to get src tensor desc");
  const auto data_type = src_output_tensor_desc->GetDataType();

  NodePtr constant_node;
  GE_CHK_STATUS_RET(CreateConstantNode(*task_info, data_type, constant_node), "Failed to create extra nodes");

  NodePtr reshard_node;
  GE_CHK_STATUS_RET(CreateReshardNode(*task_info, *src_output_tensor_desc, *constant_node, reshard_node),
                    "Failed to create reshard node");
  context_->SetOutputNode(reshard_node);
  return SUCCESS;
}

Status ModifyValueReshardTaskHandler::CreateReshardNode(const ModifyValueReshardTask &task_info,
                                                        const GeTensorDesc &tensor_desc, const Node &constant_node,
                                                        NodePtr &modify_value_node) const {
  OpDescPtr modify_value_op;
  GE_CHK_STATUS_RET(CreateOpDesc(task_info.op_type + GetNameSuffix(), task_info.op_type, modify_value_op),
                    "Failed to create OpDesc, type = %s", task_info.op_type.c_str());
  const auto &src_output_tensor_desc = context_->GetSrcTensorDesc();
  GE_CHECK_NOTNULL(src_output_tensor_desc);
  GE_CHK_GRAPH_STATUS_RET(modify_value_op->UpdateInputDesc(0, CreateTensorDesc(tensor_desc)),
                          "[%s] Failed to update input desc, index = 0", modify_value_op->GetName().c_str());
  GE_CHK_GRAPH_STATUS_RET(modify_value_op->UpdateInputDesc(1, constant_node.GetOpDesc()->GetOutputDesc(0)),
                          "[%s] Failed to update input desc, index = 1", modify_value_op->GetName().c_str());
  modify_value_node = context_->AddNode(modify_value_op);
  GE_CHECK_NOTNULL(modify_value_node, ", failed to add reshard node, type = %s", task_info.op_type.c_str());
  GE_CHK_STATUS_RET(context_->LinkSrcAnchorTo(modify_value_node->GetInDataAnchor(0)),
                    "[%s] Failed to link anchor",
                    modify_value_node->GetName().c_str());
  GE_CHK_GRAPH_STATUS_RET(GraphUtils::AddEdge(constant_node.GetOutDataAnchor(0),
                                              modify_value_node->GetInDataAnchor(1)),
                          "Failed to add edge [%s:0]->[%s:1]",
                          constant_node.GetName().c_str(), modify_value_node->GetName().c_str());
  GE_CHK_STATUS_RET_NOLOG(TensorParallelUtils::InferShape(modify_value_node));
  return SUCCESS;
}

Status ModifyValueReshardTaskHandler::CreateConstantNode(const ModifyValueReshardTask &task_info,
                                                         const DataType data_type, NodePtr &node_ptr) const {
  OpDescPtr const_op_desc;
  GE_CHK_STATUS_RET(CreateOpDesc("dynamic_const" + GetNameSuffix(), CONSTANT, const_op_desc),
                    "Failed to create OpDesc for constant");
  const auto &output_desc = const_op_desc->MutableOutputDesc(0);
  GE_CHECK_NOTNULL(output_desc);
  output_desc->SetShape(GeShape(std::vector<int64_t>{static_cast<int64_t>(task_info.value.size())}));
  output_desc->SetDataType(data_type);
  GeTensor ge_tensor;
  ge_tensor.SetTensorDesc(*output_desc);
  GE_CHK_STATUS_RET(SetTensorValue(data_type, task_info, ge_tensor), "Failed to set tensor for const op");
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetTensor(const_op_desc, ATTR_NAME_WEIGHTS, ge_tensor),
                         FAILED,
                         "Failed to set value attr for const op");
  node_ptr = context_->AddNode(const_op_desc);
  GE_CHECK_NOTNULL(node_ptr, ", failed to add const node");
  return SUCCESS;
}

Status ModifyValueReshardTaskHandler::SetTensorValue(const DataType data_type,
                                                     const ModifyValueReshardTask &task_info,
                                                     GeTensor &ge_tensor) {
  const auto &values = task_info.value;
  GE_CHK_BOOL_RET_STATUS(!values.empty(), PARAM_INVALID, "value is empty");

  if ((data_type == DT_INT64) || (data_type == DT_UINT64)) {
    GE_CHK_GRAPH_STATUS_RET(ge_tensor.SetData(PtrToPtr<int64_t, uint8_t>(values.data()),
                                              sizeof(values[0]) * values.size()),
                            "Failed to set tensor data");
    return SUCCESS;
  }
  if ((data_type == DT_INT32) || (data_type == DT_UINT32)) {
    return ConvertAndSetTensorValue<int64_t, int32_t>(values, ge_tensor);
  }
  if ((data_type == DT_FLOAT)) {
    return ConvertAndSetTensorValue<int64_t, float32_t>(values, ge_tensor);
  }
  if ((data_type == DT_FLOAT16)) {
    return ConvertAndSetTensorValue<int64_t, fp16_t>(values, ge_tensor);
  }
  GELOGE(UNSUPPORTED, "unsupported dtype: %d", static_cast<int32_t>(data_type));
  return UNSUPPORTED;
}
}  // namespace tp
}  // namespace ge

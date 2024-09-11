/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/passes/memory_optimize/concat_notask_pass.h"
#include "graph/utils/node_utils.h"
#include "transfer_shape_utils.h"
#include "runtime/mem.h"
#include "graph/utils/type_utils.h"
#include "common/memory/mem_type_utils.h"
#include "common/checker.h"

namespace ge {
const std::string ATTR_NAME_L2_FUSION_EXTEND_PTR = "l2_fusion_extend_content";
const char_t *const kPartSrcGraph = "part_src_graph";
const std::string kATTR_CAN_REUSED_FOR_CONCAT_OPTIMIZE = "can_reused_for_concat_optimize";
const int32_t VALID_NC_DIM_SIZE = 2;
constexpr int32_t TENSOR_ALIGN_SIZE  = 32;
Status ConcatNotaskPass::Run(ComputeGraphPtr graph) {
  GE_CHECK_NOTNULL(graph);
  if (ge::GraphUtils::IsSingleOpScene(graph)) {
    GELOGI("Single op scene has no need to do concat optimize.");
    return SUCCESS;
  }
  bool is_memory_discontinuous = false;
  (void)ge::AttrUtils::GetBool(graph, ge::ATTR_NAME_MEMORY_DISCONTIGUOUS_ALLOCATION, is_memory_discontinuous);
  if (is_memory_discontinuous) {
    GELOGI("memory discontinuous scene has no need to do concat optimize.");
    return SUCCESS;
  }
  for (const auto &node : graph->GetDirectNode()) {
    const auto op_desc = node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);

    bool is_not_concat = op_desc->GetType() != "ConcatD" && op_desc->GetType() != "ConcatV2D";
    if (is_not_concat) {
      continue;
    }
    GELOGI("concat node [%s] start notask check.", node->GetName().c_str());
    cur_pro_node_name_ = node->GetName();

    if (IsUnknownShapeOp(op_desc)) {
      GELOGI("concat node [%s] is unknown shape op.", node->GetName().c_str());
      continue;
    }

    if (IsNodeOfUnknownGraph(node)) {
      GELOGI("concat node [%s] is belong to unknown graph.", node->GetName().c_str());
      continue;
    }

    if (!CheckConcatDim(op_desc)) {
      GELOGI("concat node [%s] concat dim does not meet the conditions.", node->GetName().c_str());
      continue;
    }

    if (!InputCheck(node)) {
      GELOGI("concat node [%s] input does not meet the conditions.", node->GetName().c_str());
      continue;
    }

    if (!OutputCheck(node)) {
      GELOGI("concat node [%s] output does not meet the conditions.", node->GetName().c_str());
      continue;
    }

    if (!LxFusionCheck(node)) {
      GELOGI("concat node [%s] lxFusion does not meet the conditons.", node->GetName().c_str());
      continue;
    }

    SetAttrForConcatNotask(node);
  }

  return SUCCESS;
}

bool ConcatNotaskPass::IsFirstAxisOne(const ge::OpDescPtr &op_desc) const {
  for (const auto &cur_desc_ptr : op_desc->GetAllInputsDescPtr()) {
    if (cur_desc_ptr == nullptr) {
      return false;
    }
    auto shape = cur_desc_ptr->GetShape().GetDims();
    if (shape.size() < VALID_NC_DIM_SIZE) {
      GELOGD("[%s] input shape is invalid, size=%zu", op_desc->GetName().c_str(), shape.size());
      return false;
    }
    if (shape[0] != 1) {
      GELOGD("[%s] first axis is %lld, not meet optimize condition.", op_desc->GetName().c_str(), shape[0]);
      return false;
    }
  }
  return true;
}

/*
* 示例
* NCHW => FORMAT_NC1HWC0, DT: DT_FLOAT16
* align_shape: {1, 16, 1, 1}
*/
bool ConcatNotaskPass::CheckConcatDimAlignment(const ge::OpDescPtr &op_desc, const gert::Shape &align_shape,
  const int64_t concat_dim) const {
    for (const auto &cur_desc_ptr : op_desc->GetAllInputsDescPtr()) {
    if (cur_desc_ptr == nullptr) {
      return false;
    }
    auto ori_shape = cur_desc_ptr->GetOriginShape().GetDims();
    GE_ASSERT_TRUE(!(ori_shape.size() <= static_cast<size_t>(concat_dim) ||
      align_shape.GetDimNum() <= static_cast<size_t>(concat_dim) || align_shape[concat_dim] <= 0),
      "concat notask [%s] concat_dim %lld, ori shape size %zu, align shape size %zu, dim 1 value %lld.",
        op_desc->GetName().c_str(), concat_dim, ori_shape.size(), align_shape.GetDimNum(), align_shape[concat_dim]);
    if ((ori_shape[concat_dim] % align_shape[concat_dim]) != 0) {
      GELOGD("concat notask [%s] concat_dim %lld, ori shape %lld, align shape %lld.",
        op_desc->GetName().c_str(), concat_dim, ori_shape[concat_dim], align_shape[concat_dim]);
      return false;
    }
  }
  return true;
}

void ConcatNotaskPass::PrintTransferDims(const std::string name,
  const std::vector<std::vector<int32_t>> &transfer_dims) const {
  std::stringstream ss;
  ss << "{";
  for (size_t i = 0; i < transfer_dims.size(); i++) {
    ss << "{";
    for (size_t j = 0; j < transfer_dims[i].size(); j++) {
      ss << transfer_dims[i][j];
      if (j != transfer_dims[i].size() - 1) {
        ss << ",";
      }
    }
    ss << "}";
    if (i != transfer_dims.size() - 1) {
    ss << ",";
  }
  }
  ss << "}";
  GELOGI("[%s]: %s", name.c_str(), ss.str().c_str());
}

void ConcatNotaskPass::PrintShape(const std::string name, const gert::Shape &shape) const {
  std::stringstream ss;
  ss << "{";
  for (size_t i = 0; i < shape.GetDimNum(); i++) {
    ss << shape[i];
    if (i != shape.GetDimNum() - 1) {
      ss << ",";
    }
  }
  ss << "}";
  GELOGI("[%s]: %s", name.c_str(), ss.str().c_str());
}

/*
* 示例：NCHW => FORMAT_NC1HWC0
* 1.不需要补维
* src_to_dst_transfer_dims: {{0}, {1, 4}, {2}, {3}}
* dst_to_src_transfer_dims: {{0},{1},{2},{3},{1}}
* 2.需要补维
* CH => FORMAT_NC1HWC0
* 原始shape [16, 32], 运行时shape [1,2,32,1,16](需要补NW)
* src_to_dst_transfer_dims: {{1, 4}, {2}}
* dst_to_src_transfer_dims: {{-1},{0},{1},{-1},{0}}
*/
bool ConcatNotaskPass::CheckRealConcatDim(const ge::OpDescPtr &op_desc, const gert::Shape &src_shape,
  const int64_t &reshape_type_mask, const int64_t &concat_dim) const {
  ge::GeTensorDesc input_tensor = op_desc->GetInputDesc(0);
  auto input_format = input_tensor.GetFormat();
  ge::Format input_orinal_format = input_tensor.GetOriginFormat();
  ge::GeShape input_orinal_shape = input_tensor.GetOriginShape();
  int64_t real_concat_dim = 0;

  GELOGD("Concat node [%s] original_format=%d, format=%d, reshape_type_mask=%lld.", op_desc->GetName().c_str(),
  input_orinal_format, input_format, reshape_type_mask);
  transformer::TransferDimsInfo transfer_dims_info;
  transfer_dims_info.src_format = input_orinal_format;
  transfer_dims_info.dst_format = input_format;
  transfer_dims_info.src_shape = src_shape;
  transfer_dims_info.reshape_type_mask = reshape_type_mask;
  transformer::AxisIndexMapping axis_index_mapping;
  // 调用FE接口，获取原始格式到运行时格式的轴对应关系及运行时格式到原始格式的轴对应关系
  if (!transformer::TransferShapeUtils::TransferDims(transfer_dims_info, axis_index_mapping)) {
    GELOGD("Concat [%s] notask transfer dims failed.", op_desc->GetName().c_str());
    return false;
  }
  PrintTransferDims("src_to_dst_transfer_dims", axis_index_mapping.src_to_dst_transfer_dims);
  PrintTransferDims("dst_to_src_transfer_dims", axis_index_mapping.dst_to_src_transfer_dims);
  
  // 通过原始格式到运行时格式的对应关系，获取实际的concat dim轴
  if (static_cast<size_t>(concat_dim) >= axis_index_mapping.src_to_dst_transfer_dims.size() ||
    axis_index_mapping.src_to_dst_transfer_dims[concat_dim].size() == 0) {
    GELOGD("Concat node [%s] concat_dim %lld, src_to_dst_transfer_dims size %zu.",
      op_desc->GetName().c_str(), concat_dim, axis_index_mapping.src_to_dst_transfer_dims.size());
    return false;
  }
  real_concat_dim = axis_index_mapping.src_to_dst_transfer_dims[concat_dim][0];

  const bool vector_range_invalid = (real_concat_dim == -1) ||
    (static_cast<size_t>(real_concat_dim) >= axis_index_mapping.dst_to_src_transfer_dims.size()) ||
    (axis_index_mapping.dst_to_src_transfer_dims[real_concat_dim].size() == 0);
  const bool real_concat_dim_valid = (real_concat_dim == 0) || ((real_concat_dim == 1) && (IsFirstAxisOne(op_desc)));
  /* 
  * 1.校验数组下标是否合法
  * 2.如果concat轴在运行时格式被合并了，是否是合并之后最外边的轴，当前仅优化最外轴
  * 3.当前仅优化0轴和1轴
  */
  if (vector_range_invalid || (concat_dim != axis_index_mapping.dst_to_src_transfer_dims[real_concat_dim][0]) ||
    !real_concat_dim_valid) {
    GELOGD("Concat [%s] notask check real concat dim:real_concat_dim %lld, concat_dim %lld.", op_desc->GetName().c_str(),
      real_concat_dim, concat_dim);
    return false;
  }

  return true;
}

// 当前只支持0轴和1轴notask优化
bool ConcatNotaskPass::CheckConcatDim(const ge::OpDescPtr &op_desc) const {
  int64_t concat_dim = 0;
  ge::GeTensorDesc input_tensor = op_desc->GetInputDesc(0);
  auto input_format = input_tensor.GetFormat();
  ge::Format input_orinal_format = input_tensor.GetOriginFormat();
  ge::GeShape input_orinal_shape = input_tensor.GetOriginShape();

  (void)ge::AttrUtils::GetInt(op_desc, "concat_dim", concat_dim);
  if (concat_dim < 0) {
    GELOGD("Concat_dim[%lld] is nagtive number, change it to positive.", concat_dim);
    concat_dim = static_cast<int64_t>(input_orinal_shape.GetDimNum()) + concat_dim;
  }
  GE_ASSERT_TRUE(concat_dim >= 0);

  gert::Shape src_shape;
  src_shape.SetDimNum(input_orinal_shape.GetDimNum());
  for (size_t i = 0; i < src_shape.GetDimNum(); i++) {
    src_shape[i] = input_orinal_shape.GetDim(i);
  }
  PrintShape("src_shape", src_shape);
  int64_t reshape_type_mask = 0;
  (void)ge::AttrUtils::GetInt(input_tensor, ge::ATTR_NAME_RESHAPE_TYPE_MASK, reshape_type_mask);
  if (!CheckRealConcatDim(op_desc, src_shape, reshape_type_mask, concat_dim)) {
    return false;
  }
  gert::Shape align_shape;
  GELOGD("Concat [%s] original_format=%d, format=%d, data_type=%d, reshape_type_mask=%lld.",
    op_desc->GetName().c_str(), input_orinal_format, input_format, input_tensor.GetDataType(), reshape_type_mask);
  transformer::AlignShapeInfo align_shape_info;
  align_shape_info.src_format = input_orinal_format;
  align_shape_info.dst_format = input_format;
  align_shape_info.src_shape = src_shape;
  align_shape_info.data_type = input_tensor.GetDataType();
  align_shape_info.reshape_type_mask = reshape_type_mask;
  if (!transformer::TransferShapeUtils::GetAlignedShape(align_shape_info, align_shape)) {
    GELOGD("Concat notask %s get align shape failed.", op_desc->GetName().c_str());
    return false;
  }
  PrintShape("align_shape", align_shape);
  if (!CheckConcatDimAlignment(op_desc, align_shape, concat_dim)) {
      GELOGD("Concat notask [%s] check concat dim alignment failed.", op_desc->GetName().c_str());
    return false;
  }
  return true;
}

bool ConcatNotaskPass::IsUnknownShapeOp(const ge::OpDescPtr &op_desc) const {
  for (auto &tenosr_desc_ptr : op_desc->GetAllInputsDescPtr()) {
    if ((tenosr_desc_ptr != nullptr) && (tenosr_desc_ptr->GetShape().IsUnknownShape())) {
      GELOGD("Concat notask input tensor is unknown shape.");
      return true;
    }
  }

  for (auto &tenosr_desc_ptr : op_desc->GetAllOutputsDescPtr()) {
    if ((tenosr_desc_ptr != nullptr) && (tenosr_desc_ptr->GetShape().IsUnknownShape())) {
      GELOGD("Concat notask output tensor is unknown shape.");
      return true;
    }
  }
  return false;
}

bool ConcatNotaskPass::OutputCheck(const ge::NodePtr &concat_node) const {
  for (auto &output_anchor : concat_node->GetAllOutDataAnchors()) {
    for (size_t i = 0; i < output_anchor->GetPeerInDataAnchors().size(); i++) {
      auto peerAnchor = output_anchor->GetPeerInDataAnchors().at(i);
      GE_ASSERT_TRUE(peerAnchor != nullptr);
      auto next_node = peerAnchor->GetOwnerNode();
      const auto output_nodes = next_node->GetOutDataNodes();
      if ((next_node->GetType() == RESHAPE) && (!output_nodes.empty())) {
        next_node = output_nodes.at(0);
      }
      ge::OpDescPtr next_node_desc = next_node->GetOpDesc();
      string next_node_name = next_node_desc->GetName();
      bool no_task = false;
      bool output_reuse_input = false;
      bool no_padding_continuous_input = false;
      (void)ge::AttrUtils::GetBool(next_node_desc, ge::ATTR_NAME_NOTASK, no_task);
      (void)ge::AttrUtils::GetBool(next_node_desc, ge::ATTR_NAME_OUTPUT_REUSE_INPUT, output_reuse_input);
      (void)ge::AttrUtils::GetBool(next_node_desc, ge::ATTR_NAME_NOPADDING_CONTINUOUS_INPUT,
                                   no_padding_continuous_input);
      const bool is_virtual_op = no_task || output_reuse_input || no_padding_continuous_input;
      if (is_virtual_op) {
        GELOGD("Next node %s has _no_task attribute, %s can't optimize.", next_node_name.c_str(),
                concat_node->GetName().c_str());
        return false;
      }
    }
  }
  return true;
}

bool ConcatNotaskPass::IsNodeOfUnknownGraph(const ge::NodePtr &concat_node) const {
  const auto &owner_graph = concat_node->GetOwnerComputeGraph();
  if (owner_graph == nullptr) {
    return false;
  }
  const auto &src_graph = owner_graph->TryGetExtAttr(kPartSrcGraph, ge::ComputeGraphPtr());
  ge::ComputeGraphPtr root_graph;
  if (src_graph == nullptr) {
    root_graph = ge::GraphUtils::FindRootGraph(owner_graph);
  } else {
    root_graph = ge::GraphUtils::FindRootGraph(src_graph);
  }
  return root_graph->GetGraphUnknownFlag();
}

bool ConcatNotaskPass::LxFusionCheck(const ge::NodePtr &node) const {
  const auto op_desc = node->GetOpDesc();
  return !IsLxFusionMem(op_desc) && !IsLxFusionOp(node);
}

bool ConcatNotaskPass::IsLxFusionMem(const ge::OpDescPtr &op_desc) const {
  std::vector<uint32_t> input_mem_type;
  (void)ge::AttrUtils::GetListInt(op_desc, ge::ATTR_NAME_INPUT_MEM_TYPE_LIST, input_mem_type);
  std::vector<uint32_t> output_mem_type;
  (void)ge::AttrUtils::GetListInt(op_desc, ge::ATTR_NAME_OUTPUT_MEM_TYPE_LIST, output_mem_type);
  for (auto mem_type : input_mem_type) {
    if (mem_type == RT_MEMORY_L1 || mem_type == RT_MEMORY_L2) {
      GELOGD("Node [%s] has lx addr input, not optimize.", op_desc->GetName().c_str());
      return true;
    }
  }
  for (auto mem_type : output_mem_type) {
    if (mem_type == RT_MEMORY_L1 || mem_type == RT_MEMORY_L2) {
      GELOGD("Node [%s] has lx addr output, not optimize.", op_desc->GetName().c_str());
      return true;
    }
  }
  return false;
}

const std::string kLxSlice = "lxslice";
bool ConcatNotaskPass::IsLxFusionOp(const ge::NodePtr &node) const {
  std::string op_name = node->GetName();
  size_t pos = op_name.find(kLxSlice);
  if (pos != std::string::npos) {
    GELOGD("Node [%s] is lxfusion op, can not optimize.", node->GetName().c_str());
    return true;
  }
  return false;
}

void ConcatNotaskPass::SetAttrForConcatNotask(const ge::NodePtr &node) const {
  const auto op_desc = node->GetOpDesc();
  GELOGI("success to set concat attribute for node [%s]", op_desc->GetName().c_str());
  (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_NOTASK, true);
  (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_NOPADDING_CONTINUOUS_INPUT, true);
  (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_OUTPUT_REUSE_INPUT, true);
  (void)ge::AttrUtils::SetInt(op_desc, ge::ATTR_NAME_REUSE_INPUT_ON_DIM_INDEX, 0);

  const auto input_size = node->GetAllInDataAnchorsSize();
  for (uint32_t index = 0; index < input_size; ++index) {
    auto input_anchor = node->GetInDataAnchor(index);
    if (input_anchor == nullptr) {
      continue;
    }
    auto peer_out_anchor = input_anchor->GetPeerOutAnchor();
    if (peer_out_anchor == nullptr) {
      continue;
    }
    auto outupt_idx = peer_out_anchor->GetIdx();
    auto peer_node = peer_out_anchor->GetOwnerNode();
    auto output_tensor_desc = peer_node->GetOpDesc()->MutableOutputDesc(outupt_idx);
    if (output_tensor_desc != nullptr) {
      ge::AttrUtils::SetBool(output_tensor_desc, kATTR_CAN_REUSED_FOR_CONCAT_OPTIMIZE, false);
    }
  }
}

// 输入校验
const int32_t kDeepth = 100;
const std::unordered_set<std::string> kGeDeleteOpType = {
  "Expanddims",
  "Reshape",
  "ReFormat",
  "Squeeze",
  "Unsqueeze",
  "SqueezeV2",
  "UnsqueezeV2",
  "SqueezeV3",
  "UnsqueezeV3",
  "Size",
  "Shape",
  "ShapeN",
  "Rank"
};

bool ConcatNotaskPass::InputCheck(const ge::NodePtr &node) {
  std::set<ge::OutDataAnchorPtr> src_anchors;
  std::set<int64_t> mem_types;
  for (size_t i = 0U; i < node->GetAllInDataAnchors().size(); i++) {
    const auto in_anchor = node->GetAllInDataAnchors().at(i);
    GE_CHECK_NOTNULL(in_anchor);
    const auto pre_out_anchor = in_anchor->GetPeerOutAnchor();
    if (pre_out_anchor == nullptr) {
      continue;
    }
    auto outupt_idx = pre_out_anchor->GetIdx();
    auto pre_node = pre_out_anchor->GetOwnerNode();
    auto pre_op_desc = pre_node->GetOpDesc();

    // 1. 校验Tensor是否满足对齐条件
    if (!CheckTensorAlign(node, i)) {
      GELOGD("concat node [%s] check tensor align failed.", node->GetName().c_str());
      return false;
    }

    // 2. 校验是否存在多个输入来源于相同的输出, 如存在则不满足no task条件
    if (HasSameSourceAnchor(in_anchor, src_anchors)) {
      GELOGD("concat node [%s] has same source anchor.", node->GetName().c_str());
      return false;
    }

    // 3. 校验上游节点类型是否支持no task
    if (!IsPreNodeTypeValid(pre_node)) {
      return false;
    }

    // 4. 校验pre node out anchor Tensor是否可以参与no task优化
    if (!IsPreOutAnchorCanReuseForConcatOptimize(pre_out_anchor)) {
      GELOGD("concat node [%s] pre node [%s] can not reused.", node->GetName().c_str(), pre_node->GetName().c_str());
      return false;
    }

    // 5. 校验pre node out anchor是否也是模型输出, 如果是则不满足no task条件
    if (!IsPreOutAnchorValidMultiRef(pre_out_anchor)) {
      GELOGD("Previous node [%s] connect to netoutput, [%s] can't optimize.", pre_node->GetName().c_str(),
        cur_pro_node_name_.c_str());
      return false;
    }

    // 6、校验输入节点属性
    if (!IsPreNodeAttrValid(pre_op_desc)) {
      return false;
    }

    if (!IsSameInputMemType(pre_op_desc, outupt_idx, mem_types)) {
      GELOGD("Input mem type is not same, [%s] can't optimize.", cur_pro_node_name_.c_str());
      return false;
    }
  }
  return true;
}

bool ConcatNotaskPass::CheckTensorAlign(const ge::NodePtr &node, const size_t input_index) const {
  // 如果只有一个输入, 认为天然满足对齐条件
  if (node->GetAllInDataAnchorsSize() == 1) {
    return true;
  }

  // 大于1个输入的情况下, 需要判断每个输入都满足32B对齐，空tensor认为是不满足对齐条件
  const auto td = node->GetOpDesc()->GetInputDesc(input_index);
  const auto shape_size = td.GetShape().GetShapeSize();
  if (ge::GetSizeByDataType(td.GetDataType()) < 0) {
    GELOGI("Get data type[%s] size less than zero.",
           ge::TypeUtils::DataTypeToSerialString(td.GetDataType()).c_str());
    return false;
  }
  const auto tensor_size = ge::GetSizeInBytes(shape_size, td.GetDataType());
  return ((tensor_size > 0) && (tensor_size % TENSOR_ALIGN_SIZE == 0));
}

// 2. 不能存在多个输入来源于同一个输出, 即同一个输出被Concat多个输入引用
bool ConcatNotaskPass::HasSameSourceAnchor(const ge::InDataAnchorPtr &in_anchor,
                         std::set<ge::OutDataAnchorPtr> &src_anchors) const {
  ge::OutDataAnchorPtr src_anchor = nullptr;
  GetFirstOutAnchorNotInDeleteList(in_anchor, src_anchor, 0);
  const bool has_same_src_anchor = (src_anchors.count(src_anchor) == 1U);
  src_anchors.insert(src_anchor);
  return has_same_src_anchor;
}

// 3. 输入内存必须是可分配内存, 能是用户内存, Const, variable
bool ConcatNotaskPass::IsPreNodeTypeValid(const ge::NodePtr &node) {
  std::string op_type = node->GetType();
  auto input_nodes = node->GetInDataNodes();
  if ((op_type == RESHAPE) && (!input_nodes.empty())) {
    op_type = input_nodes.at(0)->GetType();
  }

  // Hcom算子仅放开盘古场景用到的AllGather算子
  static std::set<std::string> not_support_type = {DATA, REFDATA, VARIABLE, CONSTANTOP, CONSTANT,
                                                   "HcomCollRemoteLookupPaired",
                                                   "HcomCollRemoteUpdatePaired",
                                                   "HcomCollRemoteLookupUniquedAndPaired"};
  if (not_support_type.count(op_type) != 0U) {
    GELOGD("concat node [%s] pre node [%s] opType is %s.", cur_pro_node_name_.c_str(),
      node->GetName().c_str(), op_type.c_str());
    return false;
  }

  return true;
}

// 4. 输入Tensor不能打已Concat no task属性
bool ConcatNotaskPass::IsPreOutAnchorCanReuseForConcatOptimize(const ge::OutDataAnchorPtr out_anchor) const {
  auto peer_node = out_anchor->GetOwnerNode();
  auto outupt_idx = out_anchor->GetIdx();
  auto output_tensor_desc = peer_node->GetOpDesc()->MutableOutputDesc(outupt_idx);
  if (output_tensor_desc == nullptr) {
    return false;
  }
  bool can_reuse = true;
  (void)ge::AttrUtils::GetBool(output_tensor_desc, kATTR_CAN_REUSED_FOR_CONCAT_OPTIMIZE, can_reuse);
  return can_reuse;
}

// 5. 输入不可以同时为模型输出
bool ConcatNotaskPass::IsPreOutAnchorValidMultiRef(const ge::OutDataAnchorPtr out_anchor) const {
  auto in_anchors = out_anchor->GetPeerInDataAnchors();
  if (in_anchors.size() == 1U) {
    return true;
  }

  for (const auto &anchor : in_anchors) {
    if (anchor->GetOwnerNode()->GetType() == NETOUTPUT) {
      return false;
    }
  }
  return true;
}

// 6、输入节点属性校验
bool ConcatNotaskPass::IsPreNodeAttrValid(const ge::OpDescPtr &pre_op_desc) {
 string pre_node_name = pre_op_desc->GetName();
  bool is_continous_input = false;
  bool is_continous_output = false;
  bool is_ref = false;
  bool no_task = false;
  bool output_reuse_input = false;
  bool no_padding_continuous_input = false;
  vector<int64_t> output_index;
  (void)ge::AttrUtils::GetBool(pre_op_desc, ge::ATTR_NAME_CONTINUOUS_INPUT, is_continous_input);
  (void)ge::AttrUtils::GetBool(pre_op_desc, ge::ATTR_NAME_CONTINUOUS_OUTPUT, is_continous_output);
  (void)ge::AttrUtils::GetBool(pre_op_desc, ge::ATTR_NAME_REFERENCE, is_ref);
  (void)ge::AttrUtils::GetListInt(pre_op_desc, ge::ATOMIC_ATTR_OUTPUT_INDEX, output_index);
  (void)ge::AttrUtils::GetBool(pre_op_desc, ge::ATTR_NAME_NOTASK, no_task);
  (void)ge::AttrUtils::GetBool(pre_op_desc, ge::ATTR_NAME_OUTPUT_REUSE_INPUT, output_reuse_input);
  (void)ge::AttrUtils::GetBool(pre_op_desc, ge::ATTR_NAME_NOPADDING_CONTINUOUS_INPUT, no_padding_continuous_input);

  if (is_continous_input || is_continous_output || is_ref) {
    GELOGD("Previous node %s attribute: continuous_input %s, continuous_output %s,"
      " reference %s, node %s can't optimize.",
      pre_node_name.c_str(), is_continous_input ? "true" : "false", is_continous_output ? "true" : "false",
      is_ref ? "true" : "false", cur_pro_node_name_.c_str());
    return false;
  }

  bool is_virtual_op = no_task || output_reuse_input || no_padding_continuous_input;
  if (is_virtual_op) {
    GELOGD("Previous node %s has _no_task attribute, %s can't optimize.", pre_node_name.c_str(),
           cur_pro_node_name_.c_str());
    return false;
  }
  if (!output_index.empty()) {
    GELOGD("Previous node %s has atomic output, %s can not optimize.", pre_node_name.c_str(),
           cur_pro_node_name_.c_str());
    return false;
  }

  return true;
}

// 7. 输入tensor的内存类型要相同
bool ConcatNotaskPass::IsSameInputMemType(const ge::OpDescPtr &pre_op_desc, const size_t outupt_idx,
                         std::set<int64_t> &mem_types) const {
  std::vector<int64_t> output_mem_type;
  int64_t mem_type = RT_MEMORY_HBM;
  (void)ge::AttrUtils::GetListInt(pre_op_desc, ge::ATTR_NAME_OUTPUT_MEM_TYPE_LIST, output_mem_type);
  if (outupt_idx < output_mem_type.size()) {
    if (MemTypeUtils::IsMemoryTypeSpecial(output_mem_type[outupt_idx])) {
      mem_type = output_mem_type[outupt_idx];
    }
  }
  mem_types.insert(mem_type);

  return (mem_types.size() == 1);
}

void ConcatNotaskPass::GetFirstOutAnchorNotInDeleteList(const ge::InDataAnchorPtr &input_anchor,
                                      ge::OutDataAnchorPtr &src_anchor,
                                      int32_t current_deep) const {
  if (current_deep >= kDeepth) {
    return;
  }
  auto peer_out_anchor = input_anchor->GetPeerOutAnchor();
  if (peer_out_anchor == nullptr) {
      return;
  }
  auto peer_node = peer_out_anchor->GetOwnerNode();
  if (peer_node == nullptr) {
      return;
  }
  if (kGeDeleteOpType.count(peer_node->GetType()) != 0) {
    auto in_anchor = peer_node->GetInDataAnchor(0);
    if (in_anchor == nullptr) {
      return;
    }
    GetFirstOutAnchorNotInDeleteList(in_anchor, src_anchor, current_deep + 1);
  } else {
    src_anchor = peer_out_anchor;
  }
  return;
}

REG_PASS_OPTION("ConcatNotaskPass").LEVELS(OoLevel::kO3);
}  // namespace ge

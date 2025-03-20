/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph_optimizer/shape_format_transfer/trans_node_implementation/trans_node_transpose_generator.h"
#include "common/fe_inner_error_codes.h"
#include "common/util/op_info_util.h"
#include "graph/utils/tensor_utils.h"
#include "graph_optimizer/shape_format_transfer/trans_node_manager/trans_node_insertion/trans_node_insertion.h"

namespace fe {
namespace {
const string kInsertedByFe = "_inserted_by_fe";

static const trans_pose_map kTransposeMap = {
    /* dst format is FORMAT_C1HWNCoC0 */
    {CalcStrategyId(ge::FORMAT_NCHW, ge::FORMAT_C1HWNCoC0, kStrategyIdExtDeft), ge::FORMAT_HWCN},
    {CalcStrategyId(ge::FORMAT_NHWC, ge::FORMAT_C1HWNCoC0, kStrategyIdExtDeft), ge::FORMAT_HWCN},
    {CalcStrategyId(ge::FORMAT_HWCN, ge::FORMAT_C1HWNCoC0, kStrategyIdExtDeft), ge::FORMAT_HWCN},
    {CalcStrategyId(ge::FORMAT_C1HWNCoC0, ge::FORMAT_C1HWNCoC0, kStrategyIdExtDeft), ge::FORMAT_HWCN},
    {CalcStrategyId(ge::FORMAT_FRACTAL_NZ, ge::FORMAT_C1HWNCoC0, kStrategyIdExtDeft), ge::FORMAT_HWCN},
    /* dst format is FORMAT_NC1HWC0 */
    {CalcStrategyId(ge::FORMAT_HWCN, ge::FORMAT_NC1HWC0, kStrategyIdExtDeft), ge::FORMAT_NCHW},
    {CalcStrategyId(ge::FORMAT_CHWN, ge::FORMAT_NC1HWC0, kStrategyIdExtDeft), ge::FORMAT_NCHW},
    {CalcStrategyId(ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, kStrategyIdExtDeft), ge::FORMAT_MAX},
    {CalcStrategyId(ge::FORMAT_NHWC, ge::FORMAT_NC1HWC0, kStrategyIdExtDeft), ge::FORMAT_MAX},
    {CalcStrategyId(ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0, kStrategyIdExtDeft), ge::FORMAT_MAX},
    {CalcStrategyId(ge::FORMAT_ND, ge::FORMAT_NC1HWC0, kStrategyIdExtDeft), ge::FORMAT_MAX},
    {CalcStrategyId(ge::FORMAT_FRACTAL_NZ, ge::FORMAT_NC1HWC0, kStrategyIdExtDeft), ge::FORMAT_MAX},
    /* dst format is FORMAT_FRACTAL_Z */
    {CalcStrategyId(ge::FORMAT_NCHW, ge::FORMAT_FRACTAL_Z, kStrategyIdExtThree), ge::FORMAT_HWCN},
    {CalcStrategyId(ge::FORMAT_NHWC, ge::FORMAT_FRACTAL_Z, kStrategyIdExtDeft), ge::FORMAT_NCHW},
    {CalcStrategyId(ge::FORMAT_CHWN, ge::FORMAT_FRACTAL_Z, kStrategyIdExtDeft), ge::FORMAT_NCHW},
    {CalcStrategyId(ge::FORMAT_HWCN, ge::FORMAT_FRACTAL_Z, kStrategyIdExtDeft), ge::FORMAT_MAX},
    {CalcStrategyId(ge::FORMAT_NC1HWC0, ge::FORMAT_FRACTAL_Z, kStrategyIdExtDeft), ge::FORMAT_MAX},
    {CalcStrategyId(ge::FORMAT_FRACTAL_Z, ge::FORMAT_FRACTAL_Z, kStrategyIdExtDeft), ge::FORMAT_MAX},
    {CalcStrategyId(ge::FORMAT_ND, ge::FORMAT_FRACTAL_Z, kStrategyIdExtDeft), ge::FORMAT_MAX},
    {CalcStrategyId(ge::FORMAT_FRACTAL_NZ, ge::FORMAT_FRACTAL_Z, kStrategyIdExtDeft), ge::FORMAT_MAX},
};

Status SetTransposeOrder(ge::Format input_format, ge::Format output_format,
                         const std::map<ge::Format, uint32_t>& format_index_map,
                         const std::vector<std::vector<std::vector<int64_t>>>& perm_value_vector,
                         ge::OpDescPtr op_desc_ptr) {
  auto input_iter = format_index_map.find(input_format);
  if (input_iter == format_index_map.end()) {
    FE_LOGW("Can not find input format %u in format map!", input_format);
    return SUCCESS;
  }
  auto output_iter = format_index_map.find(output_format);
  if (output_iter == format_index_map.end()) {
    FE_LOGW("Can not find output format0 %u in format map!", input_format);
    return SUCCESS;
  }
  if (perm_value_vector.empty()) {
    FE_LOGW("Perm value vector is empty!");
    return SUCCESS;
  }

  if (input_iter->second >= perm_value_vector.size()) {
    FE_LOGW("Index %u is larger than first dimension of Perm vector.", input_iter->second);
    return SUCCESS;
  }

  if (perm_value_vector[input_iter->second].empty()) {
    FE_LOGW("Perm value vector %u is empty!", input_iter->second);
    return SUCCESS;
  }

  if (output_iter->second >= perm_value_vector[input_iter->second].size()) {
    FE_LOGW("Index %u is larger than second dim of Perm vector %u.", output_iter->second, input_iter->second);
    return SUCCESS;
  }

  vector<int64_t> attr_order = perm_value_vector[input_iter->second][output_iter->second];

  // 3D format not set permute attr
  if (attr_order.size() == NCHW_DIMENSION_NUM) {
    if (!(ge::AttrUtils::SetListInt(op_desc_ptr, ge::PERMUTE_ATTR_ORDER, attr_order))) {
      FE_LOGW(
          "Failed to set transpose order for op (name [%s] type [%s]). And the "
          "input format is [%u].",
          op_desc_ptr->GetName().c_str(), op_desc_ptr->GetType().c_str(), input_format);
    }
  }
  if (!(ge::AttrUtils::SetListInt(op_desc_ptr, PERM, attr_order))) {
    FE_LOGW(
        "Failed to set transpose perm for op (name [%s] type [%s]). And the "
        "input format is [%u].",
        op_desc_ptr->GetName().c_str(), op_desc_ptr->GetType().c_str(), input_format);
  }

  return SUCCESS;
}

void SetTransposeOrder(ge::Format input_format, ge::Format output_format, ge::OpDescPtr op_desc_ptr) {
  if (TransNodeBaseGenerator::Is3DFormat(input_format) && TransNodeBaseGenerator::Is3DFormat(output_format)) {
    SetTransposeOrder(input_format, output_format, FORMAT_3D_INDEX_MAP, PERM_VALUE_3D_VECTOR, op_desc_ptr);
  } else {
    SetTransposeOrder(input_format, output_format, FORMAT_INDEX_MAP, PERM_VALUE_VECTOR, op_desc_ptr);
  }
}
} // namespace

TransNodeTransposeGenerator::TransNodeTransposeGenerator(FEOpsKernelInfoStorePtr fe_ops_store_ptr,
                                                         TransInfoPtr trans_info_ptr)
    : TransNodeBaseGenerator(fe_ops_store_ptr, trans_info_ptr) {}

TransNodeTransposeGenerator::~TransNodeTransposeGenerator() {}

Status TransNodeTransposeGenerator::AddTransNode(ge::ComputeGraph &fused_graph, TransInfoPtr trans_info_ptr) {
  trans_info_ptr_ = trans_info_ptr;
  TransformDimsWithFormat(true);
  /* output format and dtype of source node should be the same as permute op's
   * input format and dtype! */
  ge::Format out_format_new_node = trans_info_ptr->dst_in_primary_format;
  int32_t out_sub_format = trans_info_ptr->dst_in_sub_format;

  auto trans_pose = kTransposeMap.find(trans_info_ptr->strategy_id);
  if (trans_pose != kTransposeMap.end()) {
    if (trans_pose->second == ge::FORMAT_MAX) {
      /* In Other Cases, we will not tranform by transpose op */
      out_format_new_node = trans_info_ptr->src_out_primary_format;
      out_sub_format = trans_info_ptr->src_out_sub_format;
    } else {
      out_format_new_node = trans_pose->second;
      out_sub_format = 0;
    }
  }

  return AddOpAndNode(fused_graph, out_format_new_node, out_sub_format, trans_info_ptr->src_out_data_type);
}

void TransNodeTransposeGenerator::GetNewShape(ge::OpDescPtr &op_desc_ptr, ge::Format format, ge::DataType dtype,
                                              ge::GeShape &newshape) {
  ShapeAndFormat output_shape_and_format_info = {trans_info_ptr_->src_out_shape,
                                                 newshape,
                                                 trans_info_ptr_->src_out_primary_format,
                                                 format,
                                                 dtype};
  /* Update output shape of transpose based on it's imple type */
  (void)GetShapeAccordingToFormat(output_shape_and_format_info);

  SetTensorRealDimCountAndNewShape(op_desc_ptr, {trans_info_ptr_->src_out_shape}, newshape);
  SetNewShapeRange(op_desc_ptr, trans_info_ptr_->src_out_range, trans_info_ptr_->dst_in_range);
}

Status TransNodeTransposeGenerator::AddOpAndNode(ge::ComputeGraph &fused_graph, const ge::Format &primary_format,
                                                 const int32_t &sub_format, const ge::DataType &dtype) {
  TransInfoPtr trans_info_ptr = trans_info_ptr_;
  if (trans_info_ptr_->src_out_primary_format == primary_format) {
    FE_LOGD("format %u of %s is equal to format %u of %s.", trans_info_ptr_->src_out_primary_format,
            trans_info_ptr->src_op_desc->GetName().c_str(), primary_format,
            trans_info_ptr->dst_op_desc->GetName().c_str());
    return SUCCESS;
  }
  ge::OpDescPtr op_desc_ptr = CreateBasicOpDescForTransNode(TRANSPOSE);
  FE_CHECK_NOTNULL(op_desc_ptr);

  FE_LOGD("Create [%s] node between [%s] and [%s] successfully!", TRANSPOSE.c_str(),
          trans_info_ptr->src_op_desc->GetName().c_str(), trans_info_ptr->dst_op_desc->GetName().c_str());

  ge::GeShape newshape = trans_info_ptr_->src_out_shape;
  ge::Format input_format = static_cast<ge::Format>(
      ge::GetFormatFromSub(trans_info_ptr_->src_out_primary_format, trans_info_ptr_->src_out_sub_format));
  if (op_desc_ptr->AddInputDesc(TRANSPOSE_INPUT_NAME, ge::GeTensorDesc(trans_info_ptr_->src_out_shape, input_format,
                                                                       trans_info_ptr->src_out_data_type)) != SUCCESS) {
    FE_LOGD("CreateReshapeOp: op [RESHAPE]: add input desc unsuccess.");
    return FAILED;
  }

  ge::Format output_format = static_cast<ge::Format>(ge::GetFormatFromSub(primary_format, sub_format));
  if (op_desc_ptr->AddOutputDesc(TRANSPOSE_OUTPUT_NAME, ge::GeTensorDesc(newshape, output_format, dtype)) != SUCCESS) {
    FE_LOGD("CreateReshapeOp: op [RESHAPE]: add output desc unsuccess.");
    return FAILED;
  }
  /* Set required attr perm first */
  SetTransposeOrder(trans_info_ptr_->src_out_primary_format, primary_format, op_desc_ptr);
  int64_t inserted_by_fe = 1;
  ge::AttrUtils::SetInt(op_desc_ptr, kInsertedByFe, inserted_by_fe);
  (void)SetTensorDescInfo(op_desc_ptr);
  if (!TransNodeCheckSupportedByFormatTune(fused_graph, op_desc_ptr)) {
    FE_LOGW("[GraphOpt][Trans][TransPose] Format %u to %u of op %s to %s is not supported by %s!",
            trans_info_ptr_->src_out_primary_format, trans_info_ptr_->dst_in_primary_format,
            trans_info_ptr_->src_op_desc->GetName().c_str(), trans_info_ptr_->dst_op_desc->GetName().c_str(),
            op_desc_ptr->GetName().c_str());
    return FAILED;
  }
  // insert new op need add attr ATTR_NAME_DATA_DUMP_ORIGIN_OP_NAMES for data dump
  std::vector<std::string> original_names;
  if (!ge::AttrUtils::SetListStr(op_desc_ptr, ge::ATTR_NAME_DATA_DUMP_ORIGIN_OP_NAMES, original_names)) {
    REPORT_FE_ERROR("[GraphOptJdgInst][ShapeTrans][AddOpAndNd] Node[%s]: fail to set attr _datadump_original_op_names.",
                    op_desc_ptr->GetName().c_str());
    return FAILED;
  }

  GetNewShape(op_desc_ptr, primary_format, dtype, newshape);
  SetNodeParallelGroupId(op_desc_ptr, trans_info_ptr_->src_op_desc, trans_info_ptr_->dst_op_desc);
  if (AddEdgesAndFreshTransInfo(fused_graph, op_desc_ptr) != SUCCESS) {
    FE_LOGD("Add edge unsuccess!");
    return FAILED;
  }

  return SUCCESS;
}

}  // namespace fe

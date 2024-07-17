/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/passes/shape_optimize/bitcast_pass.h"

#include <vector>
#include <string>
#include "common/plugin/ge_util.h"
#include "common/checker.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/type_utils.h"

namespace ge {
namespace {
const char *const kAttrNameType = "type";
constexpr int64_t kUnknownSizeByDtype = -1;
const std::unordered_set<ge::DataType> kUnsupportDtypes = {ge::DT_STRING, ge::DT_RESOURCE, ge::DT_STRING_REF,
                                                           ge::DT_UNDEFINED, ge::DT_MAX};

ge::Status CalSizeOfDtypeWithSameUnit(const ge::DataType ori_data_type, const ge::DataType dst_data_type,
                                      int32_t &ori_data_size, int32_t &dst_data_size) {
  ori_data_size = GetSizeByDataType(ori_data_type);
  dst_data_size = GetSizeByDataType(dst_data_type);
  GE_ASSERT_TRUE((ori_data_size != kUnknownSizeByDtype) && (dst_data_size != kUnknownSizeByDtype),
                 "x dtype[%s, size[%d]] or attr dtype[%s, size[%d]] contains size -1, not supported.",
                 ge::TypeUtils::DataTypeToSerialString(ori_data_type).c_str(), ori_data_size,
                 ge::TypeUtils::DataTypeToSerialString(dst_data_type).c_str(), dst_data_size);
  if ((ori_data_size > kDataTypeSizeBitOffset) || (dst_data_size > kDataTypeSizeBitOffset)) {
    ori_data_size = ori_data_size > kDataTypeSizeBitOffset ? (ori_data_size - kDataTypeSizeBitOffset)
                                                           : (ori_data_size * kBitNumOfOneByte);
    dst_data_size = dst_data_size > kDataTypeSizeBitOffset ? (dst_data_size - kDataTypeSizeBitOffset)
                                                           : (dst_data_size * kBitNumOfOneByte);
  }
  return ge::SUCCESS;
}
}  // namespace

Status BitcastPass::Run(NodePtr &node) {
  if (node == nullptr) {
    REPORT_INNER_ERROR("E19999", "Param node is nullptr, check invalid");
    GELOGE(PARAM_INVALID, "[Check][Param] Param [node] must not be null.");
    return PARAM_INVALID;
  }

  OpDescPtr op_desc = node->GetOpDesc();
  if (op_desc == nullptr) {
    REPORT_INNER_ERROR("E19999", "Param op_desc of node is nullptr, check invalid");
    GELOGE(PARAM_INVALID, "[Get][OpDesc] failed, op_desc of node is nullptr");
    return PARAM_INVALID;
  }

  if (node->GetType() != BITCAST) {
    return SUCCESS;
  }

  GELOGD("Bitcast running");
  ge::DataType dst_data_type;
  if (CheckDstDataType(op_desc, dst_data_type) != SUCCESS) {
    return PARAM_INVALID;
  }

  if (CheckOutputShape(op_desc, dst_data_type) != SUCCESS) {
    return PARAM_INVALID;
  }

  auto owner_graph = node->GetOwnerComputeGraphBarePtr();
  GE_ASSERT_NOTNULL(owner_graph);
  if (!owner_graph->GetGraphUnknownFlag()) {
    const auto &output_desc = op_desc->MutableOutputDesc(0);
    GE_ASSERT_NOTNULL(output_desc);
    ge::TensorUtils::SetReuseInput(*output_desc, true);
    ge::TensorUtils::SetReuseInputIndex(*output_desc, 0);
  }
  return ge::SUCCESS;
}

Status BitcastPass::CheckDstDataType(const OpDescPtr op_desc, ge::DataType &dst_data_type) const {

  if (!ge::AttrUtils::GetDataType(op_desc, kAttrNameType, dst_data_type)) {
    REPORT_CALL_ERROR("E19999", "Get Attr:%s of op:%s(%s) failed",
                      kAttrNameType, op_desc->GetName().c_str(), op_desc->GetType().c_str());
    GELOGE(PARAM_INVALID, "[Get][Attr] %s of op:%s(%s) failed",
           kAttrNameType, op_desc->GetName().c_str(), op_desc->GetType().c_str());
    return PARAM_INVALID;
  }
  if (kUnsupportDtypes.count(dst_data_type) > 0) {
    REPORT_INNER_ERROR("E19999", "Param dst_data_type:%d check invalid, op:%s(%s)",
                       dst_data_type, op_desc->GetName().c_str(), op_desc->GetType().c_str());
    GELOGE(PARAM_INVALID, "[Check][Param] dst_data_type[%s] is not valid, op:%s(%s)",
           TypeUtils::DataTypeToSerialString(dst_data_type).c_str(),
           op_desc->GetName().c_str(), op_desc->GetType().c_str());
    return PARAM_INVALID;
  }

  if (op_desc->GetOutputDescPtr(0) == nullptr) {
    REPORT_INNER_ERROR("E19999", "Index 0 ouput desc of op:%s(%s) not exist, check invalid",
                       op_desc->GetName().c_str(), op_desc->GetType().c_str());
    GELOGE(PARAM_INVALID, "[Get][OutputDescPtr] Index 0 ouput desc of op:%s(%s) not exist.",
           op_desc->GetName().c_str(), op_desc->GetType().c_str());
    return PARAM_INVALID;
  }
  if (op_desc->GetOutputDescPtr(0)->GetDataType() != dst_data_type) {
    REPORT_INNER_ERROR("E19999", "Index 0 ouput desc of op:%s(%s), it't data type:%s not equal to dst_data_type:%s, "
                       "check invalid", op_desc->GetName().c_str(), op_desc->GetType().c_str(),
                       TypeUtils::DataTypeToSerialString(dst_data_type).c_str(),
                       TypeUtils::DataTypeToSerialString(op_desc->GetOutputDescPtr(0)->GetDataType()).c_str());
    GELOGE(PARAM_INVALID, "[Check][Param] dst_data_type[%s] is not equal to output_data_type[%s], op:%s(%s).",
           TypeUtils::DataTypeToSerialString(dst_data_type).c_str(),
           TypeUtils::DataTypeToSerialString(op_desc->GetOutputDescPtr(0)->GetDataType()).c_str(),
           op_desc->GetName().c_str(), op_desc->GetType().c_str());
    return PARAM_INVALID;
  }
  return SUCCESS;
}

Status BitcastPass::CheckOutputShape(const OpDescPtr op_desc, const ge::DataType dst_data_type) {
  const GeTensorDescPtr &input_tensor_desc = op_desc->MutableInputDesc(0);
  const GeTensorDescPtr &output_tensor_desc = op_desc->MutableOutputDesc(0);
  if (input_tensor_desc == nullptr) {
    REPORT_INNER_ERROR("E19999", "Index 0 input desc of op:%s(%s) not exist, check invalid",
                       op_desc->GetName().c_str(), op_desc->GetType().c_str());
    GELOGE(PARAM_INVALID, "[Check][Param] input_tensor_desc(index:0) of op:%s(%s) must not be null.",
           op_desc->GetName().c_str(), op_desc->GetType().c_str());
    return PARAM_INVALID;
  }

  // get origin data_type and shape
  ge::DataType ori_data_type = input_tensor_desc->GetDataType();
  if (kUnsupportDtypes.count(ori_data_type) > 0) {
    REPORT_INNER_ERROR("E19999", "ori_data_type:%d of index 0 input desc in op:%s(%s), "
                       "check invalid",
                       ori_data_type, op_desc->GetName().c_str(), op_desc->GetType().c_str());
    GELOGE(PARAM_INVALID, "[Check][Param] ori_data_type[%s] of input desc(index 0) in op:%s(%s) is not valid.",
           TypeUtils::DataTypeToSerialString(ori_data_type).c_str(),
           op_desc->GetName().c_str(), op_desc->GetType().c_str());
    return PARAM_INVALID;
  }

  if (ori_data_type == dst_data_type) {
    GELOGW("Origin data type is equal to dest data type.");
    return SUCCESS;
  }

  BitcastPass::kVecInt64 dim_vec(input_tensor_desc->GetShape().GetDims());
  if (CalcAndUpdateShape(dim_vec, ori_data_type, dst_data_type) != SUCCESS) {
    GELOGE(PARAM_INVALID, "[Call][CalcAndUpdateShape] failed.");
    return PARAM_INVALID;
  }

  if (dim_vec != output_tensor_desc->GetShape().GetDims()) {
    REPORT_INNER_ERROR("E19999", "Shape:%s of index 0 output desc in op:%s(%s), different from expect shape:%s ,"
                       "check invalid",
                       ToString(output_tensor_desc->GetShape().GetDims()).c_str(),
                       op_desc->GetName().c_str(), op_desc->GetType().c_str(), ToString(dim_vec).c_str());
    GELOGE(PARAM_INVALID, "[Check][Param] Shape:%s of index 0 output desc in op:%s(%s), different from expect shape:%s",
           ToString(output_tensor_desc->GetShape().GetDims()).c_str(),
           op_desc->GetName().c_str(), op_desc->GetType().c_str(), ToString(dim_vec).c_str());
    return PARAM_INVALID;
  }

  return SUCCESS;
}

Status BitcastPass::CalcAndUpdateShape(BitcastPass::kVecInt64 &dim_vec, ge::DataType ori_data_type,
                                       ge::DataType dst_data_type) const {
  int32_t ori_data_size = kUnknownSizeByDtype;
  int32_t dst_data_size = kUnknownSizeByDtype;
  GE_ASSERT_SUCCESS(CalSizeOfDtypeWithSameUnit(ori_data_type, dst_data_type, ori_data_size, dst_data_size));

  if (ori_data_size == dst_data_size) {
    return SUCCESS;
  } else if (ori_data_size > dst_data_size) {
    GE_ASSERT_TRUE(ori_data_size % dst_data_size == 0,
                   "[Check][Param] size:%d of input dtype:%s is not divisible by size:%d of target dtype:%s.",
                   ori_data_size, TypeUtils::DataTypeToSerialString(ori_data_type).c_str(), dst_data_size,
                   TypeUtils::DataTypeToSerialString(dst_data_type).c_str());
    dim_vec.push_back(ori_data_size / dst_data_size);
    return SUCCESS;
  } else {
    GE_ASSERT_TRUE(!dim_vec.empty(),
                   "Bitcast input is scalar, input dtype[%s], target dtype[%s], can not squeeze any more.",
                   ge::TypeUtils::DataTypeToSerialString(ori_data_type).c_str(),
                   ge::TypeUtils::DataTypeToSerialString(dst_data_type).c_str());

    GE_ASSERT_TRUE(dst_data_size % ori_data_size == 0,
                   "[Check][Param] size:%d of target dtype:%s is not divisible by size:%d of input dtype:%s.",
                   dst_data_size, TypeUtils::DataTypeToSerialString(dst_data_type).c_str(), ori_data_size,
                   TypeUtils::DataTypeToSerialString(ori_data_type).c_str());

    GE_ASSERT_TRUE((dim_vec.back() == ge::UNKNOWN_DIM) || (dim_vec.back() == (dst_data_size / ori_data_size)),
                   "last dim[%ld] of input shape is neither equal to -1, neither to(target dtype[%s, size[%d]] / input "
                   "dtype[%s, size[%d]]).",
                   dim_vec.back(), ge::TypeUtils::DataTypeToSerialString(dst_data_type).c_str(), dst_data_size,
                   ge::TypeUtils::DataTypeToSerialString(ori_data_type).c_str(), ori_data_size);
    dim_vec.pop_back();
  }
  return SUCCESS;
}
} // namespace ge

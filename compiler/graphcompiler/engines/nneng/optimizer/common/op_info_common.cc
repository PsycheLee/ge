/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/op_info_common.h"
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>
#include "common/configuration.h"
#include "common/fe_inner_attr_define.h"
#include "common/fe_type_utils.h"
#include "common/unknown_shape_util.h"
#include "common/graph/fe_graph_utils.h"
#include "platform/platform_info.h"
#include "common/platform_utils.h"
#include "common/scope_allocator.h"
#include "expand_dimension.h"
#include "graph/ge_context.h"
#include "graph/utils/op_desc_utils.h"
#include "register/graph_optimizer/fusion_common/unknown_shape_utils.h"
#include "ops_store/ops_kernel_manager.h"
#include "graph/utils/op_type_utils.h"
#include "graph_optimizer/json_parser/fatbin_info.h"
namespace fe {
std::mutex run_info_map_mutex;
std::mutex graph_attr_mutex;
std::unordered_map<std::string, RunInfoPtr> run_info_map;

namespace {
const uint32_t CHECK_WEIGHT_MAX_COUNT = 100;
const std::unordered_set<std::string> kNonComputeNodeTypeSet {
        DATA, REFDATA, VARIABLE, NETOUTPUT, CONSTANT, CONSTANTOP, OP_TYPE_PLACE_HOLDER, OP_TYPE_END};

const std::unordered_set<ge::Format> kSupportedTransType = {ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ,
                                                            ge::FORMAT_ND_RNN_BIAS, ge::FORMAT_FRACTAL_ZN_RNN};

const std::unordered_set<ge::DataType> kComplexDtypeSet = {ge::DT_COMPLEX32, ge::DT_COMPLEX64, ge::DT_COMPLEX128};

// {c0_value, bit_value}: c0_value = 2 ^ (bit_value - 1)
const std::map<int64_t, int32_t> kC0PowerMap = {{1, 1}, {2, 2}, {4, 3}, {8, 4}, {16, 5},
                                                {32, 6}, {64, 7}, {128, 8}, {256, 9}};
}

bool IsDynamicInputOrOutput(const InputOrOutputInfoPtr& input_output_info) {
  return input_output_info->GetParamType() == OpParamType::DYNAMIC;
}

bool CheckInputSubString(const std::string& op_desc_input_name, const std::string& info_input_name) {
  size_t length_of_info_input_name = info_input_name.length();
  size_t length_of_op_desc_input_name = op_desc_input_name.length();
  if (length_of_info_input_name > length_of_op_desc_input_name) {
    return false;
  } else {
    /* LengthOfInfoInputName less than length_of_op_desc_input_name */
    if (op_desc_input_name.substr(0, length_of_info_input_name) == info_input_name) {
      /* Get from the first char after "infoInputName"
       * to the end of op_desc_input_name */
      std::string rest = op_desc_input_name.substr(length_of_info_input_name);
      if (rest.empty()) {
        return true;
      }
      if (StringUtils::IsInteger(rest)) {
        return true;
      } else {
        /* In other cases, we consider this input name of op_desc is illegal.
         * Digits should only appears at the end of name
         * as index. */
        FE_LOGW("Illegal input name [%s] in opdesc during comparison with input name [%s].", op_desc_input_name.c_str(),
                info_input_name.c_str());
        return false;
      }
    } else {
      return false;
    }
  }
}

void CheckSpecialCases(const std::vector<InputOrOutputInfoPtr>& input_or_output_info, IndexNameMap& index_name_map,
                       uint32_t index, uint32_t op_desc_input_or_output_size, bool& has_found) {
  if (input_or_output_info.size() == 1 && input_or_output_info[0]->GetParamType() == DYNAMIC) {
    has_found = true;
    index_name_map[index] = input_or_output_info[0]->GetName();
  }
  if (!has_found) {
    size_t optional_count = 0;
    // Find the count of input or output whose parameter type is optional
    for (size_t loop = 0; loop < input_or_output_info.size(); loop++) {
      if (input_or_output_info[loop]->GetParamType() == OPTIONAL) {
        if (CheckSizetAddOverFlow(optional_count, 1) != SUCCESS) {
          REPORT_FE_ERROR("[GraphOpt][Setcheck][ChkSplCases] The addition between [%lu] and 1 is overflow.",
                          optional_count);
          return;
        }
        optional_count++;
      }
    }
    // If more than one optional input or output is found, can not decide which
    // one should be choose.
    if ((op_desc_input_or_output_size >= input_or_output_info.size() - optional_count) &&
        (op_desc_input_or_output_size <= input_or_output_info.size())) {
      for (auto const& ele : input_or_output_info) {
        uint32_t index_in_op_kernel = ele->GetIndex();
        if (index == index_in_op_kernel) {
          has_found = true;
          index_name_map[index] = ele->GetName();
          break;
        }
      }
    }
  }
}

Status GetInputIndexNameMap(const ge::OpDesc &op_desc, const OpKernelInfo &op_kernel_info,
                            IndexNameMap &input_map) {
  const std::vector<InputOrOutputInfoPtr>& input_info = op_kernel_info.GetAllInputInfo();
  size_t input_size_in_op_kernel = input_info.size();
  if (input_size_in_op_kernel == 0) {
    return fe::SUCCESS;
  }
  auto input_desc_size = op_desc.GetAllInputsSize();
  for (size_t i = 0; i < input_desc_size; i++) {
    std::string op_desc_input_name = op_desc.GetInputNameByIndex(i);
    FE_LOGD("Op[name:%s,type:%s] op desc index is %zu, desc name is %s.",
            op_desc.GetName().c_str(),
            op_desc.GetType().c_str(), i, op_desc_input_name.c_str());
    bool has_found = false;

    for (auto const& ele : input_info) {
      std::string info_input_name = ele->GetName();
      if ((!IsDynamicInputOrOutput(ele) && op_desc_input_name == info_input_name) ||
          (IsDynamicInputOrOutput(ele) && CheckInputSubString(op_desc_input_name, info_input_name))) {
        has_found = true;
        input_map[i] = info_input_name;
        break;
      }
    }
    // Now op node info is not created by IR, so many node name is none or is
    // wrong. Fix this problem by match the input count with the input count in op kernel info
    bool input_size_match_flag =
        (input_desc_size == input_size_in_op_kernel ||
         (input_desc_size == input_size_in_op_kernel - 1 && op_kernel_info.GetOpStoreImplType() == EN_IMPL_PLUGIN_TBE));
    if (!has_found && (input_size_match_flag)) {
      for (auto const& ele : input_info) {
        uint32_t index = ele->GetIndex();
        if (index == i) {
          has_found = true;
          input_map[i] = ele->GetName();
          break;
        }
      }
    }
    if (!has_found) {
      CheckSpecialCases(input_info, input_map, i, op_desc.GetAllInputsSize(), has_found);
    }
    if (!has_found) {
      FE_LOGI("Input name[%s] index %zu is not found in kernel of [%s]. "
              "Size in Opdesc is [%zu] and in kernel is [%zu].",
              op_desc_input_name.c_str(), i, op_kernel_info.GetOpType().c_str(), op_desc.GetAllInputsSize(),
              input_info.size());
      return fe::FAILED;
    }
  }
  return fe::SUCCESS;
}

Status GetOutputIndexNameMap(const ge::OpDesc &op_desc, const OpKernelInfo &op_kernel_info, IndexNameMap &output_map) {
  const std::vector<InputOrOutputInfoPtr>& output_info = op_kernel_info.GetAllOutputInfo();
  size_t output_size_in_op_kernel = output_info.size();
  if (output_size_in_op_kernel == 0) {
    return fe::SUCCESS;
  }
  for (size_t i = 0; i < op_desc.GetAllOutputsDescSize(); i++) {
    std::string op_desc_output_name = op_desc.GetOutputNameByIndex(i);
    FE_LOGD("Op[name:%s,type:%s] op desc index is %zu, desc name is %s.",
            op_desc.GetName().c_str(), op_desc.GetType().c_str(), i, op_desc_output_name.c_str());
    bool has_found = false;
    auto output0_op_kernel_info = output_info[0];
    if (output_size_in_op_kernel == 1 && output_info[0]->GetParamType() == DYNAMIC) {
      has_found = true;
      output_map[i] = output0_op_kernel_info->GetName();
      continue;
    }
    for (auto const& ele : output_info) {
      std::string info_output_name = ele->GetName();
      if ((!IsDynamicInputOrOutput(ele) && op_desc_output_name == info_output_name) ||
          (IsDynamicInputOrOutput(ele) && CheckInputSubString(op_desc_output_name, info_output_name))) {
        has_found = true;
        output_map[i] = info_output_name;
        break;
      }
    }
    // Now op node info is not created by IR, so many node name is none or is wrong.
    // Fix this problem by match the input count with the input count in op kernel info
    if (!has_found && op_desc.GetOutputsSize() == output_info.size()) {
      for (auto const& ele : output_info) {
        uint32_t index = ele->GetIndex();
        if (index == i) {
          has_found = true;
          output_map[i] = ele->GetName();
          break;
        }
      }
    }
    if (!has_found) {
      CheckSpecialCases(output_info, output_map, i, op_desc.GetAllOutputsDescSize(), has_found);
    }
    if (!has_found) {
      FE_LOGI("Output name[%s] index %zu is not found in kernel of [%s]. "
              "Size in Opdesc is [%u] and in kernel is [%zu].",
              op_desc_output_name.c_str(), i, op_kernel_info.GetOpType().c_str(), op_desc.GetAllOutputsDescSize(),
              output_info.size());
      return fe::FAILED;
    }
  }
  return fe::SUCCESS;
}

Status GetInputOutputNameMap(const ge::OpDesc &op_desc, const OpKernelInfoPtr &op_kernel_info_ptr,
                             IndexNameMap &input_map, IndexNameMap &output_map) {
  // feed all inputs to TbeOpInfo
  FE_CHECK(op_kernel_info_ptr == nullptr,
           REPORT_FE_ERROR("[GraphOpt][Setcheck][GetInOutNm] opKernelInfoPtr is nullptr."),
           return FAILED);

  if (GetInputIndexNameMap(op_desc, *op_kernel_info_ptr, input_map) != SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][Setcheck][GetInOutNm] Failed to get input index name map for op %s.",
                    op_desc.GetName().c_str());
    return FAILED;
  }

  if (GetOutputIndexNameMap(op_desc, *op_kernel_info_ptr, output_map) != SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][Setcheck][GetInOutNm] Failed to get output index name map for op %s.",
                    op_desc.GetName().c_str());
    return FAILED;
  }
  return SUCCESS;
}

Status GetOutputNameMap(const ge::OpDesc& op_desc, const OpKernelInfoPtr& op_kernel_info_ptr,
                        IndexNameMap& output_map) {
  FE_CHECK(op_kernel_info_ptr == nullptr, REPORT_FE_ERROR("[GraphOpt][Setcheck][GetOutNm] opKernelInfoPtr is nullptr"),
           return FAILED);
  if (GetOutputIndexNameMap(op_desc, *op_kernel_info_ptr, output_map) != SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][Setcheck][GetOutNm] Failed to GetOutputIndexNameMap for op %s.",
                    op_desc.GetName().c_str());
    return FAILED;
  }
  return SUCCESS;
}

bool GetInputOutputNameMap(const ge::NodePtr &node, const OpKernelInfoPtr &op_kernel_info_ptr,
                           IndexNameMap &input_map, IndexNameMap &output_map, UnSupportedReason &reason) {
  ge::OpDescPtr op_desc_ptr = node->GetOpDesc();
  ge::OpDesc &op_desc = *(op_desc_ptr.get());
  FE_CHECK(op_kernel_info_ptr == nullptr, FE_LOGI("opKernelInfoPtr must not be nullptr"), return false);
  if (GetInputIndexNameMap(op_desc, *(op_kernel_info_ptr.get()), input_map) != SUCCESS) {
    reason.reason = "the inputs in op desc and inputs in op information library are not matched";
    reason.reason_id = static_cast<uint64_t>(OpNotSupportedReasonID::EN_INPUTS_NUM_NOT_MATCH);
    FE_LOGW("[ChkSpt][GetInputName]Failed to GetInputIndexNameMap for op %s.", op_desc.GetName().c_str());
    return false;
  }

  if (GetOutputIndexNameMap(op_desc, *(op_kernel_info_ptr.get()), output_map) != SUCCESS) {
    reason.reason = "the outputs in op desc and outputs in op information library are not matched";
    reason.reason_id = static_cast<uint64_t>(OpNotSupportedReasonID::EN_OUTPUTS_NUM_NOT_MATCH);
    FE_LOGW("[ChkSpt][GetOutputName]Failed to GetOutputIndexNameMap for op %s.", op_desc.GetName().c_str());
    return false;
  }
  return true;
}

void ExpandDimension(const ge::Format &origin_format, const ge::Format &format, const string &reshape_type,
                     ge::GeShape &shape, const ge::GeTensorDescPtr tensor_desc) {
  int64_t reshape_type_mask = 0;
  (void)transformer::ExpandDimension::GenerateReshapeType(origin_format, format, shape.GetDimNum(),
                                                          reshape_type, reshape_type_mask);
  if (tensor_desc != nullptr) {
    (void)ge::AttrUtils::SetInt(tensor_desc, ge::ATTR_NAME_RESHAPE_TYPE_MASK, reshape_type_mask);
  }
  transformer::ExpandDimension::ExpandDims(reshape_type_mask, shape);
}

void ExpandDimension(const ge::Format &origin_format, const ge::Format &format, const string &reshape_type,
                     const ge::GeShape &origin_shape, ge::GeShape &shape, const ge::GeTensorDescPtr tensor_desc) {
  int64_t reshape_type_mask = 0;
  (void)transformer::ExpandDimension::GenerateReshapeType(origin_format, format, origin_shape.GetDimNum(),
                                                          reshape_type, reshape_type_mask);
  if (tensor_desc != nullptr) {
    (void)ge::AttrUtils::SetInt(tensor_desc, ge::ATTR_NAME_RESHAPE_TYPE_MASK, reshape_type_mask);
  }
  if (reshape_type_mask == 0) {
    shape = origin_shape;
  } else {
    transformer::ExpandDimension::ExpandDims(reshape_type_mask, origin_shape, shape);
  }
}

void GetReshapeAxisValueByName(const ge::Format &origin_format, const ge::GeShape &shape,
                               char axic_name, ge::GeTensorDesc &tensor_desc) {
  int64_t reshape_type_mask = -1;
  if (!ge::AttrUtils::GetInt(tensor_desc, ge::ATTR_NAME_RESHAPE_TYPE_MASK, reshape_type_mask)) {
    return;
  }
  auto c_dim = transformer::ExpandDimension::GetReshapeAxicValueByName(reshape_type_mask,
                                                                       axic_name,
                                                                       shape,
                                                                       origin_format);
  FE_LOGD("GetReshapeAxisValueByName get_cdim = %ld.", c_dim);
  (void)ge::AttrUtils::SetInt(tensor_desc, fe::ATTR_NAME_RESHAPE_CXVALUE, c_dim);
}

int64_t GetAxisValueByName(char axic_name, ge::GeTensorDesc &tensor_desc) {
  int64_t c_dim = -1;
  auto idx = transformer::ExpandDimension::GetAxisIndexByName(axic_name, tensor_desc.GetOriginFormat());
  if (idx == -1) {
    return c_dim;
  }
  return tensor_desc.GetOriginShape().GetDim(idx);
}

Status GetDefaultReshapeType(const ge::Format& original_format, size_t old_dims_size, std::string& reshape_type) {
  bool ret = transformer::ExpandDimension::GetDefaultReshapeType(original_format, old_dims_size, reshape_type);
  return ret ? SUCCESS : FAILED;
}

Status GetShapeAccordingToFormat(ShapeAndFormat &shape_and_format) {
  shape_and_format.new_shape = shape_and_format.old_shape;
  if (static_cast<ge::Format>(ge::GetPrimaryFormat(shape_and_format.old_format)) ==
      static_cast<ge::Format>(ge::GetPrimaryFormat(shape_and_format.new_format))) {
    FE_LOGD("Origin format and format is same, no need to transfer shape");
    return SUCCESS;
  }
  if (shape_and_format.old_shape.IsUnknownDimNum()) {
    FE_LOGD("Do not need to do shape transformation for unknown rank case.");
    return SUCCESS;
  }
  int64_t c0_value = 0;
  if (ge::HasC0Format(shape_and_format.new_format)) {
    c0_value = ge::GetC0Value(shape_and_format.new_format);
  }
  ge::Format format = shape_and_format.new_format;
  if (shape_and_format.group_count > GROUPS_DEFAULT_VALUE) {
    format = static_cast<ge::Format>(ge::GetFormatFromSub(static_cast<int32_t>(format),
                                                          static_cast<int32_t>(shape_and_format.group_count)));
  }

  transformer::ExtAxisValue ext_axis = {shape_and_format.extra_attr.input_size, shape_and_format.extra_attr.hidden_size,
      shape_and_format.extra_attr.state_size,
      transformer::TransferShapeUtils::GetM0ByDtype(shape_and_format.current_data_type)};
  int32_t c0_bit = GetC0BitValFromC0(c0_value);
  format = static_cast<ge::Format>(ge::GetFormatFromC0(format, c0_bit));
  bool ret = TransformerShape::TransferShape(shape_and_format.old_format, format, shape_and_format.current_data_type,
                                             ext_axis, shape_and_format.old_shape, shape_and_format.new_shape);
  return ret ? SUCCESS : FAILED;
}

bool IsAxisAligned(const int64_t &dim_value, const int64_t &aligned_value) {
  if (aligned_value == 0) {
    return false;
  }
  return dim_value % aligned_value == 0;
}

int64_t GetC0ValByDataType(const ge::DataType &data_type) {
  return transformer::TransferShapeUtils::GetC0ByDtype(data_type);
}

bool IsAxisC0Aligned(const ge::DataType &dtype, const int64_t &dim_value) {
  int64_t c0 = GetC0ValByDataType(dtype);
  return IsAxisAligned(dim_value, c0);
}

int64_t GetC0ValByOpDescAndDtype(const ge::OpDescPtr &op_desc, const ge::DataType &dtype) {
  if (dtype == ge::DT_FLOAT && PlatformUtils::Instance().IsEnableCubeHighPrecision()) {
    auto cube_op_list = Configuration::Instance(AI_CORE_NAME).GetFp16OpTypeList();
    if (cube_op_list.count(op_desc->GetType()) > 0) {
      return SHAPE_NUMBER_8;
    } else {
      return SHAPE_NUMBER_16;
    }
  }
  return GetC0ValByDataType(dtype);
}

int32_t GetC0BitValFromC0(const int64_t &c0) {
  int32_t c0_bit = 0;
  auto iter = kC0PowerMap.find(c0);
  if (iter != kC0PowerMap.end()) {
    c0_bit = iter->second;
  }
  return c0_bit;
}

int32_t GetC0BitByDataType(const ge::DataType &data_type) {
  int64_t c0_val = GetC0ValByDataType(data_type);
  return GetC0BitValFromC0(c0_val);
}

ge::Format ModifyC0Format(const ge::Format &format, const ge::DataType &new_dtype) {
  int32_t new_c0_bit = GetC0BitByDataType(new_dtype);
  return static_cast<ge::Format>(ge::GetFormatFromC0(format, new_c0_bit));
}

string GetShapeDims(const ge::GeShape &shape) {
  std::vector<int64_t> dims = shape.GetDims();
  return GetShapeDims(dims);
}

string GetShapeDims(const std::vector<int64_t> &shape_vec) {
  string dim_string;
  size_t size = shape_vec.size();
  for (size_t i = 0; i != size; ++i) {
    dim_string += std::to_string(shape_vec[i]);
    if (i != size - 1) {
      dim_string += ", ";
    }
  }
  return dim_string;
}

bool CheckVirtualSoftsyncOp(const OpKernelInfoPtr &op_kernel_ptr, const ge::OpDescPtr &op_desc_ptr) {
  bool virtual_env = Configuration::Instance(AI_CORE_NAME).IsEnableVirtualType();
  bool is_soft_sync_op = op_kernel_ptr->IsSoftSyncOp();
  bool is_dynamic_shape = UnknownShapeUtils::IsUnknownShapeOp(*op_desc_ptr);
  return (virtual_env && !is_dynamic_shape && is_soft_sync_op);
}

void CheckStridedReadInConv2d(const vector<ge::NodePtr> &conv_nodes, vector<ge::NodePtr> &fusion_nodes) {
  for (const auto &fusion_node : fusion_nodes) {
    if (fusion_node->GetType() == STRIDEDREAD) {
      return;
    }
  }
  for (const auto &conv2d_node : conv_nodes) {
    auto conv2d_in_nodes = conv2d_node->GetInDataNodes();
    if (!conv2d_in_nodes.empty()) {
      if (conv2d_in_nodes.at(0)->GetType() == STRIDEDREAD) {
        fusion_nodes.emplace_back(conv2d_in_nodes.at(0));
      }
    }
  }
}

/*
 * @brief: check if is TVM type op
 * @param [in] node: node
 * @return bool: check result
 */
bool IsTbeOp(ge::NodePtr node) {
  FE_CHECK((node == nullptr),
           REPORT_FE_ERROR("[SubGraphOpt][UbFusion][IsTbeOP] null node in judging AICoreOp"), return false);
  int64_t type = 0;
  (void)ge::AttrUtils::GetInt(node->GetOpDesc(), ge::ATTR_NAME_IMPLY_TYPE, type);
  const bool res = (type == static_cast<int64_t>(domi::ImplyType::TVM));
  if (!res) {
    FE_LOGD("Op [%s] is not tbe op.", node->GetName().c_str());
    return false;
  }
  return true;
}

/*
 * @brief: get the optype of a node
 * @param [in] node: graph node
 * @param [out] op_type: type represent by string
 * @return bool: get op type ok or not
 */
bool GetOpAttrType(const ge::NodePtr &node, string &op_type, const bool use_op_type) {
  string name = node->GetName();
  if (use_op_type) {
    op_type = node->GetType();
    return true;
  }
  if (!ge::AttrUtils::GetStr(node->GetOpDesc(), kOpPattern, op_type)) {
    FE_LOGD("Node[%s] get pattern unsuccessful.", name.c_str());
    return false;
  }

  if (op_type.empty()) {
    REPORT_FE_ERROR("[SubGraphOpt][UbFusion][GetOpAttrType] optype is empty for node name [%s].", name.c_str());
    return false;
  }
  return true;
}

bool IsFusedOp(const ge::NodePtr &node) {
  int64_t scope_id = 0;
  return ScopeAllocator::GetScopeAttr(node->GetOpDesc(), scope_id);
}

bool IsThread1Node(const ge::NodePtr &node) {
  if (node == nullptr || node->GetOpDesc() == nullptr) {
    return false;
  }
  ge::NodePtr thread1_node = node->GetOpDesc()->TryGetExtAttr<ge::NodePtr>(kAttrThread1Node, nullptr);
  if (thread1_node != nullptr) {
    FE_LOGD("Thread1 node of op[%s, %s] is not null.", node->GetName().c_str(), node->GetType().c_str());
    return true;
  }
  return false;
}

bool NeedIgnoreOp(const ge::NodePtr &node, const bool use_op_type) {
  (void)use_op_type;
  FE_CHECK((node == nullptr),
           REPORT_FE_ERROR("[SubGraphOpt][UbFusion][NeedIgnOp] null node in judging ValidOp"), return false);
  auto node_type = node->GetType();
  if (node_type == OP_TYPE_PLACE_HOLDER || node_type == OP_TYPE_END) {
    return true;
  }
  bool no_task = false;
  (void)ge::AttrUtils::GetBool(node->GetOpDesc(), ge::ATTR_NAME_NOTASK, no_task);
  if (no_task) {
    return false;
  }
  // TBE core, fused pattern and hasn't fused op can not be ignore
  if (!IsTbeOp(node)) {
    FE_LOGD("Node [%s] is not tbe op, and will be skipped ub fusion.", node->GetName().c_str());
    return true;
  }

  if (IsFusedOp(node)) {
    FE_LOGD("This node[%s] has been fused.", node->GetName().c_str());
    return true;
  }
  bool stc_to_dyn_soft_sync = false;
  (void)ge::AttrUtils::GetBool(node->GetOpDesc(), kStaticToDynamicSoftSyncOp, stc_to_dyn_soft_sync);
  bool stc_tiling_depend = false;
  (void)ge::AttrUtils::GetBool(node->GetOpDesc(), kDynamicTilingDependOp, stc_tiling_depend);
  if (stc_to_dyn_soft_sync || stc_tiling_depend) {
    FE_LOGD("Node [%s] is soft sync or stc_tiling_depend op, not support fusion.", node->GetName().c_str());
    return true;
  }
  return false;
}

bool IsPlaceOrEnd(const std::string& op_type) {
  return PLACE_OR_END_SET.count(op_type) > 0 ? true : false;
}

bool IsNoTaskOp(const ge::NodePtr &node) {
  bool no_task = false;
  (void)ge::AttrUtils::GetBool(node->GetOpDesc(), ge::ATTR_NAME_NOTASK, no_task);
  return no_task;
}

bool CheckVirtualOp(const ge::OpDescPtr op_desc_ptr) {
  bool no_task = false;
  (void)ge::AttrUtils::GetBool(op_desc_ptr, ge::ATTR_NAME_NOTASK, no_task);
  return no_task;
}

bool IsNd(const ge::Format& format) { return format == ge::FORMAT_ND; }

bool IsSupportedTransType(const ge::Format& ori_format, const ge::Format& final_format) {
  if (kSupportedTransType.count(final_format) != 0 ||
      (ori_format == ge::FORMAT_ND && final_format == ge::FORMAT_FRACTAL_Z)) {
    return true;
  }
  return false;
}

bool CheckOpConstOrVariableInOriGraph(const ge::OpDescPtr &op_desc) {
  string op_type = op_desc->GetType();
  if (op_type == fe::CONSTANT || op_type == fe::CONSTANTOP || op_type == fe::VARIABLE) {
    return true;
  }

  return false;
}

ge::Format GetCurOpOriginFormat(const ge::GeTensorDesc& cur_tensor_desc) {
  auto cur_format = static_cast<ge::Format>(ge::GetPrimaryFormat(cur_tensor_desc.GetFormat()));
  if (cur_format == ge::FORMAT_ND) {
    return cur_tensor_desc.GetOriginFormat();
  } else {
    return cur_format;
  }
}

ge::GeShape GetCurOpOriginShape(const ge::GeTensorDesc& cur_tensor_desc) {
  ge::Format cur_format = static_cast<ge::Format>(ge::GetPrimaryFormat(cur_tensor_desc.GetFormat()));
  ge::GeShape cur_shape = cur_tensor_desc.GetShape();
  if (cur_format == ge::FORMAT_ND) {
    return cur_tensor_desc.GetOriginShape();
  } else {
    return cur_shape;
  }
}

void LogFormatMap(const map<string, vector<ge::Format>>& format_map) {
  map<string, vector<ge::Format>>::const_iterator iter;
  for (iter = format_map.begin(); iter != format_map.end(); ++iter) {
    const vector<ge::Format> &format_vec = iter->second;
    const string &str = GetStrByFormatVec(format_vec);
    FE_LOGD("name=[%s], formats=[%s].", iter->first.c_str(), str.c_str());
  }
}

void LogDataTypeMap(const map<string, vector<ge::DataType>>& data_type_map) {
  map<string, vector<ge::DataType>>::const_iterator iter;
  for (iter = data_type_map.begin(); iter != data_type_map.end(); ++iter) {
    const vector<ge::DataType> &data_type_vec = iter->second;
    const string &str = GetStrByDataTypeVec(data_type_vec);
    FE_LOGD("Data type of [%s] is [%s].", iter->first.c_str(), str.c_str());
  }
}

void LogSubformatMap(const map<string, vector<uint32_t>>& subformat_map) {
  map<string, vector<uint32_t>>::const_iterator iter;
  for (iter = subformat_map.begin(); iter != subformat_map.end(); ++iter) {
    const vector<uint32_t> &subformat_vec = iter->second;
    const string &str = GetStrBySubFormatVec(subformat_vec);
    FE_LOGD("name=[%s], subformats=[%s].", iter->first.c_str(), str.c_str());
  }
}

Status GenerateUnionFormatDtype(const vector<ge::Format>& old_formats, const vector<ge::DataType>& old_data_types,
                                vector<ge::Format>& new_formats, vector<ge::DataType>& new_data_types) {
  size_t old_formats_size = old_formats.size();
  size_t old_dtypes_size = old_data_types.size();
  if (old_formats.empty() || old_data_types.empty()) {
    FE_LOGI("The old_formats_size [%zu] is 0 or the old_dtypes_size [%zu] is 0.", old_formats_size, old_dtypes_size);
    if (!old_formats.empty()) {
      new_formats = old_formats;
    }
    if (!old_data_types.empty()) {
      new_data_types = old_data_types;
    }
    return SUCCESS;
  }

  for (size_t i = 0; i != old_formats_size; i++) {
    new_formats.insert(new_formats.cend(), old_dtypes_size, old_formats[i]);
    new_data_types.insert(new_data_types.cend(), old_data_types.cbegin(), old_data_types.cend());
  }
  size_t new_formats_size = new_formats.size();
  size_t new_dtypes_size = new_data_types.size();
  if (new_formats_size != new_dtypes_size) {
    REPORT_FE_ERROR(
        "[GraphOpt][FmtJdg][GenFmtUnion] The new_formats_size [%zu] is not same with the new_dtypes_size [%zu].",
        new_formats_size, new_dtypes_size);
    return FAILED;
  }
  return SUCCESS;
}

Status GetAllInputAndOutputKernelInfo(const OpKernelInfoPtr& op_kernel_info_ptr, const ge::NodePtr& current_node,
                                      const std::vector<IndexNameMap>& tensor_map,
                                      std::vector<std::vector<InputOrOutputInfoPtr>>& input_and_output_kernel) {
  ge::OpDescPtr op_desc_ptr = current_node->GetOpDesc();
  FE_CHECK_NOTNULL(op_desc_ptr);
  auto all_input_tensor = op_desc_ptr->GetAllInputsDescPtr();
  if (all_input_tensor.empty()) {
    FE_LOGW("Input tensor vector of node %s is empty", current_node->GetName().c_str());
    return FAILED;
  }

  if (input_and_output_kernel.size() != INPUT_OUTPUT_INDEX_BOTTOM) {
    FE_LOGW("Size of input kernel vector %zu is not correct for node %s.", input_and_output_kernel.size(),
            current_node->GetName().c_str());
    return FAILED;
  }

  for (size_t index = 0; index < op_desc_ptr->GetAllInputsSize(); index++) {
    auto input_desc = op_desc_ptr->GetInputDescPtr(index);
    if (input_desc == nullptr) {
      continue;
    }
    InputOrOutputInfoPtr input_info;
    auto iter = tensor_map[INPUT_INDEX].find(index);
    if (iter == tensor_map[INPUT_INDEX].end()) {
      FE_LOGW("Can not find input %zu in tensor map!", index);
      continue;
    }
    FE_LOGD("Valid input index %zu for node[%s].", index, op_desc_ptr->GetName().c_str());
    Status ret = op_kernel_info_ptr->GetInputInfoByName(iter->second, input_info);

    if (ret == FAILED) {
      return FAILED;
    }
    input_and_output_kernel[INPUT_INDEX].emplace_back(input_info);
  }

  for (size_t index = 0; index < op_desc_ptr->GetAllOutputsDescSize(); index++) {
    auto output_desc = op_desc_ptr->GetOutputDescPtr(index);
    if (output_desc == nullptr) {
      continue;
    }
    InputOrOutputInfoPtr output_info;
    auto iter = tensor_map[OUTPUT_INDEX].find(index);
    if (iter == tensor_map[OUTPUT_INDEX].end()) {
      FE_LOGW("Can not find output %zu in tensor map!", index);
      continue;
    }
    FE_LOGD("Valid output index %zu for node[%s].", index, op_desc_ptr->GetName().c_str());
    Status ret = op_kernel_info_ptr->GetOutputInfoByName(iter->second, output_info);
    if (ret == FAILED) {
      return FAILED;
    }
    input_and_output_kernel[OUTPUT_INDEX].emplace_back(output_info);
  }
  return SUCCESS;
}

/* Only a FORMAT_ND tensor will be considered as scalar input or output.
 * If shape is [1] and format is NHWC or NCHW, we are still able to
 * transform it to 5HD. */
bool IsScalarInputOrOutput(const ge::GeShape& shape, ge::Format format) {
  if (shape.IsScalar()) {
    return true;
  }

  return shape.GetDimNum() == 1 && shape.GetDims().at(0) == 1 && format == ge::FORMAT_ND;
}

bool IsScalarShape(const ge::GeShape& shape) {
  return shape.IsScalar() || (shape.GetDimNum() == 1 && shape.GetDim(0) == 1);
}

bool IsSameShape(const ge::GeShape& first_shape, const ge::GeShape& second_shape) {
  if (first_shape.GetDimNum() != second_shape.GetDimNum()) {
    return false;
  }
  size_t dim_value = first_shape.GetDimNum();
  for (size_t i = 0; i < dim_value; i++) {
    if (first_shape.GetDim(i) == SHAPE_UNKNOWN_DIM && second_shape.GetDim(i) == SHAPE_UNKNOWN_DIM) {
      return false;
    }
    if (first_shape.GetDim(i) != second_shape.GetDim(i)) {
      return false;
    }
  }
  return true;
}

bool CheckOriginShapesDimNum(const vector<ge::GeShape>& shapes, const size_t& dim_min) {
  for (auto shape : shapes) {
    if (!CheckOriginShapeDimNum(shape, dim_min)) {
      return false;
    }
  }
  return true;
}

bool CheckAccuracyOriginShapesDimNum(const vector<ge::GeShape>& shapes, const size_t& dim_size) {
  for (auto shape : shapes) {
    if (shape.GetDimNum() != dim_size) {
      return false;
    }
  }
  return true;
}

bool CheckOriginShapeDimNum(const ge::GeShape& shape, const size_t& dim_min) {
  if (shape.GetDimNum() < dim_min) {
    FE_LOGD("The dim_num [%zu] is less than dim_min[%zu].", shape.GetDimNum(), dim_min);
    return false;
  }
  return true;
}

bool CheckOriginFormatsIdentifiable(const vector<ge::Format>& formats) {
  for (auto format : formats) {
    FE_LOGD("The format %s.", ge::TypeUtils::FormatToSerialString(format).c_str());
    if (!CheckOriginFormatIdentifiable(format)) {
      return false;
    }
  }
  return true;
}

bool CheckOriginFormatIdentifiable(const ge::Format& format) {
  if (std::find(FE_IDENTIFIABLE_ORIGIN_FORMAT_VECTOR.begin(), FE_IDENTIFIABLE_ORIGIN_FORMAT_VECTOR.end(), format) ==
      FE_IDENTIFIABLE_ORIGIN_FORMAT_VECTOR.end()) {
    FE_LOGD("The format %s is not identifiable.", ge::TypeUtils::FormatToSerialString(format).c_str());
    return false;
  }
  return true;
}

bool GetDimValueByFormatAndShape(const ge::Format &format, const ge::GeShape &shape, const std::string &axis,
                                 int64_t &dim_value) {
  int32_t dim_index = GetAxisIndexByFormat(format, axis);
  if (dim_index < 0) {
    FE_LOGW("Can not find axis index by format[%s] and axis[%s].",
            FormatToStr(format).c_str(), axis.c_str());
    return false;
  }

  if (static_cast<size_t>(dim_index) >= shape.GetDimNum()) {
    FE_LOGW("Axis index[%u] of format[%s] and axis[%s] should be larger than shape size[%zu].",
            dim_index, FormatToStr(format).c_str(), axis.c_str(), shape.GetDimNum());
    return false;
  }

  dim_value = shape.GetDim(static_cast<size_t>(dim_index));
  return true;
}

Status GetGroupAttributeWithVerify(ge::OpDescPtr op_desc_ptr, int64_t& group) {
  if (op_desc_ptr == nullptr) {
    return FAILED;
  }

  group = GROUPS_DEFAULT_VALUE;
  if (!ge::AttrUtils::GetInt(op_desc_ptr, ATTR_NAME_GROUPS, group)) {
    FE_LOGD("Op Desc[%s, %s] does not have groups attribute, take default value [1].",
            op_desc_ptr->GetName().c_str(),
            op_desc_ptr->GetType().c_str());
    return SUCCESS;
  }
  if (group < GROUPS_DEFAULT_VALUE) {
    REPORT_FE_ERROR(
        "[GraphOpt][Setcheck][GetGrpAttr] Node[%s, %s]: The group value %ld should not be less than one.",
        op_desc_ptr->GetName().c_str(), op_desc_ptr->GetType().c_str(), group);
    return FAILED;
  }

  return SUCCESS;
}

std::string GetRealNodeType(ge::OpDescPtr OpDescPtr) {
  if (OpDescPtr->GetType() == FRAMEWORKOP) {
    string op_type = "";
    if (!ge::AttrUtils::GetStr(OpDescPtr, ge::ATTR_NAME_FRAMEWORK_ORIGINAL_TYPE, op_type)) {
      REPORT_FE_ERROR("[GraphOpt][Setcheck][GetRealNodeType] Get original_type for op[%s] fail!",
                      OpDescPtr->GetName().c_str());
      return FRAMEWORKOP;
    }
    return op_type;
  } else {
    return OpDescPtr->GetType();
  }
}

bool CheckWeightTypeQualifiedWithCount(const ge::NodePtr& weight_node, const string& expected_type,
                                       uint32_t& recursion_count) {
  recursion_count++;
  if (recursion_count > CHECK_WEIGHT_MAX_COUNT) {
    FE_LOGD("The count of CheckWeightTypeQualified recursion has reached %d, now stopping recursion.", recursion_count);
    return false;
  }

  if (weight_node == nullptr) {
    FE_LOGW("Node is nullptr!");
    return false;
  }

  if (weight_node->GetType() == expected_type) {
    return true;
  } else if (FeGraphUtils::IsSubGraphData(weight_node->GetOpDesc())) {
    ge::OutDataAnchorPtr pre_out_data_anchor_ptr = nullptr;
    if (FeGraphUtils::GetPreOutAnchorOfSubData(weight_node, pre_out_data_anchor_ptr) != SUCCESS) {
      FE_LOGW("Parent node of sub graph is not found.");
      return false;
    }
    FE_CHECK_NOTNULL(pre_out_data_anchor_ptr);
    ge::NodePtr parent_node = pre_out_data_anchor_ptr->GetOwnerNode();
    if (parent_node == nullptr) {
      FE_LOGW("Parent node of sub graph is null.");
      return false;
    }
    return CheckWeightTypeQualifiedWithCount(parent_node, expected_type, recursion_count);
  } else {
    auto input_anchors = weight_node->GetAllInDataAnchors();
    if (input_anchors.empty()) {
      return false;
    }

    size_t unsupported_count = 0;
    for (const auto& in_anchor : input_anchors) {
      if (in_anchor == nullptr || in_anchor->GetPeerOutAnchor() == nullptr) {
        unsupported_count++;
        continue;
      }

      if (CheckWeightTypeQualifiedWithCount(in_anchor->GetPeerOutAnchor()->GetOwnerNode(), expected_type,
                                            recursion_count)) {
        /* We need to check all top inputs of the Conv2D's weight. */
        continue;
      } else {
        /* If one of the top inputs of Conv2D's weight is not const, we consider this is not the
         * inference network. */
        return false;
      }
    }

    return unsupported_count != input_anchors.size();
  }
}

bool CheckWeightTypeQualified(const ge::NodePtr& weight_node, const string& expected_type) {
  uint32_t recursion_count = 0;
  return CheckWeightTypeQualifiedWithCount(weight_node, expected_type, recursion_count);
}

void CheckHasNoFather(bool is_input, int32_t index, const ge::NodePtr& node, ge::InDataAnchorPtr& in_data_anchor,
                      bool& has_no_father) {
  if (is_input) {
    in_data_anchor = node->GetInDataAnchor(index);
    has_no_father = (in_data_anchor == nullptr || in_data_anchor->GetPeerOutAnchor() == nullptr ||
                     in_data_anchor->GetPeerOutAnchor()->GetOwnerNode() == nullptr ||
                     in_data_anchor->GetPeerOutAnchor()->GetOwnerNode()->GetOpDesc() == nullptr);
  } else {
    has_no_father = true;
  }
}

// If a subgraph has been optimized by L2fusion, some nodes in the subgraph will have the lx_fusion_pass attribute
// if a node in the subgraph has attr lx_fusion_pass and the value is true,
// that means this subgraph should do lxfusion
bool CheckL2FusionFusionStrategy(const ge::ComputeGraph& graph) {
  bool lx_fusion_pass = false;
  for (auto node : graph.GetDirectNode()) {
    (void)ge::AttrUtils::GetBool(node->GetOpDesc(), ATTR_NAME_LX_FUSION_PASS, lx_fusion_pass);
    if (lx_fusion_pass) {
      return true;
    }
  }
  return false;
}

// If a subgraph has been optimized by L2fusion, some nodes in the subgraph will have the lx_fusion_pass attribute
// if a node in the subgraph has attr lx_fusion_pass and the value is true,
// that means this subgraph should do lxfusion
bool CheckL2BufferFusionStrategy(ge::ComputeGraph& graph) {
  bool lx_fusion_pass = false;
  for (auto node : graph.GetDirectNode()) {
    (void)ge::AttrUtils::GetBool(node->GetOpDesc(), "lx_fusion_pass", lx_fusion_pass);
    if (lx_fusion_pass) {
      return false;
    }
  }
  return true;
}

bool IsNeedReshape(const ge::OpDescPtr& op_desc_ptr) {
  bool need_reshape = true;
  std::string op_name = op_desc_ptr->GetName();
  std::string op_type = op_desc_ptr->GetType();
  std::vector<ge::GeShape> input_shapes;
  for (auto input : op_desc_ptr->GetAllInputsDescPtr()) {
    auto shape = input->GetOriginShape();
    if (IsScalarShape(shape)) {
      FE_LOGD("op[name:%s,type:%s] input has scalar, do not need to reshape.", op_name.c_str(), op_type.c_str());
      need_reshape = false;
    }
    input_shapes.push_back(shape);
  }

  if (need_reshape) {
    ge::GeShape first_shape = input_shapes.front();
    for (auto iter = input_shapes.begin(); iter != input_shapes.end(); iter++) {
      if (!IsSameShape(first_shape, *iter)) {
        FE_LOGD("op[name:%s,type:%s] shape is not same, need to reshape.", op_name.c_str(), op_type.c_str());
        return true;
      }
    }
    need_reshape = false;
  }

  FE_LOGD("Op[name:%s,type:%s] reshape flag is %d.", op_name.c_str(), op_type.c_str(), need_reshape);
  return need_reshape;
}

void CopyWeightAttrToPlaceHolder(ge::NodePtr& node) {
  if (node == nullptr || node->GetOpDesc() == nullptr) {
    return;
  }

  if (node->GetType() != OP_TYPE_PLACE_HOLDER) {
    return;
  }

  ge::NodePtr parent_node = nullptr;
  parent_node = node->GetOpDesc()->TryGetExtAttr(ATTR_NAME_PARENT_NODE, parent_node);
  if (parent_node == nullptr || parent_node->GetOpDesc() == nullptr) {
    return;
  }

  if (parent_node->GetType() != CONSTANT && parent_node->GetType() != CONSTANTOP) {
    FE_LOGD("Op type[%s] of parent node[%s] is not const or constant.", parent_node->GetType().c_str(),
            parent_node->GetName().c_str());
    return;
  }

  ge::GeTensorPtr weight = nullptr;
  bool find_weight = ge::AttrUtils::MutableTensor(parent_node->GetOpDesc(), ge::ATTR_NAME_WEIGHTS, weight);
  if (!find_weight || weight == nullptr) {
    FE_LOGD("Can not find attr ATTR_NAME_WEIGHTS for node:%s.", parent_node->GetName().c_str());
    return;
  }

  ge::GeTensor copy_weight = weight->Clone();
  if (!ge::AttrUtils::SetTensor(node->GetOpDesc(), ge::ATTR_NAME_WEIGHTS, copy_weight)) {
    FE_LOGW("Failed to set weight attr value for place holder node[%s].", node->GetName().c_str());
    return;
  }
  FE_LOGD("Clone ATTR_NAME_WEIGHTS for node:%s success.", node->GetName().c_str());
}

bool InvalidMemType(const ge::OpDescPtr& node_desc) {
  std::vector<uint32_t> input_mem_type;
  (void)ge::AttrUtils::GetListInt(node_desc, ge::ATTR_NAME_INPUT_MEM_TYPE_LIST, input_mem_type);
  std::vector<uint32_t> output_mem_type;
  (void)ge::AttrUtils::GetListInt(node_desc, ge::ATTR_NAME_OUTPUT_MEM_TYPE_LIST, output_mem_type);
  for (auto mem_type : input_mem_type) {
    if (mem_type == RT_MEMORY_L1 || mem_type == RT_MEMORY_L2) {
      FE_LOGD("Node [%s] has lx addr input, not optimize.", node_desc->GetName().c_str());
      return true;
    }
  }
  for (auto mem_type : output_mem_type) {
    if (mem_type == RT_MEMORY_L1 || mem_type == RT_MEMORY_L2) {
      FE_LOGD("Node [%s] has lx addr output, not optimize.", node_desc->GetName().c_str());
      return true;
    }
  }
  return false;
}

bool GetFusionScopeAttr(const ge::OpDescPtr &op_desc, int64_t &scope_id) {
  bool is_l1_fusion = false;
  return GetFusionScopeAttr(op_desc, scope_id, is_l1_fusion);
}

bool GetFusionScopeAttr(const ge::OpDescPtr &op_desc, int64_t &scope_id, bool &is_l1_fusion) {
  if (op_desc == nullptr) {
    return false;
  }
  if (ge::AttrUtils::GetInt(op_desc, L1_SCOPE_ID_ATTR, scope_id)) {
    is_l1_fusion = true;
    return true;
  }
  if (ge::AttrUtils::GetInt(op_desc, SCOPE_ID_ATTR, scope_id)) {
    is_l1_fusion = false;
    return true;
  }
  return false;
}

void RemoveL1FusionScopeAttr(const ge::OpDescPtr &op_desc) {
  int64_t scope_id = 0;
  if (ge::AttrUtils::GetInt(op_desc, L1_SCOPE_ID_ATTR, scope_id)) {
    (void)ge::AttrUtils::SetInt(op_desc, FAILED_L1_SCOPE_ID_ATTR, scope_id);
    (void)op_desc->DelAttr(L1_SCOPE_ID_ATTR);
  }
}

bool IsOpDynamicImpl(const ge::OpDescPtr &op_desc_ptr) {
  if (op_desc_ptr == nullptr) {
    return false;
  }
  bool is_dynamic_impl = false;
  return ge::AttrUtils::GetBool(op_desc_ptr, ATTR_NAME_IS_OP_DYNAMIC_IMPL, is_dynamic_impl) && is_dynamic_impl;
}

bool IsOpDynamicImpl(const ge::OpDesc &op_desc) {
  bool is_dynamic_impl = false;
  return ge::AttrUtils::GetBool(op_desc, ATTR_NAME_IS_OP_DYNAMIC_IMPL, is_dynamic_impl) && is_dynamic_impl;
}

bool IsDtypeSensitiveOp(const ge::OpDescPtr &op_desc) {
  if (op_desc == nullptr) {
    return false;
  }
  if (op_desc->GetType() == CAST) {
    return true;
  }
  for (size_t i = 0; i < op_desc->GetAllInputsSize(); ++i) {
    ge::ConstGeTensorDescPtr tensor_desc_ptr = op_desc->GetInputDescPtr(static_cast<uint32_t>(i));
    if (tensor_desc_ptr == nullptr) {
      continue;
    }
    if (kComplexDtypeSet.count(tensor_desc_ptr->GetDataType()) > 0) {
      return true;
    }
  }
  for (size_t i = 0; i < op_desc->GetOutputsSize(); ++i) {
    ge::ConstGeTensorDescPtr tensor_desc_ptr = op_desc->GetOutputDescPtr(static_cast<uint32_t>(i));
    if (tensor_desc_ptr == nullptr) {
      continue;
    }
    if (kComplexDtypeSet.count(tensor_desc_ptr->GetDataType()) > 0) {
      return true;
    }
  }
  return false;
}

bool IsZeroShapeTensor(const ge::GeTensorDescPtr &tensor) {
  if (tensor == nullptr) {
    return false;
  }
  auto &shape = tensor->MutableShape();
  for (size_t i = 0; i < shape.GetDimNum(); i++) {
    if (shape.GetDim(i) == 0) {
      return true;
    }
  }
  return false;
}

bool IsStaticZeroShapeOp(const ge::OpDescPtr &op_desc) {
  for (size_t i = 0; i < op_desc->GetAllInputsSize(); i++) {
    auto tensor = op_desc->MutableInputDesc(i);
    if (tensor == nullptr) {
      continue;
    }

    if (IsZeroShapeTensor(tensor) &&
        !tensor->MutableShape().IsUnknownShape()) {
      return true;
    }
  }

  for (size_t i = 0; i < op_desc->GetAllOutputsDescSize(); i++) {
    auto tensor = op_desc->MutableOutputDesc(i);
    if (tensor == nullptr) {
      continue;
    }

    if (IsZeroShapeTensor(tensor) &&
        !tensor->MutableShape().IsUnknownShape()) {
      return true;
    }
  }
  return false;
}

bool IsAtomicStaticReuseBinaryOp(const ge::NodePtr &node) {
  auto type = node->GetType();
  if (type != ATOMIC_CLEAN_OP_TYPE && type != MEMSET_OP_TYPE) {
    return true;
  }
  auto out_nodes = node->GetOutNodes();
  if (out_nodes.empty()) {
    return true;
  }
  for (auto &out_node : out_nodes) {
    if (!UnknownShapeUtils::IsUnknownShapeOp(*out_node->GetOpDesc())) {
      return true;
    }
  }
  return false;
}

bool IsStaticOrAutoFuseReuseBinaryOp(const ge::NodePtr &node) {
  auto op_desc = node->GetOpDesc();
  if (op_desc == nullptr) {
    return false;
  }
  if (UnknownShapeUtils::IsUnknownShapeOp(*op_desc)) {
    return false;
  }
  if (ge::OpTypeUtils::IsAutofuseNode(op_desc)) {
    FE_LOGD("Op[name:%s] is auto fused node.", op_desc->GetName().c_str());
    return true;
  }
  bool stc_tiling_depend = false;
  (void)ge::AttrUtils::GetBool(op_desc, kDynamicTilingDependOp, stc_tiling_depend);
  if (stc_tiling_depend) {
    return false;
  }
  return op_desc->HasAttr(COMPILE_INFO_JSON);
}

bool IsLifeCycleEnd(const ge::Node &node, const ge::GeTensorDescPtr &input_desc,
                    int input_idx) {
  auto op_desc = node.GetOpDesc();
  auto op_name = op_desc->GetName();
  auto op_type = op_desc->GetType();

  bool is_life_cycle_end = false;
  if (ge::AttrUtils::HasAttr(input_desc, ge::ATTR_NAME_IS_END_OF_INPUTMEM_LIFECYCLE)) {
    (void)ge::AttrUtils::GetBool(input_desc, ge::ATTR_NAME_IS_END_OF_INPUTMEM_LIFECYCLE, is_life_cycle_end);
    FE_LOGD("Op[name=%s,type=%s,input=%d]: has attr %s, the life_cycle is %s.", op_name.c_str(), op_type.c_str(),
            input_idx, ge::ATTR_NAME_IS_END_OF_INPUTMEM_LIFECYCLE.c_str(), is_life_cycle_end ? "end" : "not end");
    return is_life_cycle_end;
  }
  return is_life_cycle_end;
}

bool IsAiCoreOp(const ge::NodePtr &node) {
  ge::OpDescPtr op_desc = node->GetOpDesc();
  int64_t imply_value = 0;
  (void)ge::AttrUtils::GetInt(op_desc, FE_IMPLY_TYPE, imply_value);
  OpImplType op_impl_type = GetMainImplType<OpImplType>(imply_value);
  bool is_aicore_op = false;
  is_aicore_op = op_impl_type == EN_IMPL_CUSTOM_TIK || op_impl_type == EN_IMPL_CUSTOM_TBE ||
                 op_impl_type == EN_IMPL_HW_TIK || op_impl_type == EN_IMPL_HW_TBE;
  return is_aicore_op;
}

bool IsTbeOp(const ge::OpDescPtr &op_desc) {
  int64_t imply_value = 0;
  if (!ge::AttrUtils::GetInt(op_desc, FE_IMPLY_TYPE, imply_value)) {
    return false;
  }
  OpImplType op_impl_type = GetMainImplType<OpImplType>(imply_value);
  // now deal with TBE op
  return IsTbe(op_impl_type);
}

void GenerateOpSupportInfo(const OpKernelInfoPtr &op_kernel_info_ptr, const bool &is_dynamic_impl,
                           const std::map<string, vector<ge::Format>> &format_map,
                           const std::map<string, vector<ge::DataType>> &datatype_map,
                           std::string &op_support_info) {
  nlohmann::json op_info_json;
  op_info_json["is_dynamic_impl"] = is_dynamic_impl ? kStrTrue : kStrFalse;
  for (const InputOrOutputInfoPtr &input_info_ptr : op_kernel_info_ptr->GetAllInputInfo()) {
    nlohmann::json input_json;
    input_json["name"] = input_info_ptr->GetName();
    input_json["param_type"] = GetOpParamTypeStr(input_info_ptr->GetParamType());
    std::string unique_name = input_info_ptr->GetUniqueName();
    auto format_iter = format_map.find(unique_name);
    if (format_iter != format_map.end()) {
      input_json["format"] = GetStrByFormatVec(format_iter->second);
    }
    auto dtype_iter = datatype_map.find(unique_name);
    if (dtype_iter != datatype_map.end()) {
      input_json["dtype"] = GetStrByDataTypeVec(dtype_iter->second);
    }
    op_info_json[unique_name.substr(0, unique_name.find("."))] = input_json;
  }
  for (const InputOrOutputInfoPtr &output_info_ptr : op_kernel_info_ptr->GetAllOutputInfo()) {
    nlohmann::json output_json;
    output_json["name"] = output_info_ptr->GetName();
    output_json["param_type"] = GetOpParamTypeStr(output_info_ptr->GetParamType());
    std::string unique_name = output_info_ptr->GetUniqueName();
    auto format_iter = format_map.find(unique_name);
    if (format_iter != format_map.end()) {
      output_json["format"] = GetStrByFormatVec(format_iter->second);
    }
    auto dtype_iter = datatype_map.find(unique_name);
    if (dtype_iter != datatype_map.end()) {
      output_json["dtype"] = GetStrByDataTypeVec(dtype_iter->second);
    }
    op_info_json[unique_name.substr(0, unique_name.find("."))] = output_json;
  }
  op_support_info = op_info_json.dump();
}

bool IsSingleOpGraph(const ge::ComputeGraph& graph) {
  size_t node_count = 0;
  for (const ge::NodePtr &node : graph.GetDirectNode()) {
    if (node == nullptr) {
      continue;
    }
    if (kNonComputeNodeTypeSet.count(node->GetType()) > 0) {
      continue;
    }
    node_count++;
    if (node_count > 1) {
      break;
    }
  }
  return node_count <= 1;
}

bool GetIsSingleOpFlag(const ge::ComputeGraph& graph, bool &isSingleFlag) {
  std::lock_guard<std::mutex> set_graph_attr_lock(graph_attr_mutex);
  return ge::AttrUtils::GetBool(graph, kFESingleOpScene, isSingleFlag);
}

void SetIsSingleOpFlag(ge::ComputeGraph& graph, const bool &isSingleFlag) {
  std::lock_guard<std::mutex> set_graph_attr_lock(graph_attr_mutex);
  (void)ge::AttrUtils::SetBool(graph, kFESingleOpScene, isSingleFlag);
}

bool IsSingleOpGraphWithCache(ge::ComputeGraph& graph) {
  bool is_single_flag = false;
  if (GetIsSingleOpFlag(graph, is_single_flag)) {
    return is_single_flag;
  }
  is_single_flag = IsSingleOpGraph(graph);
  SetIsSingleOpFlag(graph, is_single_flag);
  FE_LOGD("Graph[%s] single op flag is %d.", graph.GetName().c_str(), is_single_flag);
  return is_single_flag;
}

bool IsStcToDynSoftSyncOp(const ge::OpDescPtr &op_desc) {
  bool stc_to_dyn_soft_sync = false;
  (void)ge::AttrUtils::GetBool(op_desc, kStaticToDynamicSoftSyncOp, stc_to_dyn_soft_sync);
  return stc_to_dyn_soft_sync;
}

std::string GetSessionGraphId(const uint64_t &session_id, const uint32_t &graph_id) {
  return std::to_string(session_id) + "_" + std::to_string(graph_id);
}

std::string GetSessionGraphId(const ge::ComputeGraph &graph) {
  std::string session_graph_id;
  (void)ge::AttrUtils::GetStr(graph, ge::ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
  if (!session_graph_id.empty()) {
    return session_graph_id;
  }
  return GetSessionGraphId(graph.GetSessionID(), graph.GetGraphID());
}

std::string GetSessionGraphId(const ge::NodePtr &node) {
  std::string session_graph_id;
  if (node == nullptr) {
    return session_graph_id;
  }
  if (node->GetOwnerComputeGraph() == nullptr) {
    return session_graph_id;
  }
  return GetSessionGraphId(*(node->GetOwnerComputeGraph()));
}

bool IsValidOp(const ge::NodePtr &node) {
  const string &op_type = node->GetType();
  string const_op_type;
  bool const_flag = ge::NodeUtils::GetConstOpType(node, const_op_type);
  const std::unordered_set<string> invalid_types = {
          OP_TYPE_PLACE_HOLDER, OP_TYPE_END, RESHAPE, REFORMAT, OP_TYPE_PHONY_CONCAT,
          COMPRESSOP, COMPRESSFCOP, SQUEEZE_V2, UNSQUEEZE_V2
  };

  if ((invalid_types.count(op_type) != 0) || const_flag) {
    return false;
  }
  return true;
}

bool IsCustomOp(const ge::OpDesc &op_desc) {
  int64_t tmp_imply_type = -1;
  if (!ge::AttrUtils::GetInt(op_desc, FE_IMPLY_TYPE, tmp_imply_type)) {
    FE_LOGW("Failed to get fe_imply_type for Node [%s].", op_desc.GetName().c_str());
    return false;
  }
  int impl_type = GetMainImplType<int>(tmp_imply_type);
  if (BUILT_IN_IMPLY_TYPE.count(impl_type) != 0) {
    return false;
  }
  return true;
}

bool IsDumpableOp(const ge::OpDescPtr &op_desc) {
  bool isDumpAble = false;
  return ge::AttrUtils::GetBool(op_desc, kAttrDumpAble, isDumpAble) && isDumpAble;
}

std::string GetFusionNodesDescStr(const std::vector<ge::NodePtr> &fusion_nodes) {
  std::string desc_str;
  if (fusion_nodes.empty()) {
    return desc_str;
  }
  bool is_first_node = true;
  for (const ge::NodePtr &node : fusion_nodes) {
    if (node == nullptr) {
      continue;
    }
    if (is_first_node) {
      is_first_node = false;
    } else {
      desc_str += ", ";
    }
    std::string node_desc = "(" + node->GetName() + ", " + node->GetType() + ")";
    desc_str += node_desc;
  }
  return desc_str;
}

std::string GetFusionNodesDescStr(const std::vector<ge::Node*> &fusion_nodes) {
  std::string desc_str;
  if (fusion_nodes.empty()) {
    return desc_str;
  }
  bool is_first_node = true;
  for (const ge::Node *node : fusion_nodes) {
    if (node == nullptr) {
      continue;
    }
    if (is_first_node) {
      is_first_node = false;
    } else {
      desc_str += ", ";
    }
    std::string node_desc = "(" + node->GetName() + ", " + node->GetType() + ")";
    desc_str += node_desc;
  }
  return desc_str;
}

void GetCoreTypeAndRatio(const ge::OpDescPtr &op_desc, const int64_t cube_ratio, const int64_t vector_ratio,
                         std::string &core_type, int32_t &ratio) {
  string tmp_core_type;
  if (cube_ratio == 0) {
    ratio = 0;
    tmp_core_type = kCoreTypeMixAIV;
  } else if (vector_ratio == 0) {
    ratio = 0;
    tmp_core_type = kCoreTypeMixAIC;
  } else if (cube_ratio > vector_ratio) {
    ratio = static_cast<int32_t>(cube_ratio / vector_ratio);
    tmp_core_type = kCoreTypeMixAIV;
    (void)ge::AttrUtils::SetBool(op_desc, kMixIsAiv, true);
  } else {
    ratio = static_cast<int32_t>(vector_ratio / cube_ratio);
    tmp_core_type = kCoreTypeMixAIC;
  }
  if (core_type != kCoreTypeMixEnhance && core_type != kCoreTypeMixVectorCore &&
      core_type != kCoreTypeMixAICore) {
    core_type = tmp_core_type;
  }
}

Status UpdateMixByTilingKey(const ge::OpDescPtr &op_desc, const RunInfoPtr &tiling_info) {
  if (!op_desc->HasAttr(kMixDynamicRatio)) {
    return SUCCESS;
  }
  FE_LOGD("Update mix ratio attr by tilingKey");
  ge::GeAttrValue::NAMED_ATTRS tiling_with_ratio;
  if (!ge::AttrUtils::GetNamedAttrs(op_desc, kDynRatioAttr, tiling_with_ratio)) {
    FE_LOGE("Mix ratio attr mix_tiling_with_ratio_attr not found.");
    return FAILED;
  }
  std::string tiling_key_str = std::to_string(tiling_info->GetTilingKey());
  std::vector<std::string> tiling_key_vec;
  (void)tiling_with_ratio.GetItem(kDynRatioTiling).GetValue<std::vector<std::string>>(tiling_key_vec);
  size_t all_num = tiling_key_vec.size();
  std::vector<int64_t> c_ratio_vec;
  std::vector<int64_t> v_ratio_vec;
  (void)tiling_with_ratio.GetItem(kDynRatioCRatio).GetValue<std::vector<int64_t>>(c_ratio_vec);
  (void)tiling_with_ratio.GetItem(kDynRatioVRatio).GetValue<std::vector<int64_t>>(v_ratio_vec);
  if (c_ratio_vec.size() != v_ratio_vec.size() || v_ratio_vec.size() != all_num || all_num == 0) {
    FE_LOGE("Mix ratio attr vectors size invalid");
    return FAILED;
  }
  size_t i = 0;
  for (; i < all_num; ++i) {
    if (tiling_key_vec[i] == tiling_key_str) {
      break;
    }
  }
  if (i == all_num) {
    return FAILED;
  }

  FE_LOGD("Matched mix ratio attr with tilingKey[%s].", tiling_key_vec[i].c_str());
  int32_t ratio = 0;
  std::string core_type;
  (void)ge::AttrUtils::GetStr(op_desc, ATTR_NAME_CUBE_VECTOR_CORE_TYPE, core_type);
  GetCoreTypeAndRatio(op_desc, c_ratio_vec[i], v_ratio_vec[i], core_type, ratio);
  ge::AttrUtils::SetStr(op_desc, ATTR_NAME_CUBE_VECTOR_CORE_TYPE, core_type);
  ge::AttrUtils::SetInt(op_desc, kTaskRadio, ratio);
  return SUCCESS;
}

Status TilingResultCheck(const ge::OpDescPtr &op_desc, RunInfoPtr &tiling_info) {
  RunInfoPtr tmp_tiling_info = nullptr;
  tmp_tiling_info = op_desc->TryGetExtAttr(ge::ATTR_NAME_OP_RUN_INFO, nullptr);
  if (tmp_tiling_info != nullptr) {
    FE_LOGD("Node [%s] already has tiling data attr.", op_desc->GetName().c_str());
    tiling_info = tmp_tiling_info;
    return SUCCESS;
  }

  if (IsStcToDynSoftSyncOp(op_desc)) {
    FE_LOGD("Node[%s] is sync op, can not reuse tiling.", op_desc->GetName().c_str());
    return FAILED;
  }

  std::string tiling_key;
  (void)ge::AttrUtils::GetStr(op_desc, kTilingRemoveDuplicates, tiling_key);
  std::lock_guard<std::mutex> lock_guard(run_info_map_mutex);
  auto iter = run_info_map.find(tiling_key);
  if (iter != run_info_map.end() && iter->second != nullptr) {
    if (UpdateMixByTilingKey(op_desc, iter->second) != SUCCESS) {
      FE_LOGE("Node[%s] update mix attr by tilingKey failed.", op_desc->GetName().c_str());
      return FAILED;
    }
    if (op_desc->GetType() != MEMSET_OP_TYPE) {
      op_desc->SetWorkspaceBytes(iter->second->GetAllWorkspaces());
    }
    op_desc->SetExtAttr(ge::ATTR_NAME_OP_RUN_INFO, iter->second);
    (void)ge::AttrUtils::SetInt(op_desc, ge::TVM_ATTR_NAME_BLOCKDIM, iter->second->GetBlockDim());

    FE_LOGD("Node[%s] has cache tiling data with key[%s], tiling_data size:%zu, blockdim:%u.",
        op_desc->GetName().c_str(), tiling_key.c_str(), iter->second->GetAllTilingData().str().size(),
        iter->second->GetBlockDim());
    tiling_info = iter->second;
    return SUCCESS;
  }

  return FAILED;
}

void SetTilingResult(const ge::OpDescPtr &op_desc, const RunInfoPtr &tiling_info) {
  op_desc->SetExtAttr(ge::ATTR_NAME_OP_RUN_INFO, tiling_info);
  if (op_desc->GetType() != MEMSET_OP_TYPE) {
    op_desc->SetWorkspaceBytes(tiling_info->GetAllWorkspaces());
  }
  (void)ge::AttrUtils::SetStr(op_desc, kAttrTilingDataStr, tiling_info->GetAllTilingData().str());
  (void)ge::AttrUtils::SetInt(op_desc, ge::TVM_ATTR_NAME_BLOCKDIM, tiling_info->GetBlockDim());
  (void)ge::AttrUtils::SetInt(op_desc, kAicpuBlockDim, tiling_info->GetAicpuBlockDim());
  (void)ge::AttrUtils::SetInt(op_desc, kAttrScheduleMode, tiling_info->GetScheduleMode());
  (void)ge::AttrUtils::SetInt(op_desc, kLocalMemorySize, tiling_info->GetLocalMemorySize());
  FE_LOGD("Set attr block dim[%u], aicpu blockdim[%u] and schedule mode[%u] for op[%s, %s].",
          tiling_info->GetBlockDim(), tiling_info->GetAicpuBlockDim(), tiling_info->GetScheduleMode(),
          op_desc->GetNamePtr(), op_desc->GetTypePtr());

  if (IsStcToDynSoftSyncOp(op_desc)) {
    FE_LOGD("Node[%s] is sync op, no need to store tiling.", op_desc->GetName().c_str());
    return;
  }

  std::string tiling_key;
  (void)ge::AttrUtils::GetStr(op_desc, kTilingRemoveDuplicates, tiling_key);
  if (tiling_key.empty()) {
    FE_LOGW("Tiling cache key of op[%s] is empty.", op_desc->GetName().c_str());
  } else {
    std::lock_guard<std::mutex> lock_guard(run_info_map_mutex);
    run_info_map.emplace(tiling_key, tiling_info);
  }
}

Status GetRunInfoFromGe(const ge::NodePtr &node, const PlatFormInfos &platform_infos, const RunInfoPtr &tiling_info) {
  ge::Operator op = ge::OpDescUtils::CreateOperatorFromNode(node);
  if (node->GetType() == MEMSET_OP_TYPE) {
    if (optiling::AtomicRtParseAndTiling(op, platform_infos, *tiling_info) != ge::GRAPH_SUCCESS) {
      FE_LOGE("Do tiling failed for node:%s.", node->GetName().c_str());
      return FAILED;
    }
  } else {
    if (optiling::AicoreRtParseAndTiling(op, platform_infos, *tiling_info) != ge::GRAPH_SUCCESS) {
      FE_LOGE("Do tiling failed for node:%s.", node->GetName().c_str());
      return FAILED;
    }
  }
  return SUCCESS;
}

Status UpdateTilingResult(const RunInfoPtr &tiling_info, const RunInfoPtr &temp_tiling_info) {
  const std::vector<int64_t> &old_workspace = tiling_info->GetAllWorkspaces();
  if (old_workspace.empty()) {
    tiling_info->SetWorkspaces(temp_tiling_info->GetAllWorkspaces());
    return SUCCESS;
  }

  const std::vector<int64_t> &new_workspace = temp_tiling_info->GetAllWorkspaces();
  if (new_workspace.empty()) {
    return SUCCESS;
  }

  if (old_workspace.size() != new_workspace.size()) {
    FE_LOGE("OldWorkspaceSize[%zu] not equal to newWorkspaceSize[%zu].", old_workspace.size(), new_workspace.size());
    return FAILED;
  }

  std::vector<int64_t> max_workspace;
  for (size_t i = 0U; i < old_workspace.size(); ++i) {
    if (old_workspace[i] < new_workspace[i]) {
      max_workspace.push_back(new_workspace[i]);
    } else {
      max_workspace.push_back(old_workspace[i]);
    }
  }
  tiling_info->SetWorkspaces(max_workspace);

  return SUCCESS;
}

Status TilingForSoftSyncOp(const ge::NodePtr &node, PlatFormInfos &platform_infos,
                           const RunInfoPtr &tiling_info) {
  const std::vector<uint32_t> &vir_type_list = PlatformUtils::Instance().GetVirTypeList();
  for (auto &vir_type : vir_type_list) {
    RunInfoPtr temp_tiling_info;
    FE_MAKE_SHARED(temp_tiling_info = std::make_shared<optiling::utils::OpRunInfo>(0, false, 0), return FAILED);
    FE_CHECK_NOTNULL(temp_tiling_info);
    platform_infos.SetCoreNum(vir_type);
    if (GetRunInfoFromGe(node, platform_infos, temp_tiling_info) != SUCCESS) {
      FE_LOGE("SoftSyncOp[%s] get runinfo from ge with vir_type[%u] failed.", node->GetName().c_str(), vir_type);
      return FAILED;
    }
    if (UpdateTilingResult(tiling_info, temp_tiling_info) != SUCCESS) {
      FE_LOGE("SoftSyncOp[%s] update tiling result with vir_type[%u] failed.", node->GetName().c_str(), vir_type);
      return FAILED;
    }
  }
  return SUCCESS;
}

Status TilingForOneNode(const ge::NodePtr &node) {
  FE_LOGD("Try do Tiling for node:%s.", node->GetName().c_str());
  auto op_desc = node->GetOpDesc();
  RunInfoPtr tiling_info = nullptr;
  if (TilingResultCheck(op_desc, tiling_info) == SUCCESS) {
    SetTilingResult(op_desc, tiling_info);
    return SUCCESS;
  }

  PlatFormInfos platform_infos;
  OptionalInfos opti_compilation_info;
  if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_infos,
      opti_compilation_info) != SUCCESS) {
    FE_LOGE("Do tiling failed for node:%s, failed to get platform.", node->GetName().c_str());
    return FAILED;
  }

  FE_MAKE_SHARED(tiling_info = std::make_shared<optiling::utils::OpRunInfo>(0, false, 0), return FAILED);
  FE_CHECK_NOTNULL(tiling_info);
  const std::string *core_type = ge::AttrUtils::GetStr(op_desc, ATTR_NAME_CUBE_VECTOR_CORE_TYPE);
  if (core_type == nullptr) {
    FE_LOGE("Do tiling failed for node:%s, No core type.", node->GetName().c_str());
    return FAILED;
  }
  bool mix_is_aiv = false;
  std::string final_core_type = *core_type;
  (void)ge::AttrUtils::GetBool(op_desc, kMixIsAiv, mix_is_aiv);
  if (final_core_type == kCoreTypeMixEnhance && mix_is_aiv) {
    final_core_type = kCoreTypeMixAIV;
    FE_LOGI("Op[%s,%s] process aicore mix_aiv node", node->GetNamePtr(), node->GetTypePtr());
  }
  platform_infos.SetCoreNumByCoreType(final_core_type);
  if (GetRunInfoFromGe(node, platform_infos, tiling_info) != SUCCESS) {
    return FAILED;
  }

  if (IsStcToDynSoftSyncOp(op_desc)) {
    FE_LOGD("Node:%s is soft sync node.", node->GetName().c_str());
    if (TilingForSoftSyncOp(node, platform_infos, tiling_info) != SUCCESS) {
      FE_LOGE("Soft sync node[%s] tiling failed.", node->GetName().c_str());
      return FAILED;
    }
  }
  if (UpdateMixByTilingKey(op_desc, tiling_info) != SUCCESS) {
    FE_LOGE("Node[%s] update mix attr by tilingKey failed.", node->GetName().c_str());
    return FAILED;
  }

  SetTilingResult(op_desc, tiling_info);
  FE_LOGD("Success do Tiling for node:%s, tiling_data size:%zu, blockdim:%u.", node->GetName().c_str(),
          tiling_info->GetAllTilingData().str().size(), tiling_info->GetBlockDim());
  if (UpdateTileFwkKernelInfo(op_desc, tiling_info) != SUCCESS) {
    FE_LOGE("Node[%s, %s]: failed to update tile fwk kernel info.", op_desc->GetNamePtr(), op_desc->GetTypePtr());
    return FAILED;
  }
  return SUCCESS;
}

Status UpdateTileFwkKernelInfo(const ge::OpDescPtr &op_desc, const RunInfoPtr &tiling_info) {
  bool tile_fwk_op_flag = false;
  (void)ge::AttrUtils::GetBool(op_desc, kAttrTileFwkOpStr, tile_fwk_op_flag);
  if (!tile_fwk_op_flag) {
    return SUCCESS;
  }
  uint64_t config_key = tiling_info->GetTilingKey();
  FE_LOGD("Node[%s, %s]: config_key is %lu.", op_desc->GetNamePtr(), op_desc->GetTypePtr(), config_key);

  SubkernelInfo subkernel_info;
  if (FatbinInfo::Instance().GetFatbinInfo(op_desc->GetType(), config_key, subkernel_info)) {
    FE_LOGE("Node[%s, %s]: failed to get subkernel info by config key %lu.",
            op_desc->GetNamePtr(), op_desc->GetTypePtr(), config_key);
    return FAILED;
  }
  FE_CHECK_NOTNULL(subkernel_info.subkernel_ptr);

  std::vector<int64_t> workspaces = tiling_info->GetAllWorkspaces();
  if (!workspaces.empty()) {
    subkernel_info.workspace_size += workspaces[0];
  } else {
    FE_LOGW("Node[%s, %s]: workspace list is empty.", op_desc->GetNamePtr(), op_desc->GetTypePtr());
  }
  FE_LOGD("Node[%s, %s]: block dim is %ld, workspace size is %ld.", op_desc->GetNamePtr(), op_desc->GetTypePtr(),
          subkernel_info.block_dim, subkernel_info.workspace_size);

  const uint8_t* subkernel_bin = subkernel_info.subkernel_ptr->GetBinData();
  KernelHeader kernel_header;
  if (memcpy_s(&kernel_header, sizeof(KernelHeader), subkernel_bin, sizeof(KernelHeader)) != EOK) {
    FE_LOGE("Node[%s, %s]: failed to get subkernel header.", op_desc->GetNamePtr(), op_desc->GetTypePtr());
    return FAILED;
  }
  std::vector<char> op_binary_bin(
      subkernel_bin + kernel_header.dataOffset[static_cast<size_t>(KernelContextType::OpBinary)],
      subkernel_bin + kernel_header.dataOffset[static_cast<size_t>(KernelContextType::OpBinary)] +
      kernel_header.dataSize[static_cast<size_t>(KernelContextType::OpBinary)]);
  std::vector<char> kernel_bin(
      subkernel_bin + kernel_header.dataOffset[static_cast<size_t>(KernelContextType::Kernel)],
      subkernel_bin + kernel_header.dataOffset[static_cast<size_t>(KernelContextType::Kernel)] +
      kernel_header.dataSize[static_cast<size_t>(KernelContextType::Kernel)]);
  FE_LOGD("Node[%s, %s]: op binary size is %zu, kernel size is %ld.", op_desc->GetNamePtr(), op_desc->GetTypePtr(),
          op_binary_bin.size(), kernel_bin.size());
  ge::Buffer op_binary_buffer =
      ge::Buffer::CopyFrom(reinterpret_cast<uint8_t*>(op_binary_bin.data()), op_binary_bin.size());
  (void)ge::AttrUtils::SetBytes(op_desc, kAttrSubkernelOpBinaryStr, op_binary_buffer);
  std::string attr_prefix;
  (void)ge::AttrUtils::GetStr(op_desc, kAttrPrefixStr, attr_prefix);
  std::string kernel_name;
  (void)ge::AttrUtils::GetStr(op_desc, attr_prefix + kKernelName, kernel_name);
  ge::OpKernelBinPtr kernel_bin_ptr = nullptr;
  FE_MAKE_SHARED(kernel_bin_ptr =
      std::make_shared<ge::OpKernelBin>(kernel_name, std::move(kernel_bin)), return FAILED);
  (void)op_desc->SetExtAttr(attr_prefix + ge::OP_EXTATTR_NAME_TBE_KERNEL, kernel_bin_ptr);
  (void)ge::AttrUtils::SetInt(op_desc, ge::TVM_ATTR_NAME_BLOCKDIM, subkernel_info.block_dim);
  op_desc->SetWorkspaceBytes({subkernel_info.workspace_size});
  return SUCCESS;
}

bool IsSuppoertedFormat(const ge::Format cur_heavy_format, const uint32_t &cur_sub_format,
                        const vector<ge::Format> &input_formats, const vector<uint32_t> &input_sub_formats) {
  vector<size_t> index;
  size_t format_len = input_formats.size();
  if (input_sub_formats.empty() && cur_sub_format > DEFAULT_SUB_FORMAT) {
    FE_LOGW("[IsSuppoertedFormat] Support subformat_vec is empty.");
    return false;
  }
  if (std::find(input_sub_formats.begin(), input_sub_formats.end(), SUPPORT_ALL_SUB_FORMAT) ==
      input_sub_formats.end() && cur_sub_format > DEFAULT_SUB_FORMAT &&
      std::find(input_sub_formats.begin(), input_sub_formats.end(), cur_sub_format) ==
      input_sub_formats.end()) {
    FE_LOGD("[IsSuppoertedFormat] Cur sub_format not support.");
    return false;
  }

  for (size_t i = 0; i < format_len; ++i) {
    if (cur_heavy_format == input_formats[i]) {
      FE_LOGD("[IsSuppoertedFormat] Heavyformat and subformat check successfully");
      return true;
    }
  }
  FE_LOGD("[IsSuppoertedFormat] Format not support");
  return false;
}
}  // namespace fe

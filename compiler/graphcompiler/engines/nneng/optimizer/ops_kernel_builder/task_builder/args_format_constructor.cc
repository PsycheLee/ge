/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "args_format_constructor.h"
#include "common/op_tensor_utils.h"
#include "common/aicore_util_types.h"
#include "common/aicore_util_attr_define.h"
#include "common/aicore_util_constants.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/op_desc_utils.h"
#include "register/graph_optimizer/fusion_common/unknown_shape_utils.h"

namespace fe {
Status ArgsFormatConstructor::ConstructDynInArgsDesc(size_t id, size_t &arg_id,
    const std::vector<std::pair<std::string, ge::IrInputType>> &ir_inputs) {
  if (arg_id >= ir_inputs.size()) {
    return FAILED;
  }
  auto input_name = op_desc_->GetInputNameByIndex(id);
  FE_LOGD("Node name:%s, input[%zu] name is %s.", op_desc_->GetNamePtr(), id, input_name.c_str());
  if (dyn_num_ == 0) {
    if (input_name != (ir_inputs[arg_id].first + std::to_string(dyn_num_))) {
      REPORT_FE_ERROR("[%s] not equal ir[%zu]name[%s]+[%zu].",
                      input_name.c_str(), arg_id, ir_inputs[arg_id].first.c_str(), dyn_num_);
      return FAILED;
    }
  } else {
    if (input_name != (ir_inputs[arg_id].first + std::to_string(dyn_num_))) {
      dyn_num_ = 0;
      dyn_group_++;
      arg_id = pre_is_dyn_ ? (arg_id + 1) : arg_id;
      dyn_io_vv_.emplace_back(dyn_io_v_);
      dyn_io_v_.clear();
      if (input_name != (ir_inputs[arg_id].first + std::to_string(dyn_num_))) {
        REPORT_FE_ERROR("Io name:[%s] not equal ir[%zu]name[%s] + [%zu].",
                        input_name.c_str(), arg_id, ir_inputs[arg_id].first.c_str(), dyn_num_);
        return FAILED;
      }
    }
  }
  dyn_io_v_.emplace_back(id);
  if (dyn_num_ == 0) {
    if (is_dy_folded_) {
      format_desc_.Append(ge::AddrType::INPUT_DESC, arg_id, true);
    } else {
      format_desc_.Append(ge::AddrType::INPUT, arg_id);
    }
  }
  pre_is_dyn_ = true;
  dyn_num_++;
  return SUCCESS;
}

Status ArgsFormatConstructor::ConstructDynOutArgsDesc(size_t id, size_t &arg_id,
    const std::vector<std::pair<std::string, ge::IrOutputType>> &ir_outputs) {
  if (arg_id >= ir_outputs.size()) {
    return FAILED;
  }
  auto output_name = op_desc_->GetOutputNameByIndex(id);
  FE_LOGD("Node name:%s, output[%zu] name is %s.", op_desc_->GetNamePtr(), id, output_name.c_str());
  if (dyn_num_ == 0) {
    if (output_name != (ir_outputs[arg_id].first + std::to_string(dyn_num_))) {
      REPORT_FE_ERROR("[%s] not equal ir[%zu]name[%s]+[%zu].",
                      output_name.c_str(), arg_id, ir_outputs[arg_id].first.c_str(), dyn_num_);
      return FAILED;
    }
  } else {
    if (output_name != (ir_outputs[arg_id].first + std::to_string(dyn_num_))) {
      dyn_num_ = 0;
      dyn_group_++;
      arg_id = pre_is_dyn_ ? (arg_id + 1) : arg_id;
      dyn_io_vv_.emplace_back(dyn_io_v_);
      dyn_io_v_.clear();
      if (output_name != (ir_outputs[arg_id].first + std::to_string(dyn_num_))) {
        REPORT_FE_ERROR("Io name:[%s] not equal ir[%zu]name[%s] + [%zu].",
                        output_name.c_str(), arg_id, ir_outputs[arg_id].first.c_str(), dyn_num_);
        return FAILED;
      }
    }
  }
  dyn_io_v_.emplace_back(id);
  if (dyn_num_ == 0) {
    if (is_dy_folded_) {
      format_desc_.Append(ge::AddrType::OUTPUT_DESC, arg_id, true);
    } else {
      format_desc_.Append(ge::AddrType::OUTPUT, arg_id);
    }
  }
  pre_is_dyn_ = true;
  dyn_num_++;
  return SUCCESS;
}

void ArgsFormatConstructor::AddDynamicInputDesc(const std::pair<size_t, size_t> &range, size_t &arg_id) {
  dyn_io_v_.clear();
  for (size_t dy_idx = 0; dy_idx < range.second; ++dy_idx) {
    if (!is_dy_folded_) {
      format_desc_.Append(ge::AddrType::INPUT, arg_id++);
      continue;
    }
    if (dy_idx == 0) {
      format_desc_.Append(ge::AddrType::INPUT_DESC, arg_id++, true);
    }
    dyn_io_v_.emplace_back(static_cast<int64_t>(range.first + dy_idx));
  }
  dyn_io_vv_.emplace_back(dyn_io_v_);
}
Status ArgsFormatConstructor::ConstructInArgsDescByIR(const std::vector<std::pair<std::string, ge::IrInputType>>
                                                      &ir_inputs) {
  // (ir index, (input index on graph, range))
  std::map<size_t, std::pair<size_t, size_t>> ir_input_2_range;
  if(ge::OpDescUtils::GetIrInputInstanceDescRange(op_desc_, ir_input_2_range) != ge::GRAPH_SUCCESS) {
    FE_LOGD("Get ir input range failed.");
    return SUCCESS;
  }
  size_t in_num = ir_inputs.size();
  if (in_num > ir_input_2_range.size()) {
    FE_LOGW("Ir size[%zu] bigger than range size[%zu].", in_num, ir_input_2_range.size());
    return SUCCESS;
  }
  size_t arg_id = 0;
  for (size_t ir_idx = 0; ir_idx < in_num; ++ir_idx) {
    const auto &range = ir_input_2_range[ir_idx];
    if (ir_inputs[ir_idx].second == ge::IrInputType::kIrInputRequired) {
      FE_LOGD("Ir Input[%zu] is required range[%zu/%zu].", ir_idx, range.first, range.second);
      format_desc_.Append(ge::AddrType::INPUT, arg_id++);
    } else if (ir_inputs[ir_idx].second == ge::IrInputType::kIrInputOptional) {
      FE_LOGD("Ir Input[%zu] is optional range[%zu/%zu].", ir_idx, range.first, range.second);
      if (range.second == 0 && !is_gen_place_) {
        FE_LOGD("Ir Input[%zu] is optional no need construct.", ir_idx);
        continue;
      }
      format_desc_.Append(ge::AddrType::INPUT, arg_id++);
    } else if (ir_inputs[ir_idx].second == ge::IrInputType::kIrInputDynamic) {
      if (range.second == 0) {
        // if dynamic is 0 need gen place holder, here need append INPUT desc
        FE_LOGD("Ir Input[%zu] is dynamic and no use.", ir_idx);
        continue;
      }
      FE_LOGD("Ir Input[%zu] is dynamic range[%zu/%zu].", ir_idx, range.first, range.second);
      AddDynamicInputDesc(range, arg_id);
    } else {
      REPORT_FE_ERROR("Node[%s][%s] in type %d invalid.",
                      op_desc_->GetNamePtr(), op_desc_->GetTypePtr(), ir_inputs[ir_idx].second);
      return FAILED;
    }
  }
  if (!dyn_io_vv_.empty()) {
    (void)ge::AttrUtils::SetListListInt(op_desc_, "_dynamic_inputs_indexes", dyn_io_vv_);
  }
  return SUCCESS;
}

inline bool NeedConstructByIR(const std::vector<std::pair<std::string, ge::IrInputType>> &ir_inputs,
                              const ge::OpDescPtr op_desc, bool is_gen_place) {
  bool ret = !ir_inputs.empty() && !ge::AttrUtils::HasAttr(op_desc, "_original_fusion_graph");
  ret &= is_gen_place;
  FE_LOGD("Need by ir[%d].", ret);
  return ret;
}

Status ArgsFormatConstructor::ConstructInArgsDesc() {
  const auto &ir_inputs = op_desc_->GetIrInputs();
  if (NeedConstructByIR(ir_inputs, op_desc_, is_gen_place_)) {
    return ConstructInArgsDescByIR(ir_inputs);
  }
  std::vector<uint32_t> input_type_list;
  (void)ge::AttrUtils::GetListInt(op_desc_, kInputParaTypeList, input_type_list);
  size_t all_num = op_desc_->GetAllInputsSize();
  if (input_type_list.size() != all_num) {
    REPORT_FE_ERROR("Node[%s][%s] input para type size[%zu] not equal to input size[%zu].",
                    op_desc_->GetNamePtr(), op_desc_->GetTypePtr(), input_type_list.size(), all_num);
    return FAILED;
  }
  pre_is_dyn_ = false;
  size_t arg_id = 0;
  for (size_t id = 0; id < all_num; ++id) {
    uint32_t in_type = input_type_list[id];
    if (in_type != static_cast<uint32_t>(fe::OpParamType::DYNAMIC) && pre_is_dyn_) {
      pre_is_dyn_ = false;
      arg_id++;
    }
    FE_LOGD("Input[%zu] type is %u.", id, in_type);
    if (in_type == fe::OpParamType::OPTIONAL) {
      bool has_input = (op_desc_->GetInputDescPtr(id) != nullptr);
      FE_LOGD("Input[%zu] is optional use flag:%d, gen place flag:%d.", id, has_input, is_gen_place_);
      if (is_gen_place_ || has_input) {
        format_desc_.Append(ge::AddrType::INPUT, arg_id++);
      } else {
        arg_id++;
        continue;
      }
    } else if (in_type == static_cast<uint32_t>(fe::OpParamType::DYNAMIC)) {
      if (ConstructDynInArgsDesc(id, arg_id, ir_inputs) != SUCCESS) {
        REPORT_FE_ERROR("Node[%s][%s] construct dynamic args desc failed.",
                        op_desc_->GetNamePtr(), op_desc_->GetTypePtr());
        return FAILED;
      }
    } else {
      // normal input
      format_desc_.Append(ge::AddrType::INPUT, arg_id++);
    }
  }
  if (!dyn_io_v_.empty()) {
    dyn_io_vv_.emplace_back(dyn_io_v_);
  }
  if (!dyn_io_vv_.empty()) {
    (void)ge::AttrUtils::SetListListInt(op_desc_, "_dynamic_inputs_indexes", dyn_io_vv_);
  }
  return SUCCESS;
}

Status ArgsFormatConstructor::ConstructOutArgsDesc() {
  std::vector<uint32_t> output_type_list;
  (void)ge::AttrUtils::GetListInt(op_desc_, kOutputParaTypeList, output_type_list);
  size_t all_num = op_desc_->GetOutputsSize();
  if (output_type_list.size() != all_num) {
    REPORT_FE_ERROR("Node[%s][%s] output para type size[%zu] not equal to output size[%zu].",
                    op_desc_->GetNamePtr(), op_desc_->GetTypePtr(), output_type_list.size(), all_num);
    return FAILED;
  }
  pre_is_dyn_ = false;
  const auto &ir_outputs = op_desc_->GetIrOutputs();
  size_t arg_id = 0;
  for (size_t id = 0; id < all_num; ++id) {
    if (output_type_list[id] != static_cast<uint32_t>(fe::OpParamType::DYNAMIC) && pre_is_dyn_) {
      pre_is_dyn_ = false;
      arg_id++;
    }
    FE_LOGD("Output[%zu] type is %u.", id, output_type_list[id]);
    if (output_type_list[id] == static_cast<uint32_t>(fe::OpParamType::DYNAMIC)) {
      if (ConstructDynOutArgsDesc(id, arg_id, ir_outputs) != SUCCESS) {
        REPORT_FE_ERROR("Node[%s][%s] construct dynamic output args desc failed.",
                        op_desc_->GetNamePtr(), op_desc_->GetTypePtr());
        return FAILED;
      }
    } else {
      // normal output
      format_desc_.Append(ge::AddrType::OUTPUT, arg_id++);
    }
  }
  if (!dyn_io_v_.empty()) {
    dyn_io_vv_.emplace_back(dyn_io_v_);
  }
  if (!dyn_io_vv_.empty()) {
    (void)ge::AttrUtils::SetListListInt(op_desc_, "_dynamic_outputs_indexes", dyn_io_vv_);
  }
  return SUCCESS;
}

Status ArgsFormatConstructor::ConstructNodeArgsDesc() {
  FE_CHECK_NOTNULL(op_desc_);
  std::string dyn_mode;
  (void)ge::AttrUtils::GetStr(op_desc_, fe::kAttrDynamicParamMode, dyn_mode);
  is_dy_folded_ = (dyn_mode == fe::kFoldedWithDesc);
  std::string opt_mode;
  (void)ge::AttrUtils::GetStr(op_desc_, fe::kAttrOptionalInputMode, opt_mode);
  is_gen_place_ = (opt_mode == fe::kGenPlaceholder);
  uint32_t mode = 0;
  (void) ge::AttrUtils::GetInt(op_desc_, kModeInArgsFirstField, mode);
  bool inter_core_sync = false;
  (void)ge::AttrUtils::GetBool(op_desc_, kAttrIntercoreSync, inter_core_sync);
  if (mode == IS_MIX_FIRST_FIELD_MODE || inter_core_sync) {
    FE_LOGD("Add ffts addr arg.");
    format_desc_.Append(ge::AddrType::FFTS_ADDR);
  }
  if (ConstructInArgsDesc() != SUCCESS) {
    FE_LOGE("Node construct in args desc failed.");
    return FAILED;
  }
  dyn_io_v_.clear();
  dyn_io_vv_.clear();
  dyn_num_ = 0;
  dyn_group_ = 0;
  if (ConstructOutArgsDesc() != SUCCESS) {
    FE_LOGE("Node construct out args desc failed.");
    return FAILED;
  }
  auto tiling_type = is_ffts_plus_ ? ge::AddrType::TILING_FFTS : ge::AddrType::TILING;
  if (fe::UnknownShapeUtils::IsUnknownShapeOp(*op_desc_)) {
    format_desc_.Append(ge::AddrType::WORKSPACE);
    format_desc_.Append(tiling_type);
  } else {
    auto work_size = op_desc_->GetWorkspaceBytes().size();
    for (size_t i = 0; i < work_size; ++i) {
      format_desc_.Append(ge::AddrType::WORKSPACE, i);
    }
    if (fe::OpTensorUtils::IsStaticReuseBinaryOp(op_desc_)) {
      format_desc_.Append(tiling_type);
    }
  }
  if (!is_ffts_plus_ && ge::AttrUtils::HasAttr(op_desc_, ge::GLOBALWORKSPACE_TYPE)) {
    format_desc_.Append(ge::AddrType::OVERFLOW_ADDR);
  }
  return SUCCESS;
}

Status ArgsFormatConstructor::GetArgsSize(size_t &args_size) {
  if (format_desc_.GetArgsSize(op_desc_, args_size) != ge::GRAPH_SUCCESS) {
    return FAILED;
  }
  return SUCCESS;
}

std::string ArgsFormatConstructor::GetArgsFormatString() {
  return format_desc_.ToString();
}
}  // namespace fe

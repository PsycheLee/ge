/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "reg_load_api_call.h"

#include <sstream>

#include "ascir_ops.h"
#include "common/ge_common/debug/log.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "common/checker.h"
#include "reg_api_call_utils.h"
#include "api_call/utils/api_call_factory.h"
#include "codegen_kernel_api_call_ir.h"

using namespace ge::ops;
using namespace ge::ascir_op;

namespace {
constexpr size_t kDmaMaxLen = 2U;
constexpr size_t kFourAxisNum = 4U;
}
namespace codegen {
Status LoadRegApiCall::ParseAttr(const ascir::NodeView &node) {
  (void)node->attr.ir_attr->GetAttrValue("offset", offset_);
  return ge::SUCCESS;
}

void BuildApiCallIrInCVFusion(ApiCallIr &api_call_ir, DmaSpecificParams &dma_specific_params, const Tensor &gm,
                              const Tensor &ub) {
  api_call_ir.template_params_.emplace_back("AscendC::PaddingMode::Normal");
  api_call_ir.input_params_.emplace_back(gm.Str(), true, "offset");
  api_call_ir.output_params_.emplace_back(ub.Str(), true, "0");
  dma_specific_params.data_copy_params_.block_count_ = "curAivM";
  dma_specific_params.data_copy_params_.block_len_ = "load_block_len";
  dma_specific_params.data_copy_params_.src_stride_ = "load_src_stride";
  dma_specific_params.data_copy_params_.dst_stride_ = "load_dst_stride";
}

void SetApiCallIrDataCopyParams(const TPipe &tpipe, DataCopyParams& data_copy_param,
                                DmaSpecificParams& dma_specific_params) {
  DmaParams dma_param;
  SetDmaParams(tpipe, data_copy_param, dma_param, true);
  dma_specific_params.data_copy_params_.block_count_ = dma_param.block_count;
  dma_specific_params.data_copy_params_.block_len_ = dma_param.block_len;
  dma_specific_params.data_copy_params_.src_stride_ = dma_param.src_stride;
  dma_specific_params.data_copy_params_.dst_stride_ = dma_param.dst_stride;
}

void SetApiCallIrLoopModeParams(const TPipe &tpipe, DataCopyParams& data_copy_param,
                                DmaSpecificParams& dma_specific_params, int64_t input_dtype_size,
                                int64_t output_dtype_size) {
  LoopModeParams loop_mode_param;
  SetLoopModeParams(tpipe, data_copy_param, loop_mode_param, true);
  dma_specific_params.loop_mode_params_.loop_size_.emplace_back("static_cast<uint32_t>(" +
    loop_mode_param.loop_size[0] + ")");
  dma_specific_params.loop_mode_params_.loop_size_.emplace_back("static_cast<uint32_t>(" +
    loop_mode_param.loop_size[1] + ")");
  dma_specific_params.loop_mode_params_.loop_src_stride_.emplace_back("static_cast<uint64_t>(" +
    loop_mode_param.loop_src_stride[0] + " * " + std::to_string(input_dtype_size) + ")");
  dma_specific_params.loop_mode_params_.loop_src_stride_.emplace_back("static_cast<uint64_t>(" +
    loop_mode_param.loop_src_stride[1] + " * " + std::to_string(input_dtype_size) + ")");
  dma_specific_params.loop_mode_params_.loop_dst_stride_.emplace_back("static_cast<uint64_t>(" +
    loop_mode_param.loop_dst_stride[0] + " * " + std::to_string(output_dtype_size) + ")");
  dma_specific_params.loop_mode_params_.loop_dst_stride_.emplace_back("static_cast<uint64_t>(" +
    loop_mode_param.loop_dst_stride[1] + " * " + std::to_string(output_dtype_size) + ")");
}

Status BuildApiCallIrInNormal(const TPipe &tpipe, ApiCallIr &api_call_ir, DmaSpecificParams &dma_specific_params,
                              const Tensor &gm, const Tensor &ub, std::string &gm_offset) {
  DataCopyParams data_copy_param;
  GE_ASSERT_TRUE(CalculateDmaParams(tpipe, ub, ub, data_copy_param), "CalculateDmaParams failed");
  size_t total_len = data_copy_param.repeats.size();
  std::string padding_mode = GetPaddingMode(tpipe, ub, data_copy_param);
  api_call_ir.template_params_.emplace_back(padding_mode);
  std::string ub_offset = "0";

  SetApiCallIrDataCopyParams(tpipe, data_copy_param, dma_specific_params);
  if (total_len > kDmaMaxLen && total_len <= kFourAxisNum) {
    SetApiCallIrLoopModeParams(tpipe, data_copy_param, dma_specific_params, ge::GetSizeByDataType(gm.dtype),
                               ge::GetSizeByDataType(ub.dtype));
  }

  if (total_len > kFourAxisNum) {
    // 超过四层for循环，需要外抛
    std::vector<ascir::SizeExpr> gm_stride(data_copy_param.gm_strides.begin(),
                                           data_copy_param.gm_strides.end() - kFourAxisNum);
    std::vector<ascir::SizeExpr> ub_stride(data_copy_param.ub_strides.begin(),
                                           data_copy_param.ub_strides.end() - kFourAxisNum);
    std::vector<ascir::SizeExpr> repeats(data_copy_param.repeats.begin(),
                                         data_copy_param.repeats.end() - kFourAxisNum);
    std::string gm_inner_offset = CalcInnerOffset(tpipe, gm_stride);
    std::string ub_inner_offset = CalcInnerOffset(tpipe, ub_stride);
    gm_offset = gm_offset + " + " + gm_inner_offset;
    ub_offset = ub_inner_offset;
    for (auto repeat : repeats) {
      api_call_ir.outer_loop_axes_.emplace_back(tpipe.tiler.ActualSize(repeat));
    }
  }
  api_call_ir.input_params_.emplace_back(gm.Str(), true, gm_offset);
  api_call_ir.output_params_.emplace_back(ub.Str(), true, ub_offset);
  return ge::SUCCESS;
}

Status LoadRegApiCall::BuildApiCallIr(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                      const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                      const std::vector<std::reference_wrapper<const Tensor>> &outputs) const {
  const auto &gm = inputs[0].get();
  const auto &ub = outputs[0].get();
  ApiCallIr api_call_ir;
  api_call_ir.api_name_ = api_name_;
  std::string dtype_name;
  Tensor::DtypeName(gm.dtype, dtype_name);
  api_call_ir.template_params_.emplace_back(dtype_name);
  DmaSpecificParams dma_specific_params;
  if (tpipe.cv_fusion_type == ascir::CubeTemplateType::kUBFuse && !ub.is_ub_scalar) {
    BuildApiCallIrInCVFusion(api_call_ir, dma_specific_params, gm, ub);
  } else {
    std::string gm_offset = ub.is_ub_scalar ? "0" : tpipe.tiler.Offset(current_axis, ub.axis, ub.axis_strides);
    gm_offset = gm_offset + " + " + tpipe.tiler.Size(offset_);
    BuildApiCallIrInNormal(tpipe, api_call_ir, dma_specific_params, gm, ub, gm_offset);
  }
  api_call_ir.specific_params_ = dma_specific_params;
  ApiCallIrRegistry::GetInstance().Register(graph_name_, node_name_, api_call_ir);
  return ge::SUCCESS;
}

Status LoadRegApiCall::GenDimensionDesc(const ApiCallIr* api_call_ir, std::stringstream &ss) const {
  auto* dma_params = std::get_if<DmaSpecificParams>(&api_call_ir->specific_params_);
  GE_ASSERT_NOTNULL(dma_params, "dma_params is null, graph name: %s, node name: %s", graph_name_.c_str(),
                    node_name_.c_str());
  ss << dma_params->data_copy_params_.block_count_ << ", ";
  ss << dma_params->data_copy_params_.block_len_ << ", ";
  ss << dma_params->data_copy_params_.src_stride_ << ", ";
  ss << dma_params->data_copy_params_.dst_stride_;
  if (dma_params->loop_mode_params_.loop_size_.size() > 0) {
    ss << ", " << "{" << dma_params->loop_mode_params_.loop_size_[0] << ", "
       << dma_params->loop_mode_params_.loop_size_[1] << ", "
       << dma_params->loop_mode_params_.loop_src_stride_[0] << ", "
       << dma_params->loop_mode_params_.loop_dst_stride_[0] << ", "
       << dma_params->loop_mode_params_.loop_src_stride_[1] << ", "
       << dma_params->loop_mode_params_.loop_dst_stride_[1] << "}";
  }
  ss << ");" << std::endl;
  return ge::SUCCESS;
}
static ApiCallRegister<LoadRegApiCall> register_load_reg_api_call("LoadRegApiCall");
}  // namespace codegen
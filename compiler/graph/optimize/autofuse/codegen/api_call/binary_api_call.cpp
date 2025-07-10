/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "binary_api_call.h"

#include <sstream>
#include "attr_utils.h"
#include "ascir_ops.h"
#include "common_utils.h"
#include "common/ge_common/debug/log.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "common/checker.h"
#include "api_call_factory.h"

namespace codegen {
using namespace std;
using namespace ge::ops;
using namespace ge::ascir_op;
using namespace ascgen_utils;

Status BinaryApicall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
  const std::vector<std::reference_wrapper<const Tensor>> &inputs,
  const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const {
  if (generalized_brc_inline_scene) {
    return BrcInlineGenerate(tpipe, current_axis, inputs, outputs, result);
  }
  size_t x1_idx = 0;
  size_t x2_idx = 1;
  bool switch_scalar = false;
  // 对于input[0]为Data节点，input[1]为Scalar节点，scheduler无法调换顺序，需要codegen调换顺序
  if (inputs[0].get().is_constant) {
    x1_idx = 1;
    x2_idx = 0;
    switch_scalar = true;
  }
  const auto &x1 = inputs[x1_idx].get();
  const auto &x2 = inputs[x2_idx].get();

  GELOGD("x2, is_constant:%d, is_ub_scalar:%d, need_gen_get_value_of_ub_scalar:%d",
         static_cast<int32_t>(x2.is_constant), static_cast<int32_t>(x2.is_ub_scalar),
         static_cast<int32_t>(x2.need_gen_get_value_of_ub_scalar));

  const bool is_scalar = (x2.is_constant);
  const auto &y = outputs[0].get();
  stringstream ss;
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(x1.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(x1.dtype));
  const std::string is_scalar_latter = switch_scalar ? "false" : "true";
  if (x2.is_ub_scalar && x2.need_gen_get_value_of_ub_scalar) {
    if (this->api_name_ == "Div" || this->api_name_ == "Sub") {
      ss << this->api_name_ << "s<" << dtype_name << ", " << is_scalar_latter << ">" << "(" << y << "["
         << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x1 << "["
         << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], "
         << "(" << dtype_name << ")" << x2.ub_scalar_name << ", " << x1.actual_size << ", " << tpipe.tmp_buf << ");"
         << std::endl;
    } else {
      ss << this->api_name_ << "s(";
      ss << y << "[";
      ss << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], ";
      ss << x1 << "[";
      ss << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], ";
      ss << "(" << dtype_name << ")" << x2.ub_scalar_name << ", ";
      ss << x1.actual_size << ");" << std::endl;
    }
  } else if (is_scalar) {
    if (this->api_name_ == "Div" || this->api_name_ == "Sub") {
      ss << this->api_name_ << "s<" << dtype_name << ", " << is_scalar_latter << ">" << "(" << y << "["
         << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x1 << "["
         << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], "
         << "(" << dtype_name << ")" << x2 << ", " << x1.actual_size << ", " << tpipe.tmp_buf << ");" << std::endl;
    } else {
      ss << this->api_name_ << "s(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x1
         << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], "
         << "(" << dtype_name << ")" << x2 << ", " << x1.actual_size << ");" << std::endl;
    }
  } else {
    ss << this->api_name_ << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x1
       << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], " << x2 << "["
       << tpipe.tiler.TensorVectorizedOffset(current_axis, x2) << "], " << x1.actual_size << ");" << std::endl;
  }
  result = ss.str();
  return ge::SUCCESS;
}

std::string BinaryApicall::GetAscendApiName(const std::string &api_name) {
  const std::string prefix = "AscendC::";
  return api_name.find(prefix) != std::string::npos ? api_name : prefix + api_name;
}

Status BinaryApicall::BrcInlineGenerate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
  const std::vector<std::reference_wrapper<const Tensor>> &inputs,
  const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const {
  const auto& x1 = inputs[0].get();
  const auto& x2 = inputs[1].get();

  const auto& y = outputs[0].get();

  std::vector<ge::Expression> i0_v_repeates;
  std::vector<ge::Expression> i1_v_repeates;

  for (size_t i = 0UL; i < x1.vectorized_axis.size(); ++i) {
    auto pos1 = x1.vectorized_axis_pos[i];
    auto pos2 = x2.vectorized_axis_pos[i];
    i0_v_repeates.push_back(x1.axis_size[pos1]);
    i1_v_repeates.push_back(x2.axis_size[pos2]);
  }

  GELOGD("input0_v_stride: %s, input1_v_stride: %s", VectorToStr(x1.vectorized_strides).c_str(), VectorToStr(x2.vectorized_strides).c_str());

  std::vector<ge::Expression> i0_meger_repeates;
  std::vector<ge::Expression> i1_meger_repeates;

  if (input_idx_2_brc_inline[0]) {
    MegerAxisRepeate(i0_v_repeates, i1_v_repeates, i0_meger_repeates, i1_meger_repeates);
  } else {
    MegerAxisRepeate(i1_v_repeates, i0_v_repeates, i1_meger_repeates, i0_meger_repeates);
  }
  
  auto& meger_shape = input_idx_2_brc_inline[0] ? i1_meger_repeates : i0_meger_repeates;

  std::string shape = "{" + tpipe.tiler.ActualSize(meger_shape[0]) + ", " +
                      ge::SymbolicUtils::ToString(meger_shape[1]) + "}";

  ge::Expression v_strides;
  auto& x_in = input_idx_2_brc_inline[0] ? x1 : x2;
  for(size_t i = 0UL; i < x_in.vectorized_axis_pos.size(); ++i) {
    const uint32_t axis_ids = x_in.vectorized_axis_pos[i];
    ge::Expression cur_axis_strides = y.vectorized_strides[i];
    ge::Expression cur_axis_repeats = x_in.axis_size[axis_ids];
    if (cur_axis_repeats != ge::Symbol(1)) {
      break;
    }
    v_strides = cur_axis_strides;
  }

  int64_t type_size = GetSizeByDataType(y.dtype);
  stringstream ss;
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(x1.dtype, dtype_name), "Codegen get data type:%d failed",
    static_cast<int32_t>(x1.dtype));

  ss << "BinaryBrcInlineApiWithTwoVectorizedAxis<" << dtype_name << ">" << "("
    << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
    << x1 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], "
    << x2 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x2) << "], "
    << tpipe.tiler.ActualSize(meger_shape[0]) << ", " << tpipe.tiler.ActualSize(meger_shape[1])
    << ", " << (int)(!input_idx_2_brc_inline[0]) << ", " << (int)(!input_idx_2_brc_inline[1])
    << ", " << tpipe.tiler.ActualSize(v_strides) << ", " << (int)type_size << ", &"
    << GetAscendApiName(this->api_name_) << ", &" << GetAscendApiName(this->api_name_) << ");" << std::endl;
  result = ss.str();
  return ge::SUCCESS;
}

Status BinaryApicall::Init(const ascir::NodeView &node) {
  GE_CHK_STATUS_RET(ApiCall::Init(node));
  generalized_brc_inline_scene = IsGeneralizeBrcInlineScene(node, input_idx_2_brc_inline);
  return ge::SUCCESS;
}

Status BinaryApicall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                               std::string &result) const {
  std::vector<reference_wrapper<const Tensor>> input_tensors;
  for (const auto &in : this->inputs) {
    auto tensor_ptr = tpipe.GetTensor(in->id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, ge::FAILED, "Check[Param] tensor_ptr is nullptr");
    input_tensors.emplace_back(*tensor_ptr);
  }

  std::vector<reference_wrapper<const Tensor>> output_tensors;
  for (const auto &out : this->outputs) {
    auto tensor_ptr = tpipe.GetTensor(out.id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, ge::FAILED, "Check[Param] tensor_ptr is nullptr");
    output_tensors.emplace_back(*tensor_ptr);
  }

  stringstream ss;
  // apicall pre process
  std::string pre_result;
  GE_CHK_STATUS_RET(PreProcess(tpipe, current_axis, output_tensors, pre_result),
                    "Codegen generate API call pre_p failed");
  ss << pre_result;

  std::string local_result;
  GE_CHK_STATUS_RET(Generate(tpipe, current_axis, input_tensors, output_tensors, local_result),
                    "Codegen generate API call failed, api_name: %s", this->api_name_.c_str());
  ss << local_result;

  // apicall post precess
  std::string post_result;
  GE_CHK_STATUS_RET(PostProcess(tpipe, current_axis, output_tensors, post_result),
                    "Codegen generate API call post_p failed");
  ss << post_result;

  result = ss.str();
  return ge::SUCCESS;
}

REGISTER_API_CALL_INFO(Div, BinaryApicall, Div);
REGISTER_API_CALL_INFO(Sub, BinaryApicall, Sub);
REGISTER_API_CALL_INFO(Add, BinaryApicall, Add);
REGISTER_API_CALL_INFO(Mul, BinaryApicall, Mul);
REGISTER_API_CALL_INFO(TrueDiv, BinaryApicall, Div);
REGISTER_API_CALL_INFO(Minimum, BinaryApicall, AscendC::Min);
REGISTER_API_CALL_INFO(Maximum, BinaryApicall, AscendC::Max);
}  // namespace codegen
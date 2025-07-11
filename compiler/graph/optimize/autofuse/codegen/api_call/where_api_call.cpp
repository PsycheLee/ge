/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "where_api_call.h"

#include <sstream>
#include "attr_utils.h"
#include "ascir_ops.h"
#include "common_utils.h"
#include "common/ge_common/debug/log.h"
#include "graph/ascendc_ir/utils//asc_tensor_utils.h"
#include "common/checker.h"
#include "api_call_factory.h"

namespace codegen {
using namespace std;
using namespace ge::ops;
using namespace ge::ascir_op;
using namespace ascgen_utils;


static void SaveApiLoopAxisParams(const VectorizedAixsLoopMergeStatus &merge_info, ApiLoopParams &param) {
  if (merge_info.merge_repeats.size() == 1) {
    param.cal_count = merge_info.merge_repeats[0];
  } else if (merge_info.merge_repeats.size() > 1) {
    int64_t total_len = merge_info.merge_repeats.size();
    param.cal_count = merge_info.merge_repeats[total_len - 1];
    param.input_second_to_last_stride = merge_info.inputs_strides[0][total_len - 2];
    param.output_second_to_last_stride = merge_info.outputs_strides[0][total_len - 2];

    param.outer_repeats.assign(merge_info.merge_repeats_str.begin(), merge_info.merge_repeats_str.end() - 1);
    for (size_t i = 0; i < param.inputs_strides.size(); i++) {
      param.inputs_strides[i].assign(merge_info.inputs_strides[i].begin(),
        merge_info.inputs_strides[i].end() - 1);
    }

    for (size_t i = 0; i < param.outputs_strides.size(); i++) {
      param.outputs_strides[i].assign(merge_info.outputs_strides[i].begin(),
        merge_info.outputs_strides[i].end() - 1);
    }
  }
}

static void GetOneAxisSize(const TPipe &tpipe, const Tensor &tensor, const uint32_t idx, std::stringstream &ss) {
  auto axis_pos = tensor.vectorized_axis_pos[idx];
  ascir::AxisId axis_id = tensor.axis[axis_pos];
  if (tpipe.tiler.GetAxis(axis_id).type != ascir::Axis::Type::kAxisTypeTileInner
      || tensor.vectorized_axis[0] == axis_id) {
    ss << tpipe.tiler.ActualSize(tensor.axis_size[axis_pos]);
    return;
  }
  ss << tpipe.tiler.Size(tensor.axis_size[axis_pos]);
}

static void SaveApiLoopAxisStatus(const std::vector<Tensor> &inputs, const std::vector<Tensor> &outputs, int64_t vec_cur_idx,
                           VectorizedAixsLoopStatus &axis_info, VectorizedAixsLoopMergeStatus &merge_info,
                           const TPipe &tpipe) {
  stringstream ss;
  auto axis_pos = inputs[0].vectorized_axis_pos[vec_cur_idx];
  GetOneAxisSize(tpipe, inputs[0], vec_cur_idx, ss);
  merge_info.merge_repeats_str.emplace_back(ss.str());
  merge_info.merge_repeats.emplace_back(inputs[0].axis_size[axis_pos]);

  for (size_t i = 0; i < inputs.size(); i++) {
    merge_info.inputs_strides[i].emplace_back(inputs[i].vectorized_strides[vec_cur_idx]);
    axis_info.prev_input_axis_stride[i] = inputs[i].vectorized_strides[vec_cur_idx];
  }

  for (size_t i = 0; i < outputs.size(); i++) {
    merge_info.outputs_strides[i].emplace_back(outputs[i].vectorized_strides[vec_cur_idx]);
    axis_info.prev_output_axis_stride[i] = outputs[i].vectorized_strides[vec_cur_idx];
  }

  axis_info.prev_repeat = inputs[0].axis_size[axis_pos];
}

static bool CheckAxisContinuous(const std::vector<Tensor> &inputs, const std::vector<Tensor> &outputs,
                         VectorizedAixsLoopStatus &axis_info, int64_t index) {
  for (size_t i = 0; i < inputs.size(); i++) {
    ascir::SizeExpr cur_axis_stride = axis_info.prev_input_axis_stride[i] * axis_info.prev_repeat;
    if (cur_axis_stride != inputs[i].vectorized_strides[index]) {
      return false;
    }
  }
  for (size_t i = 0; i < outputs.size(); i++) {
    ascir::SizeExpr cur_axis_stride = axis_info.prev_output_axis_stride[i] * axis_info.prev_repeat;
    if (cur_axis_stride != outputs[i].vectorized_strides[index]) {
      return false;
    }
  }
  return true;
}

static bool GenerateApiLoopParams(const std::vector<Tensor> &inputs, const std::vector<Tensor> &outputs, ApiLoopParams &param,
                           const TPipe &tpipe) {
  param.inputs_strides.resize(inputs.size());
  param.outputs_strides.resize(outputs.size());
  VectorizedAixsLoopStatus axis_info;
  for (size_t i = 0; i < inputs.size(); i++) {
    axis_info.prev_input_axis_stride.push_back(ge::ops::One);
  }
  for (size_t i = 0; i < outputs.size(); i++) {
    axis_info.prev_output_axis_stride.push_back(ge::ops::One);
  }
  VectorizedAixsLoopMergeStatus merge_info;
  merge_info.inputs_strides.resize(inputs.size());
  merge_info.outputs_strides.resize(outputs.size());

  int64_t vec_cur_idx = inputs[0].vectorized_axis.size() - 1;         // 由内向外遍历向量化轴
  bool has_non_zero_axis = false;
  while(vec_cur_idx >= 0) {
    bool ignore_zero_axis = has_non_zero_axis || vec_cur_idx == 0 ||
                            inputs[0].vectorized_strides[vec_cur_idx - 1] == One ||
                            inputs[0].vectorized_strides[vec_cur_idx - 1] == Zero;
    if (inputs[0].vectorized_strides[vec_cur_idx] == Zero && ignore_zero_axis) {
      vec_cur_idx--;
      continue;
    }
    has_non_zero_axis = true;
    if (!CheckAxisContinuous(inputs, outputs, axis_info, vec_cur_idx)) {          // 检查vec-cur-idx位置的向量化轴的步长是否连续
      SaveApiLoopAxisStatus(inputs, outputs, vec_cur_idx, axis_info, merge_info, tpipe);
      vec_cur_idx--;
      continue;
    }

    if (merge_info.merge_repeats.empty()) {
      SaveApiLoopAxisStatus(inputs, outputs, vec_cur_idx, axis_info, merge_info, tpipe);
      vec_cur_idx--;
      continue;
    }

    std::string product_str;
    stringstream ss;
    auto axis_pos = inputs[0].vectorized_axis_pos[vec_cur_idx];
    GetOneAxisSize(tpipe, inputs[0], vec_cur_idx, ss);
    product_str = ss.str() + " * " + merge_info.merge_repeats_str.back();
    merge_info.merge_repeats_str.pop_back();
    merge_info.merge_repeats_str.push_back(product_str);

    ascir::SizeExpr product = inputs[0].axis_size[axis_pos] * merge_info.merge_repeats.back();
    axis_info.prev_repeat = product;
    merge_info.merge_repeats.pop_back();
    merge_info.merge_repeats.push_back(product);

    for (size_t i = 0; i < inputs.size(); i++) {
      axis_info.prev_input_axis_stride[i] = inputs[i].vectorized_strides[vec_cur_idx];
    }

    for (size_t i = 0; i < outputs.size(); i++) {
      axis_info.prev_output_axis_stride[i] = outputs[i].vectorized_strides[vec_cur_idx];
    }
    axis_info.prev_repeat = inputs[0].axis_size[axis_pos];
    vec_cur_idx--;
  }
  std::reverse(merge_info.merge_repeats.begin(), merge_info.merge_repeats.end());
  std::reverse(merge_info.merge_repeats_str.begin(), merge_info.merge_repeats_str.end());
  for (size_t i = 0; i < merge_info.inputs_strides.size(); i++) {
    std::reverse(merge_info.inputs_strides[i].begin(), merge_info.inputs_strides[i].end());
  }

  for (size_t i = 0; i < merge_info.outputs_strides.size(); i++) {
    std::reverse(merge_info.outputs_strides[i].begin(), merge_info.outputs_strides[i].end());
  }

  SaveApiLoopAxisParams(merge_info, param);
  return true;
}

static std::string CalcInnerOffset(const TPipe &tpipe, const std::vector<ascir::SizeExpr> &strides) {
  std::stringstream ss;
  for (size_t i = 0; i < strides.size(); i++) {
    ss << "outer_for_" << i << " * " << tpipe.tiler.Size(strides[i]);
    if (i != strides.size() - 1) {
      ss << " + ";
    }
  }
  return ss.str();
}

static void CreateComputeNodeOuterFor(const TPipe &tpipe, const std::vector<std::string> &outer_repeats,
 const std::stringstream &ss1, std::stringstream& ss, size_t cur_idx) {
  if (cur_idx == outer_repeats.size()) {
    return;
  }
  ss << "for( int outer_for_" <<cur_idx << " = 0; outer_for_" << cur_idx << " < "
     << outer_repeats[cur_idx] << "; outer_for_" << cur_idx << "++) {" << std::endl;
  CreateComputeNodeOuterFor(tpipe, outer_repeats, ss1, ss, cur_idx + 1);
  if (cur_idx == outer_repeats.size() - 1) {
    ss << ss1.str() << std::endl;
  }
  ss << "}" << std::endl;
}

Status WhereApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
  const std::vector<std::reference_wrapper<const Tensor>> &inputs,
  const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const {
  size_t x1_idx = 0;
  size_t x2_idx = 1;
  size_t x3_idx = 2;
  auto x1 = inputs[x1_idx].get();
  auto x2 = inputs[x2_idx].get();
  auto x3 = inputs[x3_idx].get();
  auto y = outputs[0].get();

  GELOGD("x2, is_constant:%d, is_ub_scalar:%d, need_gen_get_value_of_ub_scalar:%d",
    static_cast<int32_t>(x2.is_constant),
    static_cast<int32_t>(x2.is_ub_scalar),
    static_cast<int32_t>(x2.need_gen_get_value_of_ub_scalar));
  GELOGD("x3, is_constant:%d, is_ub_scalar:%d, need_gen_get_value_of_ub_scalar:%d",
    static_cast<int32_t>(x3.is_constant),
    static_cast<int32_t>(x3.is_ub_scalar),
    static_cast<int32_t>(x3.need_gen_get_value_of_ub_scalar));

  // todo 暂不支持非标量且需要广播的场景
  ApiLoopParams param;
  std::vector<Tensor> ub_inputs;
  std::vector<Tensor> ub_outputs;
  ub_inputs.push_back(x1);
  if (!x2.is_constant && !x2.need_gen_get_value_of_ub_scalar) {
    ub_inputs.push_back(x2);
  }
  if (!x3.is_constant && !x3.need_gen_get_value_of_ub_scalar) {
    ub_inputs.push_back(x3);
  }
  ub_outputs.push_back(y);
  bool status = GenerateApiLoopParams(ub_inputs, ub_outputs, param, tpipe);
  GE_ASSERT_TRUE(status, "GenerateApiLoopParams failed");
  stringstream ss;

  const bool x2_is_scalar_scene = (x2.is_constant) || (x2.is_ub_scalar && x2.need_gen_get_value_of_ub_scalar);
  const bool x3_is_scalar_scene = (x3.is_constant) || (x3.is_ub_scalar && x3.need_gen_get_value_of_ub_scalar);
  // api层面x2 x3 dtype类型一样
  std::string x2_dtype_name;
  std::string x3_dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(x2.dtype, x2_dtype_name),
    "Codegen get data type:%d failed", static_cast<int32_t>(x2.dtype));
  GE_CHK_STATUS_RET(Tensor::DtypeName(x3.dtype, x3_dtype_name),
  "Codegen get data type:%d failed", static_cast<int32_t>(x3.dtype));
  GE_ASSERT_TRUE(x2_dtype_name == x3_dtype_name, "x2_dtype_name:%s, x3_dtype_name:%s",
    x2_dtype_name.c_str(), x3_dtype_name.c_str());
  std::string x2_scalar = x2.need_gen_get_value_of_ub_scalar ? ("(" + x2_dtype_name + ")" + x2.ub_scalar_name) : x2.Str();
  std::string x3_scalar = x3.need_gen_get_value_of_ub_scalar ? ("(" + x3_dtype_name + ")" + x3.ub_scalar_name) : x3.Str();
  // 参考cast
  if (param.outer_repeats.size() == 0) {  // 没有loop，调用原where
    std::cout << "[Where] This is (x2_scalar/x3_scalar) in where api call" << std::endl;
    ss << this->api_name_ << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "  // 输出
       << x1 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], ";                    // 输入1
    if (x2_is_scalar_scene) {
      ss << x2_scalar << ", ";  // 输入2
    } else {
      ss << x2 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x2) << "], ";  // 输入2
    }
    if (x3_is_scalar_scene) {
      ss << x3_scalar << ", ";  // 输入3
    } else {
      ss << x3 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x3) << "], ";  // 输入3
    }
    ss << x1.actual_size << ", " << tpipe.tmp_buf << ");" << std::endl;
  } else {  // 有loop，调用两根轴输入的新where接口
    std::stringstream ss1;
    if (x2_is_scalar_scene && x3_is_scalar_scene) {
      std::cout << "[Where] This is for(x2_scalar x3_scalar) in where api call" << std::endl;
      // Broadcast src0 and src1
      ss << "LocalTensor<float> src0_buf = " << tpipe.tmp_buf << "[0].template ReinterpretCast<float>();" << std::endl;
      ss << "Duplicate(src0_buf[0], (float)" << x2_scalar << ", KernelUtils::BlkSize<float>());" << std::endl;
      ss << "LocalTensor<float> src1_buf = " << tpipe.tmp_buf << "[ONE_BLK_SIZE].template ReinterpretCast<float>();" << std::endl;
      ss << "Duplicate(src1_buf[0], (float)" << x3_scalar << ", KernelUtils::BlkSize<float>());" << std::endl;
      // 计算 output stride
      size_t output_strides_size = param.outputs_strides[0].size();
      std::vector<ascir::SizeExpr> inner_output_strides(param.outputs_strides[0].begin(),
                                                        param.outputs_strides[0].begin() + output_strides_size - 1);
      std::string output_inner_offset = output_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner_output_strides);
      // 计算 input stride
      uint32_t index = 0U;
      size_t input0_strides_size = param.inputs_strides[index].size();
      std::vector<ascir::SizeExpr> inner0_input_strides(param.inputs_strides[index].begin(),
                                                      param.inputs_strides[index].begin() + input0_strides_size - 1);
      std::string input0_inner_offset = input0_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner0_input_strides);

      ss1 << this->api_name_ << "<true, true>(" << y << "[" << output_inner_offset << "], " << x1 << "[" << input0_inner_offset << "], "
          << "src0_buf[0], "
          << "src1_buf[0], "
          << param.outer_repeats[param.outer_repeats.size() - 1] << ", " << tpipe.tiler.ActualSize(param.cal_count) << ", "
          << tpipe.tiler.Size(param.output_second_to_last_stride) << ", "
          << tpipe.tiler.Size(param.input_second_to_last_stride) << ", "
          << "ONE_BLK_SIZE / sizeof(float), "
          << "ONE_BLK_SIZE / sizeof(float), "
          << tpipe.tmp_buf << ", ONE_BLK_SIZE * 2);" << std::endl;
      if (param.outer_repeats.size() == 1) {
        ss << ss1.str();
      } else {
        std::vector<std::string> inner_outer_repeats(param.outer_repeats.begin(),
                                                     param.outer_repeats.begin() + param.outer_repeats.size() - 1);
        CreateComputeNodeOuterFor(tpipe, param.outer_repeats, ss1, ss, 0);
      }
    } else if (x2_is_scalar_scene) {
      std::cout << "[Where] This is for(x2_scalar) in where api call" << std::endl;
      // Broadcast src0
      ss << "LocalTensor<float> src0_buf = " << tpipe.tmp_buf << "[0].template ReinterpretCast<float>();" << std::endl;
      ss << "Duplicate(src0_buf[0], (float)" << x2_scalar << ", KernelUtils::BlkSize<float>());" << std::endl;
      // 计算 output stride
      size_t output_strides_size = param.outputs_strides[0].size();
      std::vector<ascir::SizeExpr> inner_output_strides(param.outputs_strides[0].begin(),
                                                        param.outputs_strides[0].begin() + output_strides_size - 1);
      std::string output_inner_offset = output_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner_output_strides);
      // 计算 input stride
      uint32_t index = 0U;
      size_t input0_strides_size = param.inputs_strides[index].size();
      std::vector<ascir::SizeExpr> inner0_input_strides(param.inputs_strides[index].begin(),
                                                      param.inputs_strides[index].begin() + input0_strides_size - 1);
      std::string input0_inner_offset = input0_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner0_input_strides);

      index++;
      size_t input2_strides_size = param.inputs_strides[index].size();
      std::vector<ascir::SizeExpr> inner2_input_strides(param.inputs_strides[index].begin(),
                                                      param.inputs_strides[index].begin() + input2_strides_size - 1);
      std::string input2_inner_offset = input2_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner2_input_strides);

      ss1 << this->api_name_ << "<true, false>(" << y << "[" << output_inner_offset << "], " << x1 << "[" << input0_inner_offset << "], "
          << "src0_buf[0], "
          << x3 << "[" << input2_inner_offset << "], "  // 输入3
          << param.outer_repeats[param.outer_repeats.size() - 1] << ", " << tpipe.tiler.ActualSize(param.cal_count) << ", "
          << tpipe.tiler.Size(param.output_second_to_last_stride) << ", "
          << tpipe.tiler.Size(param.input_second_to_last_stride) << ", "
          << "ONE_BLK_SIZE / sizeof(float), "
          << tpipe.tiler.Size(param.input_second_to_last_stride) << ", "
          << tpipe.tmp_buf << ", ONE_BLK_SIZE);" << std::endl;
      if (param.outer_repeats.size() == 1) {
        ss << ss1.str();
      } else {
        std::vector<std::string> inner_outer_repeats(param.outer_repeats.begin(),
                                                     param.outer_repeats.begin() + param.outer_repeats.size() - 1);
        CreateComputeNodeOuterFor(tpipe, param.outer_repeats, ss1, ss, 0);
      }
    } else if (x3_is_scalar_scene) {
      std::cout << "[Where] This is for(x3_scalar) in where api call" << std::endl;
      // Broadcast src1
      ss << "LocalTensor<float> src1_buf = " << tpipe.tmp_buf << "[0].template ReinterpretCast<float>();" << std::endl;
      ss << "Duplicate(src1_buf[0], (float)" << x3_scalar << ", KernelUtils::BlkSize<float>());" << std::endl;
      // 计算 output stride
      size_t output_strides_size = param.outputs_strides[0].size();
      std::vector<ascir::SizeExpr> inner_output_strides(param.outputs_strides[0].begin(),
                                                        param.outputs_strides[0].begin() + output_strides_size - 1);
      std::string output_inner_offset = output_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner_output_strides);
      // 计算 input stride
      uint32_t index = 0U;
      size_t input0_strides_size = param.inputs_strides[index].size();
      std::vector<ascir::SizeExpr> inner0_input_strides(param.inputs_strides[index].begin(),
                                                      param.inputs_strides[index].begin() + input0_strides_size - 1);
      std::string input0_inner_offset = input0_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner0_input_strides);

      index++;
      size_t input1_strides_size = param.inputs_strides[index].size();
      std::vector<ascir::SizeExpr> inner1_input_strides(param.inputs_strides[index].begin(),
                                                      param.inputs_strides[index].begin() + input1_strides_size - 1);
      std::string input1_inner_offset = input1_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner1_input_strides);

      ss1 << this->api_name_ << "<false, true>(" << y << "[" << output_inner_offset << "], " << x1 << "[" << input0_inner_offset << "], "
          << x2 << "[" << input1_inner_offset << "], "  // 输入2
          << "src1_buf[0], "
          << param.outer_repeats[param.outer_repeats.size() - 1] << ", " << tpipe.tiler.ActualSize(param.cal_count) << ", "
          << tpipe.tiler.Size(param.output_second_to_last_stride) << ", "
          << tpipe.tiler.Size(param.input_second_to_last_stride) << ", "
          << tpipe.tiler.Size(param.input_second_to_last_stride) << ", "
          << "ONE_BLK_SIZE / sizeof(float), "
          << tpipe.tmp_buf << ", ONE_BLK_SIZE);" << std::endl;
      if (param.outer_repeats.size() == 1) {
        ss << ss1.str();
      } else {
        std::vector<std::string> inner_outer_repeats(param.outer_repeats.begin(),
                                                     param.outer_repeats.begin() + param.outer_repeats.size() - 1);
        CreateComputeNodeOuterFor(tpipe, param.outer_repeats, ss1, ss, 0);
      }
    } else {
      // 参考cast/compare
      std::cout << "[Where] This is for() in where api call" << std::endl;
      // 计算 output stride
      size_t output_strides_size = param.outputs_strides[0].size();
      std::vector<ascir::SizeExpr> inner_output_strides(param.outputs_strides[0].begin(),
                                                        param.outputs_strides[0].begin() + output_strides_size - 1);
      std::string output_inner_offset = output_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner_output_strides);
      // 计算 input stride
      uint32_t index = 0U;
      size_t input0_strides_size = param.inputs_strides[index].size();
      std::vector<ascir::SizeExpr> inner0_input_strides(param.inputs_strides[index].begin(),
                                                      param.inputs_strides[index].begin() + input0_strides_size - 1);
      std::string input0_inner_offset = input0_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner0_input_strides);

      index++;
      size_t input1_strides_size = param.inputs_strides[index].size();
      std::vector<ascir::SizeExpr> inner1_input_strides(param.inputs_strides[index].begin(),
                                                      param.inputs_strides[index].begin() + input1_strides_size - 1);
      std::string input1_inner_offset = input1_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner1_input_strides);

      index++;
      size_t input2_strides_size = param.inputs_strides[index].size();
      std::vector<ascir::SizeExpr> inner2_input_strides(param.inputs_strides[index].begin(),
                                                      param.inputs_strides[index].begin() + input2_strides_size - 1);
      std::string input2_inner_offset = input2_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner2_input_strides);

      ss1 << this->api_name_ << "<false, false>(" << y << "[" << output_inner_offset << "], " << x1 << "[" << input0_inner_offset << "], "
          << x2 << "[" << input1_inner_offset << "], "  // 输入2
          << x3 << "[" << input2_inner_offset << "], "  // 输入3
          << param.outer_repeats[param.outer_repeats.size() - 1] << ", " << tpipe.tiler.ActualSize(param.cal_count) << ", "
          << tpipe.tiler.Size(param.output_second_to_last_stride) << ", "
          << tpipe.tiler.Size(param.input_second_to_last_stride) << ", "
          << tpipe.tiler.Size(param.input_second_to_last_stride) << ", "
          << tpipe.tiler.Size(param.input_second_to_last_stride) << ", "
          << tpipe.tmp_buf << ", 0);" << std::endl;
      if (param.outer_repeats.size() == 1) {
        ss << ss1.str();
      } else {
        std::vector<std::string> inner_outer_repeats(param.outer_repeats.begin(),
                                                     param.outer_repeats.begin() + param.outer_repeats.size() - 1);
        CreateComputeNodeOuterFor(tpipe, param.outer_repeats, ss1, ss, 0);
      }
    }
  }

  result = ss.str();
  return ge::SUCCESS;
}


Status WhereApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis, std::string &result) const {
  std::vector<reference_wrapper<const Tensor>> input_tensors;
  for (const auto& in : this->inputs) {
    auto tensor_ptr = tpipe.GetTensor(in->id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, ge::FAILED, "Check[Param] tensor_ptr is nullptr");
    input_tensors.emplace_back(*tensor_ptr);
  }

  std::vector<reference_wrapper<const Tensor>> output_tensors;
  for (const auto& out : this->outputs) {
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
  GE_CHK_STATUS_RET(Generate(tpipe, current_axis, input_tensors, output_tensors,local_result),
                      "Codegen generate API call failed, api_name: %s", this->api_name_.c_str());
  ss << local_result;

  // apicall post process
  std::string post_result;
  GE_CHK_STATUS_RET(PostProcess(tpipe, current_axis, output_tensors, post_result),
    "Codegen generate API call post_p failed");
  ss << post_result;

  result = ss.str();
  return ge::SUCCESS;
}

REGISTER_API_CALL_INFO(Where, WhereApiCall, Where);
REGISTER_API_CALL_INFO(Select, WhereApiCall, Select);
}

/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "compare_api_call.h"

#include <sstream>
#include "attr_utils.h"
#include "ascir_ops.h"
#include "common_utils.h"
#include "common/ge_common/debug/log.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "common/checker.h"
#include "api_call_factory.h"
#include "api_call_utils.h"

namespace codegen {
using namespace std;
using namespace ge::ops;
using namespace ge::ascir_op;
using namespace ascgen_utils;

static bool EnableCompareMaskModeOptimize(const std::string &input_dtype, const std::string &compare_mode) {
  std::set<std::string> candidates = {"float", "half", "int32_t"};
  std::set<std::string> dtype_supports = {"EQ", "NE", "GT", "LE", "GE"};
  return candidates.count(input_dtype) || (input_dtype == "int64_t" && dtype_supports.count(compare_mode));
}

Status CompareApiCall::Generate(std::string compare_mode, const TPipe &tpipe,
                                const std::vector<ascir::AxisId> &current_axis,
                                const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                std::string &result) const {
  auto x1 = inputs[0].get();
  auto x2 = inputs[1].get();
  auto y = outputs[0].get();
  stringstream ss;
  ApiLoopParams param;
  std::vector<Tensor> ub_inputs;
  std::vector<Tensor> ub_outputs;

  // 如果第2个输入是ub_scalar场景, 初始化x2为ub_scalar对应的变量
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(x2.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(x2.dtype));
  std::string x2_scalar = x2.Str();
  if (x2.is_ub_scalar && x2.need_gen_get_value_of_ub_scalar) {
    x2_scalar = "(" + dtype_name + ")" + x2.ub_scalar_name;
  }

  bool is_scalar_scene = (x2.is_constant) || (x2.is_ub_scalar && x2.need_gen_get_value_of_ub_scalar);
  if (is_scalar_scene) {
    ub_inputs.push_back(x1);
    ub_outputs.push_back(y);
    bool status = GenerateApiLoopParams(ub_inputs, ub_outputs, param, tpipe);
    GE_ASSERT_TRUE(status, "GenerateApiLoopParams failed");
    if (param.outer_repeats.size() == 0U) {
      ss << "CompareScalarExtend" << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
         << x1 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], " << x2_scalar << ", "
         << "CMPMODE::" << compare_mode << ", " << x1.actual_size << ", " << tpipe.tmp_buf << ");" << std::endl;
    } else {
      std::string input_inner_offset = CalcInnerOffset(tpipe, param.inputs_strides[0]);
      std::string output_inner_offset = CalcInnerOffset(tpipe, param.outputs_strides[0]);
      std::stringstream ss1;
      ss1 << "CompareScalarExtend" << "(" << y << "[" << output_inner_offset << "], " << x1 << "[" << input_inner_offset
          << "], " << x2_scalar << ", "
          << "CMPMODE::" << compare_mode << ", " << tpipe.tiler.ActualSize(param.cal_count) << ", " << tpipe.tmp_buf
          << ");" << std::endl;
      CreateComputeNodeOuterFor(param.outer_repeats, ss1, ss, 0);
    }
  } else {
    ub_inputs.push_back(x1);
    ub_inputs.push_back(x2);
    ub_outputs.push_back(y);
    bool status = GenerateApiLoopParams(ub_inputs, ub_outputs, param, tpipe);
    GE_ASSERT_TRUE(status, "GenerateApiLoopParams failed");
    size_t outer_repeats_size = param.outer_repeats.size();
    if (outer_repeats_size == 0U) {
      ss << "CompareExtend" << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x1
         << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], " << x2 << "["
         << tpipe.tiler.TensorVectorizedOffset(current_axis, x2) << "], "
         << "CMPMODE::" << compare_mode << ", " << x1.actual_size << ", " << tpipe.tmp_buf << ");" << std::endl;
    } else {
      if (EnableCompareMaskModeOptimize(dtype_name, compare_mode)) {
        // 目前只会对float32和float16相互转换的case做mask模式下的性能优化
        size_t input0_strides_size = param.inputs_strides[0].size();
        std::vector<ascir::SizeExpr> inner0_input_strides(param.inputs_strides[0].begin(),
                                                          param.inputs_strides[0].begin() + input0_strides_size - 1);
        std::string input0_inner_offset = input0_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner0_input_strides);

        size_t input1_strides_size = param.inputs_strides[1].size();
        std::vector<ascir::SizeExpr> inner1_input_strides(param.inputs_strides[1].begin(),
                                                          param.inputs_strides[1].begin() + input1_strides_size - 1);
        std::string input1_inner_offset = input1_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner1_input_strides);

        size_t output_strides_size = param.outputs_strides[0].size();
        std::vector<ascir::SizeExpr> inner_output_strides(param.outputs_strides[0].begin(),
                                                          param.outputs_strides[0].begin() + output_strides_size - 1);
        std::string output_inner_offset = output_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner_output_strides);

        std::string dtype_size = "4";
        std::stringstream ss1;
        ss1 << "CompareExtend<" << dtype_name << ", CMPMODE::" << compare_mode << ">(" << y << "["
            << output_inner_offset << "], " << x1 << "[" << input0_inner_offset << "], " << x2 << "["
            << input1_inner_offset << "], " << param.outer_repeats[outer_repeats_size - 1] << ", "
            << tpipe.tiler.ActualSize(param.cal_count) << ", " << tpipe.tiler.Size(param.input_second_to_last_stride)
            << ", " << tpipe.tiler.Size(param.output_second_to_last_stride) << ", " << tpipe.tmp_buf << ");"
            << std::endl;
        if (outer_repeats_size == 1) {
          ss << ss1.str();
        } else {
          std::vector<std::string> inner_outer_repeats(param.outer_repeats.begin(),
                                                       param.outer_repeats.begin() + outer_repeats_size - 1);
          CreateComputeNodeOuterFor(inner_outer_repeats, ss1, ss, 0);
        }
      } else {
        std::string x1_inner_offset = CalcInnerOffset(tpipe, param.inputs_strides[0]);
        std::string x2_inner_offset = CalcInnerOffset(tpipe, param.inputs_strides[1]);
        std::string output_inner_offset = CalcInnerOffset(tpipe, param.outputs_strides[0]);
        std::stringstream ss1;
        ss1 << "CompareExtend" << "(" << y << "[" << output_inner_offset << "], " << x1 << "[" << x1_inner_offset
            << "], " << x2 << "[" << x2_inner_offset << "], "
            << "CMPMODE::" << compare_mode << ", " << tpipe.tiler.ActualSize(param.cal_count) << ", " << tpipe.tmp_buf
            << ");" << std::endl;
        CreateComputeNodeOuterFor(param.outer_repeats, ss1, ss, 0);
      }
    }
  }

  result = ss.str();
  return ge::SUCCESS;
}

Status CompareApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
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
  GE_CHK_STATUS_RET(Generate(this->api_name_, tpipe, current_axis, input_tensors, output_tensors, local_result),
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

REGISTER_API_CALL_INFO(Ge, CompareApiCall, GE);
REGISTER_API_CALL_INFO(Eq, CompareApiCall, EQ);
REGISTER_API_CALL_INFO(Ne, CompareApiCall, NE);
REGISTER_API_CALL_INFO(Gt, CompareApiCall, GT);
REGISTER_API_CALL_INFO(Le, CompareApiCall, LE);
REGISTER_API_CALL_INFO(Lt, CompareApiCall, LT);
static ApiCallRegister<CompareApiCall> register_compare_api_call("CompareApiCall");

} // namespace codegen
/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "unary_bitwidth_change_api_call.h"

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

Status UnaryBitWidthChangeApiCall::Generate(std::string unaryname, const TPipe &tpipe,
                                            const std::vector<ascir::AxisId> &current_axis,
                                            const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                            const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                            std::string &result) const {
  (void)unaryname;

  auto x = inputs[0].get();
  auto y = outputs[0].get();
  GE_ASSERT_TRUE((x.dtype != y.dtype), "cast s_dtype:%d, y.dtype:%d", static_cast<int32_t>(x.dtype),
                 static_cast<int32_t>(y.dtype));

  ApiLoopParams param;
  std::vector<Tensor> ub_inputs;
  std::vector<Tensor> ub_outputs;
  ub_inputs.push_back(x);
  ub_outputs.push_back(y);
  bool status = GenerateApiLoopParams(ub_inputs, ub_outputs, param, tpipe);
  GE_ASSERT_TRUE(status, "GenerateApiLoopParams failed");
  stringstream ss;
  if (param.outer_repeats.size() == 0) {
    ss << unaryname << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x << "["
       << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], " << x.actual_size << " ," << tpipe.tmp_buf << ");"
       << std::endl;
  } else {
    std::string input_inner_offset = CalcInnerOffset(tpipe, param.inputs_strides[0]);
    std::string output_inner_offset = CalcInnerOffset(tpipe, param.outputs_strides[0]);
    std::stringstream ss1;
    ss1 << unaryname << "(" << y << "[" << output_inner_offset << "], " << x << "[" << input_inner_offset << "], "
        << tpipe.tiler.ActualSize(param.cal_count) << " ," << tpipe.tmp_buf << ");" << std::endl;
    CreateComputeNodeOuterFor(param.outer_repeats, ss1, ss, 0);
  }

  result = ss.str();
  return ge::SUCCESS;
}

Status UnaryBitWidthChangeApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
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

REGISTER_API_CALL_INFO(Isnan, UnaryBitWidthChangeApiCall, IsnanExtend);
REGISTER_API_CALL_INFO(IsFinite, UnaryBitWidthChangeApiCall, IsFiniteExtend);
static ApiCallRegister<UnaryBitWidthChangeApiCall> register_unary_bitwidth_change_api_call("UnaryBitWidthChangeApiCall");

} // namespace codegen
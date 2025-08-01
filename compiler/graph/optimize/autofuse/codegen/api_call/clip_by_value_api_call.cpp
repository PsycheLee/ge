/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "clip_by_value_api_call.h"

#include <sstream>
#include "attr_utils.h"
#include "ascir_ops.h"
#include "common_utils.h"
#include "common/ge_common/debug/log.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "common/checker.h"
#include "api_call_factory.h"

namespace codegen {
using namespace std;
using namespace ge::ops;
using namespace ge::ascir_op;
using namespace ascgen_utils;

Status ClipByValueApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                    const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                    const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                    std::string &result) const {
  const auto &x1 = inputs[0].get();
  const auto &x2 = inputs[1].get();
  const auto &x3 = inputs[2].get();
  const auto &y = outputs[0].get();
  GELOGD("x1, is_constant:%d, is_ub_scalar:%d, need_gen_get_value_of_ub_scalar:%d",
         static_cast<int32_t>(x1.is_constant), static_cast<int32_t>(x1.is_ub_scalar),
         static_cast<int32_t>(x1.need_gen_get_value_of_ub_scalar));
  GELOGD("x2, is_constant:%d, is_ub_scalar:%d, need_gen_get_value_of_ub_scalar:%d",
         static_cast<int32_t>(x2.is_constant), static_cast<int32_t>(x2.is_ub_scalar),
         static_cast<int32_t>(x2.need_gen_get_value_of_ub_scalar));
  GELOGD("x3, is_constant:%d, is_ub_scalar:%d, need_gen_get_value_of_ub_scalar:%d",
         static_cast<int32_t>(x3.is_constant), static_cast<int32_t>(x3.is_ub_scalar),
         static_cast<int32_t>(x3.need_gen_get_value_of_ub_scalar));
  // api层面x1 x2 x3 dtype类型一样
  std::string x1_dtype_name;
  std::string x2_dtype_name;
  std::string x3_dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(x1.dtype, x1_dtype_name), "Codegen get x1 data type:%d failed",
                    static_cast<int32_t>(x1.dtype));
  GE_CHK_STATUS_RET(Tensor::DtypeName(x2.dtype, x2_dtype_name), "Codegen get x2 data type:%d failed",
                    static_cast<int32_t>(x2.dtype));
  GE_CHK_STATUS_RET(Tensor::DtypeName(x3.dtype, x3_dtype_name), "Codegen get x3 data type:%d failed",
                    static_cast<int32_t>(x3.dtype));
  GE_ASSERT_TRUE(x1_dtype_name == x2_dtype_name, "x1_dtype_name:%s, x2_dtype_name:%s", x1_dtype_name.c_str(),
                 x2_dtype_name.c_str());
  GE_ASSERT_TRUE(x1_dtype_name == x3_dtype_name, "x1_dtype_name:%s, x3_dtype_name:%s", x1_dtype_name.c_str(),
                 x3_dtype_name.c_str());
  const bool x1_is_scalar_scene = (x1.is_constant) || (x1.is_ub_scalar && x1.need_gen_get_value_of_ub_scalar);
  const bool x2_is_scalar_scene = (x2.is_constant) || (x2.is_ub_scalar && x2.need_gen_get_value_of_ub_scalar);
  const bool x3_is_scalar_scene = (x3.is_constant) || (x3.is_ub_scalar && x3.need_gen_get_value_of_ub_scalar);

  std::string x1_scalar =
      x1.need_gen_get_value_of_ub_scalar ? ("(" + x1_dtype_name + ")" + x1.ub_scalar_name) : x1.Str();
  std::string x2_scalar =
      x2.need_gen_get_value_of_ub_scalar ? ("(" + x2_dtype_name + ")" + x2.ub_scalar_name) : x2.Str();
  std::string x3_scalar =
      x3.need_gen_get_value_of_ub_scalar ? ("(" + x3_dtype_name + ")" + x3.ub_scalar_name) : x3.Str();

  stringstream ss;
  ss << this->api_name_ << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], ";  // 输出
  if (x1_is_scalar_scene) {
    ss << x1_scalar << ", ";  // 输入1
  } else {
    ss << x1 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], ";  // 输入1
  }
  if (x2_is_scalar_scene) {
    ss << x2_scalar << ", ";  // 输入2
  } else {
    ss << x2 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x2) << "], ";  // 输入2
  }
  if (x3_is_scalar_scene) {
    ss << x3_scalar;  // 输入3
  } else {
    ss << x3 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x3) << "]";  // 输入3
  }
  if (!(x1_is_scalar_scene && x2_is_scalar_scene && x3_is_scalar_scene)) {
    ss << ", " << x1.actual_size << ", " << tpipe.tmp_buf << ");" << std::endl;
  } else {
    ss << ");" << std::endl;
  }
  result = ss.str();
  return ge::SUCCESS;
}

Status ClipByValueApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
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
                    "Codegen generate API call failed, api_name: %s", api_name_.c_str());
  ss << local_result;

  // apicall post precess
  std::string post_result;
  GE_CHK_STATUS_RET(PostProcess(tpipe, current_axis, output_tensors, post_result),
                    "Codegen generate API call post_p failed");
  ss << post_result;

  result = ss.str();
  return ge::SUCCESS;
}

REGISTER_API_CALL_INFO(ClipByValue, ClipByValueApiCall, ClipByValue);
static ApiCallRegister<ClipByValueApiCall> register_clip_by_value_api_call("ClipByValueApiCall");

}  // namespace codegen
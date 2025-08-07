/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "pad_api_call.h"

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

Status PadApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                            const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                            const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                            std::string &result) const {
  auto x = inputs[0].get();
  auto y = outputs[0].get();

  stringstream ss;
  stringstream axis_size_product;
  size_t axis_num = y.vectorized_axis.size();
  for (size_t i = 0; i < axis_num; i++) {
    auto axis = tpipe.tiler.GetAxis(y.vectorized_axis[i]);
    if (i == (axis_num - 1UL)) {
      axis_size_product << axis.actual_size;
    } else {
      axis_size_product << axis.actual_size << " * ";
    }
  }

  string blk_align;
  GE_CHK_STATUS_RET(KernelUtils::BlkAlign(x.dtype, blk_align), "Codegen blk align failed in Pad api");
  uint32_t tiling_case_id = tpipe.tiler.GetTilingCaseId();
  std::string apiTilingDataString = "t." + this->api_tiling_data_field + "_" + std::to_string(tiling_case_id);
  auto axis_pos = y.vectorized_axis_pos[axis_num - 1];
  ss << "if (" << tpipe.tiler.Size(y.vectorized_strides[axis_num - 2]) << " != " << tpipe.tiler.ActualSize(y.axis_size[axis_pos]) << ") {" << std::endl; // 2表示倒数第二个维度
  ss << "AscendC::PadParams padParams = {0, static_cast<uint16_t>(" << tpipe.tiler.Size(y.vectorized_strides[axis_num - 2]) << " - " << tpipe.tiler.ActualSize(y.axis_size[axis_pos]) << "), 0};" << std::endl; // 2表示倒数第二个维度
  ss << "PadTiling apiTilingData = " << apiTilingDataString << ";" << std::endl;
  ss << "AscendC::Pad(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x << "["
       << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], " << "padParams, " << tpipe.tmp_buf << ", " << "apiTilingData);"
       << std::endl;
  ss << "} else {" << std::endl;
  ss << "AscendC::DataCopy(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x << "["
     << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], " << blk_align << "(" << axis_size_product.str()
     << "));" << std::endl;
  ss << "}" << std::endl;

  result = ss.str();
  return ge::SUCCESS;
}

Status PadApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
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

Status PadApiCall::ParseAttr(const ascir::NodeView &node) {
  GE_ASSERT_SUCCESS(GetApiTilingFieldName(node, this->api_tiling_data_field));
  GELOGD("Get Pad api tiling field name success, field_name: %s\n", this->api_tiling_data_field.c_str());
  return ge::SUCCESS;
}

static ApiCallRegister<PadApiCall> register_pad_api_call("PadApiCall");
}  // namespace codegen
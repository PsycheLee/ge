/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "leaky_relu_api_call.h"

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

static Status LeakyReluApicall(std::string binaryname, const TPipe &tpipe,
  const std::vector<ascir::AxisId> &current_axis,
  const std::vector<std::reference_wrapper<const Tensor>> &inputs,
  const std::vector<std::reference_wrapper<const Tensor>> &outputs, float negative_slope, std::string &result) {
    auto x = inputs[0].get();
    auto y = outputs[0].get();

    std::string x_dtype;
    GE_CHK_STATUS_RET(Tensor::DtypeName(x.dtype, x_dtype), "get name of dtype:%d failed", static_cast<int32_t>(x.dtype));

    stringstream ss;
    ss << binaryname << "("
       << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
       << x << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], "
       << "(" << x_dtype << ")" << std::to_string(negative_slope) << ", "
       << x.actual_size << ");" << std::endl;
    result = ss.str();

    return ge::SUCCESS;
}

Status LeakyReluApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
  std::string &result) const {
    std::vector<reference_wrapper<const Tensor>> input_tensors;
    for (const auto& in: this->inputs) {
      input_tensors.emplace_back(tpipe.GetTensor(in->id));
    }

    std::vector<reference_wrapper<const Tensor>> output_tensors;
    for (const auto& out: this->outputs) {
      output_tensors.emplace_back(tpipe.GetTensor(out.id));
    }

    stringstream ss;
    // apicall pre process
    std::string pre_result;
    GE_CHK_STATUS_RET(PreProcess(tpipe, current_axis, output_tensors, pre_result),
                      "Codegen generate API call pre_p failed");
    ss << pre_result;

    std::string local_result;
    string api_name = "LeakyRelu";
    GE_CHK_STATUS_RET(LeakyReluApicall(api_name, tpipe, current_axis, input_tensors, output_tensors, this->negative_slope, local_result),
                      "Codegen generate API call failed, api_name: %s", api_name.c_str());
    ss << local_result;

    // apicall post precess
    std::string post_result;
    GE_CHK_STATUS_RET(PostProcess(tpipe, current_axis, output_tensors, post_result),
                      "Codegen generate API call post_p failed");
    ss << post_result;

    result = ss.str();
    return ge::SUCCESS;
}

Status LeakyReluApiCall::ParseAttr(const ascir::NodeView &node) {
  GE_CHK_GRAPH_STATUS_RET(node->attr.ir_attr->GetAttrValue("negative_slope", this->negative_slope),
                          "Failed to get LeakyRelu negative_slope attr, node = %s", node->GetNamePtr());
  GELOGI("name:%s, negative_slope:%f", node->GetNamePtr(), this->negative_slope);
  return ge::SUCCESS;
}

REGISTER_API_CALL_INFO(LeakyRelu::Type, LeakyReluApiCall, leaky_relu);
}
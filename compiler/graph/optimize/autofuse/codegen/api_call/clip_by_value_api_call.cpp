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

Status ClipByValueApiCall::Generate(std::string binaryname, const TPipe &tpipe,
  const std::vector<ascir::AxisId> &current_axis,
  const std::vector<std::reference_wrapper<const Tensor>> &inputs,
  const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const {
    const auto& x1 = inputs[0].get();
    const auto& x2 = inputs[1].get();
    const auto& x3 = inputs[2].get();
    const auto& y = outputs[0].get();
    stringstream ss;
    if (!x1.is_constant && x2.is_constant && x3.is_constant) { // 场景2
      ss << binaryname << "("
         << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
         << x1 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], "
         << x2 << ", "
         << x3 << ", "
         << x1.actual_size << ", "
         << tpipe.tmp_buf << ");" << std::endl;
    } else if (!x1.is_constant && !x2.is_constant && x3.is_constant) { // 场景3
      ss << binaryname << "("
         << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
         << x1 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], "
         << x2 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x2) << "], "
         << x3 << ", "
         << x1.actual_size << ", "
         << tpipe.tmp_buf << ");" << std::endl;
    } else if (!x1.is_constant && x2.is_constant && !x3.is_constant) { // 场景3
      ss << binaryname << "("
         << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
         << x1 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], "
         << x2 << ", "
         << x3 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x3) << "], "
         << x1.actual_size << ", "
         << tpipe.tmp_buf << ");" << std::endl;
    } else if (!x1.is_constant && !x2.is_constant && !x3.is_constant) { // 场景1
      ss << binaryname << "("
         << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], "
         << x1 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], "
         << x2 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x2) << "], "
         << x3 << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x3) << "], "
         << x1.actual_size << ", "
         << tpipe.tmp_buf << ");" << std::endl;
    } else if (x1.is_constant && x2.is_constant && x3.is_constant) { // 场景4
      ss << binaryname << "(" << y << ", "
         << x1 << ", "
         << x2 << ", "
         << x3 << ", "
         << x1.actual_size << ", "
         << tpipe.tmp_buf << ");" << std::endl;
    }

    result = ss.str();
    return ge::SUCCESS;
}

Status ClipByValueApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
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
    string api_name = "ClipByValue";
    GE_CHK_STATUS_RET(Generate(api_name, tpipe, current_axis, input_tensors, output_tensors, local_result),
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

REGISTER_API_CALL_INFO(ClipByValue::Type, ClipByValueApiCall, clip_by_value);
}
/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "gather_api_call.h"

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

Status GatherApiCall::Generate(std::string binaryname, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                         const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                         const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const {
  std::stringstream ss;
  const auto& x1 = inputs[0].get(); // param_gm
  const auto& x2 = inputs[1].get(); // indices_gm
  const auto& y = outputs[0].get(); // dst_ub
  DataCopyParams param_x1;
  DataCopyParams param_x2;
  DataCopyParams param;
  std::string x1_offset = tpipe.tiler.Offset(current_axis, x1.axis, x1.axis_strides);
  std::string dst_offset = tpipe.tiler.Offset(current_axis, y.axis, y.axis_strides);
  size_t pos = dst_offset.rfind('+');
  std::string x2_offset = (pos != std::string::npos) ? dst_offset.substr(pos + 1) : dst_offset;
  x2_offset.erase(0, x2_offset.find_first_not_of(" "));
  if (this->axis + 1 != x1.axis_size.size()) {
    GELOGE(ge::FAILED, "Gather not support auto fuse when axis is not last axis, current axis = %d, x1.axis_size = %d", this->axis, x1.axis_size.size());
    return ge::FAILED;
  } else {
    if (x1.axis_size.size() == 1) {
      ss << binaryname << "(" << y << ", " << x1 << "[" << x1_offset << "], " << x2 << "[" << dst_offset << "], "
         << tpipe.tiler.Size(x1.axis_size[0], true) << ", " << y.actual_size << ", "
         << tpipe.tmp_buf << ");" << std::endl;
    } else {
      auto first_merge_axis = tpipe.tiler.GetAxis(x1.axis_size.size() + x2.axis_size.size()); // 获取首轴合轴之后的拼接字符串
      std::string param_last_axis_size = tpipe.tiler.Size(x1.axis_size[x1.axis_size.size() - 1], true);
      x1_offset = first_merge_axis.Str() + " * " + param_last_axis_size;
      ss << binaryname << "(" << y << ", " << x1 << "[" << x1_offset << "], " << x2 << "[" << x2_offset << "], "
         << param_last_axis_size << ", " << y.actual_size << ", "
         << tpipe.tmp_buf << ");" << std::endl;
    }
  }
  result = ss.str();
  return ge::SUCCESS;
}

Status GatherApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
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
    string api_name = "GatherExtend";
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

Status GatherApiCall::ParseAttr(const ascir::NodeView &node) {
 GE_CHK_GRAPH_STATUS_RET(node->attr.ir_attr->GetAttrValue("axis", this->axis),
                            "Failed to get Gahter axis attr, node = %s", node->GetNamePtr());
    GELOGI("name:%s, axis:%lld", node->GetNamePtr(), this->axis);
  return ge::SUCCESS;
}

REGISTER_API_CALL_INFO(Gather::Type, GatherApiCall, gather);
}
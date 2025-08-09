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
#include "api_call_utils.h"
#include "graph/symbolizer/symbolic_utils.h"

namespace codegen {
using namespace std;
using namespace ge::ops;
using namespace ge::ascir_op;
using namespace ascgen_utils;

std::string CalGatherOuterAxesSize(const std::vector<ascir::AxisId> &param_outer_axes,
                                   const std::vector<ascir::AxisId> &indices_axes, size_t index, const TPipe &tpipe) {
  stringstream ss;
  ss << "(";
  for (size_t i = index + 1; i < param_outer_axes.size(); i++) {
    ss << tpipe.tiler.GetAxis(param_outer_axes[i]).axis_size << " * ";
  }
  for (size_t i = 0; i < indices_axes.size(); i++) {
    ss << tpipe.tiler.GetAxis(indices_axes[i]).axis_size << " * ";
  }
  ss << "1)";
  return ss.str();
}

std::string CalGatherOuterAxesIndex(std::string outer_axis_offset, const std::vector<ascir::AxisId> &param_outer_axes,
                                    const std::vector<ascir::AxisId> &indices_axes, const TPipe &tpipe) {
  stringstream ss;
  for (size_t i = 0; i < param_outer_axes.size(); i++) {
    auto outer_axis = tpipe.tiler.GetAxis(param_outer_axes[i]);
    ss << outer_axis.AsArg() << " = " << outer_axis_offset << " / "
       << CalGatherOuterAxesSize(param_outer_axes, indices_axes, i, tpipe) << " % " << outer_axis.axis_size << ";"
       << std::endl;
  }
  return ss.str();
}

bool IsAxisInParamAxes(ascir::AxisId axis_id, const std::vector<ascir::AxisId> &param_axes, const TPipe &tpipe) {
  for (auto param_axis : param_axes) {
    if (tpipe.tiler.IsFrom(axis_id, param_axis)) {
      return true;
    }
  }
  return false;
}
std::string CalGatherOuterAxisOffset(const std::vector<ascir::AxisId> &current_axis,
                                     const std::vector<ascir::AxisId> &param_inner_axes,
                                     ascir::AxisId tile_inner_axis_id, const TPipe &tpipe) {
  stringstream ss;
  std::vector<ascir::AxisId> gather_outer_axis_id;
  std::vector<ascir::SizeExpr> gather_outer_axis_strides;
  for (auto axis_id : current_axis) {
    if (IsAxisInParamAxes(axis_id, param_inner_axes, tpipe)) {
      continue;
    }
    gather_outer_axis_id.emplace_back(axis_id);
  }
  if (tile_inner_axis_id != ge::kIdNone) {
    gather_outer_axis_id.emplace_back(tile_inner_axis_id);
  }
  ascir::SizeExpr size_product = ge::sym::kSymbolOne;
  for (auto axis_id = gather_outer_axis_id.rbegin(); axis_id != gather_outer_axis_id.rend(); axis_id++) {
    auto axis = tpipe.tiler.GetAxis(*axis_id);
    if (ge::SymbolicUtils::StaticCheckEq(axis.size, ge::sym::kSymbolOne) == ge::TriBool::kTrue) {
      gather_outer_axis_strides.emplace_back(ge::sym::kSymbolZero);
    } else {
      gather_outer_axis_strides.emplace_back(size_product);
      size_product = size_product * axis.size;
    }
  }
  std::reverse(gather_outer_axis_strides.begin(), gather_outer_axis_strides.end());
  ss << "(" << tpipe.tiler.Offset(gather_outer_axis_id, gather_outer_axis_id, gather_outer_axis_strides) << ")";
  return ss.str();
}

void CollectParamOuterAndInnerAxes(const std::vector<ascir::AxisId> &param_axis, ascir::AxisId gather_axis_id,
                                   std::vector<ascir::AxisId> &param_outer_axes,
                                   std::vector<ascir::AxisId> &param_inner_axes) {
  for (size_t i = 0; i < param_axis.size(); i++) {
    if (i < gather_axis_id) {
      param_outer_axes.emplace_back(param_axis[i]);
    }
    if (i > gather_axis_id) {
      param_inner_axes.emplace_back(param_axis[i]);
    }
  }
  return;
}

std::string CalGatherParamOffset(const std::vector<ascir::AxisId> &param_axis, std::string indices_value,
                                 ascir::AxisId gather_axis_id, const Axis &inner_vectorized_axis, const TPipe &tpipe) {
  stringstream ss;
  for (size_t i = 0; i < param_axis.size(); i++) {
    if (i == gather_axis_id) {
      ss << indices_value << " * ";
      for (size_t j = i + 1; j < param_axis.size(); j++) {
        ss << tpipe.tiler.GetAxis(param_axis[j]).axis_size << " * ";
      }
      ss << "1";
      break;
    }
    ss << tpipe.tiler.GetAxis(param_axis[i]) << " * ";
    for (size_t j = i + 1; j < param_axis.size(); j++) {
      ss << tpipe.tiler.GetAxis(param_axis[j]).axis_size << " * ";
    }
    ss << "1 + ";
  }
  const auto &outer_axis = tpipe.tiler.GetAxis(inner_vectorized_axis.split_pair_other_id);
  ss << " + " << outer_axis << " * " << tpipe.tiler.Size(inner_vectorized_axis.size) << ";" << std::endl;
  return ss.str();
}

std::string CalGatherIndicesAxesSize(const std::vector<ascir::AxisId> &indices_axes, const TPipe &tpipe) {
  stringstream ss;
  ss << "(";
  for (size_t i = 0; i < indices_axes.size(); i++) {
    ss << tpipe.tiler.GetAxis(indices_axes[i]).axis_size << " * ";
  }
  ss << "1)";
  return ss.str();
}

std::string GenerateNonLastAxisGather(const std::vector<ascir::AxisId> &current_axis,
                                      const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                      const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                      int64_t gather_axis, const TPipe &tpipe) {
  stringstream ss;
  const auto &x1 = inputs[0].get();  // param_gm
  const auto &x2 = inputs[1].get();  // indices_gm
  const auto &y = outputs[0].get();  // dst_ub
  if (y.vectorized_axis.size() > 1) {
    auto axis0 = tpipe.tiler.GetAxis(y.vectorized_axis[0]);
    auto axis1 = tpipe.tiler.GetAxis(y.vectorized_axis[1]);
    std::vector<ascir::AxisId> param_outer_axes;
    std::vector<ascir::AxisId> param_inner_axes;
    CollectParamOuterAndInnerAxes(x1.axis, gather_axis, param_outer_axes, param_inner_axes);
    std::string outer_axis_offset = CalGatherOuterAxisOffset(current_axis, param_inner_axes, axis0.id, tpipe);
    ss << "for (" << axis0.AsArg() << " = 0; " << axis0 << " < " << axis0.actual_size << "; " << axis0 << "++) {"
       << std::endl;
    ss << CalGatherOuterAxesIndex(outer_axis_offset, param_outer_axes, x2.axis, tpipe);

    ss << "auto indices_index = " << outer_axis_offset << " % " << CalGatherIndicesAxesSize(x2.axis, tpipe) << ";"
       << std::endl;
    std::string indices_value = x2.Str() + ".GetValue(indices_index)";
    ss << "auto param_offset = " << CalGatherParamOffset(x1.axis, indices_value, gather_axis, axis1, tpipe);

    ss << "DataCopyPadExtend(" << y << "[" << axis0 << " * " << tpipe.tiler.Size(y.vectorized_strides[0]) << "], " << x1
       << "[param_offset], 1, " << axis1.actual_size << ", 0, 0);" << std::endl;
    ss << "}" << std::endl;
  } else {
    auto axis0 = tpipe.tiler.GetAxis(y.vectorized_axis[0]);
    std::vector<ascir::AxisId> param_outer_axes;
    std::vector<ascir::AxisId> param_inner_axes;
    CollectParamOuterAndInnerAxes(x1.axis, gather_axis, param_outer_axes, param_inner_axes);
    std::string outer_axis_offset = CalGatherOuterAxisOffset(current_axis, param_inner_axes, ge::kIdNone, tpipe);

    ss << "auto indices_index = " << outer_axis_offset << " % " << CalGatherIndicesAxesSize(x2.axis, tpipe) << ";"
       << std::endl;
    std::string indices_value = x2.Str() + ".GetValue(indices_index)";
    ss << "auto param_offset = " << CalGatherParamOffset(x1.axis, indices_value, gather_axis, axis0, tpipe);

    ss << "DataCopyPadExtend(" << y << "[0], " << x1 << "[param_offset], 1, " << axis0.actual_size << ", 0, 0);"
       << std::endl;
  }
  return ss.str();
}

Status GatherApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                               const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                               const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                               std::string &result) const {
  std::stringstream ss;
  const auto &x1 = inputs[0].get();  // param_gm
  const auto &x2 = inputs[1].get();  // indices_gm
  const auto &y = outputs[0].get();  // dst_ub
  DataCopyParams param_x1;
  DataCopyParams param_x2;
  DataCopyParams param;
  std::string x1_offset = tpipe.tiler.Offset(current_axis, x1.axis, x1.axis_strides);
  std::string dst_offset = tpipe.tiler.Offset(current_axis, y.axis, y.axis_strides);
  size_t pos = dst_offset.rfind('+');
  std::string x2_offset = (pos != std::string::npos) ? dst_offset.substr(pos + 1) : dst_offset;
  x2_offset.erase(0, x2_offset.find_first_not_of(" "));
  if (this->axis + 1 > x1.axis_size.size()) {
    GELOGE(ge::FAILED, "gather axis(%d) is larger than x1 axis size(%d)", this->axis, x1.axis_size.size());
    return ge::FAILED;
  }
  if (this->axis + 1 != x1.axis_size.size()) {
    ss << GenerateNonLastAxisGather(current_axis, inputs, outputs, this->axis, tpipe);
  } else {
    if (x1.axis_size.size() == 1) {
      ss << this->api_name_ << "(" << y << ", " << x1 << ", " << x2 << "[" << dst_offset << "], "
         << tpipe.tiler.Size(x1.axis_size[0], true) << ", " << y.actual_size << ", " << tpipe.tmp_buf << ");"
         << std::endl;
    } else {
      string first_merge_axis = "0";
      string block_inner_axis;
      for (size_t i = 0; i < current_axis.size(); i++) {
        if (tpipe.tiler.GetAxis(current_axis[i]).type == Axis::Type::kAxisTypeBlockInner) {
          block_inner_axis = tpipe.tiler.GetAxis(current_axis[i]).Str();
        }
      }
      if (block_inner_axis.length() > 1) {
        first_merge_axis = block_inner_axis.substr(0, block_inner_axis.length() - 1);  // 获取合轴之后的首轴未切分的轴
      }
      std::string param_last_axis_size = tpipe.tiler.Size(x1.axis_size[x1.axis_size.size() - 1], true);
      x1_offset = first_merge_axis + " * " + param_last_axis_size;
      ss << this->api_name_ << "(" << y << ", " << x1 << "[" << x1_offset << "], " << x2 << "[" << x2_offset << "], "
         << param_last_axis_size << ", " << y.actual_size << ", " << tpipe.tmp_buf << ");" << std::endl;
    }
  }
  result = ss.str();
  return ge::SUCCESS;
}

Status GatherApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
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

Status GatherApiCall::ParseAttr(const ascir::NodeView &node) {
  GE_CHK_GRAPH_STATUS_RET(node->attr.ir_attr->GetAttrValue("axis", this->axis),
                          "Failed to get Gahter axis attr, node = %s", node->GetNamePtr());
  GELOGI("name:%s, axis:%lld", node->GetNamePtr(), this->axis);
  return ge::SUCCESS;
}

static ApiCallRegister<GatherApiCall> register_gather_api_call("GatherApiCall");

}  // namespace codegen
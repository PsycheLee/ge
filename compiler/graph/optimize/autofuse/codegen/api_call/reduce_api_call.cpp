/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "reduce_api_call.h"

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

static void GetReduceMergedSize(const TPipe &tpipe, std::stringstream &ss, const Tensor &src, const Tensor &dst,
                                bool is_tail = false) {
  std::stringstream first;
  std::stringstream first_actual;
  std::stringstream last;
  std::stringstream last_actual;
  first << "{uint32_t " << (is_tail ? "first_tail" : "first") << " = ";
  first_actual << "uint32_t " << (is_tail ? "first_tail_actual" : "first_actual") << " = ";
  last << "uint32_t " << (is_tail ? "last_tail" : "last") << " = ";
  last_actual << "uint32_t " << (is_tail ? "last_tail_actual" : "last_actual") << " = ";
  std::string dtype_name;
  Tensor::DtypeName(dst.dtype, dtype_name);
  bool is_last = false;
  bool is_first = true;
  const size_t num_axes = src.vectorized_axis.size();
  ascir::SizeExpr lastNonZeroStride = Zero;
  for (size_t i = 0; i < num_axes; ++i) {
    const auto axis = tpipe.tiler.GetAxis(src.vectorized_axis[i]);
    const auto axis_size = tpipe.tiler.AxisSize(src.vectorized_axis[i]);
    if (!is_last && i > 0U) {
      is_last = (dst.vectorized_strides[i] == 0 && dst.vectorized_strides[i - 1] != 0) ||
                (dst.vectorized_strides[i] != 0 && dst.vectorized_strides[i - 1] == 0);
    }
    if (i == num_axes - 1U) {
      if (is_first) {
        first << ";\n";
        first_actual << ";\n";
        last << KernelUtils::SizeAlign() << "(" << axis_size << ", 32/sizeof(" << dtype_name << "))";
        last_actual << KernelUtils::SizeAlign() << "(" << axis.actual_size << ", 32/sizeof(" << dtype_name << "))";
      } else {
        last << " * " << tpipe.tiler.Size(lastNonZeroStride);
        last_actual << " * " << tpipe.tiler.Size(lastNonZeroStride);
      }
      continue;
    }
    if (is_last) {
      if (src.vectorized_strides[i] != Zero) {
        lastNonZeroStride = src.vectorized_strides[i];
      }
      if (is_first) {
        first << ";\n";
        first_actual << ";\n";
        last << axis_size;
        last_actual << axis.actual_size;
        is_first = false;
      } else {
        last << " * " << axis_size;
        last_actual << " * " << axis.actual_size;
      }
      continue;
    }
    if (i == 0U) {
      first << axis_size;
      first_actual << axis.actual_size;
    } else {
      first << " * " << axis_size;
      first_actual << " * " << axis.actual_size;
    }
  }
  ss << first.str() << first_actual.str() << last.str() << ";\n" << last_actual.str() << ";\n";
  return;
}

static bool isTilerLastReduceAxis(const Tensor &tensor) {
  int count = 0;
  for (auto stride : tensor.vectorized_strides) {
    if (stride == 0) {
      count++;
    }
  }
  return count == 1;
}

static bool IsNeedMultiReduce(const Tiler &tiler, const Tensor &tensor, ascir::AxisId axis_id) {
  int64_t total_count = 0;
  int64_t valid_count = 0;
  std::function<void(ascir::AxisId)> recursive_functor = [&](ascir::AxisId id) {
    Axis axis = tiler.GetAxis(id);
    auto pos = std::find(tensor.axis.begin(), tensor.axis.end(), id);
    if (pos != tensor.axis.end()) {
      size_t diff = pos - tensor.axis.begin();
      total_count++;
      valid_count = tensor.axis_strides[diff] == Zero ? valid_count + 1 : valid_count;
      return;
    }
    for (size_t i = 0; i < axis.from.size(); i++) {
      auto from_axis = tiler.GetAxis(axis.from[i]);
      bool need_recursive = from_axis.type != Axis::Type::kAxisTypeOriginal;
      auto pos = std::find(tensor.axis.begin(), tensor.axis.end(), axis.from[i]);
      if (pos != tensor.axis.end()) {
        size_t diff = pos - tensor.axis.begin();
        total_count++;
        valid_count = tensor.axis_strides[diff] == Zero ? valid_count + 1 : valid_count;
        return;
      }
      if (need_recursive) {
        for (size_t j = 0; j < from_axis.from.size(); j++) {
          recursive_functor(from_axis.from[j]);
        }
      }
    }
  };
  recursive_functor(axis_id);
  return total_count == valid_count;
}

static void reduce_mean_generate(std::string &dtype_name, const TPipe &tpipe, const Tensor &dst,
                                 std::string &reduce_dim_a, std::stringstream &ss) {
  std::set<ascir::AxisId> r_from_axis;
  for (size_t i = 0; i < dst.axis_strides.size(); i++) {
    if (dst.axis_strides[i] == 0) {  // 如果目标张量的轴步长为0
      auto axis_id = dst.axis[i];  // 获取当前轴ID
      // 定义递归函数用于收集原始轴
      std::function<void(int)> collect_original_axes = [&](int current_axis_id) {
        auto axis = tpipe.tiler.GetAxis(current_axis_id);  // 获取当前轴对象
        if (axis.type == ascir::Axis::Type::kAxisTypeOriginal) {
          r_from_axis.insert(current_axis_id);  // 如果是原始轴则加入集合
        } else {
          // 否则递归处理所有来源轴
          for (auto from_axis_id : axis.from) {
            collect_original_axes(from_axis_id);
          }
        }
      };
      collect_original_axes(axis_id);  // 从当前轴开始递归收集
    }
  }
  ss << "const float dimr_recip = 1.0f / (";
  uint32_t count = 0;
  for (auto axis_id : r_from_axis) {
    if (count == 0) {
      ss << tpipe.tiler.AxisSize(axis_id);
      count++;
    } else {
      ss << " * " << tpipe.tiler.AxisSize(axis_id);
    }
  }
  ss << ");" << std::endl;
  ss << "Muls(" << dst << ", " << dst << ", " << "dimr_recip, "
     << KernelUtils::SizeAlign() << "(" << reduce_dim_a << ", 32 / sizeof(" << dtype_name << ")));" << std::endl;
  return;
}

Status ReduceApiCall::Generate(std::string api_name, const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                               const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                               const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                               std::string &result) const {
  std::map<std::string, std::pair<int, std::string>> reduce_map = {
      {"Min", {ReduceOpType::kMin, "Min"}},  {"Max", {ReduceOpType::kMax, "Max"}},
      {"Any", {ReduceOpType::kAny, "Max"}},  {"All", {ReduceOpType::kAll, "Min"}},
      {"Sum", {ReduceOpType::kSum, "Add"}},  {"Prod", {ReduceOpType::kProd, "Mul"}},
      {"Mean", {ReduceOpType::kMean, "Add"}}};
  auto iter = reduce_map.find(api_name);
  GE_CHK_BOOL_RET_STATUS(iter != reduce_map.end(), ge::FAILED, "Codegen unsupported reduce api::%s", api_name.c_str());
  auto &[type_value, instr_type] = iter->second;
  auto x = inputs[0].get();
  auto y = outputs[0].get();
  x.isAr = (y.vectorized_strides.back() == 0);
  std::unordered_map<bool, std::string> reduce_pattern_map = {{true, "AscendC::Pattern::Reduce::AR"},
                                                              {false, "AscendC::Pattern::Reduce::RA"}};
  std::string reduce_pattern = reduce_pattern_map[x.isAr];
  stringstream ss;
  GetReduceMergedSize(tpipe, ss, x, y);
  bool is_last_axis = isTilerLastReduceAxis(y);
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(y.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(y.dtype));
  GELOGI("Tensor::DtypeName(y.dtype) == %s", dtype_name.c_str());
  std::string reduce_dim_a = "reduce_dim_a";
  if (x.isAr) {
    if (api_name == "Mean") {
      ss << reduce_dim_a << " = first_actual;" << std::endl;
    }
    std::string is_last_axis_str = is_last_axis ? "true" : "false";
    ss << "ReduceInit<" << dtype_name << ", " << type_value << ", " << is_last_axis_str << ">(" << x << ", "
       << "first_actual"
       << ", last" << ", last_actual, " << tpipe.tiler.GetAxis(x.vectorized_axis.back()).actual_size << ");";
    ss << std::endl;
    ss << "AscendC::PipeBarrier<PIPE_V>();";
    ss << std::endl;
  } else {
    if (api_name == "Mean") {
      ss << reduce_dim_a << " = last_actual;" << std::endl;
    }
  }
  ss << "uint32_t tmp_reduce_shape[] = {first_actual, last};" << std::endl;
  bool need_multi_reduce = IsNeedMultiReduce(tpipe.tiler, y, current_axis.back());
  if (!need_multi_reduce) {
    std::string new_api_name = api_name == "Mean" ? "Sum" : api_name;
    if (new_api_name == "Sum" && dtype_name == "int32_t") {
      ss << "ReduceSumInt32<" << dtype_name << ", " << reduce_pattern << ", false>"
         << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "],"
         << x << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x)
         << "], " << tpipe.tmp_buf <<",tmp_reduce_shape, true);";
      ss << std::endl;
    } else {
      ss << "Reduce" << new_api_name << "<" << dtype_name << ", " << reduce_pattern << ", false>"
         << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "],"
         << x << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x)
         << "], " << tpipe.tmp_buf <<",tmp_reduce_shape, true);";
      ss << std::endl;
    }
    if (api_name == "Mean") {
      reduce_mean_generate(dtype_name, tpipe, y, reduce_dim_a, ss);
    }
    ss << "}" << std::endl;
  } else {
    ss << "LocalTensor<" << dtype_name << "> tmp_reduce;" << std::endl;
    ss << "tmp_reduce = " << tpipe.tmp_buf << "_0" << ".template ReinterpretCast<" << dtype_name << ">();" << std::endl;
    api_name = api_name == "Mean" ? "Sum" : api_name;
    if (api_name == "Sum" && dtype_name == "int32_t") {
      ss << "ReduceSumInt32<" << dtype_name << ", " << reduce_pattern << ", false>"
         << "(tmp_reduce[0], " << x << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], "
         << tpipe.tmp_buf << ",tmp_reduce_shape, true);";
      ss << std::endl;
    } else {
      ss << "Reduce" << api_name << "<" << dtype_name << "," << reduce_pattern << ", false>"
         << "(tmp_reduce[0], " << x << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], "
         << tpipe.tmp_buf << ",tmp_reduce_shape, true);";
      ss << std::endl;
    }
    ss << "AscendC::PipeBarrier<PIPE_V>();" << std::endl;
    ss << "uint32_t temp_size = " << KernelUtils::SizeAlign() << "(" << y.actual_size << ", 32/sizeof(" << dtype_name
       << "));" << std::endl;
    ss << "if (" << tpipe.tiler.GetAxis(current_axis.back()) << " == 0) {" << std::endl;
    ss << "DataCopyExtend(" << y << "[0], " << "tmp_reduce[0], " << "temp_size);" << std::endl;
    ss << "} else {" << std::endl;
    ss << "AscendC::" << instr_type << "(" << y << "[0], " << "tmp_reduce[0], " << y << "[0], temp_size);\n"
       << "}";
    ss << std::endl;
    ss << "}";
    ss << std::endl;
  }

  result = ss.str();
  return ge::SUCCESS;
}

Status ReduceApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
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

REGISTER_API_CALL_INFO(Max, ReduceApiCall, Max);
REGISTER_API_CALL_INFO(Sum, ReduceApiCall, Sum);
REGISTER_API_CALL_INFO(Min, ReduceApiCall, Min);
REGISTER_API_CALL_INFO(Mean, ReduceApiCall, Mean);
REGISTER_API_CALL_INFO(Prod, ReduceApiCall, Prod);
REGISTER_API_CALL_INFO(Any, ReduceApiCall, Any);
REGISTER_API_CALL_INFO(All, ReduceApiCall, All);
static ApiCallRegister<ReduceApiCall> register_reduce_api_call("ReduceApiCall");

}  // namespace codegen
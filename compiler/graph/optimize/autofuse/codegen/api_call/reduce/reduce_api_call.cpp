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
#include "../utils/api_call_factory.h"
#include "../utils/api_call_utils.h"

namespace codegen {
using namespace std;
using namespace ge::ops;
using namespace ge::ascir_op;
using namespace ascgen_utils;

/*  
  返回AR或者RA的fist_size和last_size；
  为了避免由于存在src[i].axis_size=1(此时strides=0)导致误判为R轴，所以在遍历过程中过滤掉了src[i].axis_size为1的情况；
  用last_not_1_axis_size_index来记录上一次的axis_size != 1的位置。
*/
static void GetReduceMergedSize(const TPipe &tpipe, std::stringstream &ss, const Tensor &src, const Tensor &dst,
                                bool is_tail = false) {
  std::stringstream first;
  std::stringstream first_actual;
  std::stringstream last;
  std::stringstream last_actual;
  first << "{\nuint32_t " << (is_tail ? "first_tail" : "first") << " = 1";
  first_actual << "uint32_t " << (is_tail ? "first_tail_actual" : "first_actual") << " = 1";
  last << "uint32_t " << (is_tail ? "last_tail" : "last") << " = 1";
  last_actual << "uint32_t " << (is_tail ? "last_tail_actual" : "last_actual") << " = 1";
  std::string dtype_name;
  Tensor::DtypeName(dst.dtype, dtype_name);
  bool is_last  = false;
  bool is_first = true;
  const size_t num_axes = src.vectorized_axis.size();
  ascir::SizeExpr lastNonZeroStride = Zero;
  size_t last_not_1_axis_size_index = 0xFFFFFFFF;
  for (size_t i = 0; i < num_axes; ++i) {
    const auto axis      = tpipe.tiler.GetAxis(src.vectorized_axis[i]);
    const auto axis_size = tpipe.tiler.AxisSize(src.vectorized_axis[i]);
    if (i == num_axes - 1U) {
      if (is_first) {
        last << " * " << KernelUtils::SizeAlign() << "(" << axis_size << ", 32/sizeof(" << dtype_name << "))";
        last_actual << " * " << KernelUtils::SizeAlign() << "(" << axis.actual_size << ", 32/sizeof(" << dtype_name << "))";
      } else {
        last << " * " << tpipe.tiler.Size(lastNonZeroStride);
        last_actual << " * " << tpipe.tiler.Size(lastNonZeroStride);
      }
      break;
    }
    if (axis_size == "1") {
      continue;
    }
    if (!is_last && last_not_1_axis_size_index != 0xFFFFFFFF) {
      is_last = (dst.vectorized_strides[i] == 0 && dst.vectorized_strides[last_not_1_axis_size_index] != 0) ||
                (dst.vectorized_strides[i] != 0 && dst.vectorized_strides[last_not_1_axis_size_index] == 0);
    }
    if (is_last) {
      if (src.vectorized_strides[i] != Zero) {
        lastNonZeroStride = src.vectorized_strides[i];
      }
      is_first = false;
      last << " * " << axis_size;
      last_actual << " * " << axis.actual_size;
    } else {
      first << " * " << axis_size;
      first_actual << " * " << axis.actual_size;
      last_not_1_axis_size_index = i;
    }
  }
  ss << first.str() << ";\n" << first_actual.str() << ";\n" << last.str() << ";\n" << last_actual.str() << ";\n";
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

Status ReduceApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                               const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                               const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                               std::string &result) const {
  std::map<std::string, std::pair<int, std::string>> reduce_map = {
      {"Min", {ReduceOpType::kMin, "Min"}},  {"Max", {ReduceOpType::kMax, "Max"}},
      {"Any", {ReduceOpType::kAny, "Max"}},  {"All", {ReduceOpType::kAll, "Min"}},
      {"Sum", {ReduceOpType::kSum, "Add"}},  {"Prod", {ReduceOpType::kProd, "Mul"}},
      {"Mean", {ReduceOpType::kMean, "Add"}}};
  auto iter = reduce_map.find(this->api_name_);
  GE_CHK_BOOL_RET_STATUS(iter != reduce_map.end(), ge::FAILED, "Codegen unsupported reduce api::%s", this->api_name_.c_str());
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
    if (this->api_name_ == "Mean") {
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
    if (this->api_name_ == "Mean") {
      ss << reduce_dim_a << " = last_actual;" << std::endl;
    }
  }
  ss << "uint32_t tmp_reduce_shape[] = {first_actual, last};" << std::endl;
  bool need_multi_reduce = IsNeedMultiReduce(tpipe.tiler, y, current_axis.back());
  std::string new_api_name = this->api_name_ == "Mean" ? "Sum" : this->api_name_;
  if (!need_multi_reduce) {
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
    if (this->api_name_== "Mean") {
      reduce_mean_generate(dtype_name, tpipe, y, reduce_dim_a, ss);
    }
    ss << "}" << std::endl;
  } else {
    ss << "LocalTensor<" << dtype_name << "> tmp_reduce;" << std::endl;
    ss << "tmp_reduce = " << tpipe.tmp_buf << "_0" << ".template ReinterpretCast<" << dtype_name << ">();" << std::endl;
    if (new_api_name == "Sum" && dtype_name == "int32_t") {
      ss << "ReduceSumInt32<" << dtype_name << ", " << reduce_pattern << ", false>"
         << "(tmp_reduce[0], " << x << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x) << "], "
         << tpipe.tmp_buf << ",tmp_reduce_shape, true);";
      ss << std::endl;
    } else {
      ss << "Reduce" << new_api_name << "<" << dtype_name << "," << reduce_pattern << ", false>"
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

static ApiCallRegister<ReduceApiCall> register_reduce_api_call("ReduceApiCall");

}  // namespace codegen
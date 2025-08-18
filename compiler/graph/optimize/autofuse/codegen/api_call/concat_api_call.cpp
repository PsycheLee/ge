/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "concat_api_call.h"
#include "common_utils.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "ascir_ops.h"
#include "common/checker.h"
#include "api_call_factory.h"

namespace codegen {
using namespace ascgen_utils;

namespace {
constexpr uint32_t kDataBlockSize = 32;
constexpr uint32_t kAddrListSize = 16;
}  // namespace

Status ConcatApiCall::ParseAttr(const ascir::NodeView &node) {
  // TTODO 消除Brc后可能会导致repeat不连续，先用attr规避，后续整改
  GE_ASSERT_SUCCESS(ApiCall::ParseAttr(node));
  (void) ge::AttrUtils::GetBool(node->GetOpDesc(), "_concat_small_tail", use_concat_small_tail_api_);
  node_ = node;
  return ge::SUCCESS;
}

Status ConcatApiCall::Generate(const TPipe &tpipe, const vector<ascir::AxisId> &current_axis, string &result) const {
  std::vector<std::reference_wrapper<const Tensor>> input_tensors;
  for (const auto &in : this->inputs) {
    auto tensor_ptr = tpipe.GetTensor(in->id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, ge::FAILED, "Check[Param] tensor_ptr is nullptr");
    input_tensors.emplace_back(*tensor_ptr);
  }

  std::vector<std::reference_wrapper<const Tensor>> output_tensors;
  for (const auto &out : this->outputs) {
    auto tensor_ptr = tpipe.GetTensor(out.id);
    GE_CHK_BOOL_RET_STATUS(tensor_ptr != nullptr, ge::FAILED, "Check[Param] tensor_ptr is nullptr");
    output_tensors.emplace_back(*tensor_ptr);
  }

  std::stringstream ss;
  // apicall pre process
  std::string pre_result;
  GE_CHK_STATUS_RET(PreProcess(tpipe, current_axis, output_tensors, pre_result),
                    "Codegen generate API call pre_p failed");
  ss << pre_result;

  std::string local_result;
  GE_CHK_STATUS_RET(GenConcatApiCall(tpipe, input_tensors, output_tensors, local_result),
                    "Codegen generate API call failed, api_name: Concat");
  ss << local_result;

  // apicall post precess
  std::string post_result;
  GE_CHK_STATUS_RET(PostProcess(tpipe, current_axis, output_tensors, post_result),
                    "Codegen generate API call post_p failed");
  ss << post_result;

  result = ss.str();
  return ge::SUCCESS;
}

Status ConcatApiCall::GenConcatApiCall(const TPipe &tpipe, const vector<std::reference_wrapper<const Tensor>> &inputs,
                                       const vector<std::reference_wrapper<const Tensor>> &outputs,
                                       string &result) const {
  GE_CHK_BOOL_RET_STATUS((!inputs.empty()) && (!outputs.empty()), ge::FAILED,
                         "Codegen input or output tensor is empty");
  const auto &x0 = inputs[0].get();
  const auto &y = outputs[0].get();
  size_t concat_dim;
  GE_ASSERT_SUCCESS(ParseConcatDim(x0, y, concat_dim), "Failed to parse concat dim");
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(y.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(y.dtype));

  // 调用api
  ConcatTiling concat_tiling;
  GE_ASSERT_SUCCESS(InitializeTiling(concat_dim, inputs, y, concat_tiling));
  std::stringstream ss;
  if (use_concat_small_tail_api_) {
    GE_ASSERT_SUCCESS(CalcTiling(concat_dim, inputs, concat_tiling));
    DefineInputList(concat_tiling, dtype_name, inputs, ss);
    DefineConcatContext(concat_tiling, dtype_name, tpipe.tiler, ss);
    DefineConcatTiling(concat_tiling, ss);
    ss << "ConcatExtendV2(concat_context, tiling, " << y << ", " << tpipe.tmp_buf << ");" << std::endl;
  } else {
    if (IsAllAligned(concat_tiling)) {
      GE_ASSERT_SUCCESS(GenerateForAllAligned(inputs, y, concat_tiling, tpipe.tiler, ss));
    } else {
      // 生成concat dim
      ss << "uint32_t concat_dim = " << concat_dim << ";" << std::endl;
      GenConcatParams(inputs, y, tpipe.tiler, dtype_name, ss);
      ss << "ConcatExtend<" << dtype_name << ", " << y.vectorized_axis.size() << ", " << std::to_string(inputs.size())
         << ">(dst_params, srcs_params, concat_dim, " << tpipe.tmp_buf << ");" << std::endl;
    }
  }
  result = ss.str();
  return ge::SUCCESS;
}

ge::Status ConcatApiCall::GenerateForAllAligned(const vector<std::reference_wrapper<const Tensor>> &inputs,
                                                const Tensor &y,
                                                const ConcatApiCall::ConcatTiling &tiling,
                                                const Tiler &tiler,
                                                std::stringstream &ss) {
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(y.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(y.dtype));
  GenConcatTilingForAllAligned(tiling, tiler, ss);
  GenSrcTensors(inputs, dtype_name, ss);
  ss << "ConcatAllAligned<" << dtype_name << ", " << inputs.size() << ">("
     << tiler.ActualSize(tiling.total_rows_expr) << ", " << "concat_tiling"
     << ", " << y << ", " << "concat_src_tensors"
     << ");" << std::endl;
  return ge::SUCCESS;
}

void ConcatApiCall::GenConcatParams(const std::vector<std::reference_wrapper<const Tensor>> &inputs, const Tensor &y,
                                    const Tiler &tiler, const string &dtype_name, std::stringstream &ss) {
  ss << "const ConcatParams<" + dtype_name + ", " << y.vectorized_axis.size() << ">"
     << " dst_params = {" << std::endl
     << ".shape  = {";
  for (size_t i = 0; i < y.vectorized_axis.size(); i++) {
    auto pos = y.vectorized_axis_pos[i];
    ss << tiler.Size(y.axis_size[pos], true);
    if (i != y.vectorized_axis.size() - 1) {
      ss << ", ";
    }
  }
  ss << "}," << std::endl << ".stride = {";
  for (size_t i = 0; i < y.vectorized_axis.size(); i++) {
    ss << tiler.Size(y.vectorized_strides[i], true);
    if (i != y.vectorized_axis.size() - 1) {
      ss << ", ";
    }
  }

  ss << "}," << std::endl << ".tensor = &" << y << "," << std::endl << "};" << std::endl;

  // 生成concat输入参数
  ss << "const ConcatParams<" + dtype_name + ", " << y.vectorized_axis.size() << "> srcs_params["
     << std::to_string(inputs.size()) << "] = {" << std::endl;

  for (auto &input : inputs) {
    const auto &x = input.get();
    ss << "{" << std::endl << ".shape  = {";
    for (size_t i = 0U; i < x.vectorized_axis.size(); i++) {
      auto pos = x.vectorized_axis_pos[i];
      ss << tiler.Size(x.axis_size[pos], true);
      if (i != x.vectorized_axis.size()) {
        ss << ", ";
      }
    }
    ss << "}," << std::endl << ".stride = {";
    for (size_t i = 0U; i < x.vectorized_axis.size(); i++) {
      ss << tiler.Size(x.vectorized_strides[i], true);
      if (i != x.vectorized_axis.size() - 1) {
        ss << ", ";
      }
    }
    ss << "}," << std::endl << ".tensor = &" << x << "," << std::endl << "}," << std::endl;
  }
  ss << "};" << std::endl;
}

Status ConcatApiCall::ParseConcatDim(const Tensor &x0, const Tensor &y, size_t &concat_dim) {
  GELOGD("x0_t_name:%s, axis_id:%s, size:%s, strides:%s, v_axis_id:%s, v_axis_pos:%s, v_strides:%s", x0.name.c_str(),
         VectorToStr(x0.axis).c_str(), VectorToStr(x0.axis_size).c_str(), VectorToStr(x0.axis_strides).c_str(),
         VectorToStr(x0.vectorized_axis).c_str(), VectorToStr(x0.vectorized_axis_pos).c_str(),
         VectorToStr(x0.vectorized_strides).c_str());
  GELOGD("y_t_name:%s, axis_id:%s, size:%s, strides:%s, v_axis_id:%s, v_axis_pos:%s, v_strides:%s", y.name.c_str(),
         VectorToStr(y.axis).c_str(), VectorToStr(y.axis_size).c_str(), VectorToStr(y.axis_strides).c_str(),
         VectorToStr(y.vectorized_axis).c_str(), VectorToStr(y.vectorized_axis_pos).c_str(),
         VectorToStr(y.vectorized_strides).c_str());

  GE_CHK_BOOL_RET_STATUS(x0.vectorized_axis.size() == y.vectorized_axis.size(), ge::FAILED,
                         "Codegen concat input output vectorized axis not equal");
  // 遍历向量化轴, 确定concat轴
  bool find_concat_dim = false;
  for (size_t i = 0; i < y.vectorized_axis.size(); i++) {
    auto pos = y.vectorized_axis_pos[i];
    if (ge::SymbolicUtils::StaticCheckEq(x0.axis_size[pos], y.axis_size[pos]) != ge::TriBool::kTrue) {
      concat_dim = i;
      find_concat_dim = true;
      GELOGI("find concat_dim:%zu, ", concat_dim);
      break;
    }
  }
  GE_ASSERT_TRUE(find_concat_dim, "not find concat dim in vectorized_axis");
  return ge::SUCCESS;
}

Status ConcatApiCall::InitializeTiling(size_t concat_dim, const vector<std::reference_wrapper<const Tensor>> &inputs,
                                       const Tensor &y, ConcatApiCall::ConcatTiling &tiling) {
  auto data_type_size = ge::GetSizeByDataType(y.dtype);
  GE_ASSERT_TRUE(data_type_size > 0);
  tiling.data_type_size = static_cast<uint32_t>(data_type_size);
  tiling.total_rows_expr = ge::ops::One;
  tiling.dst_col_size_expr = ge::ops::One;
  for (size_t i = 0; i < y.vectorized_axis.size(); ++i) {
    auto pos = y.vectorized_axis_pos[i];
    auto axis_size_expr = y.axis_size[pos];
    if (i < concat_dim) {
      tiling.total_rows_expr = tiling.total_rows_expr * axis_size_expr;
    } else {
      tiling.dst_col_size_expr = tiling.dst_col_size_expr * axis_size_expr;
    }
  }
  auto concat_dim_stride = y.vectorized_strides[concat_dim];
  tiling.dst_col_actual_size_expr = y.axis_size[y.vectorized_axis_pos[concat_dim]] * concat_dim_stride;
  tiling.src_col_size_exprs.resize(inputs.size());
  tiling.src_col_actual_size_exprs.resize(inputs.size());
  for (size_t input_index = 0; input_index < inputs.size(); ++input_index) {
    auto &x = inputs[input_index].get();
    tiling.src_col_size_exprs[input_index] = ge::ops::One;
    for (size_t i = concat_dim; i < x.vectorized_axis.size(); ++i) {
      auto pos = x.vectorized_axis_pos[i];
      auto axis_size_expr = x.axis_size[pos];
      tiling.src_col_size_exprs[input_index] = tiling.src_col_size_exprs[input_index] * axis_size_expr;
    }
    tiling.src_col_actual_size_exprs[input_index] = x.axis_size[x.vectorized_axis_pos[concat_dim]] * concat_dim_stride;
  }
  return ge::SUCCESS;
}

Status ConcatApiCall::CalcTiling(size_t concat_dim, const vector<std::reference_wrapper<const Tensor>> &inputs,
                                 ConcatApiCall::ConcatTiling &tiling) const {
  const uint32_t kScaleToB16 = tiling.data_type_size / sizeof(uint16_t);
  const uint32_t kEltNumPerBlock = kAddrListSize * kDataBlockSize / tiling.data_type_size;

  GE_ASSERT_TRUE(!node_->attr.tmp_buffers.empty());
  GE_ASSERT_TRUE(node_->attr.tmp_buffers.front().buf_desc.size.GetConstValue(tiling.tmp_buf_size));
  GE_ASSERT_TRUE(tiling.dst_col_size_expr.GetConstValue(tiling.dst_col_size));
  tiling.gcd = kAddrListSize;
  for (size_t input_index = 0; input_index < inputs.size(); ++input_index) {
    int64_t dim_size = -1;
    GE_ASSERT_TRUE(tiling.src_col_size_exprs[input_index].GetConstValue(dim_size));
    GE_ASSERT_TRUE(dim_size < std::numeric_limits<uint32_t>::max());
    tiling.gcd = ascgen_utils::Gcd(tiling.gcd, static_cast<uint32_t>(dim_size));
    tiling.src_col_sizes.emplace_back(dim_size);
  }

  tiling.dst_row_num_unit = tiling.dst_col_size * kScaleToB16;
  tiling.max_repeat_times = (tiling.tmp_buf_size >> 10U) / (tiling.dst_col_size / tiling.gcd);
  // 非尾块, 每次loop的结果元素个数
  tiling.max_element_num = tiling.max_repeat_times * (tiling.dst_col_size / tiling.gcd) * kEltNumPerBlock;
  // 非尾块, 每次loop的原始行数
  tiling.max_orig_row_num = tiling.max_element_num / tiling.dst_col_size;
  tiling.first_copy_repeat_times = tiling.max_repeat_times * kAddrListSize / kScaleToB16 / tiling.gcd;
  tiling.last_trans_repeat_times = tiling.max_repeat_times * (tiling.dst_col_size / tiling.gcd);
  tiling.per_repeat_size = (tiling.dst_col_size / tiling.gcd) * kEltNumPerBlock;
  CalcTilingForInputs(concat_dim, inputs, kEltNumPerBlock, tiling);
  GELOGI("ConcatTiling: gcd=%u, tmp_buf_size=%u, max_repeat_times=%u, max_element_num=%u, max_orig_row_num=%u",
         tiling.gcd, tiling.tmp_buf_size, tiling.max_repeat_times, tiling.max_element_num, tiling.max_orig_row_num);
  return ge::SUCCESS;
}

Status ConcatApiCall::CalcTilingForInputs(size_t concat_dim, const vector<std::reference_wrapper<const Tensor>> &inputs,
                                          size_t block_size, ConcatApiCall::ConcatTiling &concat_tiling) {
  uint32_t buffer_offset = 0;
  for (size_t input_index = 0; input_index < inputs.size(); ++input_index) {
    auto &x = inputs[input_index].get();
    int64_t concat_dim_stride = -1;
    for (int32_t i = static_cast<int32_t>(concat_dim) - 1; i >= 0; --i) {
      GE_ASSERT_TRUE(x.vectorized_strides[i].GetConstValue(concat_dim_stride));
      if (concat_dim_stride != 0) {
        break;
      }
    }

    GE_ASSERT_TRUE(concat_dim_stride >= 0, "Failed to get stride before concat dim");
    concat_tiling.src_strides.emplace_back(concat_tiling.max_orig_row_num * concat_dim_stride);
    concat_tiling.src_buffer_offsets.emplace_back(buffer_offset);
    buffer_offset +=
        (concat_tiling.max_repeat_times * (concat_tiling.src_col_sizes[input_index] / concat_tiling.gcd) * block_size);

    // 检查是否存在padding, 当前padding只会在最后一维, RemovePadding与concat dim无关
    int64_t second_last_stride = -1;
    for (int32_t i = static_cast<int32_t>(x.vectorized_axis.size()) - 2; i >= 0; --i) {
      GE_ASSERT_TRUE(x.vectorized_strides[i].GetConstValue(second_last_stride));
      if (second_last_stride != 0) {
        break;
      }
    }

    auto last_dim_size_expr = x.axis_size[x.vectorized_axis_pos[x.vectorized_axis.size() - 1]];
    int64_t last_dim_size = -1;
    GE_ASSERT_TRUE(last_dim_size_expr.GetConstValue(last_dim_size));
    GE_ASSERT_TRUE(second_last_stride >= 0, "Failed to get second last stride");
    bool is_padded = (last_dim_size != second_last_stride);
    GE_CHK_BOOL_ONLY_LOG(is_padded,
                         "Input[%zu] tensor is not continuous, axes = %s, strides = %s", input_index,
                         VectorToStr(x.vectorized_axis).c_str(), VectorToStr(x.vectorized_strides).c_str());
    concat_tiling.is_padded.emplace_back(is_padded);
    concat_tiling.any_padded = (concat_tiling.any_padded || is_padded);
    concat_tiling.second_last_dim_strides.emplace_back(second_last_stride);
    concat_tiling.gather_mask_dim_sizes.emplace_back(last_dim_size);
  }
  return ge::SUCCESS;
}

void ConcatApiCall::DefineConcatTiling(const ConcatApiCall::ConcatTiling &tiling, std::stringstream &ss) {
  ss << "constexpr ConcatTiling<" << tiling.src_col_size_exprs.size() << "> tiling {" << std::endl;
  ss << "  .gcd = " << tiling.gcd << ", " << std::endl;
  ss << "  .tmp_buf_size = " << tiling.tmp_buf_size << ", " << std::endl;
  ss << "  .dst_dim_size = " << tiling.dst_col_size << ", " << std::endl;
  ss << "  .dst_row_num_unit = " << tiling.dst_row_num_unit << ", " << std::endl;
  ss << "  .max_repeat_times = " << tiling.max_repeat_times << ", " << std::endl;
  ss << "  .max_element_num = " << tiling.max_element_num << ", " << std::endl;
  ss << "  .max_orig_row_num = " << tiling.max_orig_row_num << ", " << std::endl;
  ss << "  .per_repeat_size = " << tiling.per_repeat_size << ", " << std::endl;
  ss << "  .first_copy_repeat_times = " << tiling.first_copy_repeat_times << ", " << std::endl;
  ss << "  .last_trans_repeat_times = " << tiling.last_trans_repeat_times << ", " << std::endl;
  ss << "  .src_dim_sizes = {";
  for (const auto &src_dim_size : tiling.src_col_size_exprs) {
    ss << src_dim_size << ", ";
  }
  ss << "}," << std::endl;
  ss << "  .src_strides = {";
  for (const auto src_stride : tiling.src_strides) {
    ss << src_stride << ", ";
  }
  ss << "}," << std::endl;
  ss << "  .src_buffer_offsets = {";
  for (const auto src_buffer_offset : tiling.src_buffer_offsets) {
    ss << src_buffer_offset << ", ";
  }
  ss << "}," << std::endl;
  ss << "  .gather_mask_repeat_strides = {";
  for (size_t i = 0; i < tiling.second_last_dim_strides.size(); ++i) {
    auto repeat_stride =
        tiling.is_padded[i] ? tiling.second_last_dim_strides[i] * tiling.data_type_size / kDataBlockSize : 0U;
    ss << repeat_stride << ", ";
  }
  ss << "}," << std::endl;
  ss << "  .gather_mask_dim_sizes = {";
  for (const auto scale : tiling.gather_mask_dim_sizes) {
    ss << scale << ", ";
  }
  ss << "}" << std::endl;
  ss << "};" << std::endl;
}

void ConcatApiCall::DefineConcatContext(ConcatApiCall::ConcatTiling &tiling, const std::string &dtype_name,
                                        const Tiler &tiler, std::stringstream &ss) {
  size_t index = 0;
  std::set<int64_t> concat_axis_sizes;
  bool any_padded = false;
  for (size_t i = 0U; i < tiling.src_col_sizes.size(); ++i) {
    concat_axis_sizes.emplace(tiling.src_col_sizes[i]);
    auto input_is_padded = tiling.is_padded[i];
    any_padded = any_padded || input_is_padded;
    ++index;
  }

  bool concat_same_dim = (concat_axis_sizes.size() == 1) && (*concat_axis_sizes.cbegin() == 1);
  const auto &sub_type = (concat_same_dim ? "SameDim" : "DiffDim");
  const auto &padding_type = (any_padded ? "Padded" : "");
  const auto &concat_type = std::string("ConcatContext") + sub_type + padding_type;
  GELOGI("Concat type = %s", concat_type.c_str());
  ss << concat_type << "<" << dtype_name << ", " << tiling.src_col_size_exprs.size();
  if (concat_same_dim) {
    ss << ", " << *concat_axis_sizes.cbegin();
  }
  ss << "> concat_context;" << std::endl;
  ss << "concat_context.total_row_num = " << tiler.ActualSize(tiling.total_rows_expr) << ";" << std::endl;
  ss << "concat_context.input_list = &input_list;" << std::endl;
}

void ConcatApiCall::DefineInputList(const ConcatTiling &tiling, const std::string &dtype_name,
                                    const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                    std::stringstream &ss) {
  ss << "ConcatInputList<" << dtype_name << ", " << inputs.size() << "> input_list {" << std::endl;
  ss << "  .src_tensor_base_addrs = {";
  for (const auto &input : inputs) {
    ss << "(" << dtype_name << " *)" << input << ".GetPhyAddr(), ";
  }
  ss << "}," << std::endl;
  if (tiling.any_padded) {
    ss << "  .src_tensors = {";
    for (size_t i = 0U; i < inputs.size(); ++i) {
      std::string addr = tiling.is_padded[i] ? std::string("&") + inputs[i].get().Str() : "nullptr";
      ss << addr << ", ";
    }
    ss << "}," << std::endl;
  }
  ss << "};" << std::endl;
}

bool ConcatApiCall::IsAllAligned(ConcatApiCall::ConcatTiling &tiling) {
  tiling.dst_offsets.resize(tiling.src_col_actual_size_exprs.size());
  auto offset = ge::ops::Zero;
  for (size_t index = 0U; index < tiling.src_col_actual_size_exprs.size(); ++index) {
    auto size = ge::Symbol(tiling.data_type_size) * tiling.src_col_actual_size_exprs[index];
    if (ge::SymbolicUtils::StaticCheckEq(ge::sym::Mod(size, ge::Symbol(kDataBlockSize)), ge::ops::Zero) != ge::TriBool::kTrue) {
      GELOGI("input[%zu] size = %s, is not aligned", index,
             ge::SymbolicUtils::ToString(tiling.src_col_actual_size_exprs[index]).c_str());
      return false;
    }
    if (!tiling.src_col_actual_size_exprs[index].IsConstExpr()) {
      tiling.all_static = false;
    }
    tiling.dst_offsets[index] = offset;
    offset = offset + tiling.src_col_actual_size_exprs[index];
  }
  return true;
}

void ConcatApiCall::GenConcatTilingForAllAligned(const ConcatApiCall::ConcatTiling &tiling, const Tiler &tiler,
                                                 std::stringstream &ss) {
  const auto qualifier = tiling.all_static ? "constexpr " : "const ";
  ss << qualifier;
  ss << "ConcatTilingAllAligned<" << tiling.src_col_size_exprs.size() << "> concat_tiling {" << std::endl;
  ss << "  .dst_col_size = " << tiler.Size(tiling.dst_col_actual_size_expr, true) << "," << std::endl;
  ss << "  .src_col_sizes = { ";
  for (const auto &src_col_size : tiling.src_col_actual_size_exprs) {
    ss << tiler.Size(src_col_size, true) << ", ";
  }
  ss << "}," << std::endl;
  ss << "  .dst_offsets = { ";
  for (const auto &src_col_size : tiling.dst_offsets) {
    ss << tiler.Size(src_col_size, true) << ", ";
  }
  ss << "}," << std::endl;
  ss << "};" << std::endl;
}

void ConcatApiCall::GenSrcTensors(const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                  const std::string &dtype_name, std::stringstream &ss) {
  ss << "LocalTensor<" << dtype_name << "> concat_src_tensors[] { ";
  for (auto &input : inputs) {
    const auto &x = input.get();
    ss << x << ", ";
  }
  ss << "};" << std::endl;
}

static ApiCallRegister<ConcatApiCall> register_concat_api_call("ConcatApiCall");
}  // namespace codegen

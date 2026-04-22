/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <numeric>
#include "common/checker.h"
#include "perf_param_v2.h"
#include "api_perf_register/ascendc_api_perf.h"
#include "api_perf_register/api_perf_factory.h"
namespace att {
namespace {
// 获取 CacheLine 大小，与 TilingScheduleConfigTable 保持一致
uint32_t GetCacheLineSize() {
  return TilingScheduleConfigTableV2().GetCacheLineSize();
}

// 初始化block_len扩展所需的参数
ge::Status InitBlockLenExpandParams(const NodeDetail &node_info, const std::vector<Expr> &dims,
                                     Expr &block_len, Expr &cache_line_ele_num) {
  const size_t dim_size = dims.size();
  block_len = dims[dim_size - 1UL];
  const int32_t kCacheLineSize = static_cast<int32_t>(GetCacheLineSize());
  const auto &data_type_size = kDataTypeSizeMap.find(node_info.input_dtype[0]);
  GE_ASSERT_TRUE(data_type_size != kDataTypeSizeMap.cend(), "Check data type size failed, node[%s]",
                 node_info.ToString().c_str());
  cache_line_ele_num = CreateExpr(kCacheLineSize) / data_type_size->second;
  return ge::SUCCESS;
}

ge::Status GetBlockCount(const NodeDetail &node_info, vector<CacheLineConfig> *cache_line_config) {
  if (cache_line_config != nullptr) {
    auto dims = node_info.input_dims;
    Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return a * b; });
    auto iter1 = kDataTypeSizeMap.find(node_info.input_dtype[0]);
    GE_ASSERT_TRUE(iter1 != kDataTypeSizeMap.end());
    Expr dim_product_byte = ge::sym::Mul(dim_product, iter1->second);
    if (!dim_product_byte.IsConstExpr()) {
      cache_line_config->push_back({node_info.name, dim_product_byte, GetCacheLineSize()});
    }
  }
  return ge::SUCCESS;
}

ge::Status GetLoadCase(const NodeDetail &node_info, Expr &blk, int32_t &use_case) {
  size_t dim_size = node_info.input_dims.size();
  GE_ASSERT_TRUE(!node_info.input_dims.empty(), "Check node input dims failed, node[%s]", node_info.ToString().c_str());
  const auto blk_len = node_info.input_dims[dim_size - 1UL];
  if (blk_len.IsConstExpr()) {
    int32_t blk_len_val;
    constexpr int32_t blk_threshold = 256U;
    blk_len.GetConstValue(blk_len_val);
    if (blk_len_val > blk_threshold) {
      use_case = kCaseOne;
    } else {
      use_case = kCaseTwo;
    }
  } else {
    const auto blk_thr = CreateExpr(256);
    blk = blk_len - blk_thr;
    use_case = kCaseDefault;
  }
  GELOGD("input dtype is %s, dim_size[%zu], block_len[%s], use_case[%d], node[%s]", node_info.input_dtype[0].c_str(),
         dim_size, blk_len.Str().get(), use_case, node_info.ToString().c_str());
  return ge::SUCCESS;
}

ge::Status InitBlockLenExpand(const NodeDetail &node_info, std::vector<Expr> &dims,
                              Expr &block_len, Expr &cache_line_ele_num,
                              Expr &block_len_ref, int32_t &kCacheLineSize,
                              int32_t &blk_len_val, int32_t &stride_val) {
  GE_ASSERT_SUCCESS(InitBlockLenExpandParams(node_info, dims, block_len, cache_line_ele_num));
  block_len_ref = dims[dims.size() - 1UL];
  kCacheLineSize = static_cast<int32_t>(GetCacheLineSize());
  if (block_len_ref.IsConstExpr() && node_info.gm_stride.IsConstExpr()) {
    block_len_ref.GetConstValue(blk_len_val);
    node_info.gm_stride.GetConstValue(stride_val);
    return ge::SUCCESS;
  }
  return ge::FAILED;
}

// 非连续且block_len较小(字节<cache_line)时，扩展block_len到cache line大小
// tag: 用于动态分支TernaryOp变量名
// compare_expr/threshold_expr: 动态分支的比较对，MTE2用元素数，MTE3用字节数
ge::Status ExpandBlockLenImpl(const NodeDetail &node_info, PerfOutputInfo &perf, std::vector<Expr> &dims,
                              const std::string &tag, const Expr &compare_expr, const Expr &threshold_expr) {
  Expr block_len;
  Expr cache_line_ele_num;
  Expr block_len_ref;
  int32_t kCacheLineSize = 0;
  int32_t blk_len_val = 1;
  int32_t stride_val = 0;

  if (InitBlockLenExpand(node_info, dims, block_len, cache_line_ele_num,
                         block_len_ref, kCacheLineSize, blk_len_val, stride_val) == ge::SUCCESS) {
    const auto &data_type_size = kDataTypeSizeMap.find(node_info.input_dtype[0]);
    int32_t data_type_size_val = 0;
    data_type_size->second.GetConstValue(data_type_size_val);
    int32_t block_len_bytes = blk_len_val * data_type_size_val;
    if ((block_len_bytes < kCacheLineSize) && (stride_val > 0)) {
      dims[dims.size() - 1UL] = cache_line_ele_num;
      GELOGD("%s: block_len padded from %d to %d elements (%d bytes)", tag.c_str(), blk_len_val,
             kCacheLineSize / data_type_size_val, kCacheLineSize);
    }
  } else {
    auto &block_len_ref_actual = dims[dims.size() - 1UL];
    auto need_expand_checker =
        ge::sym::LogicalAnd({ge::sym::Gt(node_info.gm_stride, CreateExpr(0)), ge::sym::Lt(compare_expr, threshold_expr)});
    bool need_expand{false};
    if (need_expand_checker.IsConstExpr()) {
      need_expand_checker.GetConstValue(need_expand);
      block_len_ref_actual = need_expand ? std::move(cache_line_ele_num) : std::move(block_len_ref_actual);
    } else {
      Expr res = CreateExpr((tag + "_block_len").c_str());
      auto normal_case = std::make_shared<IfCase>(block_len_ref_actual);
      GE_ASSERT_NOTNULL(normal_case);
      auto expand_case = std::make_shared<IfCase>(cache_line_ele_num);
      GE_ASSERT_NOTNULL(expand_case);
      TernaryOp ternary_op =
          TernaryOp(CondType::K_EQ, need_expand_checker, CreateExpr(false), std::move(normal_case), std::move(expand_case));
      ternary_op.SetVariable(res);
      perf.ternary_ops[res] = ternary_op;
      block_len_ref_actual = res;
    }
    GELOGD("%s: checker[%s], need_expand[%d], block_len[%s]", tag.c_str(), need_expand_checker.Serialize().get(),
           need_expand, block_len_ref_actual.Serialize().get());
  }
  return ge::SUCCESS;
}

ge::Status ExpandBlockLen(const NodeDetail &node_info, PerfOutputInfo &perf, std::vector<Expr> &dims) {
  const auto &data_type_size = kDataTypeSizeMap.find(node_info.input_dtype[0]);
  Expr cache_line_ele_num = CreateExpr(static_cast<int32_t>(GetCacheLineSize())) / data_type_size->second;
  return ExpandBlockLenImpl(node_info, perf, dims, "load", dims[dims.size() - 1UL], cache_line_ele_num);
}

ge::Status ExpandMTE3BlockLen(const NodeDetail &node_info, PerfOutputInfo &perf, std::vector<Expr> &dims) {
  const auto &data_type_size = kDataTypeSizeMap.find(node_info.input_dtype[0]);
  Expr block_len_bytes = ge::sym::Mul(dims[dims.size() - 1UL], data_type_size->second);
  Expr cache_line_size_expr = CreateExpr(static_cast<int32_t>(GetCacheLineSize()));
  return ExpandBlockLenImpl(node_info, perf, dims, "mte3", block_len_bytes, cache_line_size_expr);
}

ge::Status LoadPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res_normal;
  Expr res_small_blk;
  Expr blk;
  Expr res_stride;
  int32_t use_case;
  GELOGD("Dma with Load: %s", node_info.ToString().c_str());
  // 非连续且block_len小于cache line时，扩展block_len到cache line大小
  std::vector<Expr> expanded_dims{node_info.input_dims};
  GE_ASSERT_SUCCESS(ExpandBlockLen(node_info, perf, expanded_dims), "Expand block len failed, node[%s]",
                    node_info.ToString().c_str());
  GE_ASSERT_SUCCESS(GetPerf({kMoveGmToUb, node_info.input_dtype[0],node_info.output_dtype[0],
                             expanded_dims, CreateExpr(0)}, res_normal));
  GE_ASSERT_SUCCESS(GetPerf({kMoveGmToUb + "SmallBlk", node_info.input_dtype[0], node_info.output_dtype[0],
                             expanded_dims, CreateExpr(0)}, res_small_blk));
  GE_ASSERT_SUCCESS(GetPerf({kMoveGmToUb + "Stride", node_info.input_dtype[0], node_info.output_dtype[0],
                             expanded_dims, node_info.gm_stride, node_info.block_count_idx}, res_stride));
  GE_ASSERT_SUCCESS(GetLoadCase(node_info, blk, use_case));
  GE_ASSERT_SUCCESS(GetBlockCount(node_info, perf.cache_line_config));
  if (use_case == kCaseOne) {
    perf.pipe_res[PipeType::AIV_MTE2] = res_normal + res_stride;
  } else if (use_case == kCaseTwo) {
    perf.pipe_res[PipeType::AIV_MTE2] = res_small_blk + res_stride;
  } else {
    Expr res = CreateExpr("load_node");
    std::shared_ptr<IfCase> branch_a = std::make_shared<IfCase>(res_normal + res_stride);
    GE_ASSERT_NOTNULL(branch_a);
    std::shared_ptr<IfCase> branch_b = std::make_shared<IfCase>(res_small_blk + res_stride);
    GE_ASSERT_NOTNULL(branch_b);
    // blocklen < 256B时走branch_b；否则走branch_a
    TernaryOp ternary_op = TernaryOp(CondType::K_LT, blk, CreateExpr(0), std::move(branch_b), std::move(branch_a));
    ternary_op.SetVariable(res);
    perf.ternary_ops[res] = ternary_op;
    perf.pipe_res[PipeType::AIV_MTE2] = res;
  }
  return ge::SUCCESS;
}

ge::Status StorePerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res_normal;
  Expr res_stride;
  GELOGD("Dma with Store: %s", node_info.ToString().c_str());
  std::vector<Expr> padded_dims{node_info.input_dims};
  // 应用MTE3场景的block_len padding（cache line大小128字节）
  GE_ASSERT_SUCCESS(ExpandMTE3BlockLen(node_info, perf, padded_dims),
                    "Expand MTE3 block len failed, node[%s]", node_info.ToString().c_str());
  GE_ASSERT_SUCCESS(GetPerf({kMoveUbToGm, node_info.input_dtype[0],node_info.output_dtype[0],
                             padded_dims, CreateExpr(0)}, res_normal));
  GE_ASSERT_SUCCESS(GetPerf({kMoveUbToGm + "Stride", node_info.input_dtype[0], node_info.output_dtype[0],
                             node_info.repeats, node_info.gm_stride, node_info.block_count_idx}, res_stride));
  GE_ASSERT_SUCCESS(GetBlockCount(node_info, perf.cache_line_config));
  perf.pipe_res[PipeType::AIV_MTE3] = res_normal + res_stride;
  return ge::SUCCESS;
}

ge::Status NddmaPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res_normal;
  Expr res_stride;
  GELOGD("Dma with nddma: %s", node_info.ToString().c_str());
  std::vector<Expr> dims{node_info.input_dims};
  // 将block_len先扩展到cache line再计算性能
  GE_ASSERT_TRUE(!dims.empty(), "Check node input dims failed, node[%s]", node_info.ToString().c_str());
  GE_ASSERT_SUCCESS(ExpandBlockLen(node_info, perf, dims), "Expand block len failed, node[%s]",
                    node_info.ToString().c_str());
  GE_ASSERT_SUCCESS(
      GetPerf({kNddma, node_info.input_dtype[0], node_info.output_dtype[0], dims, node_info.gm_stride}, res_normal));
  GE_ASSERT_SUCCESS(GetPerf({kNddma + "Stride", node_info.input_dtype[0], node_info.output_dtype[0],
                             node_info.repeats, node_info.gm_stride, node_info.block_count_idx}, res_stride));
  GE_ASSERT_SUCCESS(GetBlockCount(node_info, perf.cache_line_config));
  perf.pipe_res[PipeType::AIV_MTE2] = res_normal + res_stride;
  return ge::SUCCESS;
}

REGISTER_ASCENDC_EVAL_FUNC_TAG(kLoad, V2, LoadPerf);
REGISTER_ASCENDC_EVAL_FUNC_TAG(kStore, V2, StorePerf);
REGISTER_ASCENDC_EVAL_FUNC_TAG(kNddma, V2, NddmaPerf);
}
}
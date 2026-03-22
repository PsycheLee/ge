/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef API_PERF_REGISTER_API_PERF_H_
#define API_PERF_REGISTER_API_PERF_H_

#include <functional>
#include <utility>
#include "perf_param.h"

namespace att {
struct NodeDetail {
  std::string name;
  std::string optype;
  std::vector<std::string> input_dtype{};
  std::vector<std::string> output_dtype{};
  std::vector<Expr> repeats{}; // 合轴前
  std::vector<Expr> input_dims{}; // 合轴后
  std::vector<Expr> output_dims{}; // 合轴后
  Expr gm_stride{CreateExpr(0)};
  Expr ub_stride{CreateExpr(0)};
  int32_t block_count_idx{0};  // 用于 LoadStoreStrideV2Func，表示发生非连续的轴索引
  std::map<Expr, TernaryOp, ExprCmp> ternary_ops;  // 动态shape表达式

  std::string ToString() const {
    std::string res = name + "[" + optype + "]";
    res += ", input_dtype[";
    if (!input_dtype.empty()) {
      res += input_dtype[0];
    }
    res += "], output_dtype[";
    if (!output_dtype.empty()) {
      res += output_dtype[0];
    }
    res += "], dim_info[";
    res += GetVecString(input_dims);
    res += "], gm_stride[" + std::string(gm_stride.Str().get());
    res += "], ub_stride[" + std::string(ub_stride.Str().get()) + "]";
    return res;
  }
};
using TernaryOpMap = std::map<Expr, TernaryOp, ExprCmp>;

// 性能子项结构
struct PerfSubItem {
  std::string name;      // 子项名称，如 "base_cycles", "head_cost"
  std::string formula;   // 公式描述，如 "data_size / throughput"
  Expr value;            // 子项值表达式
};

struct PerfOutputInfo {
  std::map<PipeType, Expr> pipe_res;
  TernaryOpMap ternary_ops;
  vector<CacheLineConfig> *cache_line_config{nullptr};
  vector<PerfSubItem> sub_items;  // 性能子项列表

  // 添加子项（自动过滤静态零值）
  void AddSubItem(const std::string &name, const std::string &formula, const Expr &value) {
    // 检查是否为静态零值
    if (value.IsConstExpr()) {
      int64_t val = 0;
      if (value.GetConstValue(val) && val == 0) {
        return;  // 跳过零值子项
      }
    }
    sub_items.push_back({name, formula, value});
  }

  // 紧凑型输出：base_cycles=172 + head_cost=27 = 199
  std::string ToCompactString() const {
    std::string res;
    auto replace_vars = ConcursiveReplaceVars(ternary_ops);

    for (const auto &pair : pipe_res) {
      auto pipe_iter = PipeType2Str.find(pair.first);
      if (pipe_iter == PipeType2Str.end()) {
        continue;
      }

      res += pipe_iter->second + " = ";

      if (!sub_items.empty()) {
        std::vector<std::string> item_strs;
        for (const auto &item : sub_items) {
          Expr replaced = item.value.Replace(replace_vars);
          item_strs.push_back(item.name + "=" + Str(replaced));
        }
        res += "(" + join_strings(item_strs, " + ") + ")";

        // 添加最终结果
        Expr final_res = pair.second.Replace(replace_vars);
        res += " = " + Str(final_res);
      } else {
        res += Str(pair.second.Replace(replace_vars));
      }
    }
    return res;
  }

  // 展开型输出（用于代码注释）
  std::string ToExpandedString(const std::string &prefix) const {
    std::string res;
    auto replace_vars = ConcursiveReplaceVars(ternary_ops);

    for (const auto &pair : pipe_res) {
      auto pipe_iter = PipeType2Str.find(pair.first);
      if (pipe_iter == PipeType2Str.end()) {
        continue;
      }

      res += " * " + prefix + "_" + pipe_iter->second + "_perf:\n";

      // 输出子项（带公式和结果）
      for (const auto &item : sub_items) {
        Expr replaced = item.value.Replace(replace_vars);
        std::string result_str = Str(replaced);

        // 有 formula 时：name = formula = result；否则回退到 expr_str
        if (!item.formula.empty()) {
          res += " *   " + item.name + " = " + item.formula + " = " + result_str + "\n";
        } else {
          std::string expr_str = Str(item.value);
          if (expr_str == result_str) {
            res += " *   " + item.name + " = " + result_str + "\n";
          } else {
            res += " *   " + item.name + " = " + expr_str + " = " + result_str + "\n";
          }
        }
      }

      // 输出最终公式
      if (!sub_items.empty()) {
        std::string formula;
        for (const auto &item : sub_items) {
          if (!formula.empty()) {
            formula += " + ";
          }
          formula += item.name;
        }
        Expr final_res = pair.second.Replace(replace_vars);
        res += " *   perf = " + formula + " = " + Str(final_res) + "\n";
      }
    }
    return res;
  }

  std::string ToString() {
    std::string res;
    auto replace_vars = ConcursiveReplaceVars(ternary_ops);
    for (const auto &pair : pipe_res) {
      res += PipeType2Str.at(pair.first) + ":" + Str(pair.second.Replace(replace_vars)) + ",";
    }
    return res;
  }

private:
  static std::string join_strings(const std::vector<std::string> &strs, const std::string &delimiter) {
    std::string result;
    for (size_t i = 0; i < strs.size(); ++i) {
      if (i > 0) {
        result += delimiter;
      }
      result += strs[i];
    }
    return result;
  }
};
using MicroPerfFunc = ge::Status (*)(const std::vector<NodePerfInfo> &node_perf_infos, Expr &res);
using Perf = ge::Status (*)(const std::vector<TensorShapeInfo> &input_shapes,
                            const std::vector<TensorShapeInfo> &output_shapes, const NodeInfo &node,
                            PerfOutputInfo &res);
using AscendCPerf = ge::Status (*)(const NodeDetail &node_info, PerfOutputInfo &perf);
class ApiPerf {
 public:
  ApiPerf(const std::string &api_name, Perf perf_func, MicroPerfFunc micro_perf_func, const PerfParamTable *perf_param,
          const TilingScheduleConfigTable *tiling_schedule_config_table)
      : api_perf_func_(perf_func),
        micro_perf_func_(micro_perf_func),
        perf_param_(perf_param),
        tiling_schedule_config_table_(tiling_schedule_config_table),
        api_name_(api_name){}
  virtual ~ApiPerf() = default;
  const std::string &GetApiName() const {
    return api_name_;
  }
  Perf GetPerfFunc() const {
    return api_perf_func_;
  }
  MicroPerfFunc GetMicroPerfFunc() const {
    return micro_perf_func_;
  }
  const PerfParamTable *GetPerfParam() const {
    return perf_param_;
  }
  const TilingScheduleConfigTable *GetTilingScheduleConfigTable() const {
    return tiling_schedule_config_table_;
  }

 private:
  Perf api_perf_func_;
  MicroPerfFunc micro_perf_func_;
  const PerfParamTable *perf_param_;
  const TilingScheduleConfigTable *tiling_schedule_config_table_{nullptr};
  std::string api_name_;
};

inline ge::Status DefaultGetPerf([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                                 [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                                 [[maybe_unused]] const NodeInfo &node,
                                 [[maybe_unused]] PerfOutputInfo &res) {
  (void) res;
  return ge::SUCCESS;
}
}  // namespace att
#endif

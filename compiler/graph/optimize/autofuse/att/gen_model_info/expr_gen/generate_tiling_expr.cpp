/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "generate_tiling_expr.h"
#include <algorithm>
#include "arg_list_manager.h"
#include "att_utils.h"
#include "buf_occupy_expr.h"
#include "pipe_perf_expr.h"
#include "common/util/mem_utils.h"

namespace att {
namespace {
// Tiling 调度配置相关常量
constexpr double kDefaultUbThreshold = 0.1;      // 默认 UB 阈值
constexpr uint32_t kDefaultCacheLineSize = 128; // 默认CacheLine大小（字节）

const uint32_t kUBAlignValue = 32u;
const uint32_t kConcatOuterDimAlign = 16u;
template <typename T>
ge::Status UpdateLastTileAxisPromptAlign(const SubAxis *sub_axis, const AttAxis &arg_info, T &size) {
  GELOGD("UpdateLastTileAxisPromptAlign sub_axis=[%s]", sub_axis->ToString().c_str());
  if (arg_info.is_node_innerest_dim && (!arg_info.bind_multicore) && (arg_info.axis_pos == AxisPosition::INNER)) {
    auto block_len = std::gcd(sub_axis->data_type_size, kUBAlignValue);
    GE_ASSERT_TRUE(block_len != 0, "block_len is 0");
    size.prompt_align = kUBAlignValue / block_len;
    GELOGD("Update axis[%s] to (%u / %u)", arg_info.name.c_str(), kUBAlignValue, block_len);
  }
  return ge::SUCCESS;
}
}
ge::Status GenerateTilingExpr::GetBufConstraint(std::map<HardwareDef, Expr> &hardware_cons,
                                                std::map<std::string, Expr> &container_exprs) {
  std::unordered_map<HardwareDef, Expr> buffer_occupy;
  BufOccupEvaluatorExprPtr buf_evaluator = ge::MakeShared<BufOccupyExpr>(tuning_space_);
  GE_ASSERT_NOTNULL(buf_evaluator, "Create buff evaluator expr failed.");
  GE_ASSERT_SUCCESS(buf_evaluator->GetTotalBufferOccup(buffer_occupy, container_exprs),
                     "Collect buf constraints failed.");
  for (const auto &buff : buffer_occupy) {
    hardware_cons[buff.first] = buff.second;
    GELOGD("[DFX]Add buf constraint: %d = %s", buff.first, buff.second.Serialize().get());
  }
  return ge::SUCCESS;
}

ge::Status GenerateTilingExpr::GetReservedUbSize(Expr &reserved_ub_size) {
  for (const auto &reserved_ub : tuning_space_->reserve_ub) {
    reserved_ub_size = reserved_ub_size + CreateExpr(reserved_ub.second);
  }
  return ge::SUCCESS;
}

ge::Status GenerateTilingExpr::GetWorkSpaceSize(std::map<int64_t, Expr> &workspace_size_map) {
  workspace_size_map = tuning_space_->workspace_size_map;
  return ge::SUCCESS;
}

ge::Status GenerateTilingExpr::GetPipePerformance(std::map<PipeType, Expr> &pipe_perf_object,
                                                  std::map<Expr, TenaryOp, ExprCmp> &tenary_ops, Expr &head_cost) {
  PipePerfExpr pipe_perf(tuning_space_);
  GE_ASSERT_SUCCESS(pipe_perf.GetPerfExpr(pipe_perf_object, tenary_ops, head_cost), "Get tiling performance failed.");
  return ge::SUCCESS;
}

ge::Status GenerateTilingExpr::GetCoreConstraint(std::map<HardwareDef, Expr> &hardware_cons) {
  Expr block_dim_max_expr = CreateExpr(0U);
  // 所有block dim取最大值
  for (auto &core_info : tuning_space_->block_dims) {
    Expr block_dim_expr = CreateExpr(1U);
    for (auto &block_axis : core_info) {
      auto axis_size = ArgListManager::GetInstance().GetArgExpr(block_axis->name);
      if (!IsValid(axis_size)) {
        axis_size = block_axis->repeat;
        ArgListManager::GetInstance().SetArgExpr(block_axis->name, axis_size);
      }
      block_dim_expr = ge::sym::Mul(block_dim_expr, axis_size);
    }
    block_dim_max_expr = ge::sym::Max(block_dim_expr, block_dim_max_expr);
  }
  hardware_cons[HardwareDef::CORENUM] = block_dim_max_expr;
  GELOGD("[DFX]Add core constraint: %d = %s", HardwareDef::CORENUM, block_dim_max_expr.Serialize().get());
  return ge::SUCCESS;
}

ge::Status GenerateTilingExpr::MakeArg(const SubAxis *sub_axis,
                                       std::map<const SubAxis *, std::set<HardwareDef>> related_scopes,
                                       AttAxisPtr &arg_info) const {
  arg_info->name = sub_axis->name;
  arg_info->axis_pos = sub_axis->axis_type;
  arg_info->is_node_innerest_dim = sub_axis->is_node_innerest_dim;
  arg_info->bind_multicore = sub_axis->is_bind_multi_core;
  arg_info->is_last = sub_axis->is_last;
  arg_info->is_concat_outer_dim = sub_axis->is_concat_vec_axis && !sub_axis->is_node_innerest_dim;
  arg_info->is_concat_inner_dim = sub_axis->is_concat_vec_axis && sub_axis->is_node_innerest_dim;

  // 新增：转换分核轴类型标记
  arg_info->is_reduce_split_axis = sub_axis->is_reduce_split_axis;
  arg_info->is_broadcast_split_axis = sub_axis->is_broadcast_split_axis;

  if (sub_axis->repeat.IsConstExpr()) {
    auto size = ge::MakeShared<SymConstInfo>(sub_axis->repeat);
    GE_ASSERT_NOTNULL(size, "Create sym const info failed.");
    std::vector<std::pair<Expr, Expr>> vars_value;
    double const_value = 0;
    auto ret = sub_axis->repeat.GetResult(vars_value, const_value);
    GE_ASSERT_GRAPH_SUCCESS(ret, "Get const expr value failed, ret [%d].", ret);
    size->const_value = static_cast<uint32_t>(const_value);
    size->value_range = sub_axis->value_range;
    size->data_type_size = sub_axis->data_type_size;
    GE_ASSERT_TRUE(sub_axis->data_type_size != 0, "sub_axis->data_type_size is 0");
    // 最内轴是Tile切分内轴, 后续kUBAlignValue要统一为GetInnerDimPromptAlignSize获取
    GE_ASSERT_GRAPH_SUCCESS(UpdateLastTileAxisPromptAlign(sub_axis, *arg_info, *size));
    if (arg_info->is_concat_inner_dim) {
      size->prompt_align = kUBAlignValue / sub_axis->data_type_size;
    }
    arg_info->size = size;
  } else {
    Expr expr = ArgListManager::GetInstance().GetArgExpr(sub_axis->name);
    auto size = ge::MakeShared<SymVarInfo>(expr);
    GE_ASSERT_NOTNULL(size, "Create sym var info failed.");
    size->align = sub_axis->align;
    size->value_range = sub_axis->value_range;
    size->data_type_size = sub_axis->data_type_size;
    GE_ASSERT_TRUE(sub_axis->data_type_size != 0, "sub_axis->data_type_size is 0");
    if (arg_info->is_concat_inner_dim) {
      size->prompt_align = kUBAlignValue / sub_axis->data_type_size;
    } else if (arg_info->is_concat_outer_dim) {
      size->prompt_align = kConcatOuterDimAlign;
    }
    UpdateLastTileAxisPromptAlign(sub_axis, *arg_info, *size);
    if (related_scopes.find(sub_axis) != related_scopes.end()) {
      for (auto &scope : related_scopes[sub_axis]) {
        size->related_scope.emplace_back(scope);
      }
    }
    arg_info->size = size;
  }
  return ge::SUCCESS;
}

ge::Status GenerateTilingExpr::GetSubAxisArgs(std::vector<AttAxisPtr> &arg_lists) {
  std::map<SubAxis *, AttAxisPtr> relation;
  for (const auto &sub_axis : tuning_space_->sub_axes) {
    auto arg_info = ge::MakeShared<AttAxis>();
    GE_ASSERT_NOTNULL(arg_info, "Create att axis failed.");
    GE_ASSERT_SUCCESS(MakeArg(sub_axis.get(), tuning_space_->related_scopes, arg_info), "Make arg info failed.");
    relation[sub_axis.get()] = arg_info;
    arg_lists.emplace_back(arg_info);
  }
  // 构造轴依赖关系
  for (const auto &iter : relation) {
    for (auto axis : iter.first->orig_axis) {
      auto att = relation.find(axis);
      if (att != relation.end()) {
        iter.second->orig_axis.emplace_back(att->second.get());
      }
    }
    for (auto axis : iter.first->parent_axis) {
      auto att = relation.find(axis);
      if (att != relation.end()) {
        iter.second->from_axis.emplace_back(att->second.get());
      }
    }
  }

  return ge::SUCCESS;
}

ge::Status GenerateTilingExpr::GetAxisConstraints(std::map<std::string, std::vector<std::pair<Expr, Expr>>> &eq_exprs,
                                                  std::map<std::string, std::vector<Expr>> &leq_exprs) {
  for (const auto &cur_axis : tuning_space_->sub_axes) {
    GE_ASSERT_NOTNULL(cur_axis, "Get cur_axis failed.");
    if ((cur_axis->axis_type != AxisPosition::OUTER) && (!cur_axis->parent_axis.empty())) {
      Expr father_size = CreateExpr(1U);
      for (auto &father : cur_axis->parent_axis) {
        father_size = ge::sym::Mul(father_size, ArgListManager::GetInstance().GetArgExpr(father->name));
      }
      auto size = cur_axis->repeat;
      if (cur_axis->enable_tail == false) {
        eq_exprs[kFatherToChildNoTail].emplace_back(std::make_pair(father_size, size));
      } else if (cur_axis->enable_pad == true) {
        // 目前不需要
        continue;
      } else {
        leq_exprs[kFatherToChildLarger].emplace_back(ge::sym::Sub(size, father_size));
      }
    }
  }
  return ge::SUCCESS;
}

void GenerateTilingExpr::GetOutputSize(uint32_t &output_size) {
  uint32_t tmp_output_size = 0;
  for (const auto &node : tuning_space_->node_infos) {
    if (node.node_type == "Output") {
      tmp_output_size++;
    }
  }
  output_size = tmp_output_size;
}

ge::Status GenerateTilingExpr::GetTensorExpr(std::map<std::string, Expr> &tensor_exprs) {
  for (const auto &node : tuning_space_->node_infos) {
    for (const auto &input : node.inputs) {
      GE_ASSERT_NOTNULL(input, "Get input failed.");
      Expr tensor_size_expr = ArgListManager::GetInstance().GetArgExpr(input->name);
      if (IsValid(tensor_size_expr)) {
        tensor_exprs[input->name] = tensor_size_expr;
      }
    }
    for (const auto &output : node.outputs) {
      GE_ASSERT_NOTNULL(output, "Get output failed.");
      Expr tensor_size_expr = ArgListManager::GetInstance().GetArgExpr(output->name);
      if (IsValid(tensor_size_expr)) {
        tensor_exprs[output->name] = tensor_size_expr;
      }
    }
  }
  return ge::SUCCESS;
}

bool NeedUBMCTradeoff(TensorPtr tensor) {
  // 不是GM的不纳入ub mc tradeoff
  if (tensor->loc != HardwareDef::GM) {
    return false;
  }
  auto &repeats = tensor->repeat;
  auto &strides = tensor->gm_stride;
  GELOGD("tensor [%s] : repeats[%s], strides[%s]", tensor->name.c_str(), tensor->GetRepeat().c_str(), tensor->GetStride().c_str());
  if (repeats.size() <= 1) {
    return false;
  }
  if (repeats.size() == strides.size()) {
    Expr last_stride = ge::sym::kSymbolOne;
    for (int32_t i=strides.size() - 2; i >= 0; i--) {
      if (strides[i + 1] != ge::sym::kSymbolZero) {
        last_stride = strides[i + 1];
      }
      if (strides[i] == ge::sym::kSymbolZero) {
        continue;
      }
      auto expect_stride = repeats[i + 1] * last_stride;
      if (strides[i] != expect_stride) {
       return true; 
      }
    }
  }
  return false;
}

void GenerateTilingExpr::UpdateNeedUBMCTradeoff(ModelInfo &model_info) {
  for (auto &node_info : tuning_space_->node_infos) {
    const bool need_tradeoff_by_output =
        std::any_of(node_info.outputs.begin(), node_info.outputs.end(),
                    [](auto &output_tensor) { return NeedUBMCTradeoff(output_tensor); });
    const bool need_tradeoff_by_input = std::any_of(node_info.inputs.begin(), node_info.inputs.end(),
                                                    [](auto &input_tensor) { return NeedUBMCTradeoff(input_tensor); });
    if (need_tradeoff_by_output || need_tradeoff_by_input) {
      GELOGI(
          "model [%s] case [%d] need ub mc tradeoff, output tensor need tradeoff: %d, input tensor need tradeoff: %d",
          model_info.schedule_group_ident.GetGroupPrefixSnakeCase().c_str(), model_info.tiling_case_id,
          need_tradeoff_by_output, need_tradeoff_by_input);
      model_info.tiling_schedule_config.trade_off_config.is_enable = true;
      return;
    }
  }
}

// 查找A轴：Vectorized轴里从右向左数所有非R轴、非B轴
// 只从 Store 节点的 loop_axes (SubAxis) 中查找
std::vector<const AttAxis*> GenerateTilingExpr::FindAAxis(const std::vector<AttAxisPtr> &arg_list) const {
  std::vector<const AttAxis*> result;

  // 收集真正被Reduce掉的轴的名称（而非Reduce分核轴的orig_axis名称）
  std::set<std::string> reduce_split_axis_names;
  for (const auto &node : tuning_space_->node_infos) {
    AttUtils::CollectReduceAxisNames(node, reduce_split_axis_names);
  }

  GELOGD("[DFX] FindAAxis: reduce_split_axis_names=%s",
         std::accumulate(
             reduce_split_axis_names.begin(), reduce_split_axis_names.end(), std::string(),
             [](const std::string &acc, const std::string &name) { return acc.empty() ? name : acc + "," + name; })
             .c_str());

  // 收集所有 SubAxis（只从 Store 节点的 loop_axes 中）
  std::vector<SubAxis *> all_sub_axes;
  for (const auto &node : tuning_space_->node_infos) {
    // 只从 Store 节点的 inputs 中查找
    if (!AttUtils::IsStoreNode(node.node_ptr.get())) {
      continue;
    }
    std::string ss;
    auto debug_ss = [&ss, &node]() -> const ge::char_t * {
      for (auto &input : node.inputs) {
        ss += input->ToString() + ",";
      }
      return ss.c_str();
    };
    GELOGD("[DFX] FindAAxis: node_name=%s, node_type=%s, inputs=%s", node.name.c_str(), node.node_type.c_str(),
           debug_ss());
    for (const auto &input : node.inputs) {
      all_sub_axes.insert(all_sub_axes.cend(), input->dim_info.begin(), input->dim_info.end());
    }
    // 当前仅考虑一个输出节点，后续扩展时需处理多个输出节点，并区分不同的输出节点返回，计算Ratio的时候需要按照A轴最小的Store进行计算
    break;
  }

  // 从右向左遍历（最内层开始）
  for (auto it = all_sub_axes.rbegin(); it != all_sub_axes.rend(); ++it) {
    const SubAxis* sub_axis = *it;

    GELOGD("[DFX] FindAAxis: checking sub_axis [%s], is_reduce_split=%d, is_broadcast_split=%d",
           sub_axis->name.c_str(), sub_axis->is_reduce_split_axis, sub_axis->is_broadcast_split_axis);

    // 跳过Reduce分核轴和Broadcast分核轴
    if (sub_axis->is_reduce_split_axis || sub_axis->is_broadcast_split_axis) {
      GELOGD("[DFX] FindAAxis: skip sub_axis [%s] (is_reduce_split or is_broadcast_split)", sub_axis->name.c_str());
      continue;
    }

    // 检查该轴是否来自Reduce分核轴（通过orig_axis链检查）
    bool is_from_reduce_split = false;
    std::set<const SubAxis *> visited;
    std::vector<const SubAxis *> to_check = {sub_axis};
    while (!to_check.empty()) {
      const SubAxis *current = to_check.back();
      to_check.pop_back();
      if (visited.count(current)) {
        continue;
      }
      visited.insert(current);

      // 检查当前轴是否是Reduce分核轴的子轴
      for (const auto *orig_axis : current->orig_axis) {
        if (orig_axis != nullptr) {
          if (reduce_split_axis_names.find(orig_axis->name) != reduce_split_axis_names.end()) {
            is_from_reduce_split = true;
            GELOGD("[DFX] FindAAxis: sub_axis [%s] is from reduce split (orig_axis [%s])", sub_axis->name.c_str(),
                   orig_axis->name.c_str());
            break;
          }
          to_check.push_back(orig_axis);
        }
      }
      if (is_from_reduce_split) {
        break;
      }
    }

    if (is_from_reduce_split) {
      GELOGD("[DFX] FindAAxis: skip sub_axis [%s] as it's from reduce split", sub_axis->name.c_str());
      continue;
    }

    // 通过 name 匹配从 arg_list 中找到对应的 AttAxis*
    for (const auto &axis : arg_list) {
      if (axis->name == sub_axis->name) {
        result.push_back(axis.get());
        GELOGD("[DFX] FindAAxis: found A axis [%s]", sub_axis->name.c_str());
        break;  // 找到匹配就跳出
      }
    }
  }

  GELOGI("[DFX] FindAAxis: found %zu A axes", result.size());
  return result;
}

// 获取轴的原始大小（通过遍历orig_axis）
Expr GenerateTilingExpr::GetOriginalAxisSize(const AttAxis *axis) const {
  // 调用重载版本，传入空的reduce_axis_orig_names集合
  return GetOriginalAxisSize(axis, {});
}

// 获取轴的原始大小（通过遍历orig_axis，跳过Reduce轴）
Expr GenerateTilingExpr::GetOriginalAxisSize(const AttAxis *axis,
                                             const std::set<std::string> &reduce_axis_orig_names) const {
  if (axis == nullptr || axis->size == nullptr) {
    GELOGD("[DFX] GetOriginalAxisSize: axis is null or has no size, return 1");
    return ge::Symbol(1);
  }

  GELOGD("[DFX] GetOriginalAxisSize: input axis [%s], axis_pos=%d, size=%s",
         axis->name.c_str(), static_cast<int>(axis->axis_pos), Str(axis->size->symbol_expr).c_str());

  // 对于Tile内轴（INNER）或合并轴（MERGED），直接使用自身的size
  // 这些轴的size已经包含了正确的表达式（如 S1/s1t_size）
  if (axis->axis_pos == AxisPosition::INNER || axis->axis_pos == AxisPosition::MERGED) {
    // 检查该轴本身是否为Reduce轴（通过检查name）
    if (reduce_axis_orig_names.find(axis->name) != reduce_axis_orig_names.end()) {
      GELOGD("[DFX] GetOriginalAxisSize: axis [%s] is reduce axis, return 1",
             axis->name.c_str());
      return ge::Symbol(1);
    }
    GELOGD("[DFX] GetOriginalAxisSize: axis [%s] is INNER/MERGED, returning size=%s",
           axis->name.c_str(), Str(axis->size->symbol_expr).c_str());
    return axis->size->symbol_expr;
  }

  // 对于其他轴（如ORIGIN），遍历orig_axis获取大小
  Expr size = ge::Symbol(1);
  std::set<std::string> visited_orig_axis_names;
  for (auto *orig_axis : axis->orig_axis) {
    if ((orig_axis != nullptr) && (orig_axis->size != nullptr) && (orig_axis->size->symbol_expr.IsValid())) {
      // 检查orig_axis的name是否为Reduce轴
      bool is_reduce_axis = reduce_axis_orig_names.find(orig_axis->name) != reduce_axis_orig_names.end();
      if (is_reduce_axis) {
        GELOGD("[DFX] GetOriginalAxisSize: skip reduce axis [%s]", orig_axis->name.c_str());
        continue;
      }
      if (visited_orig_axis_names.insert(orig_axis->name).second) {
        GELOGD("[DFX] GetOriginalAxisSize: visited orig_axis [%s], size=%s",
               orig_axis->name.c_str(), Str(orig_axis->size->symbol_expr).c_str());
      } else {
        GELOGD("[DFX] GetOriginalAxisSize: skip visited orig_axis [%s]", orig_axis->name.c_str());
        continue;
      }
      if (size == ge::Symbol(1)) {
        size = orig_axis->size->symbol_expr;
      } else {
        size = ge::sym::Mul(size, orig_axis->size->symbol_expr);
      }
    }
  }

  GELOGD("[DFX] GetOriginalAxisSize: returning size=%s for axis [%s]",
         Str(size).c_str(), axis->name.c_str());
  return size;
}

// 计算惩罚的core_num_ratio
Expr GenerateTilingExpr::CalcPenaltyCoreNumRatio(const AttAxis *split_axis,
                                                 const std::vector<const AttAxis *> &a_axes) const {
  if (split_axis == nullptr || a_axes.empty()) {
    return ge::Symbol(1);
  }

  GELOGI("[DFX] CalcPenaltyCoreNumRatio: split_axis=%s, a_axes_count=%zu", split_axis->name.c_str(), a_axes.size());

  // 计算所有A轴的size乘积，Tile切分轴替换为 upper_bound 形式
  Expr a_axis_size = ge::Symbol(1);
  uint32_t data_type_size = split_axis->size->data_type_size;

  for (const AttAxis *a_axis : a_axes) {
    if (a_axis->size == nullptr || !a_axis->size->symbol_expr.IsValid()) {
      continue;
    }

    // 获取轴大小表达式
    Expr size_expr = a_axis->size->symbol_expr;
    Expr final_size = size_expr;

    // 只有Tile切分轴(INNER)才替换为 upper_bound 形式
    if (a_axis->axis_pos == AxisPosition::INNER) {
      // 替换为 upper_bound 形式：s1t_size -> s1t_size.upper_bound(s1t_size.upper_bound_vars)
      auto symbols = size_expr.FreeSymbols();
      std::vector<std::pair<Expr, Expr>> replace_pairs;
      for (const auto &sym : symbols) {
        if (sym.IsConstExpr()) {
          continue;
        }
        std::string sym_name = Str(sym);
        // 创建 upper_bound 表达式
        std::string upper_bound_expr = sym_name + ".upper_bound(" + sym_name + ".upper_bound_vars)";
        replace_pairs.emplace_back(sym, ge::Symbol(upper_bound_expr.c_str()));
      }
      final_size = size_expr.Replace(replace_pairs);

      GELOGD("[DFX] CalcPenaltyCoreNumRatio: a_axis=%s (INNER, Tile), size=%s -> upper_bound=%s",
             a_axis->name.c_str(), Str(size_expr).c_str(), Str(final_size).c_str());
    } else {
      GELOGD("[DFX] CalcPenaltyCoreNumRatio: a_axis=%s (%s), size=%s (no upper_bound)",
             a_axis->name.c_str(),
             a_axis->axis_pos == AxisPosition::OUTER ? "OUTER" :
             a_axis->axis_pos == AxisPosition::MERGED ? "MERGED" : "ORIGIN",
             Str(size_expr).c_str());
    }

    a_axis_size = a_axis_size * final_size;

    // 获取数据类型大小
    if (a_axis->size->data_type_size > 0) {
      data_type_size = a_axis->size->data_type_size;
    }

    GELOGD("[DFX] CalcPenaltyCoreNumRatio: accumulated=%s", Str(a_axis_size).c_str());
  }

  // 获取CacheLine大小
  uint32_t cache_line_size = kDefaultCacheLineSize;
  if (tuning_space_->tiling_schedule_config_table != nullptr) {
    cache_line_size = tuning_space_->tiling_schedule_config_table->GetCacheLineSize();
  }

  // 计算 core_num_ratio = (a_axis_size * data_type_size) / cache_line_size
  Expr core_num_ratio = (a_axis_size * ge::Symbol(data_type_size)) / ge::Symbol(cache_line_size);

  GELOGI("[DFX] Calculated penalty core_num_ratio: split_axis=%s, a_axes_count=%zu, "
         "total_a_size=%s, data_type_size=%u, cache_line_size=%u, ratio=%s",
         split_axis->name.c_str(), a_axes.size(), Str(a_axis_size).c_str(),
         data_type_size, cache_line_size, Str(core_num_ratio).c_str());

  return core_num_ratio;
}

// 获取输入变量名称集合（参考 ArgsManager::GetOrigVarInfos 中 is_input_var 的标记逻辑）
std::set<std::string> GenerateTilingExpr::GetInputVarNames(const ModelInfo &model_info) const {
  std::set<std::string> input_var_names;

  // 情况1: axis_pos == ORIGIN 的轴，标记为 is_input_var
  for (const auto &axis : model_info.arg_list) {
    if (axis->size == nullptr || !axis->size->symbol_expr.IsValid()) {
      continue;
    }

    if (axis->axis_pos == AxisPosition::ORIGIN) {
      auto size_symbols = axis->size->symbol_expr.FreeSymbols();
      for (const auto &sym : size_symbols) {
        input_var_names.insert(Str(sym));
      }
    } else if (axis->size->symbol_expr.GetExprType() == ge::ExprType::kExprOperation) {
      // 情况2: 操作类型的 FreeSymbols 中的变量符号标记为 is_input_var
      auto size_symbols = axis->size->symbol_expr.FreeSymbols();
      for (const auto &sym : size_symbols) {
        if (sym.GetExprType() == ge::ExprType::kExprVariable) {
          input_var_names.insert(Str(sym));
        }
      }
    }
  }

  // 情况3: model_info.sizes 中的额外变量
  for (const auto &size_var : model_info.sizes) {
    input_var_names.insert(Str(size_var));
  }

  return input_var_names;
}

// 处理表达式中的符号，为输入变量添加 .value 后缀
// 返回处理后的表达式，若有符号不在输入变量列表中则返回无效表达式
Expr GenerateTilingExpr::ProcessExprSymbols(const Expr &expr, const ModelInfo &model_info) const {
  auto input_var_names = GetInputVarNames(model_info);
  auto free_symbols = expr.FreeSymbols();

  // 检查符号是否都在输入变量列表中
  for (const auto &sym : free_symbols) {
    if (sym.IsConstExpr()) {
      continue;
    }

    std::string sym_name = Str(sym);
    if (sym_name.empty()) {
      continue;
    }

    if (input_var_names.find(sym_name) == input_var_names.end()) {
      GELOGW("[DFX] Symbol %s not found in input variables, cannot enable penalty config, "
             "model_name=%s", sym_name.c_str(), model_info.graph_name.c_str());
      return Expr();  // 返回无效表达式
    }
  }

  // 构建替换对：将符号替换为带 .value 的表达式
  std::vector<std::pair<Expr, Expr>> replace_pairs;
  for (const auto &sym : free_symbols) {
    if (sym.IsConstExpr()) {
      continue;
    }

    std::string sym_name = Str(sym);
    if (sym_name.empty()) {
      continue;
    }

    // 创建带 .value 后缀的符号表达式
    std::string value_sym_name = sym_name + ".value";
    Expr value_expr = ge::Symbol(value_sym_name.c_str());
    replace_pairs.emplace_back(sym, value_expr);
  }

  // 使用 Replace 替换符号
  if (replace_pairs.empty()) {
    return expr;
  }

  return expr.Replace(replace_pairs);
}

// 应用惩罚配置到 ModelInfo
void GenerateTilingExpr::ApplyPenaltyConfigToModelInfo(ModelInfo &model_info) {
  // 0. 首先从 TilingScheduleConfigTable 获取基础配置（无论是否有惩罚场景）
  if (tuning_space_->tiling_schedule_config_table != nullptr) {
    model_info.tiling_schedule_config = tuning_space_->tiling_schedule_config_table->GetModelTilingScheduleConfig();
    GELOGI("[DFX] Loaded base TilingScheduleConfig from table, tiling_schedule_config=%s, model_name=%s",
           model_info.tiling_schedule_config.DebugString().c_str(), model_info.graph_name.c_str());
  } else {
    GELOGD("[DFX] tiling_schedule_config_table is null, using default TilingScheduleConfig, model_name=%s",
           model_info.graph_name.c_str());
  }

  // 1. 检查配置是否启用Reduce分核惩罚功能（通过TilingScheduleConfigTable接口）
  if (tuning_space_->tiling_schedule_config_table == nullptr) {
    GELOGD("[DFX] tiling_schedule_config_table is null, skip penalty calculation, model_name=%s",
           model_info.graph_name.c_str());
    return;
  }

  bool enable_penalty = tuning_space_->tiling_schedule_config_table->IsCoreNumThresholdPenaltyEnable();
  GELOGI("[DFX] Reduce split penalty config: enabled=%s (from TilingScheduleConfigTable), model_name=%s",
         enable_penalty ? "true" : "false", model_info.graph_name.c_str());

  if (!enable_penalty) {
    GELOGD("[DFX] Reduce split penalty is disabled by config, skip penalty calculation, model_name=%s",
           model_info.graph_name.c_str());
    return;
  }

  // 2. 检查是否存在Reduce分核Store冲突（暂时不考虑Broadcast分核场景）
  for (const auto &axis : model_info.arg_list) {
    if (axis->is_reduce_split_axis) {
      // 先查找所有A轴
      std::vector<const AttAxis*> a_axes = FindAAxis(model_info.arg_list);

      GELOGI("[DFX] Found %zu A axes for penalty calculation", a_axes.size());

      // 计算惩罚 ratio
      Expr penalty_core_num_ratio = CalcPenaltyCoreNumRatio(axis.get(), a_axes);

      // 3. 设置惩罚配置（覆盖基础配置）
      model_info.tiling_schedule_config.trade_off_config.ub_ratio = ge::Symbol(kDefaultUbThreshold);
      model_info.tiling_schedule_config.trade_off_config.core_num_ratio =
          ge::sym::Min(penalty_core_num_ratio, ge::Symbol(1.0));
      model_info.tiling_schedule_config.trade_off_config.is_enable = true;
      model_info.tiling_schedule_config.is_penalty_config = true;

      GELOGI("[DFX] Applied Reduce split Store penalty, model_name=%s, split_axis=%s, "
             "core_num_ratio=%s, ub_ratio=%f", model_info.graph_name.c_str(), axis->name.c_str(),
             Str(penalty_core_num_ratio).c_str(), kDefaultUbThreshold);
      return;
    }
  }

  GELOGD("[DFX] No Reduce split axis found, model_name=%s", model_info.graph_name.c_str());
  // 注意：这里已经设置了基础配置，无需额外操作
}

ge::Status GenerateTilingExpr::Generate(ModelInfo &model_info) {
  GE_ASSERT_SUCCESS(ArgListManager::GetInstance().LoadArgList(tuning_space_), "Get tuning args failed.");
  model_info.variable_expr_map = ArgListManager::GetInstance().GetVariableExprMap();
  model_info.variable_name_map = ArgListManager::GetInstance().GetVariableNameMap();
  GELOGD("Get tuning args success.");

  GE_ASSERT_SUCCESS(GetBufConstraint(model_info.hardware_cons, model_info.container_exprs),
                     "Get buf constraints failed.");
  GELOGD("Get buf constraints success.");

  GE_ASSERT_SUCCESS(GetCoreConstraint(model_info.hardware_cons), "Get core constraints failed.");
  GELOGD("Get core constraints success.");

  GE_ASSERT_SUCCESS(GetReservedUbSize(model_info.reserved_ub_size), "Get reserved ub size failed.");
  GELOGD("Get reserved ub size success.");

  GE_ASSERT_SUCCESS(GetPipePerformance(model_info.objects, model_info.tenary_op_map, model_info.head_cost),
                    "Get perf objects failed.");
  model_info.tiling_schedule_config_table = tuning_space_->tiling_schedule_config_table;

  GE_ASSERT_SUCCESS(GetWorkSpaceSize(model_info.workspace_size_map),
                     "Get workspace size failed.");

  GE_ASSERT_SUCCESS(GetSubAxisArgs(model_info.arg_list), "Get args list failed.");

  GetAxisConstraints(model_info.eq_exprs, model_info.leq_exprs);
  GetOutputSize(model_info.output_size);

  // 如果已经因为 Reduce 分核使能了 trade_off，则不需要再更新
  if (!model_info.enable_group_parallel && !model_info.tiling_schedule_config.is_penalty_config) {
    UpdateNeedUBMCTradeoff(model_info);
  }

  // 新增：检测并应用惩罚配置
  ApplyPenaltyConfigToModelInfo(model_info);

  return ge::SUCCESS;
}

}  // namespace att

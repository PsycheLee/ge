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
constexpr uint32_t kDefaultDataTypeSize = 4;    // 默认数据类型大小（字节）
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

// 查找A轴：Vectorized轴里从右向左数第一个非R轴、非B轴
const AttAxis* GenerateTilingExpr::FindAAxis(const std::vector<AttAxisPtr> &arg_list) const {
  // 收集真正被Reduce掉的轴的名称（而非Reduce分核轴的orig_axis名称）
  std::set<std::string> reduce_split_axis_names;
  for (const auto &node : tuning_space_->node_infos) {
    AttUtils::CollectReduceAxisNames(node.inputs, node.outputs, reduce_split_axis_names);
  }

  GELOGD("[DFX] FindAAxis: reduce_split_axis_names=%s",
         std::accumulate(reduce_split_axis_names.begin(), reduce_split_axis_names.end(), std::string(),
                        [](const std::string& acc, const std::string& name) {
                          return acc.empty() ? name : acc + "," + name;
                        }).c_str());

  // 从右向左遍历（最内层开始）
  for (auto it = arg_list.rbegin(); it != arg_list.rend(); ++it) {
    const AttAxis* axis = it->get();

    GELOGD("[DFX] FindAAxis: checking axis [%s], is_reduce_split=%d, axis_pos=%d",
           axis->name.c_str(), axis->is_reduce_split_axis, static_cast<int>(axis->axis_pos));

    // 跳过Reduce分核轴和Broadcast分核轴
    if (axis->is_reduce_split_axis || axis->is_broadcast_split_axis) {
      GELOGD("[DFX] FindAAxis: skip axis [%s] (is_reduce_split or is_broadcast_split)", axis->name.c_str());
      continue;
    }

    // 检查该轴是否来自Reduce分核轴（通过orig_axis链检查）
    bool is_from_reduce_split = false;
    std::set<const AttAxis*> visited;
    std::vector<const AttAxis*> to_check = {axis};
    while (!to_check.empty()) {
      const AttAxis* current = to_check.back();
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
            GELOGD("[DFX] FindAAxis: axis [%s] is from reduce split (orig_axis [%s])",
                   axis->name.c_str(), orig_axis->name.c_str());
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
      GELOGD("[DFX] FindAAxis: skip axis [%s] as it's from reduce split", axis->name.c_str());
      continue;
    }

    // 找到第一个非R轴、非B轴、非Reduce分核子轴
    GELOGI("[DFX] FindAAxis: found A axis [%s]", axis->name.c_str());
    return axis;
  }

  GELOGW("[DFX] FindAAxis: no suitable A axis found");
  return nullptr;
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
                                                 const std::vector<AttAxisPtr> &arg_list) const {
  if (split_axis == nullptr) {
    return ge::Symbol(1);
  }

  GELOGI("[DFX] CalcPenaltyCoreNumRatio: split_axis=%s", split_axis->name.c_str());

  // 0. 收集真正被Reduce掉的轴的名称（而非Reduce分核轴的orig_axis名称）
  // 这样可以避免将所有来自orig_axis链的轴都标记为"来自Reduce分核"
  std::set<std::string> reduce_axis_orig_names;
  for (const auto &node : tuning_space_->node_infos) {
    AttUtils::CollectReduceAxisNames(node.inputs, node.outputs, reduce_axis_orig_names);
  }

  GELOGD("[DFX] Collected reduce_axis_orig_names=%s",
         std::accumulate(
             reduce_axis_orig_names.begin(), reduce_axis_orig_names.end(), std::string(),
             [](const std::string &acc, const std::string &name) { return acc.empty() ? name : acc + "," + name; })
             .c_str());

  // 1. 找到A轴
  const AttAxis *a_axis = FindAAxis(arg_list);
  if (a_axis == nullptr) {
    GELOGD("[DFX] No A axis found for split axis [%s], using default core_num_ratio",
           split_axis->name.c_str());
    return ge::Symbol(1);
  }

  GELOGI("[DFX] CalcPenaltyCoreNumRatio: found A axis [%s]", a_axis->name.c_str());

  // 2. 获取A轴的原始大小（跳过Reduce轴）
  Expr a_axis_size = GetOriginalAxisSize(a_axis, reduce_axis_orig_names);

  // 3. 获取数据类型大小（从A轴的size中获取）
  uint32_t data_type_size = kDefaultDataTypeSize;
  if ((a_axis->size != nullptr) && (a_axis->size->data_type_size > 0)) {
    data_type_size = a_axis->size->data_type_size;
  }

  // 4. 获取CacheLine大小（添加null检查）
  uint32_t cache_line_size = kDefaultCacheLineSize;
  if (tuning_space_->tiling_schedule_config_table != nullptr) {
    cache_line_size = tuning_space_->tiling_schedule_config_table->GetCacheLineSize();
    GELOGD("[DFX] Using configured cache_line_size: %u bytes", cache_line_size);
  } else {
    GELOGD("[DFX] tiling_schedule_config_table is null, using default cache_line_size: %u bytes",
           cache_line_size);
  }

  // 5. 计算 core_num_ratio = (a_axis_size * data_type_size) / cache_line_size
  Expr core_num_ratio = (a_axis_size * ge::Symbol(data_type_size)) / ge::Symbol(cache_line_size);

  GELOGI(
      "[DFX] Calculated penalty core_num_ratio: split_axis=%s, A_axis=%s, "
      "A_size=%s, data_type_size=%u, cache_line_size=%u, ratio=%s",
      split_axis->name.c_str(), a_axis->name.c_str(), Str(a_axis_size).c_str(), data_type_size, cache_line_size,
      Str(core_num_ratio).c_str());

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
  // 检查配置是否启用Reduce分核惩罚功能（通过TilingScheduleConfigTable接口）
  if (tuning_space_->tiling_schedule_config_table == nullptr) {
    GELOGD("[DFX] tiling_schedule_config_table is null, skip penalty calculation");
    return;
  }

  bool enable_penalty = tuning_space_->tiling_schedule_config_table->IsCoreNumThresholdPenaltyEnable();
  GELOGI("[DFX] Reduce split penalty config: enabled=%s (from TilingScheduleConfigTable)",
         enable_penalty ? "true" : "false");

  if (!enable_penalty) {
    GELOGD("[DFX] Reduce split penalty is disabled by config, skip penalty calculation");
    return;
  }

  // 检查是否存在Reduce分核Store冲突（暂时不考虑Broadcast分核场景）
  for (const auto &axis : model_info.arg_list) {
    if (axis->is_reduce_split_axis) {
      Expr penalty_core_num_ratio = CalcPenaltyCoreNumRatio(axis.get(), model_info.arg_list);

      // 使用 Replace 为输入变量添加 .value 后缀
      Expr processed_ratio = ProcessExprSymbols(penalty_core_num_ratio, model_info);

      // 如果处理失败（表达式无效），跳过惩罚配置
      if (!processed_ratio.IsValid()) {
        GELOGW("[DFX] Cannot enable penalty config due to invalid symbols, model_name=%s",
               model_info.graph_name.c_str());
        return;
      }

      // 设置惩罚配置
      model_info.tiling_schedule_config.trade_off_config.ub_ratio = ge::Symbol(kDefaultUbThreshold);
      model_info.tiling_schedule_config.trade_off_config.core_num_ratio =
          ge::sym::Min(processed_ratio, ge::Symbol(1.0));
      model_info.tiling_schedule_config.trade_off_config.is_enable = true;
      model_info.tiling_schedule_config.is_penalty_config = true;

      GELOGI("[DFX] Applied Reduce split Store penalty, model_name=%s, split_axis=%s, "
             "core_num_ratio=%s, ub_ratio=%f", model_info.graph_name.c_str(), axis->name.c_str(),
             Str(processed_ratio).c_str(), kDefaultUbThreshold);
      return;
    }
  }

  GELOGD("[DFX] No Reduce split axis found, model_name=%s",
         model_info.graph_name.c_str());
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
  GELOGD("Get perf objects success.");

  GE_ASSERT_SUCCESS(GetWorkSpaceSize(model_info.workspace_size_map),
                     "Get workspace size failed.");
  GELOGD("Get workspace size success.");

  GE_ASSERT_SUCCESS(GetSubAxisArgs(model_info.arg_list), "Get args list failed.");
  GELOGD("Get args list success.");

  GetAxisConstraints(model_info.eq_exprs, model_info.leq_exprs);
  GetOutputSize(model_info.output_size);
  GELOGD("Get constraints success.");

  // 如果已经因为 Reduce 分核使能了 trade_off，则不需要再更新
  if (!model_info.enable_group_parallel && !model_info.tiling_schedule_config.is_penalty_config) {
    UpdateNeedUBMCTradeoff(model_info);
  }

  // 新增：检测并应用惩罚配置
  ApplyPenaltyConfigToModelInfo(model_info);

  return ge::SUCCESS;
}

}  // namespace att

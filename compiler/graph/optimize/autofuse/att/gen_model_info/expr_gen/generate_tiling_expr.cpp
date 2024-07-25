/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "generate_tiling_expr.h"
#include "arg_list_manager.h"
#include "buf_occupy_expr.h"
#include "pipe_perf_expr.h"
#include "log.h"

namespace att {
Status GenerateTilingExpr::GetBufConstraint(std::map<HardwareDef, Expr> &hardware_cons) {
  std::unordered_map<HardwareDef, Expr> buffer_occupy;
  BufOccupEvaluatorExprPtr buf_evaluator = MakeShared<BufOccupyExpr>(tuning_space_);
  ATT_CHECK_NOTNULL(buf_evaluator, "Create buff evaluator expr failed.");
  ATT_CHK_STATUS_RET(buf_evaluator->GetTotalBufferOccup(buffer_occupy),
                     "Collect buf constraints failed.");
  for (const auto &buff : buffer_occupy) {
    hardware_cons[buff.first] = buff.second;
  }
  return SUCCESS;
}

Status GenerateTilingExpr::GetPipePerformance(std::map<PipeType, Expr> &pipe_perf_object) {
  PipePerfExpr pipe_perf(tuning_space_);
  ATT_CHK_STATUS_RET(pipe_perf.GetPerfExpr(pipe_perf_object), "Get tiling performance failed.");
  return SUCCESS;
}

Status GenerateTilingExpr::GetDepthConstraint(std::map<std::string, std::vector<Expr>> &depth_cons) {
  std::unordered_map<std::string, std::pair<SizeInfo, int32_t>> node_depth; // node_exe_times_str, loops_times, depth
  std::pair<SizeInfo, int32_t> pair_info;
  for (auto &node_info : tuning_space_->node_infos) {
    if ((node_info.node_type == "Data") || (node_info.node_type == "Workspace") || (node_info.node_type == "Output")) {
      continue;
    }
    // 添加node loop time表达式
    ArgListManager::GetInstance().AddArgExpr(node_info.name, node_info.loops_times);
    Expr node_exe_times = ArgListManager::GetInstance().GetArgExpr(node_info.name);
    ATT_CHECK_NOTNULL(node_exe_times, "Get node[%s] exe time expr failed.", node_info.name.c_str());

    std::string node_exe_times_str = node_exe_times->ToString().c_str();
    if (node_depth.find(node_exe_times_str) == node_depth.end()) {
      pair_info = std::make_pair(node_info.loops_times, node_info.depth);
      node_depth.emplace(node_exe_times_str, pair_info);
    } else {
      node_depth[node_exe_times_str].second = node_depth[node_exe_times_str].second > node_info.depth ?
                                              node_depth[node_exe_times_str].second : node_info.depth;
    }
  }
  Expr left;
  Expr right;
  Expr cur_var;
  for (auto &depth : node_depth) {
    left = UIntImm(BIT_32, 1U);
    right = UIntImm(BIT_32, depth.second.second);
    for (auto &num : depth.second.first.nums) {
      cur_var = StringImm(num);
      left = UpdateExpr(left, cur_var, OP_MUL);
    }
    for (auto &den : depth.second.first.dens) {
      cur_var = StringImm(den);
      right = UpdateExpr(right, cur_var, OP_MUL);
    }
    left = UpdateExpr(right, left, OP_SUB);
    ATT_CHECK_NOTNULL(left, "Get depth expr failed.");
    depth_cons[g_father_to_child_larger].emplace_back(left);
  }
  return SUCCESS;
}

Status GenerateTilingExpr::GetCoreConstraint(std::map<HardwareDef, Expr> &hardware_cons) {
  Expr block_dim_max_expr = UIntImm(BIT_32, 0U);
  // 所有block dim取最大值
  for (auto &core_info : tuning_space_->block_dim) {
    Expr cur_var;
    Expr block_dim_expr = UIntImm(BIT_32, 1U);
    if (core_info.nums.size() == 0U) {
      block_dim_expr = UIntImm(BIT_32, 1U);
    } else {
      for (auto &num : core_info.nums) {
        cur_var = ArgListManager::GetInstance().GetArgExpr(num);
        if (cur_var == nullptr) {
          cur_var = StringImm(num);
          ArgListManager::GetInstance().SetArgExpr(num, cur_var);
        }
        block_dim_expr = UpdateExpr(block_dim_expr, cur_var, OP_MUL);
      }
    }
    for (auto &den : core_info.dens) {
      cur_var = ArgListManager::GetInstance().GetArgExpr(den);
      if (cur_var == nullptr) {
        cur_var = StringImm(den);
        ArgListManager::GetInstance().SetArgExpr(den, cur_var);
      }
      block_dim_expr = UpdateExpr(block_dim_expr, cur_var, OP_DIV);
    }
    block_dim_max_expr = UpdateExpr(block_dim_expr, block_dim_max_expr, OP_MAX);
    ATT_CHECK_NOTNULL(block_dim_max_expr, "Get block dim expr failed.");
  }
  hardware_cons[HardwareDef::CORENUM] = block_dim_max_expr;
  return SUCCESS;
}

Status GenerateTilingExpr::MakeArg(const SubAxisPtr &sub_axis,
                                   std::map<SubAxisPtr, std::set<HardwareDef>> related_scopes,
                                   AttAxisPtr &arg_info) {
  arg_info->name = sub_axis->name;
  arg_info->axis_pos = sub_axis->axis_type;
  arg_info->is_node_innerest_dim = sub_axis->is_node_innerest_dim;
  arg_info->bind_multicore = sub_axis->is_bind_multi_core;
  arg_info->is_last = sub_axis->is_last;
  if (sub_axis->value == -1) {
    Expr expr = ArgListManager::GetInstance().GetArgExpr(sub_axis->name);     // todo size 需要赋值
    auto size = MakeShared<SymVarInfo>(expr);
    ATT_CHECK_NOTNULL(size, "Create sym var info failed.");
    size->align = sub_axis->align;
    if (related_scopes.find(sub_axis) != related_scopes.end()) {
      for (auto &scope: related_scopes[sub_axis]) {
        size->related_scope.emplace_back(scope);
      }
    }
    size->max_value = expr;
    arg_info->size = size;
  } else {
    Expr expr = UIntImm(BIT_32, static_cast<uint32_t>(sub_axis->value));;
    auto size = MakeShared<SymConstInfo>(expr);
    ATT_CHECK_NOTNULL(size, "Create sym const info failed.");
    size->const_value = static_cast<uint32_t>(sub_axis->value);
    arg_info->size = size;
  }

  return SUCCESS;
}

Status GenerateTilingExpr::GetSubAxisArgs(std::vector<AttAxisPtr> &arg_lists) {
  std::map<SubAxisPtr, AttAxisPtr> relation;
  for (const auto &sub_axis : tuning_space_->sub_axes) {
    auto arg_info = MakeShared<AttAxis>();
    ATT_CHECK_NOTNULL(arg_info, "Create att axis failed.");
    ATT_CHK_STATUS_RET(MakeArg(sub_axis, tuning_space_->related_scopes, arg_info),
                       "Make arg info failed.");
    relation[sub_axis] = arg_info;
    if (sub_axis->axis_type != AxisPosition::OUTER) {
      arg_lists.emplace_back(arg_info);
    }
  }
  // 构造轴依赖关系
  for (auto iter : relation) {
    for (auto axis : iter.first->orig_axis) {
      auto att = relation.find(axis);
      if (att != relation.end()) {
        iter.second->orig_axis.emplace_back(att->second);
      }
    }
    for (auto axis : iter.first->parent_axis) {
      // 如果是merged轴不需要设置父轴
      if (iter.first->axis_type == AxisPosition::MERGED) {
        continue;
      }
      auto att = relation.find(axis);
      if (att != relation.end()) {
        iter.second->parent_axis = att->second;
      }
    }
  }

  return SUCCESS;
}

void GenerateTilingExpr::GetAxisConstraints(std::map<std::string, std::vector<Expr>> &eq_exprs,
                                            std::map<std::string, std::vector<Expr>> &leq_exprs) {
  for (const auto &cur_axis : tuning_space_->sub_axes) {
    if ((cur_axis->axis_type != AxisPosition::OUTER) && (cur_axis->parent_size.size() > 0U)) {
      auto father_size = cur_axis->parent_size;
      auto size = cur_axis->GetRepeat();
      if (cur_axis->enable_tail == false) {
        eq_exprs[g_father_to_child_no_tail].emplace_back(Var("(" + father_size + ")/(" + size + ")"));
      } else if (cur_axis->enable_pad == true) {
        // 目前不需要
        continue;
      } else {
        leq_exprs[g_father_to_child_larger].emplace_back(Var("(" + father_size + ")-(" + size + ")"));
      }
    }
  }
}

#ifdef OPEN_SPARSE
void GenerateTilingExpr::GetSparseArgs(std::vector<SparseArg> &sparse_args,
                                       std::vector<std::string> &sparse_args_name) {
  for (const auto &axis : tuning_space_->sub_axes) {
    if (axis->axis_type == AxisPosition::ORIGIN) {
      SparseArg sparse_arg;
      sparse_arg.name = axis->GetRepeat();
      sparse_arg.sparse_group = axis->sparse_group;
      sparse_arg.basic = axis->basic;
      sparse_args_name.emplace_back(sparse_arg.name);
      sparse_args.emplace_back(sparse_arg);
    }
  }
}
#endif

Status GenerateTilingExpr::Generate(ModelInfo &model_info) {
  ATT_CHK_STATUS_RET(ArgListManager::GetInstance().LoadArgList(tuning_space_),
                     "Get tuning args failed.");
  ATTLOGD("Get tuning args success.");

  ATT_CHK_STATUS_RET(GetBufConstraint(model_info.hardware_cons),
                     "Get buf constraints failed.");
  ATTLOGD("Get buf constraints success.");

  ATT_CHK_STATUS_RET(GetCoreConstraint(model_info.hardware_cons),
                     "Get core constraints failed.");
  ATTLOGD("Get core constraints success.");

  ATT_CHK_STATUS_RET(GetDepthConstraint(model_info.leq_exprs),
                     "Get depth constraints failed.");

  ATT_CHK_STATUS_RET(GetPipePerformance(model_info.objects),
                     "Get perf objects failed.");
  ATTLOGD("Get perf objects success.");

#ifdef OPEN_SPARSE
  GetSparseArgs(model_info.sparse_args, model_info.sparse_args_name);
#endif

  ATT_CHK_STATUS_RET(GetSubAxisArgs(model_info.arg_list),
                     "Get args list failed.");
  ATTLOGD("Get args list success.");

  GetAxisConstraints(model_info.eq_exprs, model_info.leq_exprs);
  ATTLOGD("Get constraints success.");

  return SUCCESS;
}

}  // namespace att



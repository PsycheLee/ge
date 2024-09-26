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
Status GenerateTilingExpr::GetBufConstraint(std::map<HardwareDef, Expr> &hardware_cons,
                                            std::map<std::string, Expr> &container_exprs) {
  std::unordered_map<HardwareDef, Expr> buffer_occupy;
  BufOccupEvaluatorExprPtr buf_evaluator = MakeShared<BufOccupyExpr>(tuning_space_);
  ATT_CHECK_NOTNULL(buf_evaluator, "Create buff evaluator expr failed.");
  ATT_CHK_STATUS_RET(buf_evaluator->GetTotalBufferOccup(buffer_occupy, container_exprs),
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
  std::unordered_map<std::string, std::pair<SizeInfo, uint32_t>> node_depth; // node_exe_times_str, loops_times, depth
  std::pair<SizeInfo, uint32_t> pair_info;
  for (auto &node_info : tuning_space_->node_infos) {
    if ((node_info.node_type == kNodeData) || (node_info.node_type == kNodeWorkspace) ||
        (node_info.node_type == kNodeOutput)) {
      continue;
    }
    // 添加node loop time表达式
    ArgListManager::GetInstance().AddArgExpr(node_info.name, node_info.loops_times);
    Expr node_exe_times = ArgListManager::GetInstance().GetArgExpr(node_info.name);
    ATT_CHECK_NOTNULL(node_exe_times, "Get node[%s] exe time expr failed.", node_info.name.c_str());

    std::string node_exe_times_str = node_exe_times->Str().c_str();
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
    left = IntImm(1U);
    right = IntImm(depth.second.second);
    for (auto &num : depth.second.first.nums) {
      cur_var = Var(num);
      left = Mul(left, cur_var);
    }
    for (auto &den : depth.second.first.dens) {
      cur_var = Var(den);
      right = Mul(right, cur_var);
    }
    left = Sub(right, left);
    ATT_CHECK_NOTNULL(left, "Get depth expr failed.");
    depth_cons[g_father_to_child_larger].emplace_back(left);
  }
  return SUCCESS;
}

Status GenerateTilingExpr::GetCoreConstraint(std::map<HardwareDef, Expr> &hardware_cons) {
  Expr block_dim_max_expr = IntImm(0U);
  // 所有block dim取最大值
  for (auto &core_info : tuning_space_->block_dim) {
    Expr cur_var;
    Expr block_dim_expr = IntImm(1U);
    if (core_info.nums.size() == 0U) {
      block_dim_expr = IntImm(1U);
    } else {
      for (auto &num : core_info.nums) {
        cur_var = ArgListManager::GetInstance().GetArgExpr(num);
        if (cur_var == nullptr) {
          cur_var = Var(num);
          ArgListManager::GetInstance().SetArgExpr(num, cur_var);
        }
        block_dim_expr = Mul(block_dim_expr, cur_var);
      }
    }
    for (auto &den : core_info.dens) {
      cur_var = ArgListManager::GetInstance().GetArgExpr(den);
      if (cur_var == nullptr) {
        cur_var = Var(den);
        ArgListManager::GetInstance().SetArgExpr(den, cur_var);
      }
      block_dim_expr = Div(block_dim_expr, cur_var);
    }
    block_dim_max_expr = Max(block_dim_expr, block_dim_max_expr);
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
  arg_info->axis_continuous_map = sub_axis->axis_continuous_map;
  if (sub_axis->value == kVarValue) {
    Expr expr = ArgListManager::GetInstance().GetArgExpr(sub_axis->name);
    auto size = MakeShared<SymVarInfo>(expr);
    ATT_CHECK_NOTNULL(size, "Create sym var info failed.");
    size->align = sub_axis->align;
    size->value_range = sub_axis->repeat.value_range;
    if (related_scopes.find(sub_axis) != related_scopes.end()) {
      for (auto &scope: related_scopes[sub_axis]) {
        size->related_scope.emplace_back(scope);
      }
    }
    arg_info->size = size;
  } else {
    Expr expr = sub_axis->repeat.GetSize();
    auto size = MakeShared<SymConstInfo>(expr);
    ATT_CHECK_NOTNULL(size, "Create sym const info failed.");
    size->const_value = static_cast<uint32_t>(sub_axis->value);
    size->value_range = sub_axis->repeat.value_range;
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
    arg_lists.emplace_back(arg_info);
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
      auto att = relation.find(axis);
      if (att != relation.end()) {
        iter.second->from_axis.emplace_back(att->second);
      }
    }
  }

  return SUCCESS;
}

void GenerateTilingExpr::GetAxisConstraints(std::map<std::string, std::vector<Expr>> &eq_exprs,
                                            std::map<std::string, std::vector<Expr>> &leq_exprs) {
  for (const auto &cur_axis : tuning_space_->sub_axes) {
    if ((cur_axis->axis_type != AxisPosition::OUTER) && (cur_axis->parent_size != nullptr)) {
      auto father_size = cur_axis->parent_size;
      auto size = cur_axis->GetRepeat();
      if (cur_axis->enable_tail == false) {
        eq_exprs[g_father_to_child_no_tail].emplace_back(Div(father_size, size));
      } else if (cur_axis->enable_pad == true) {
        // 目前不需要
        continue;
      } else {
        leq_exprs[g_father_to_child_larger].emplace_back(Sub(size, father_size));
      }
    }
  }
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

#ifdef OPEN_SPARSE
void GenerateTilingExpr::GetSparseArgs(std::vector<SparseArg> &sparse_args,
                                       std::vector<std::string> &sparse_args_name) {
  for (const auto &axis : tuning_space_->sub_axes) {
    if (axis->axis_type == AxisPosition::ORIGIN) {
      SparseArg sparse_arg;
      sparse_arg.name = (axis->GetRepeat() != nullptr) ? axis->GetRepeat()->Str() : "";
      sparse_arg.sparse_group = axis->sparse_group;
      sparse_arg.basic = axis->basic;
      sparse_args_name.emplace_back(sparse_arg.name);
      sparse_args.emplace_back(sparse_arg);
    }
  }
}
#endif

Status GenerateTilingExpr::GetTensorExpr(std::map<std::string, Expr> &tensor_exprs) {
  for (const auto &node : tuning_space_->node_infos) {
    for (const auto &input : node.inputs) {
      Expr tensor_size_expr = ArgListManager::GetInstance().GetArgExpr(input->name);
      if (tensor_size_expr != nullptr) {
        tensor_exprs[input->name] = tensor_size_expr;
      }
    }
    for (const auto &output : node.outputs) {
      Expr tensor_size_expr = ArgListManager::GetInstance().GetArgExpr(output->name);
      if (tensor_size_expr != nullptr) {
        tensor_exprs[output->name] = tensor_size_expr;
      }
    }
  }
  return SUCCESS;
}


Status GenerateTilingExpr::Generate(ModelInfo &model_info) {
  ATT_CHK_STATUS_RET(ArgListManager::GetInstance().LoadArgList(tuning_space_),
                     "Get tuning args failed.");
  ATTLOGD("Get tuning args success.");

  // ATT_CHK_STATUS_RET(GetTensorExpr(model_info.tensor_exprs), "Get tensor expr failed.");

  ATT_CHK_STATUS_RET(GetBufConstraint(model_info.hardware_cons, model_info.container_exprs),
                     "Get buf constraints failed.");
  ATTLOGD("Get buf constraints success.");

  ATT_CHK_STATUS_RET(GetCoreConstraint(model_info.hardware_cons),
                     "Get core constraints failed.");
  ATTLOGD("Get core constraints success.");

  // 队列深度无需约束ATT_CHK_STATUS_RET(GetDepthConstraint(model_info.leq_exprs), "Get depth constraints failed.");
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
  GetOutputSize(model_info.output_size);
  ATTLOGD("Get constraints success.");

  model_info.graph_input_infos = tuning_space_->graph_input_infos;
  return SUCCESS;
}

}  // namespace att



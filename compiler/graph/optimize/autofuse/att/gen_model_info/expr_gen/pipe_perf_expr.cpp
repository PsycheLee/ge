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

#include "pipe_perf_expr.h"
#include <unordered_set>
#include <queue>
#include "arg_list_manager.h"
#include "log.h"

namespace att {
// axis按原始轴分组
std::map<std::vector<SubAxis *>, std::vector<const SubAxis *>> GetAxisGroup(const std::vector<SubAxis *> &axis_list) {
  std::map<std::vector<SubAxis *>, std::vector<const SubAxis *>> axis_group;
  for (const auto &axis : axis_list) {
    axis_group[axis->orig_axis].emplace_back(axis);
  }
  return axis_group;
}

// 不断向上合并子轴，直到没有公共父轴， 例如(s1tt, s1tT, s1T)->(s1), (s1tt, s1tT)->(s1t)
void MergeSubAxis(const SubAxis *root,
                  const std::map<const SubAxis *, std::vector<std::set<const SubAxis *>>> &parent_to_childs,
                  const std::set<const SubAxis *> &nodes, std::vector<const SubAxis *> &visited_orders) {
  if (nodes.find(root) != nodes.end()) {
    visited_orders.emplace_back(root);
    return;
  }
  if (parent_to_childs.find(root) == parent_to_childs.end()) {
    return;
  }
  for (const auto &child_group : parent_to_childs.at(root)) {
    std::vector<const SubAxis *> child_nodes;
    for (const auto &child : child_group) {
      MergeSubAxis(child, parent_to_childs, nodes, child_nodes);
    }
    if (child_nodes.empty()) {
      continue;
    }
    std::set<const SubAxis *> child_nodes_set(child_nodes.begin(), child_nodes.end());
    if (child_nodes_set == child_group) {
      visited_orders.emplace_back(root);
    } else {
      visited_orders.insert(visited_orders.end(), child_nodes.begin(), child_nodes.end());
    }
    return;
  } 
}

// 节点上的轴不是完整的，需要从图上补齐这一部分信息，例如s1->(s1T, s1t), 然后(b, n, g, s1T)->bngs1T
// 节点上没有s1T这根轴
void ModifyAxisTrees(const TuningSpacePtr &tuning_space,
                     std::map<const SubAxis *, std::vector<std::set<const SubAxis *>>> &parent_to_child_groups) {
  std::map<const SubAxis *, std::set<const SubAxis *>> graph_axis_relations;
  auto InsertAxisToChildGroups = [](const SubAxis *axis, std::vector<std::set<const SubAxis *>> &child_groups) {
    for (auto &child_group : child_groups) {
      for (auto &child_axis : child_group) {
        auto axis_size = axis->repeat;
        auto child_axis_size = child_axis->repeat;
        if (IsValid(axis_size) && (axis_size.ContainVar(child_axis_size))) {
          child_group.insert(axis);
          return;
        }
      }
    }
  };
  for (auto &sub_axis : tuning_space->sub_axes) {
    if (sub_axis->parent_axis.size() > 1U) {
      // 合轴场景,等同于原始轴处理，原始轴非空，parent轴为空
      continue;
    }
    for (auto &parent : sub_axis->parent_axis) {
      graph_axis_relations[parent].insert(sub_axis.get());
    }
  }
  for (const auto &graph_axis_group : graph_axis_relations) {
    if (parent_to_child_groups.find(graph_axis_group.first) == parent_to_child_groups.end()) {
      continue;
    }
    std::set<const SubAxis *> child_axes;
    for (auto &child_group : parent_to_child_groups[graph_axis_group.first]) {
      child_axes.insert(child_group.begin(), child_group.end());
    }
    for (const auto &axis : graph_axis_group.second) {
      if (child_axes.count(axis) == 0U) {
        InsertAxisToChildGroups(axis, parent_to_child_groups[graph_axis_group.first]);
      }
    }
  }
}

// 重建图上轴的父子关系，例如s1t.from = s1, s1T.from = s1t, s1t1.from = s1, s1T1.from = s1
// 此时s1->{{s1T, s1t}, {s1T1, s1t1}}
void PipePerfExpr::GetAxisTrees() {
  std::map<std::string, std::map<const SubAxis *, std::set<const SubAxis *>>> node_parent_to_childs;
  for (const auto& node : tuning_space_->node_infos) {
    std::map<const SubAxis *, std::set<const SubAxis *>> parent_to_childs;
    std::set<const SubAxis *> node_axis(node.loop_axes.begin(), node.loop_axes.end());
    node_axis.insert(node.in_loop_axes.begin(), node.in_loop_axes.end());
    for (auto &sub_axis : node_axis) {
      if (sub_axis->parent_axis.size() > 1U) {
        // 合轴场景,等同于原始轴处理，原始轴非空，parent轴为空
        continue;
      }
      for (auto &parent : sub_axis->parent_axis) {
        parent_to_childs[parent].insert(sub_axis);
      }
    }
    node_parent_to_childs.emplace(node.name, parent_to_childs);
  }
  std::map<const SubAxis *, std::vector<std::set<const SubAxis *>>> parent_to_child_groups;
  for (auto &parent_to_childs : node_parent_to_childs) {
    auto parent_to_child_group_map = parent_to_childs.second;
    for (auto &parent_to_child_group : parent_to_child_group_map) {
      bool find_same_group{false};
      for (auto &child_group : parent_to_child_groups[parent_to_child_group.first]) {
        if (child_group == parent_to_child_group.second) {
          find_same_group = true;
          break;
        }
      }
      if (!find_same_group) {
        parent_to_child_groups[parent_to_child_group.first].emplace_back(parent_to_child_group.second);
      }
    }
  }
  ModifyAxisTrees(tuning_space_, parent_to_child_groups);
  for (auto &parent_childs : parent_to_child_groups) {
    axis_relations_tree_[parent_childs.first->orig_axis].insert(parent_childs);
  }
}

const SubAxis *GetAxisTreeRoot(const ParentChildsMap &parent_childs) {
  std::set<const SubAxis *> child_axis;
  for (const auto &child_groups : parent_childs) {
    for (const auto &childs : child_groups.second) {
      child_axis.insert(childs.begin(), childs.end());
    }
  }
  for (const auto &parent : parent_childs) {
    if (child_axis.find(parent.first) == child_axis.end()) {
      return parent.first;
    }
  }
  return nullptr;
}

std::map<std::vector<SubAxis *>, std::vector<const SubAxis *>> MergeTensorSubAxis(const OrigAxisTree &axis_trees,
                                                                                  const TensorPtr &tensor) {
  auto tensor_axis_groups = GetAxisGroup(tensor->dim_info);
  for (auto &axis_group : tensor_axis_groups) {
    if (axis_trees.find(axis_group.first) != axis_trees.end()) {
      std::vector<const SubAxis *> new_axis_group;
      std::set<const SubAxis *> old_axis_set(axis_group.second.begin(), axis_group.second.end());
      auto root = GetAxisTreeRoot(axis_trees.at(axis_group.first));
      if (root == nullptr) {
        root = axis_group.first.front();
        ATTLOGD("Find root axis failed, use orig axis[%s].", root->name.c_str());
      }
      MergeSubAxis(root, axis_trees.at(axis_group.first), old_axis_set, new_axis_group);
      if (!new_axis_group.empty()) {
        axis_group.second = new_axis_group;
      }
    }
  }
  return tensor_axis_groups;
}

// 用于判断emit_axis是否在cond_parents中，或者emit_axis的父轴是否在cond_parents中
const SubAxis *FindCoParent(const SubAxis *emit_axis, const std::set<const SubAxis *> &cond_parents) {
  std::set<const SubAxis *> visited_axis;
  std::queue<const SubAxis *> que;
  que.push(emit_axis);
  while (!que.empty()) {
    auto axis = que.front();
    que.pop();
    visited_axis.insert(axis);
    if (cond_parents.count(axis) != 0U) {
      return axis;
    }
    for (const auto &emit_axis_parent : axis->parent_axis) {
      if (visited_axis.find(emit_axis_parent) != visited_axis.end()) {
        continue;
      }
      que.push(emit_axis_parent);
    }
  }
  return nullptr;
}

// 同一个原始轴切分出来的指令发射轴范围必须要是tensor axis内，否则报错
// 这里tensor Axis是还原切分前状态的，比如s1->(s1T, s1t), tensor axis = {s1T, s1t} -还原-> tensor axis = {s1}
Status GetCoSubAxis(const std::vector<const SubAxis *> &sched_axis, const std::vector<const SubAxis *> &tensor_axis,
                    std::vector<const SubAxis *> &co_sub_axis) {
  std::set<const SubAxis *> tensor_axis_set(tensor_axis.begin(), tensor_axis.end());
  for (const auto &emit_axis : sched_axis) {
    auto co_axis = FindCoParent(emit_axis, tensor_axis_set);
    ATT_CHECK_NOTNULL(co_axis, "Emit loop axis[%s] is not in tensor axis.", emit_axis->name.c_str());
    co_sub_axis.emplace_back(emit_axis);
  }
  return SUCCESS;
}

Status GetCoSubAxis(const OrigAxisTree &axis_trees, const std::vector<SubAxis *> &in_loop_axis,
                    const TensorPtr &tensor, std::vector<std::vector<const SubAxis *>> &co_sub_axis_groups) {
  auto in_loop_axis_group = GetAxisGroup(in_loop_axis);
  auto tenosr_axis_group = MergeTensorSubAxis(axis_trees, tensor);
  for (auto &in_loop_axis_pair : in_loop_axis_group) {
    if (tenosr_axis_group.find(in_loop_axis_pair.first) == tenosr_axis_group.end()) {
      continue;
    }
    std::vector<const SubAxis *> co_sub_axis;
    auto ret = GetCoSubAxis(in_loop_axis_pair.second, tenosr_axis_group[in_loop_axis_pair.first], co_sub_axis);
    ATT_CHK_STATUS_RET(ret, "Get co sub axis failed. tensor[%s]", tensor->ToString().c_str());
    co_sub_axis_groups.emplace_back(co_sub_axis);
  }
  return SUCCESS;
}

void GetContinusAxis(const std::map<SubAxis *, Expr> &axis_stride,
                     SubAxis *&innerest_continus_axis,
                     SubAxis *&outer_continus_axis) {
  for (const auto &axis_stride_info : axis_stride) {
    if (axis_stride_info.second == 1) {
      innerest_continus_axis = axis_stride_info.first;
      break;
    }
  }
  if (innerest_continus_axis != nullptr) {
    Expr continues_range = innerest_continus_axis->repeat;
    for (const auto &axis_stride_info : axis_stride) {
      if (axis_stride_info.second == continues_range) {
        outer_continus_axis = axis_stride_info.first;
        break;
      }
    }
  }
}

// 对轴进行排序
// 需要注意两个场景：valid_axis = {s1t}, tensor_axis = {s1tT, s1tt}, 此时valid_axis对应的stride应该为s1tt的stride
// 另一个场景是： valid_axis = {s1tt}, tensor_axis = {s1t}, 此时s1tt对应的stride为s1t的stride
void GetAxisOrders(const std::vector<std::vector<const SubAxis *>> &valid_axis,
                   const TensorPtr &tensor,
                   std::vector<std::vector<const SubAxis *>> &axis_orders) {
  // 找原始轴stride == 1 和 stride == 0
  std::map<std::vector<SubAxis *>, Expr> tensor_axis_stride;
  for (size_t i = 0U; i < tensor->dim_info.size(); ++i) {
    auto orig_axis = tensor->dim_info[i]->orig_axis;
    if ((tensor_axis_stride.find(orig_axis) != tensor_axis_stride.end()) &&
        ((tensor_axis_stride.at(orig_axis) == 0) ||
        (tensor_axis_stride.at(orig_axis) == 1))) {
      continue;
    }
    tensor_axis_stride[orig_axis] = tensor->stride[i];
  }
  std::vector<std::vector<const SubAxis *>> special_axis_group;
  for (const auto &axis_group : valid_axis) {
    if (!axis_group.empty()) {
      auto innerest_axis = axis_group.back();
      auto orig_axis = innerest_axis->orig_axis;
      // stride 为 0的轴暂时不用处理
      if ((tensor_axis_stride.find(orig_axis) != tensor_axis_stride.end())) {
        if (tensor_axis_stride.at(orig_axis) == 0) {
          continue;
        }
        if (tensor_axis_stride.at(orig_axis) == 1) {
          special_axis_group.emplace_back(axis_group);
          continue;
        }
        axis_orders.emplace_back(axis_group);
      } else {
        axis_orders.emplace_back(axis_group);
      }
    }
  }
  axis_orders.insert(axis_orders.end(), special_axis_group.begin(), special_axis_group.end());
}

Status GetTensorShapeInfo(const OrigAxisTree &axis_trees, const std::vector<SubAxis *> &sched_axis,
                          const TensorPtr &tensor, TensorShapeInfo &tensor_shape_info) {
  std::vector<std::vector<const SubAxis *>> co_sub_axis_groups;
  ATT_CHK_STATUS_RET(GetCoSubAxis(axis_trees, sched_axis, tensor, co_sub_axis_groups),
                     "Get sched and tensor co_range failed.");
  std::vector<std::vector<const SubAxis *>> reordered_axis_groups;
  GetAxisOrders(co_sub_axis_groups, tensor, reordered_axis_groups);
  for (auto &axis_group : reordered_axis_groups) {
    Expr axis_extent = ge::sym::kSymbolOne;
    for (auto &axis : axis_group) {
      axis_extent = ge::sym::Mul(axis_extent, axis->repeat);
    }
    tensor_shape_info.dims.emplace_back(axis_extent);
  }
  if (tensor_shape_info.dims.empty()) {
    tensor_shape_info.dims.emplace_back(ge::sym::kSymbolOne);
  }
  tensor_shape_info.data_type = tensor->data_type;
  tensor_shape_info.loc = tensor->loc;
  tensor_shape_info.data_type_size = tensor->data_type_size;
  return SUCCESS;
}

Status PipePerfExpr::GetTensorShapes(const NodeInfo &node, std::vector<TensorShapeInfo> &input_dims,
                                     std::vector<TensorShapeInfo> &output_dims) {
  for (const auto &tensor : node.inputs) {
    TensorShapeInfo tensor_shape_info;
    ATT_CHK_STATUS_RET(GetTensorShapeInfo(axis_relations_tree_, node.in_loop_axes, tensor, tensor_shape_info),
                       "Get node [%s] in tensor shape[%s] failed.", node.name.c_str(), tensor->name.c_str());
    input_dims.emplace_back(tensor_shape_info);
  }
  for (const auto &tensor : node.outputs) {
    TensorShapeInfo tensor_shape_info;
    ATT_CHK_STATUS_RET(GetTensorShapeInfo(axis_relations_tree_, node.in_loop_axes, tensor, tensor_shape_info),
                       "Get node [%s] out tensor shape[%s] failed.", node.name.c_str(), tensor->name.c_str());
    output_dims.emplace_back(tensor_shape_info);
  }
  return SUCCESS;
}

Status PipePerfExpr::GetNodePerf(const NodeInfo &node, std::map<PipeType, Expr> &node_perf) {
  const auto &node_type = node.node_type;
  const auto &node_unit = node.node_unit;
  std::vector<TensorShapeInfo> inputs;
  std::vector<TensorShapeInfo> outputs;
  std::map<HardwareDef, Expr> left_space;
  ATT_CHK_STATUS_RET(GetTensorShapes(node, inputs, outputs), "Get tensor shape failed!");
  auto perf_func = EvalCosts::Instance().GetFunc(node_type);
  if (perf_func == nullptr) {
    perf_func = EvalCosts::Instance().GetFunc(node_unit);
  }
  ATT_CHECK_NOTNULL(perf_func, "Get node type [%s] perf func failed, node unit[%s].", node_type.c_str(), node_unit.c_str());
  node_perf = perf_func(node_type, inputs, outputs, left_space);
  return SUCCESS;
}

Status PipePerfExpr::GetNodePerfWithL2(const NodeInfo &node, std::map<PipeType, Expr> &node_perf,
                                       std::map<uint32_t, HardwareDef> &buffer_map) {
  const auto &node_type = node.node_type;
  std::vector<TensorShapeInfo> inputs;
  std::vector<TensorShapeInfo> outputs;
  ATT_CHK_STATUS_RET(GetTensorShapes(node, inputs, outputs), "Get tensor shape failed!");
  for (size_t i = 0U; i < inputs.size(); i++) {
    if (buffer_map.find(i) != buffer_map.end()) {
      HardwareDef loc = buffer_map[i];
      inputs[i].loc = loc;
    }
  }
  for (size_t i = 0U; i < outputs.size(); i++) {
    outputs[i].loc = HardwareDef::L2;
  }
  auto perf_func = EvalCosts::Instance().GetFunc(node_type);
  ATT_CHECK_NOTNULL(perf_func, "Get node type [%s] perf func failed.", node_type.c_str());
  std::map<HardwareDef, Expr> left_space;
  node_perf = perf_func(node_type, inputs, outputs, left_space);
  return SUCCESS;
}

// 如果node类型是data且输入tensor是gm，此时如果tensor有stride==0情况就认为数据来源是L2, broadcast场景
bool PipePerfExpr::CheckInputL2ApiNodes(const NodeInfo &node, std::vector<TensorPtr> &l2_inputs,
                                        std::map<uint32_t, uint32_t> &tensor_ids) {
#if OPEN_L2_PERF
  uint32_t idx = 0U;

  ATTLOGD("Check node[%s] input is l2.", node.name.c_str());
  for (size_t i = 0U; i < node.inputs.size(); i++) {
    auto input_tensor = node.inputs[i];
    ATTLOGD("Input tensor is [%s].", input_tensor->name.c_str());
    if (input_tensor->loc == HardwareDef::GM) {
      auto node_type = input_tensor->node_type;
      ATTLOGD("Owner node type is [%s].", node_type.c_str());
      if (node_type != kNodeData) {
        continue;
      }
      for (auto &stride_info : input_tensor->ori_stride) {
        if (stride_info == 0) {
          tensor_ids[idx++] = i;
          l2_inputs.emplace_back(input_tensor);
          break;
        }
      }
    }
  }
  if (l2_inputs.size() == 0U) {
    return false;
  }
  return true;
#else
  (void)node;
  (void)l2_inputs;
  (void)tensor_ids;
  return false;
#endif
}

Status PipePerfExpr::GetNodeExeTime(const NodeInfo &node, Expr &exe_time) {
  exe_time = CreateExpr(1U);
  for (auto &loop_axis : node.loop_axes) {
    exe_time = ge::sym::Mul(exe_time, loop_axis->repeat);
  }
  if (!IsValid(exe_time)) {
    ATTLOGE(FAILED, "Get node exe times expr failed.");
  }
  ArgListManager::GetInstance().SetArgExpr(node.name, exe_time);
  return SUCCESS;
}

#if OPEN_L2_PERF
Status PipePerfExpr::GetTensorRange(std::vector<std::unordered_map<uint32_t, TensorRange>> &input_tensor_range,
                                    const NodeInfo &node, std::vector<TensorPtr> &l2_inputs) {
  for (auto input_tensor : l2_inputs) {
    std::unordered_map<uint32_t, TensorRange> gm_l2_map;
    TensorRange ori_tensor_range;
    TensorRange tensor_range;
    Coordinates ori_coordinate;
    Coordinates coordinate;
    for(uint32_t i = 0U; i < input_tensor->ori_stride.size(); i++) {
      DimRange ori_dim_range;
      DimRange dim_range;
      if (!input_tensor->ori_stride[i] == 0) {
        auto dim_info = input_tensor->ori_dim_info[i];
        auto repeat_info = input_tensor->ori_repeat[i];
        dim_range.lower_bound = CreateExpr(0U);
        ATT_CHECK_NOTNULL(dim_range.lower_bound, "Create expr failed.");
        dim_range.upper_bound = repeat_info;
        ATT_CHECK_NOTNULL(dim_range.upper_bound, "Create expr failed.");
        coordinate.emplace_back(dim_range);
        ori_coordinate.emplace_back(dim_range);
        continue;
      }
      dim_range.lower_bound = CreateExpr(0U);
      dim_range.upper_bound = CreateExpr(1U);
      ATT_CHECK_NOTNULL(dim_range.lower_bound, "Create expr failed.");
      ATT_CHECK_NOTNULL(dim_range.upper_bound, "Create expr failed.");
      auto dim_info = input_tensor->ori_dim_info[i];
      auto repeat_info = input_tensor->ori_repeat[i];
      auto axis_name = dim_info->name;
      // 如果stride==0计算性能是需要考虑dim repeat范围
      for (auto &output_tensor : node.outputs) {
        for (uint32_t j = 0U; j < output_tensor->ori_stride.size(); j++) {
          if (output_tensor->ori_dim_info[j]->name == axis_name) {
            ori_dim_range.lower_bound = CreateExpr(0U);
            ATT_CHECK_NOTNULL(ori_dim_range.lower_bound, "Create expr failed.");
            ori_dim_range.upper_bound = output_tensor->ori_repeat[j];
            ATT_CHECK_NOTNULL(ori_dim_range.upper_bound, "Create expr failed.");
            break;
          }
        }
      }
      coordinate.emplace_back(dim_range);
      ori_coordinate.emplace_back(ori_dim_range);
    }
    tensor_range.emplace_back(coordinate);
    ori_tensor_range.emplace_back(ori_coordinate);
    auto diff_tensor_range = SetOperation::Diff(ori_tensor_range, tensor_range);
    TensorRangePrint(ori_tensor_range, "Total Tensor");
    TensorRangePrint(tensor_range, "Gm Tensor");
    TensorRangePrint(diff_tensor_range, "L2 Tensor");
    gm_l2_map[0] = tensor_range;
    gm_l2_map[1] = diff_tensor_range;
    input_tensor_range.emplace_back(gm_l2_map);
  }
  return SUCCESS;
}

Status PipePerfExpr::GetL2PerfExpr(std::map<PipeType, Expr> &pipe_costs, const NodeInfo &node,
                                   std::vector<TensorPtr> &l2_inputs, std::map<uint32_t, uint32_t> &tensor_ids) {
  std::vector<std::unordered_map<uint32_t, TensorRange>> input_tensor_range;
  ATT_CHK_STATUS_RET(GetTensorRange(input_tensor_range, node, l2_inputs),
                     "Get node [%s] tensor range failed.", node.name.c_str());
  std::vector<std::vector<uint32_t>> seq;
  for (auto &map : input_tensor_range) {
    std::vector<uint32_t> num;
    for (auto &iter : map) {
      num.push_back(iter.first);
    }
    seq.push_back(num);
  }
  std::vector<std::vector<uint32_t>> product_res;
  std::vector<uint32_t> product_tmp;
  SetOperation::ProductImplement(seq, product_res, 0U, product_tmp);

  for (size_t k = 0U; k < product_res.size(); k++) {
    std::vector<uint32_t> comb = product_res[k];
    TensorRange intersection_range;
    std::map<uint32_t, HardwareDef> buffer_map;
    for (uint32_t idx = 0U; idx < comb.size(); idx++) {
      uint32_t seq_idx = comb[idx];
      if (seq_idx == 0U) {
        buffer_map[tensor_ids[idx]] = HardwareDef::GM;
      } else {
        buffer_map[tensor_ids[idx]] = HardwareDef::L2;
      }
      auto tensor_range = input_tensor_range[idx][seq_idx];
      if (idx == 0U) {
        intersection_range = tensor_range;
      } else {
        intersection_range = SetOperation::Intersection(intersection_range, tensor_range);
      }
    }

    Expr node_exe_times = SetOperation::SetComputation(intersection_range);
    TensorRangePrint(intersection_range, "Intersection range");
    ATT_CHECK_NOTNULL(node_exe_times, "Create node exe times expr failed.");
    ATTLOGD("Get node [%s] exe times [%s]", node.name.c_str(), node_exe_times.Str().get());
    std::map<PipeType, Expr> node_perf;
    ATT_CHK_STATUS_RET(GetNodePerfWithL2(node, node_perf, buffer_map),
                       "Get node [%s] perf failed.", node.name.c_str());
    for (auto &pipe_cost : node_perf) {
      ATT_CHECK_NOTNULL(pipe_cost.second, "Get node perf expr failed.");
      ATTLOGD("Get node [%s] perf times [%s]", node.name.c_str(), pipe_cost.second.Str().get());
      auto node_total_perf = ge::expression::Mul(node_exe_times, pipe_cost.second);
      ATT_CHECK_NOTNULL(node_total_perf, "Create node total perf expr failed.");
      auto iter = pipe_costs.find(pipe_cost.first);
      if (iter == pipe_costs.end()) {
        pipe_costs[pipe_cost.first] = node_total_perf;
      } else {
        pipe_costs[pipe_cost.first] = ge::expression::Add(pipe_costs[pipe_cost.first], node_total_perf);
      }
    }
  }
  return SUCCESS;
}
#endif

void PipePerfExpr::TensorRangePrint(TensorRange &tensor_range, const string &name) {
  std::stringstream ss;
  ss << name << std::endl;
  for (auto range : tensor_range) {
    ss << "[";
    for (auto dim : range) {
      ss << "[" << dim.lower_bound << ", " << dim.upper_bound << "]" << ",";
    }
    ss << "]";
  }
  ATTLOGD("%s", ss.str().c_str());
}

Status PipePerfExpr::GetPerfExpr(std::map<PipeType, Expr> &pipe_costs) {
  GetAxisTrees();
  std::unordered_set<std::string> skip_node_types = {kNodeData, kNodeWorkspace, kNodeWorkspaceWithInput, kNodeOutput,
                                                     kNodeTbufData, kScalar};
  for (const auto &node : tuning_space_->node_infos) {
    // 跳过不算pipe性能的node
    if (skip_node_types.count(node.node_type) != 0U) {
      continue;
    }
    std::vector<TensorPtr> l2_inputs; // 涉及L2的tensor
    std::map<uint32_t, uint32_t> tensor_ids; // stride==0的index
    bool is_input_from_l2 = CheckInputL2ApiNodes(node, l2_inputs, tensor_ids);
    if (is_input_from_l2) {
#if OPEN_L2_PERF
      ATT_CHK_STATUS_RET(GetL2PerfExpr(pipe_costs, node, l2_inputs, tensor_ids),
                         "Get node [%s] l2 perf failed.", node.name.c_str());
#else
      return SUCCESS;
#endif
    } else {
      Expr node_exe_times;
      ATT_CHK_STATUS_RET(GetNodeExeTime(node, node_exe_times),
                         "Get node [%s] exec times failed.", node.name.c_str());
      ATTLOGD("Get node [%s] exe times [%s]", node.name.c_str(), node_exe_times.Str().get());
      std::map<PipeType, Expr> node_perf;
      ATT_CHK_STATUS_RET(GetNodePerf(node, node_perf),
                         "Get node [%s] perf failed.", node.name.c_str());
      for (auto &pipe_cost : node_perf) {
        ATTLOGD("Get node [%s] perf times [%s]", node.name.c_str(), pipe_cost.second.Str().get());
        auto node_total_perf = ge::sym::Mul(node_exe_times, pipe_cost.second);
        auto iter = pipe_costs.find(pipe_cost.first);
        if (iter == pipe_costs.end()) {
          pipe_costs[pipe_cost.first] = node_total_perf;
        } else {
          pipe_costs[pipe_cost.first] = ge::sym::Add(pipe_costs[pipe_cost.first], node_total_perf);
        }
      }
    }
  }
  return SUCCESS;
}

}  // namespace att



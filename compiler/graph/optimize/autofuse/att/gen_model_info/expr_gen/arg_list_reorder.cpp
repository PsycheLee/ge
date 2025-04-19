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

#include "arg_list_reorder.h"
namespace att {
const std::vector<std::string> node_white_list = {"Data", "Output", "Constant", "Workspace", "TbufData"};
Status ArgListReorder::InitArgListGraph(vector<AttAxisPtr> &arg_list) {
  for (size_t i=0; i < arg_list.size(); i++) {
    auto arg = arg_list[i];
    for (const auto &from_axis : arg->from_axis) {
      if (axis_name_2_id_map_.find(from_axis->name) == axis_name_2_id_map_.end()) {
        GELOGE(FAILED, "from axis cannot be found in arg[%s]", arg->name);
        return FAILED;
      }
      size_t from_axis_id = axis_name_2_id_map_[from_axis->name];
      if (!graph_->addEdge(from_axis_id + 1, i + 1)) {
        GELOGE(FAILED, "add edge from axis[%s] to arg[%s] failed", from_axis->name.c_str(), arg->name.c_str());
        return FAILED;
      }
      GELOGI("add edge from axis[%s] to arg[%s] successfully", from_axis->name.c_str(), arg->name.c_str());
    }
  }
  return SUCCESS;
}

bool ArgListReorder::CheckReduce(SubAxis *dim, Expr &repeat, Expr &stride, std::vector<TensorPtr> output_tensors) {
  for (const auto &tensor : output_tensors) {
    for (size_t i = 0; i < tensor->dim_info.size(); i++) {
      auto dim_info = tensor->dim_info[i];
      auto output_repeat = tensor->repeat[i];
      auto output_stride = tensor->stride[i];
      if (dim_info->name == dim->name) {
        if ((repeat != ge::sym::kSymbolOne && output_repeat == ge::sym::kSymbolOne) || 
          (stride != ge::sym::kSymbolZero && output_stride == ge::sym::kSymbolZero)) {
          return true;
        }
      }
    }
  }
  return false;
}

bool ArgListReorder::CheckBroadcast(SubAxis *dim, Expr &repeat, Expr &stride, std::vector<TensorPtr> output_tensors) {
    for (const auto &tensor : output_tensors) {
      for (size_t i = 0; i < tensor->dim_info.size(); i++) {
        auto dim_info = tensor->dim_info[i];
        auto output_repeat = tensor->repeat[i];
        auto output_stride = tensor->stride[i];
        if (dim_info->name == dim->name) {
          if ((output_repeat != ge::sym::kSymbolOne && repeat == ge::sym::kSymbolOne) || 
            (output_stride != ge::sym::kSymbolZero && stride == ge::sym::kSymbolZero)) {
            return true;
          }
        }
      }
    }
    return false;
  }

void ArgListReorder::FindReduceArgs(vector<AttAxisPtr> &arg_list) {
  for (const auto &node : tuning_space_->node_infos) {
    if (std::find(node_white_list.begin(), node_white_list.end(), node.node_type) != node_white_list.end()) {
      continue;
    }
    const auto &input_tensors = node.inputs;
    const auto &output_tensors = node.outputs;
    for (const auto &tensor : input_tensors) {
      for (size_t i = 0; i < tensor->dim_info.size(); i++) {
        auto dim = tensor->dim_info[i];
        auto repeat = tensor->repeat[i];
        auto stride = tensor->stride[i];
        if (CheckReduce(dim, repeat, stride, output_tensors)) {
          GELOGI("find reduce axis %s from node %s", dim->name.c_str(), node.name.c_str());
          reduce_map_.insert({dim->name, true});
        }
        if (CheckBroadcast(dim, repeat, stride, output_tensors)) {
          GELOGI("find broadcast axis %s from node %s", dim->name.c_str(), node.name.c_str());
          broadcast_map_.insert({dim->name, true});
        }
        if (dim->is_node_innerest_dim) {
          GELOGI("find innermost dim axis %s from node %s", dim->name.c_str(), node.name.c_str());
          innermost_dim_map_.insert({dim->name, true});
        }
      }
    }
  }
}

// 构建ArgList的连边图
Status ArgListReorder::BuildArgListGraph(vector<AttAxisPtr> &arg_list) {
  GELOGI("enter build arg list graph");
  GE_ASSERT_SUCCESS(InitArgListGraph(arg_list), "init arg list graph failed");
  FindReduceArgs(arg_list);

  std::vector<std::string> reduce_arg_names;
  std::vector<std::string> non_reduce_arg_names;

  std::vector<std::string> innermost_dim_arg_names;
  std::vector<std::string> non_innermost_dim_arg_names;

  std::vector<std::string> broadcast_arg_names;
  std::vector<std::string> non_broadcast_arg_names;
  for (const auto &arg : arg_list) {
    if (reduce_map_.find(arg->name) != reduce_map_.end()) {
      reduce_arg_names.push_back(arg->name);
    } else {
      non_reduce_arg_names.push_back(arg->name);
    }
    if (broadcast_map_.find(arg->name) != broadcast_map_.end()) {
      broadcast_arg_names.push_back(arg->name);
    } else {
      non_broadcast_arg_names.push_back(arg->name);
    }
    if (innermost_dim_map_.find(arg->name)!= innermost_dim_map_.end()) {
      innermost_dim_arg_names.push_back(arg->name);
    } else {
      non_innermost_dim_arg_names.push_back(arg->name);
    }
  }
  for (auto &reduce_arg : reduce_arg_names) {
    auto reduce_arg_id = axis_name_2_id_map_[reduce_arg];
    for (auto &non_reduce_arg : non_reduce_arg_names) {
      auto non_reduce_arg_id = axis_name_2_id_map_[non_reduce_arg];
      if (!graph_->addEdge(reduce_arg_id + 1, non_reduce_arg_id + 1)) {
        GELOGE(FAILED, "add edge from reduce arg[%s] to non reduce arg[%s] failed", reduce_arg.c_str(), non_reduce_arg.c_str());
        return FAILED;
      }
      GELOGI("add edge from reduce arg[%s] to non reduce arg[%s] successfully", reduce_arg.c_str(), non_reduce_arg.c_str());
    }
  }
  for (auto &broadcast_arg : broadcast_arg_names) {
    auto broadcast_arg_id = axis_name_2_id_map_[broadcast_arg];
    for (auto &non_broadcast_arg : non_broadcast_arg_names) {
      auto non_broadcast_arg_id = axis_name_2_id_map_[non_broadcast_arg];
      if (!graph_->addEdge(broadcast_arg_id + 1, non_broadcast_arg_id + 1)) {
        GELOGE(FAILED, "add edge from broadcast arg[%s] to non broadcast arg[%s] failed", broadcast_arg.c_str(), non_broadcast_arg.c_str());
        return FAILED;
      }
      GELOGI("add edge from broadcast arg[%s] to non broadcast arg[%s] successfully", broadcast_arg.c_str(), non_broadcast_arg.c_str());
    }
  }
  for (auto &innermost_dim_arg : innermost_dim_arg_names) {
    auto innermost_dim_arg_id = axis_name_2_id_map_[innermost_dim_arg];
    for (auto &non_innermost_dim_arg : non_innermost_dim_arg_names) {
      auto non_innermost_dim_arg_id = axis_name_2_id_map_[non_innermost_dim_arg];
      if (!graph_->addEdge(innermost_dim_arg_id + 1, non_innermost_dim_arg_id + 1)) {
        GELOGE(FAILED, "add edge from innermost dim arg[%s] to non innermost dim arg[%s] failed", innermost_dim_arg.c_str(), non_innermost_dim_arg.c_str());
        return FAILED;
      }
      GELOGI("add edge from innermost dim arg[%s] to non innermost dim arg[%s] successfully", innermost_dim_arg.c_str(), non_innermost_dim_arg.c_str());
    }
  }
  return SUCCESS;
}
//入口函数
Status ArgListReorder::SortArgList(vector<AttAxisPtr> &arg_list) {
  GELOGI("Before reorder ArgList:");
  if (arg_list.empty()) {
    GELOGE(FAILED, "arg list is empty");
    return FAILED;
  }
  graph_ = std::make_shared<ArgPriorityGraph>(arg_list.size());
  for (size_t i=0; i < arg_list.size(); i++) {
    auto &arg = arg_list[i];
    axis_name_2_id_map_[arg->name] = i;
    GELOGI("arg[%s], id is [%d]", arg->name.c_str(), i);
  }
  GE_ASSERT_SUCCESS(BuildArgListGraph(arg_list), "build arg list graph failed");
  auto topo_order = graph_->topologicalSort();
  std::vector<AttAxisPtr> new_arg_list;
  for (auto &arg_id : topo_order) {
    if ((arg_id >= 1) && (arg_id <= arg_list.size())) {
      new_arg_list.emplace_back(arg_list[arg_id - 1]);
    }
  }
  if (new_arg_list.size() != arg_list.size()) {
    GELOGE(FAILED, "arg list size is not equal after reorder");
    return FAILED;
  }
  arg_list = new_arg_list;
  GELOGI("After reorder ArgList:, Arglist size is [%zu]", new_arg_list.size());
  for (size_t i=0; i < arg_list.size(); i++) {
    auto &arg = arg_list[i];
    GELOGI("arg[%s], id is [%d]", arg->name.c_str(), i);
  }
  return SUCCESS;
}
} // namespace att

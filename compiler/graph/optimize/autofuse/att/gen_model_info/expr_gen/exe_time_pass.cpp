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

#include "exe_time_pass.h"

namespace att {
namespace {
ExeTime SetExeTime(const Expr &expr, const std::vector<Expr> &args) {
  ExeTime res;
  res.exe_time.choice_a = expr;
  for (const auto &arg : args) {
    res.related_vars.emplace_back(arg);
  }
  return res;
}

ExeTime SetExeTime(const Expr &cond, const Expr &choice_a, const Expr &choice_b, const std::vector<Expr> &args) {
  ExeTime res;
  res.exe_time.cond = cond;
  res.exe_time.choice_a = choice_a;
  res.exe_time.choice_b = choice_b;
  for (const auto &arg : args) {
    res.related_vars.emplace_back(arg);
  }
  return res;
}

void AddUsedArgs(const Expr &expr, std::vector<Expr> &used_args) {
  for (const auto &arg : expr.FreeSymbols()) {
    used_args.emplace_back(arg);
  }
}

void CheckSplit(const std::map<std::string, std::set<std::string>> &axis_list, 
                                    const std::string &node_name, const std::string &orig_name, bool &is_split) {
  const auto iter = axis_list.find(node_name);
  if (iter != axis_list.end()) {
    if (iter->second.size() > 0) {
      if (iter->second.find(orig_name) != iter->second.end()) {
        is_split = true;
      }
    }
  }
}

void InsertAxis(const SubAxis *cur_dim, const NodeInfo &node_info,
                std::map<std::string, std::set<std::string>> &axis_list) {
  for (const auto &dim : cur_dim->orig_axis) {
    for (const auto &node_name : node_info.from_data) {
      axis_list[node_name].insert(dim->name);
    }
  }
}
}
void ExeTimePassManager::AddBAxis(const std::string &dim_name, const Expr &repeat, const Expr &stride,
                                  const NodeInfo &node_info) {
  TensorPtr output_tensor = node_info.outputs[0];
  for (size_t i = 0; i < output_tensor->dim_info.size(); i++) {
    auto &cur_dim = output_tensor->dim_info[i];
    if ((cur_dim->name == dim_name)) {
      if ((output_tensor->repeat[i] != ge::sym::kSymbolOne && repeat == ge::sym::kSymbolOne) ||
          (output_tensor->stride[i] != ge::sym::kSymbolZero && stride == ge::sym::kSymbolZero)) {
        InsertAxis(cur_dim, node_info, broadcast_axis_);
      }
      break;
    }
  }
}

void ExeTimePassManager::AddRAxis(const std::string &dim_name, const Expr &repeat, const Expr &stride,
                                  const NodeInfo &node_info) {
  TensorPtr output_tensor = node_info.outputs[0];
  for (size_t i = 0; i < output_tensor->dim_info.size(); i++) {
    auto &cur_dim = output_tensor->dim_info[i];
    if ((cur_dim->name == dim_name)) {
      if ((repeat != ge::sym::kSymbolOne && output_tensor->repeat[i] == ge::sym::kSymbolOne) ||
          (stride != ge::sym::kSymbolZero && output_tensor->stride[i] == ge::sym::kSymbolZero)) {
        InsertAxis(cur_dim, node_info, reduce_axis_);
      } else {
        InsertAxis(cur_dim, node_info, non_reduce_axis_);
      }
      break;
    }
  }
}

void ExeTimePassManager::CheckBroadcast(const NodeInfo &node) {
  const std::string kNodeBroadcast = "Broadcast";
  if (node.node_type == kNodeBroadcast) {
    auto &tensor = node.inputs[0];
    for (size_t i = 0; i < tensor->dim_info.size(); i++) {
      AddBAxis(tensor->dim_info[i]->name, tensor->repeat[i], tensor->stride[i], node);
    }
  }
}

void ExeTimePassManager::CheckReduce(const NodeInfo &node) {
  const std::vector<std::string> kNodeReduce = {"Sum", "Max", "Min"};
  if (std::find(kNodeReduce.begin(), kNodeReduce.end(), node.node_type) != kNodeReduce.end()) {
    auto &tensor = node.inputs[0];
    for (size_t i = 0; i < tensor->dim_info.size(); i++) {
      AddRAxis(tensor->dim_info[i]->name, tensor->repeat[i], tensor->stride[i], node);
    }
  }
}

void ExeTimePassManager::UpdateBufNode(const std::vector<NodeInfo> &nodes) {
  const std::string kNodeLoad = "Load";
  const std::string kNodeBroadcast = "Broadcast";
  std::string log;
  bool broadcast_node = false;
  for (int32_t i = nodes.size() - 1; i >= 0; --i) {
    auto &node = nodes[i];
    if (broadcast_node) {
      brc_buf_node_.insert(node.name);
    }
    if (node.node_type == kNodeBroadcast) {
      brc_buf_node_.insert(node.name);
      broadcast_node = true;
    } else if (node.node_type == kNodeLoad) {
      broadcast_node = false;
    }
  }
  for (const auto &node_name : brc_buf_node_) {
    log += node_name + ", ";
  }
  GELOGD("Brc related node is {%s}.", log.c_str());
}

void ExeTimePassManager::GenLog(const std::string &type_name, const std::map<std::string, std::set<std::string>> &axis_list) {
  std::string log;
  for (const auto &pair : axis_list) {
    log.clear();
    for (const auto &node_name : pair.second) {
      log += node_name + ", ";
    }
    GELOGD("%s axis for node[%s] is {%s}.", type_name.c_str(), pair.first.c_str(), log.c_str());
  }
}

bool ExeTimePassManager::GetRLoop(const NodeInfo &node, Expr &r_loop) const {
  for (const auto &axis : node.loop_axes) {
    if (axis->axis_type != AxisPosition::OUTER && axis->axis_type != AxisPosition::INNER) {
      continue;
    }
    for (const auto &node_name : node.from_data) {
      bool r_split = false;
      for (const auto &orig_axis : axis->orig_axis) {
        CheckSplit(reduce_axis_, node_name, orig_axis->name, r_split);
      }
      if (r_split) {
        r_loop = axis->repeat;
        GELOGD("r_loop of [%s] is [%s].", node.name.c_str(), Str(r_loop).c_str());
        return true;
      }
    }
  }
  return false;
}

/*
brc缓存执行逻辑：
1.递归计算节点的输入信息，将每一个节点与一个或多个Data节点绑定
2.扫描Broadcast节点与Reduce节点，根据绑定的Data节点确定每个Data节点的B轴，A轴与R轴
3.扫描Load至Broadcast间的所有节点
4.判断这些节点的循环轴间是否存在绑定的Data节点的B切分轴，若存在，则使能缓存：
1）若切分轴同时为R轴或非A轴，则使用性能公式除以切分轴的循环次数
2）若切分轴同时是A轴，且当前loop axis中与R轴相关的循环轴的循环轮次为1，则使用性能公式除以B切分轴的循环次数，否则不做压缩
*/
ExeTime ExeTimePassManager::UpdateNodeExeTime(const NodeInfo &node, const Expr &exe_time) const {
  bool b_split;
  bool a_split;
  bool r_split;
  Expr cur_exe_time;
  if (brc_buf_node_.find(node.name) == brc_buf_node_.end()) {
    return SetExeTime(exe_time, exe_time.FreeSymbols());
  }
  for (const auto &axis : node.loop_axes) {
    if (axis->axis_type != AxisPosition::OUTER && axis->axis_type != AxisPosition::INNER) {
      continue;
    }
    for (const auto &node_name : node.from_data) {
      b_split = false;
      a_split = false;
      r_split = false;
      for (const auto &orig_axis : axis->orig_axis) {
        CheckSplit(broadcast_axis_, node_name, orig_axis->name, b_split);
        CheckSplit(reduce_axis_, node_name, orig_axis->name, r_split);
        CheckSplit(non_reduce_axis_, node_name, orig_axis->name, a_split);
      }
      if (b_split) {
        break;
      }
    }
    if (!b_split) {
      continue;
    }
    GELOGD("axis [%s] b_split.", axis->name.c_str());
    GELOGD("axis [%s] r_split:[%u].", axis->name.c_str(), r_split);
    GELOGD("axis [%s] a_split:[%u].", axis->name.c_str(), a_split);
    std::vector<Expr> used_args;
    cur_exe_time = ge::sym::Div(exe_time, axis->repeat);
    AddUsedArgs(cur_exe_time, used_args);
    if (r_split || !a_split) {
      GELOGD("Axis [%s] r_split and not asplit.", axis->name.c_str());
      GELOGD("Brc buf module updates [%s] exe time : [%s] -> [%s]", node.name.c_str(), Str(exe_time).c_str(), Str(cur_exe_time).c_str());
      return SetExeTime(cur_exe_time, used_args);
    } else if (a_split) {
      GELOGD("Axis [%s] a_split.", axis->name.c_str());
      Expr r_loop;
      if (GetRLoop(node, r_loop)) {
        AddUsedArgs(exe_time, used_args);
        AddUsedArgs(r_loop, used_args);
        GELOGD("Brc buf module updates [%s] exe time : [%s] -> [%s == 1 ? %s : %s]", node.name.c_str(), Str(exe_time).c_str(), Str(r_loop).c_str(), Str(cur_exe_time).c_str(), Str(exe_time).c_str());
        return SetExeTime(r_loop, ge::sym::Div(cur_exe_time, r_loop), exe_time, used_args);
      }
    }
  }
  return SetExeTime(exe_time, exe_time.FreeSymbols());
}
}  // namespace att
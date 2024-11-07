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

#include "sketch_gen.h"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <queue>

namespace att {
void SketchGenerator::PreProcess() {
  for (auto &sub_axis : tuning_space_->sub_axes) {
    auto &axis_name = sub_axis->name;
    sub_axis_map_[axis_name] = sub_axis;
    auto &parent_axes = sub_axis->parent_axis;
    if (parent_axes.size() == 0) {
      orig_axes_.emplace_back(sub_axis);
    } else if (parent_axes.size() > 1) {
      for (auto &parent_axis : parent_axes) {
        merge_relation_map_[sub_axis].emplace_back(parent_axis);
      }
    } else if(parent_axes.size() == 1) {
      auto &parent_axis = parent_axes[0];
      split_relation_map_[parent_axis].emplace_back(sub_axis);
    }
  }
  for (auto &ax : graph_.GetAllAxis()) {
    axes_info_[ax->id] = ax; // 记录ascend ir轴信息便于后续搜索
  }
  for (const auto &node : graph_.GetAllNodes()) {
    if (node == nullptr) {
      continue;
    }
    auto exe_order = node->attr.sched.exec_order;
    exc_order_node_[exe_order] = node;
  }
  for (auto &node_info : tuning_space_->node_infos) {
    auto &name = node_info.name;
    node_info_map_[name] = node_info;
  }
  for (auto &container : tuning_space_->containers) {
    auto &container_id = container->container_id;
    container_id_map_[container_id] = container;
  }
  for (auto &container : tuning_space_->global_containers) {
    auto &container_id = container->container_id;
    container_id_map_[container_id] = container;
  }
}
void SketchGenerator::GenBufAllocInfo(std::string &buf_alloc) {
  std::stringstream ss;
  for (auto &container_info : container_id_map_) {
    auto &container = container_info.second;
    ss << container->name << " : [";
    auto &alloc_tensors = container->allocated_tensors;
    auto &coexist_tensors = container->coexist_tensors;
    for (auto &coexist_tensor : coexist_tensors) {
      ss << "{";
      uint32_t idx = 0;
      for (auto &tensor : coexist_tensor) {
        ss << tensor->name;
        if (idx != coexist_tensor.size()-1) {
          ss << ", ";
        }
        idx++;
      }
      ss << "}";
    }
    if (!coexist_tensors.empty()) {
      ss << ", ";
    }
    uint32_t alloc_tensor_idx = 0;
    for (auto &alloc_tensor : alloc_tensors) {
      ss << alloc_tensor->name;
      if (alloc_tensor_idx != alloc_tensors.size()-1) {
        ss << ", ";
      }
      alloc_tensor_idx++;
    }
    ss << "]\n";
  }
  ss << "\n";
  buf_alloc = ss.str();
}
void SketchGenerator::GenAxisRelations(std::string &axis_relation) {
  std::stringstream ss;
  ss << "original axes : [";
  for (auto &orig_axis : orig_axes_) {
    ss << orig_axis->name << ",";
  }
  ss << "]\n";
  for (auto &merge_axes : merge_relation_map_) {
    auto &sub_axis = merge_axes.first;
    ss << sub_axis->name << " : merged by [";
    auto &parent_axes = merge_axes.second;
    for (auto &parent_axis : parent_axes) {
      ss << parent_axis->name << ",";
    }
    ss << "]\n";
  }
  for (auto &split_axes : split_relation_map_) {
    auto &sub_axis = split_axes.first;
    ss << sub_axis->name << " : split into [";
    for (auto &split_axis : split_axes.second) {
      ss << split_axis->name << ",";
    }
    ss << "]\n";
  }
  ss << "\n";
  axis_relation = ss.str();
}

void SketchGenerator::GenInputOutputInfo(std::string &input_output_info) {
  std::stringstream ss;
  ss << "inputs: [";
  for (auto input : graph_.GetInputNodes()) {
    if (input == nullptr) {
      continue;
    }
    ss << input->GetName() << ",";
  }
  ss <<"]\n";
  ss << "workspace: [";
  for (auto node : graph_.GetAllNodes()) {
    if (node == nullptr) {
      continue;
    }
    if (node->GetType() == kNodeWorkspace) {
      ss << node->GetName() << ",";
    }
  }
  ss << "]\n\n";
  input_output_info = ss.str();
}

Status SketchGenerator::GenNodeForLoop(ge::AscNodePtr &node, std::vector<int64_t> &dumped_axes, std::string &for_loop) {
  std::stringstream ss;
  uint32_t depth=0u;
  for (auto &axis_id : node->attr.sched.axis) {
    if (std::find(dumped_axes.begin(), dumped_axes.end(), axis_id) == dumped_axes.end()) {
      dumped_axes.emplace_back(axis_id);
      // 遍历到loop_axis停止
      for (uint32_t i=0u; i < depth; i++) {
          ss << "  ";
      }
      if (axes_info_.find(axis_id) == axes_info_.end()) {
        ATTLOGE(FAILED, "axis_id[%ld] is not valid", axis_id);
        return FAILED;
      }
      auto &name = axes_info_[axis_id]->name;
      if (sub_axis_map_.find(name) == sub_axis_map_.end()) {
        ATTLOGE(FAILED, "axis_name[%s] is not valid", name.c_str());
        return FAILED;
      }
      auto &sub_axis = sub_axis_map_[name];
      ss << "for " << name << " in range(" << sub_axis->repeat->Str() << ")\n";
    }
    depth++;
    if (axis_id == node->attr.sched.loop_axis) {
      break;
    }
  }
  for (uint32_t i=0u; i < depth; i++) {
    ss << "  ";
  }
  for_loop = ss.str();
  return SUCCESS;
}

Status SketchGenerator::GenNodeInfo(ge::AscNodePtr &node, std::string &node_info_str) {
  std::stringstream ss;
  if (node_info_map_.find(node->GetName()) == node_info_map_.end()) {
    ATTLOGE(FAILED, "node name [%s] is not valid", node->GetName().c_str());
    return FAILED;
  }
  auto node_info = node_info_map_[node->GetName()];
  ATTLOGD("Gen node[%s,%s] info, output size[%zu], node info output size[%zu]", node->GetNamePtr(), node->GetTypePtr(),
          node->outputs().size(), node_info.outputs.size());
  for (size_t out_id = 0U; out_id < node->outputs().size(); out_id++) {
    if (out_id >= node_info.outputs.size()) {
      return FAILED;
    }
    auto &tensor_info = node_info.outputs[out_id];
    ss << tensor_info->name << " ";

    ss << "[";
    for (auto i=0u; i < tensor_info->dim_info.size(); i++) {
      auto &axis = tensor_info->dim_info[i];
      if (axis->axis_type == AxisPosition::OUTER) {
        continue;
      }
      ss << axis->repeat->Str();
      if (i != tensor_info->dim_info.size()-1) {
        ss << ",";
      }
    }
    ss << "] ";
    auto &container_id = tensor_info->resource_id;
    if (container_id != -1) {
      ss << ": ";
      if (container_id_map_.find(container_id) ==  container_id_map_.end()) {
        ATTLOGE(FAILED, "container id [%d] is not valid", container_id);
        return FAILED;
      }
      auto &container = container_id_map_[container_id];
      ss << container->name << "_" << BaseTypeUtils::DumpHardware(tensor_info->loc);
    }
    if (out_id != node->outputs().size() - 1) {
      ss << ", ";
    }
  }
  node_info_str = ss.str();
  return SUCCESS;
}

Status SketchGenerator::GenInputInfo(ge::AscNodePtr &node, std::string &input_info) {
  std::stringstream ss;
  ss << " = " << node->GetName() << "(";
  for (size_t in_id = 0U; in_id < node->inputs.Size(); in_id++) {
    auto peer_out = node->GetInDataAnchor(in_id)->GetPeerOutAnchor();
    if (peer_out != nullptr) {
      auto peer_out_idx = peer_out->GetIdx();
      auto peer_node = peer_out->GetOwnerNode();
      if (node_info_map_.find(peer_node->GetName()) == node_info_map_.end()) {
        ATTLOGE(FAILED, "node [%s] not in node info", peer_node->GetName().c_str());
        return FAILED;
      }
      auto &peer_node_info = node_info_map_[peer_node->GetName()];
      int32_t peer_output_size = peer_node_info.outputs.size();
      if (peer_out_idx >= peer_output_size) {
        ss << peer_node->GetName();
      } else {
        auto &peer_tensor_info = peer_node_info.outputs[peer_out_idx];
        ss << peer_tensor_info->name;
      }
      if (in_id != node->inputs.Size() - 1) {
        ss << ", ";
      }
    }
  }
  ss << ")";
  ss << "\n";
  input_info = ss.str();
  return SUCCESS;
}
/*
for bngs1TB
  for bngs1Tb
    for s2T
      query() -> { 
        query_output_0 [s1t, d] : t0_gm,
      }
      key() -> {
        key_output_0 [d, s2t] : t1_gm,
      }
      bmm1(query_output_0, key_output_0) -> {
        bmm1_output_0 [s1t, s2t] : t2_gm,
      } 
*/
Status SketchGenerator::GenSketch(std::string &sketch, std::string sketch_path) {
  PreProcess();
  std::stringstream ss;
  std::vector<int64_t> dumped_axes;
  std::string axis_relation;
  GenAxisRelations(axis_relation);
  ss << axis_relation;
  std::string input_output_info;
  GenInputOutputInfo(input_output_info);
  std::string buf_alloc;
  GenBufAllocInfo(buf_alloc);
  ss << buf_alloc;
  for (auto &node_order : exc_order_node_) {
    auto node = node_order.second;
    if (node->attr.sched.axis.empty()) {
      continue;
    }
    std::string for_loop;
    if (GenNodeForLoop(node, dumped_axes, for_loop) == FAILED) {
      return FAILED;
    }
    ss << for_loop;
    
    std::string node_info_str;
    if (GenNodeInfo(node, node_info_str) == FAILED) {
      return FAILED;
    }
    ss << node_info_str;
    
    std::string node_input_info;
    if (GenInputInfo(node, node_input_info) == FAILED) {
      return FAILED;
    }
    ss << node_input_info;
  }
  sketch = ss.str();
  sketch_printer_.AddLine(sketch);
  sketch_printer_.SaveToFile(sketch_path);
  return SUCCESS;
}
}
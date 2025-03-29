/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "buf_que_allocator.h"
#include <queue>
#include "ascir_ops.h"
#include "ascgen_log.h"
#include "ascir_ops_utils.h"
#include "schedule_utils.h"
#include "graph/ascend_ir/utils/asc_tensor_utils.h"

using namespace ge::ascir_op;
using namespace ge::ops;

namespace {
constexpr int32_t kQueueSize = 4;
constexpr int32_t kDefaultGid = 0;
constexpr int32_t kBeforeBrcGid = 1;
constexpr int32_t kAfterReduceGid = 2;
constexpr int32_t kDefaultGroup = -1;
constexpr size_t kTqueReuseThreshold = 2UL;
bool PreHasReduce(ge::AscNode &node) {
  if (node.attr.api.compute_type == ge::ComputeType::kComputeReduce) {
    return true;
  }
  for (auto &input : node.inputs()) {
    if (input == nullptr) {
      continue;
    }
    const auto last_node = ge::ascir::AscTensorUtils::GetOwner(*input);
    auto asc_node = dynamic_cast<ge::AscNode *>(last_node);
    if (PreHasReduce(*asc_node)) {
      return true;
    }
  }
  return false;
}

bool IsWriteNode(const ascir::NodeView &node_view) {
  if (optimize::ScheduleUtils::IsStore(node_view) || optimize::ScheduleUtils::IsBuffer(node_view)) {
    return false;
  }
  for (auto &output : node_view->outputs()) {
    for (auto &peer_input : output->anchor.GetPeerInDataAnchors()) {
      auto next_node = std::dynamic_pointer_cast<ge::AscNode>(peer_input->GetOwnerNode());
      if (optimize::ScheduleUtils::IsStore(next_node)) {
        return true;
      }
    }
  }
  return false;
}

int64_t SetReuseIdByPriority(std::queue<int64_t> &free_budget, int64_t &cur_id) {
  int64_t reuse_id;
  if (!free_budget.empty()) {
    reuse_id = free_budget.front();
    free_budget.pop();
    return reuse_id;
  }
  reuse_id = cur_id++;
  return reuse_id;
}

int64_t SetReuseIdByDB(std::queue<int64_t> &free_budget, const size_t used_cnt, int64_t &cur_id) {
  int64_t reuse_id;
  if (free_budget.size() >= kTqueReuseThreshold || (!free_budget.empty() && used_cnt >= kTqueReuseThreshold)) {
    reuse_id = free_budget.front();
    free_budget.pop();
    return reuse_id;
  }
  reuse_id = cur_id++;
  return reuse_id;
}

}  // namespace

namespace optimize {
void UpdateUpGroupId(ge::AscNode &node, int32_t group_id, ascir::ComputeType stop_type,
                     std::map<ge::AscTensorAttr *, MemReuseAttr> &tensor_attr_to_sch_attr) {
  if (node.attr.api.compute_type == stop_type) {
    return;
  }
  for (auto &input : node.inputs()) {
    tensor_attr_to_sch_attr[&input->attr].group_id = group_id;
    const auto last_node = ge::ascir::AscTensorUtils::GetOwner(*input);
    auto asc_node = dynamic_cast<ge::AscNode *>(last_node);
    UpdateUpGroupId(*asc_node, group_id, stop_type, tensor_attr_to_sch_attr);
  }
}

void UpdateDownGroupId(const ascir::NodeView &node, int32_t group_id, ascir::ComputeType stop_type,
                       std::map<ge::AscTensorAttr *, MemReuseAttr> &tensor_attr_to_sch_attr) {
  if (optimize::ScheduleUtils::GetComputeType(node) == stop_type) {
    return;
  }
  for (auto &output : node->outputs()) {
    tensor_attr_to_sch_attr[&output->attr].group_id = group_id;
    for (auto &peer_input : output->anchor.GetPeerInDataAnchors()) {
      auto next_node = std::dynamic_pointer_cast<ge::AscNode>(peer_input->GetOwnerNode());
      UpdateDownGroupId(next_node, group_id, stop_type, tensor_attr_to_sch_attr);
    }
  }
}

void SetGroupId(const ascir::NodeView &node, int32_t group_id,
                std::map<ge::AscTensorAttr *, MemReuseAttr> &tensor_attr_to_sch_attr) {
  for (auto &output : node->outputs()) {
    tensor_attr_to_sch_attr[&output->attr].group_id = group_id;
  }
}

void HasAllMark(const ascir::NodeView &node, bool &has_mark_group_id,
                std::map<ge::AscTensorAttr *, MemReuseAttr> &tensor_attr_to_sch_attr) {
  for (auto &output : node->outputs()) {
    if (tensor_attr_to_sch_attr[&output->attr].group_id == kDefaultGroup) {
      has_mark_group_id = false;
      break;
    }
  }
}

Status BufQueAllocator::AllocBufQue(::ascir::ScheduleResult &schedule_result) {
  GE_CHK_STATUS_RET(AllocateForIoNodes(schedule_result), "AllocateForIoNodes failed");
  for (auto &schedule_group : schedule_result.schedule_groups) {
    for (auto &impl_graph : schedule_group.impl_graphs) {
      NodeNumber(impl_graph);
      (void)DoAllocate(impl_graph);
    }
  }
  return ge::GRAPH_SUCCESS;
}

Status BufQueAllocator::AllocateForIoNodes(::ascir::ImplGraph &impl_graph) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (IsOps<Data>(node) || IsOps<Output>(node)) {
      int64_t index = -1;
      GE_CHK_STATUS_RET(node->attr.ir_attr->GetAttrValue("index", index), "Get attr index failed, node = %s[%s]",
                        node->GetNamePtr(), node->GetTypePtr());
      auto &index_to_tensor_id = node_type_to_index_to_tensor_id_[node->GetType()];
      const auto it = index_to_tensor_id.find(index);
      int64_t tensor_id;
      if (it != index_to_tensor_id.cend()) {
        tensor_id = it->second;
        GELOGI("same index, cur_node: %s", node->GetName().c_str());
        auto &index_to_node = node_type_to_index_to_node_[node->GetType()];
        if (node->GetName().size() < index_to_node[index]->GetName().size()) {
          index_to_node[index] = node;
        }
      } else {
        tensor_id = prev_tensor_id_++;
        index_to_tensor_id[index] = tensor_id;
        node_type_to_index_to_node_[node->GetType()][index] = node;
      }
      auto &tensor = IsOps<Data>(node) ? node->outputs[0] : node->inputs[0];
      SetGlobalMemInfo(tensor, tensor_id);
      GELOGI("node: %s[%s] set tensor_id = %ld", node->GetName().c_str(), node->GetType().c_str(), tensor_id);
      continue;
    }
    if (IsOps<Workspace>(node)) {
      // 只有一个workspace
      if (workspace_tensor_id_ == -1L) {
        workspace_tensor_id_ = prev_tensor_id_++;
        node_type_to_index_to_node_[Workspace::Type][-1L] = node;
      }
      SetGlobalMemInfo(node->inputs[0], workspace_tensor_id_);
      SetGlobalMemInfo(node->outputs[0], workspace_tensor_id_);
      GELOGI("node: %s[%s] set tensor_id = %ld", node->GetName().c_str(), node->GetType().c_str(),
             workspace_tensor_id_);
      continue;
    }
  }
  return ge::GRAPH_SUCCESS;
}

Status BufQueAllocator::AllocateForIoNodes(::ascir::ScheduleResult &schedule_result) {
  for (auto &schedule_group : schedule_result.schedule_groups) {
    for (auto &impl_graph : schedule_group.impl_graphs) {
      GE_CHK_STATUS_RET(AllocateForIoNodes(impl_graph), "AllocateForIoNodes failed, graph = %s",
                        impl_graph.GetName().c_str());
    }
  }
  for (const auto &index_and_node : node_type_to_index_to_node_[Data::Type]) {
    schedule_result.input_nodes.emplace_back(index_and_node.second);
  }
  for (const auto &index_and_node : node_type_to_index_to_node_[Output::Type]) {
    schedule_result.output_nodes.emplace_back(index_and_node.second);
  }
  for (const auto &index_and_node : node_type_to_index_to_node_[Workspace::Type]) {
    schedule_result.workspace_nodes.emplace_back(index_and_node.second);
  }
  return ge::GRAPH_SUCCESS;
}

Status BufQueAllocator::DoAllocate(ascir::ImplGraph &impl_graph) const {
  auto tensor_id = prev_tensor_id_;
  auto axis_ids = ScheduleUtils::GetAxisIdByAxisType(impl_graph.GetAllAxis(), ascir::Axis::Type::kAxisTypeTileInner);
  for (auto node : impl_graph.GetAllNodes()) {
    // 前面在IO分配时已经分配过了
    if (IsOps<Data>(node) || IsOps<Store>(node) || IsOps<Workspace>(node)) {
      continue;
    }

    if (IsOps<Scalar>(node) || IsOps<IndexExpr>(node)) {
      node->outputs[0].attr.mem.tensor_id = tensor_id++;
      continue;
    }

    for (auto output : node->outputs()) {
      output->attr.mem.tensor_id = tensor_id++;
      output->attr.mem.hardware = ge::MemHardware::kMemHardwareUB;

      // if tensor is used by other unit
      bool output_use_by_other_unit = IsTensorUsedByOtherUnit(node, output);
      bool not_need_double_buffer =
          ScheduleUtils::IsAxisStrideAllZero(output->attr.axis, output->attr.strides, axis_ids) && IsOps<Load>(node);
      if ((node->attr.api.unit == ge::ComputeUnit::kUnitMTE2) && output_use_by_other_unit) {
        output->attr.mem.position = ge::Position::kPositionVecIn;
      } else if ((node->attr.api.unit == ge::ComputeUnit::kUnitVector) && output_use_by_other_unit) {
        output->attr.mem.position = ge::Position::kPositionVecOut;
      } else if ((node->attr.api.unit == ge::ComputeUnit::kUnitVector) && (!output_use_by_other_unit)) {
        output->attr.mem.position = ge::Position::kPositionVecCalc;
      }

      if (output_use_by_other_unit) {
        if (not_need_double_buffer) {
          output->attr.que = {.id = output->attr.opt.reuse_id, .depth = 2, .buf_num = 1, .name = output->attr.que.name};
        } else {
          output->attr.que = {.id = output->attr.opt.reuse_id, .depth = 2, .buf_num = 2, .name = output->attr.que.name};
        }
        output->attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
        output->attr.buf.id = ge::kIdNone;
      } else {
        output->attr.que = {.id = ge::kIdNone, .depth = 1, .buf_num = 1, .name = output->attr.que.name};
        output->attr.mem.alloc_type = ge::AllocType::kAllocTypeBuffer;
        output->attr.buf.id = output->attr.opt.reuse_id;
      }

      // Currently, we don't support inplace/merge optimization
      output->attr.opt.ref_tensor = ge::kIdNone;
      output->attr.opt.merge_scope = ge::kIdNone;
    }
  }
  return ge::GRAPH_SUCCESS;
}

bool BufQueAllocator::IsTensorUsedByOtherUnit(const ge::AscNodePtr &node, const ge::AscTensor *output) {
  if (IsOps<Load>(node)) {
    return true;
  }
  for (auto &input : output->anchor.GetPeerInDataAnchors()) {
    auto peer = std::dynamic_pointer_cast<ge::AscNode>(input->GetOwnerNode());
    if (node->attr.api.unit != peer->attr.api.unit) {
      return true;
    }
  }
  return false;
}

void BufQueAllocator::SetGlobalMemInfo(ge::AscTensor &tensor, int64_t tensor_id) {
  tensor.attr.mem.tensor_id = tensor_id;
  tensor.attr.mem.alloc_type = ge::AllocType::kAllocTypeGlobal;
  tensor.attr.mem.hardware = ge::MemHardware::kMemHardwareGM;
  tensor.attr.mem.position = ge::Position::kPositionGM;
  tensor.attr.buf.id = ge::kIdNone;
  tensor.attr.que.id = ge::kIdNone;
}

void BufQueAllocator::AssignReuseId(ge::AscGraph &graph,
                                    std::map<ge::AscTensorAttr *, MemReuseAttr> &tensor_attr_to_sch_attr) {
  std::queue<int64_t> vecin_free;
  std::array<std::queue<int64_t>, kQueueSize> vec_free;
  std::array<std::queue<int64_t>, kQueueSize> vecout_free;

  std::set<int64_t> vecin_used;
  std::set<int64_t> vecout_used;
  std::set<int64_t> mem_unique_ids;
  int64_t cur_id = 0;
  auto axis_ids = ScheduleUtils::GetAxisIdByAxisType(graph.GetAllAxis(), ascir::Axis::Type::kAxisTypeTileInner);
  for (auto node : graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    for (auto &output : node->outputs()) {
      if (ScheduleUtils::IsStore(node)) {
        continue;
      }
      tensor_attr_to_sch_attr[&output->attr].depends = output->anchor.GetPeerInDataNodesSize();
      auto group = tensor_attr_to_sch_attr[&output->attr].group_id;
      if (ScheduleUtils::IsLoad(node)) {
        if (ScheduleUtils::IsAxisStrideAllZero(output->attr.axis, output->attr.strides, axis_ids)) {
          mem_unique_ids.insert(cur_id);
          output->attr.opt.reuse_id = cur_id;
          cur_id++;
          vecin_used.insert(output->attr.opt.reuse_id);
          continue;
        }
        // vecin复用vecin
        output->attr.opt.reuse_id = SetReuseIdByDB(vecin_free, vecin_used.size(), cur_id);
        vecin_used.insert(output->attr.opt.reuse_id);
      } else if (IsWriteNode(node)) {
        // vecout复用vecout
        output->attr.opt.reuse_id = SetReuseIdByPriority(vecout_free[group], cur_id);
        vecout_used.insert(output->attr.opt.reuse_id);
      } else {
        if (ScheduleUtils::IsBroadcast(node)) {
          if (ScheduleUtils::IsComputeNodes(node) && ScheduleUtils::IsBroadcastNeedMemUnique(node, axis_ids)) {
            mem_unique_ids.insert(cur_id);
            output->attr.opt.reuse_id = cur_id++;
            continue;
          }
        }
        // vec复用vec
        output->attr.opt.reuse_id = SetReuseIdByPriority(vec_free[group], cur_id);
      }
    }
    for (auto &input : node->inputs()) {
      tensor_attr_to_sch_attr[&input->attr].depends--;
      if (tensor_attr_to_sch_attr[&input->attr].depends != 0) {
        continue;
      }
      auto group = tensor_attr_to_sch_attr[&input->attr].group_id;
      auto reuse_id = input->attr.opt.reuse_id;
      if (mem_unique_ids.count(reuse_id)) {
        continue;
      }
      if (vecin_used.count(reuse_id)) {
        vecin_free.push(reuse_id);
        vecin_used.erase(reuse_id);
      } else if (vecout_used.count(reuse_id)) {
        vecout_free[group].push(reuse_id);
      } else {
        vec_free[group].push(reuse_id);
      }
    }
  }
}

// broadcast前的节点分为一组
// reduce后braodcast前的节点分为一组
// gather和scatter的index分为一组
// 其他节点分为一组
// 定义一个数据结构，重新遍历所有节点，根据节点的size，将节点分为不同的group
// 从输入开始遍历图，找到节点所属的组，然后从那个组中获取编号，每个组维护一个队列。
// 按照节点顺序遍历计算图，通过GetAllNodes得到的即为此顺序。
void BufQueAllocator::NodeNumber(ge::AscGraph &graph) {
  // 默认：0
  // broadcast前：1
  // reduce后broadcast前：2
  // gather和scatter的index：3
  std::map<ge::AscTensorAttr *, MemReuseAttr> tensor_attr_to_sch_attr;
  for (const auto &node : graph.GetAllNodes()) {
    SetGroupId(node, kDefaultGroup, tensor_attr_to_sch_attr);
  }

  for (auto node : graph.GetAllNodes()) {
    bool has_mark_group_id = true;
    HasAllMark(node, has_mark_group_id, tensor_attr_to_sch_attr);
    if (has_mark_group_id) {
      continue;
    }

    if (ScheduleUtils::IsBroadcast(node)) {
      SetGroupId(node, kDefaultGid, tensor_attr_to_sch_attr);
      if (!PreHasReduce(*node)) {
        UpdateUpGroupId(*node, kBeforeBrcGid, ge::ComputeType::kComputeInvalid, tensor_attr_to_sch_attr);
      }
    } else if (ScheduleUtils::IsReduce(node)) {
      SetGroupId(node, kAfterReduceGid, tensor_attr_to_sch_attr);
      UpdateDownGroupId(node, kAfterReduceGid, ge::ComputeType::kComputeBroadcast, tensor_attr_to_sch_attr);
    } else if (!ScheduleUtils::IsStore(node) && !ScheduleUtils::IsBuffer(node)) {
      SetGroupId(node, kDefaultGid, tensor_attr_to_sch_attr);
    }
    // todo gather and scatter
  }

  AssignReuseId(graph, tensor_attr_to_sch_attr);
}
}  // namespace optimize
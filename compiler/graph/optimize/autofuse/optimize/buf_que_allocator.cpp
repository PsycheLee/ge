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
#include "ascir_ops.h"
#include "ascgen_log.h"
#include "ascir_ops_utils.h"
#include "schedule_utils.h"

using namespace ge::ascir_op;
using namespace ge::ops;

namespace optimize {
int32_t BufQueAllocator::AllocBufQue(::ascir::ScheduleResult &schedule_result) {
  ASCCOMMON_CHK_STATUS_RET(AllocateForIoNodes(schedule_result), "AllocateForIoNodes failed");
  for (auto &schedule_group : schedule_result.schedule_groups) {
    for (auto &impl_graph : schedule_group.impl_graphs) {
      (void) DoAllocate(impl_graph);
    }
  }
  return ASCCOMMON_SUC;
}

int32_t BufQueAllocator::AllocateForIoNodes(::ascir::ImplGraph &impl_graph) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (IsOps<Data>(node) || IsOps<Output>(node)) {
      int64_t index = -1;
      ASCCOMMON_CHK_STATUS_RET(node->attr.ir_attr->GetAttrValue("index", index),
                               "Get attr index failed, node = %s[%s]",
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
      GELOGI("node: %s[%s] set tensor_id = %ld",
                node->GetName().c_str(), node->GetType().c_str(), workspace_tensor_id_);
      continue;
    }
  }
  return ASCCOMMON_SUC;
}

int32_t BufQueAllocator::AllocateForIoNodes(::ascir::ScheduleResult &schedule_result) {
  for (auto &schedule_group : schedule_result.schedule_groups) {
    for (auto &impl_graph : schedule_group.impl_graphs) {
      ASCCOMMON_CHK_STATUS_RET(AllocateForIoNodes(impl_graph),
                               "AllocateForIoNodes failed, graph = %s", impl_graph.GetName().c_str());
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
  return ASCCOMMON_SUC;
}

int32_t BufQueAllocator::DoAllocate(ascir::ImplGraph &impl_graph) const {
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
  return ASCCOMMON_SUC;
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
}  // namespace optimize
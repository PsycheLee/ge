/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshard_applier.h"
#include "framework/common/util.h"
#include "common/checker.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshard_task_handler_factory.h"

namespace ge {
namespace tp {
ReshardApplier::ReshardApplier(const DeviceIndex *device_index, std::string graph_name, PartitionState *partition_state)
    : device_index_(device_index), original_graph_name_(std::move(graph_name)), partition_state_(partition_state) {
}

void ReshardApplier::HandleStepOut(
    const NodePtr &node, const std::map<CommStepInput, std::map<DeviceIndex, OutDataAnchorPtr>> &step_outputs,
    const std::set<int32_t> &leaf_step_ids, std::set<NodePtr> &reshard_leaf_nodes) const {
  for (const auto &step_output : step_outputs) {
    if (leaf_step_ids.count(step_output.first.step_id) == 0U) {
      continue;
    }
    for (const auto &device_index_and_out_data_anchor : step_output.second) {
      reshard_leaf_nodes.emplace(device_index_and_out_data_anchor.second->GetOwnerNode());
      GELOGI("node:[%s], step_out_node_node:[%s].",
             node->GetName().c_str(),
             device_index_and_out_data_anchor.second->GetOwnerNode()->GetName().c_str());
    }
  }
}

Status ReshardApplier::ApplyReshard(const NodePtr &node,
                                    const size_t output_index,
                                    const OutputReshardRes &reshard_info) {
  GELOGD("[%s:%zu] start apply reshard, device = %s, comm_step size = %zu", node->GetName().c_str(), output_index,
         device_index_->DebugString().c_str(), reshard_info.comm_steps.size());
  bool need_reshard = false;
  std::set<int32_t> leaf_step_ids;
  GE_CHK_STATUS_RET(CheckParams(reshard_info, need_reshard, leaf_step_ids),
                    "[%s:%zu] failed to check param", node->GetName().c_str(), output_index);
  if (!need_reshard) {
    GELOGD("reshard is not needed");
    return SUCCESS;
  }
  auto src_output_index = static_cast<int32_t>(output_index);
  auto input_anchor = node->GetOutDataAnchor(src_output_index);
  GE_CHECK_NOTNULL(input_anchor, "Failed to get OutDataAnchor, node = %s, index = %d",
                   node->GetName().c_str(), src_output_index);
  // 对于HOST_CPU向多个NPU发送数据的场景，多个SendRecvReshardTask的step id是相同的
  std::map<CommStepInput, std::map<DeviceIndex, OutDataAnchorPtr>> step_outputs;
  GE_CHK_STATUS_RET(ApplyCommSteps(input_anchor, reshard_info.comm_steps, step_outputs),
                    "[%s] Failed to apply comm steps", node->GetName().c_str());
  auto &reshard_leaf_nodes =
      partition_state_->reshard_leaf_nodes_[*device_index_][original_graph_name_][node->GetName()];
  HandleStepOut(node, step_outputs, leaf_step_ids, reshard_leaf_nodes);
  for (const auto &peer_input : reshard_info.peer_inputs) {
    CommStepInput comm_step_input{};
    comm_step_input.step_id = peer_input.step_id;
    comm_step_input.output_index = 0;
    const auto &device_index_output_anchor_map = step_outputs[comm_step_input];
    for (const auto &device_index_and_output_anchor : device_index_output_anchor_map) {
      // 对于多个NPU和1个HOST_CPU间的send/recv对，可能存在只有一个数据边，其余都是控制边的场景
      const auto &output_anchor = device_index_and_output_anchor.second;
      if (output_anchor == nullptr) {
        continue;
      }
      const auto &reshard_output_node = output_anchor->GetOwnerNode();
      DeviceIndex device_index = device_index_and_output_anchor.first;
      auto dst_node_io = NodeIo{peer_input.node_name, peer_input.input_index};
      auto src_node_io = NodeIo{reshard_output_node->GetName(), static_cast<uint32_t>(output_anchor->GetIdx())};
      GE_CHK_STATUS_RET_NOLOG(partition_state_->node_connections_.RecordReshardedNodeConnection(device_index,
                                                                                                src_node_io,
                                                                                                dst_node_io));
      partition_state_->all_nodes_by_device_[device_index][reshard_output_node->GetName()] = reshard_output_node;
      partition_state_->node_to_devices_[reshard_output_node->GetName()].emplace(device_index);
      GELOGI("src_node:%s, dst_node:%s.", reshard_output_node->GetName().c_str(), peer_input.node_name.c_str());
    }
  }
  return SUCCESS;
}

Status ReshardApplier::ApplyCommSteps(const OutDataAnchorPtr &input_anchor,
                                      const std::vector<CommStep> &comm_steps,
                                      std::map<CommStepInput, std::map<DeviceIndex, OutDataAnchorPtr>> &step_outputs) {
  std::map<int32_t, std::vector<const CommStep *>> ordered_comm_steps;
  for (const auto &comm_step : comm_steps) {
    ordered_comm_steps[comm_step.id].emplace_back(&comm_step);
  }
  for (const auto &id_and_comm_steps : ordered_comm_steps) {
    for (const auto &comm_step_ptr : id_and_comm_steps.second) {
      const auto &comm_step = *comm_step_ptr;
      GELOGD("step_id = %d, comm task type = %s", comm_step.id, comm_step.comm_task.task_type.c_str());
      // 对于多维度切分场景，如果UniqueConcat的src_device_indices不包含当前节点的device_index，则跳过处理该comm_step
      if (comm_step.comm_task.task_type == kCommTaskTypeUniqueConcat) {
        const auto &task_info = comm_step.comm_task.unique_concat_reshard_task;
        const auto &src_device_indices = task_info->src_device_indices;
        if (task_info->unique_id.empty()) {
          task_info->unique_id = ReshardTaskHandler::GenerateUniqueId();
        }
        std::set<DeviceIndex> src_device_indices_set;
        for (const auto &device_index : src_device_indices) {
          src_device_indices_set.insert(device_index);
        }
        if (src_device_indices_set.size() > 1U && src_device_indices_set.count(*device_index_) == 0) {
          continue;
        }
      }
      GE_CHK_STATUS_RET_NOLOG(ApplyCommStep(input_anchor, comm_step, step_outputs));
    }
  }
  return SUCCESS;
}

Status ReshardApplier::ApplyCommStep(const OutDataAnchorPtr &input_anchor,
                                     const CommStep &comm_step,
                                     std::map<CommStepInput, std::map<DeviceIndex, OutDataAnchorPtr>> &step_outputs) {
  CommStepInput top_step_input{};
  std::map<DeviceIndex, OutDataAnchorPtr> device_index_input_anchor_map;
  device_index_input_anchor_map.emplace(*device_index_, input_anchor);
  step_outputs.emplace(top_step_input, device_index_input_anchor_map);  // treat -1 as first output
  top_step_input.output_index = input_anchor->GetIdx();
  step_outputs.emplace(top_step_input, device_index_input_anchor_map);
  std::map<DeviceIndex, std::vector<OutDataAnchorPtr>> device_index_src_anchors_map;
  const auto &input_steps =
      comm_step.inputs.empty() ? std::vector<CommStepInput>{top_step_input} : comm_step.inputs;
  for (const auto &input_step : input_steps) {
    const auto &device_index_src_anchor_map = step_outputs[input_step];
    for (const auto &device_index_and_src_anchor : device_index_src_anchor_map) {
      device_index_src_anchors_map[device_index_and_src_anchor.first].emplace_back(
          device_index_and_src_anchor.second);
    }
  }

  for (const auto &device_index_and_src_anchors : device_index_src_anchors_map) {
    const DeviceIndex &device_index = device_index_and_src_anchors.first;
    const std::vector<OutDataAnchorPtr> &src_anchors = device_index_and_src_anchors.second;
    NodePtr output_node;
    GE_CHK_STATUS_RET(ApplyCommTask(src_anchors, comm_step, output_node),
                      "Failed to apply comm task, step id = %d", comm_step.id);
    if (output_node == nullptr) {
      GELOGD("Comm step output node is nullptr, device index:%s, comm task:%s",
             device_index.DebugString().c_str(),
             comm_step.comm_task.task_type.c_str());
      continue;
    }
    // update output index
    CommStepInput current_step_output;
    current_step_output.step_id = comm_step.id;
    DeviceIndex output_node_device_index;
    GE_CHK_STATUS_RET_NOLOG(TensorParallelUtils::GetDeviceIndex(output_node, output_node_device_index));

    for (const auto &out_data_anchor : output_node->GetAllOutDataAnchors()) {
      current_step_output.output_index = out_data_anchor->GetIdx();
      step_outputs[current_step_output][output_node_device_index] = out_data_anchor;
    }
  }
  return SUCCESS;
}

Status ReshardApplier::CheckSrcAnchors(const std::vector<OutDataAnchorPtr> &src_anchors,
                                       ComputeGraphPtr &compute_graph) {
  for (const auto &src_anchor : src_anchors) {
    const auto &out_node = src_anchor->GetOwnerNode();
    GE_ASSERT_NOTNULL(out_node);
    const auto &graph = out_node->GetOwnerComputeGraph();
    GE_ASSERT_NOTNULL(graph);
    if (compute_graph == nullptr) {
      compute_graph = graph;
      continue;
    }
    GE_ASSERT_TRUE(compute_graph->GetName() == graph->GetName());
  }
  return SUCCESS;
}

Status ReshardApplier::ApplyCommTask(const std::vector<OutDataAnchorPtr> &src_anchors,
                                     const CommStep &comm_step,
                                     NodePtr &output_node) {
  //  check all src anchor in same device index
  ComputeGraphPtr compute_graph = nullptr;
  GE_CHK_STATUS_RET(CheckSrcAnchors(src_anchors, compute_graph));
  ReshardTaskContext context;
  context.SetCommTaskId(comm_step.id);
  context.SetCommTask(&comm_step.comm_task);
  context.SetPartitionState(partition_state_);

  std::string device_index_json_str;
  DeviceIndex device_index;
  GE_ASSERT_TRUE(AttrUtils::GetStr(compute_graph, ge::ATTR_NAME_DEVICE_INDEX, device_index_json_str));
  GE_ASSERT_SUCCESS(TensorParallelAttrs::FromJson(device_index_json_str, device_index));
  context.SetDeviceIndex(&device_index);
  GELOGD("ApplyCommTask graph: %s, device_index: %s.", compute_graph->GetName().c_str(),
         device_index.DebugString().c_str());
  context.SetSrcAnchors(src_anchors);
  context.SetOriginalGraphName(original_graph_name_);
  auto task_handler = ReshardTaskHandlerFactory::GetInstance().Create(comm_step.comm_task.task_type, &context);
  GE_CHECK_NOTNULL(task_handler, "Failed to create handler, task type = %s", comm_step.comm_task.task_type.c_str());

  GE_CHK_STATUS_RET(task_handler->HandleReshardTask(),
                    "Failed to handle reshard task, task type = %s",
                    comm_step.comm_task.task_type.c_str());
  output_node = context.GetOutputNode();
  if (output_node == nullptr) {
    GELOGD("Reshard output node is nullptr, step_id = %d, comm task type = %s",
           comm_step.id, comm_step.comm_task.task_type.c_str());
  }
  return SUCCESS;
}

Status ReshardApplier::CheckParams(const OutputReshardRes &reshard_info,
                                   bool &need_reshard,
                                   std::set<int32_t> &leaf_step_ids) {
  if (reshard_info.comm_steps.empty()) {
    need_reshard = false;
    return SUCCESS;
  }

  // both not empty, check input dependency
  std::set<int32_t> valid_step_ids;
  for (const auto &comm_step : reshard_info.comm_steps) {
    const auto step_id = comm_step.id;
    GE_CHK_BOOL_RET_STATUS(step_id >= 0, PARAM_INVALID, "Invalid step id: %d", step_id);
    valid_step_ids.emplace(comm_step.id);
  }

  for (const auto &peer_input : reshard_info.peer_inputs) {
    GE_CHK_BOOL_RET_STATUS(valid_step_ids.count(peer_input.step_id) > 0,
                           PARAM_INVALID,
                           "depend step id (%d) not present in comm steps", peer_input.step_id);
  }

  for (const auto &comm_step : reshard_info.comm_steps) {
    for (const auto &depend_input : comm_step.inputs) {
      valid_step_ids.erase(depend_input.step_id);
    }
  }
  leaf_step_ids = std::move(valid_step_ids);
  need_reshard = true;
  return SUCCESS;
}
}  // namespace tp
}  // namespace ge

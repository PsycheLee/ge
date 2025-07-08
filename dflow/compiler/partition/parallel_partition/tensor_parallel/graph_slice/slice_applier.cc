/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/graph_slice/slice_applier.h"
#include "framework/common/util.h"
#include "graph/utils/graph_utils.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshard_task_handler_factory.h"

namespace ge {
namespace tp {
SliceApplier::SliceApplier(const NodePtr &orig_node, LocalPartitionState *partition_state)
    : orig_node_(orig_node), partition_state_(partition_state) {}

Status SliceApplier::ApplySlicing(const NodePtr &node, const int32_t sliced_id, const size_t output_index,
                                  const OutputSlicedRes &sliced_info) {
  GELOGD("[%s:%zu] start apply slicing, inserted nodes info size = %zu", node->GetNamePtr(), output_index,
         sliced_info.inserted_nodes_info.size());
  bool need_sliced = false;
  GE_CHK_STATUS_RET(CheckParams(sliced_info, need_sliced), "[%s:%zu] failed to check param", node->GetNamePtr(),
                    output_index);
  if (!need_sliced) {
    GELOGD("slicing is not needed");
    return SUCCESS;
  }

  const auto src_output_index = static_cast<int32_t>(output_index);
  const auto input_anchor = node->GetOutDataAnchor(src_output_index);
  GE_CHECK_NOTNULL(input_anchor, "Failed to get OutDataAnchor, node = %s, index = %d", node->GetNamePtr(),
                   src_output_index);
  std::map<InsertedNodeInput, OutDataAnchorPtr> step_outputs;
  GE_CHK_STATUS_RET(ApplyCommSteps(input_anchor, sliced_id, sliced_info.inserted_nodes_info, step_outputs),
                    "[%s] Failed to apply comm steps", node->GetNamePtr());

  for (const auto &peer_out_node : sliced_info.peer_out_nodes) {
    if (!partition_state_->all_sliced_node_out_info.insert(peer_out_node).second) {
      GELOGD("src node id:%d, output index:%d --> dst node:%s, input index:%s already exit",
             peer_out_node.input_info.inserted_node_id, peer_out_node.input_info.output_index,
             peer_out_node.node_info.orig_node_info.Name().c_str(),
             peer_out_node.node_info.InputIndexesToString().c_str());
      continue;
    }
    GELOGD("process peer_out_node info, src node id:%d, output index:%d --> dst node:%s, input index:%s",
           peer_out_node.input_info.inserted_node_id, peer_out_node.input_info.output_index,
           peer_out_node.node_info.orig_node_info.Name().c_str(),
           peer_out_node.node_info.InputIndexesToString().c_str());
    GE_CHK_STATUS_RET(HandleSlicedNodeOutput(sliced_id, output_index, peer_out_node, step_outputs),
                      "handle sliced node output failed");
  }
  return SUCCESS;
}

Status SliceApplier::HandleSlicedNodeOutput(const int32_t sliced_id, const size_t output_index,
                                            const PeerOutNodeInfo &peer_out_node,
                                            std::map<InsertedNodeInput, OutDataAnchorPtr> &step_outputs) {
  InsertedNodeInput inserted_node_input{};
  inserted_node_input.input_info.inserted_node_id = peer_out_node.input_info.inserted_node_id;
  inserted_node_input.input_info.output_index = peer_out_node.input_info.output_index;
  if (peer_out_node.input_info.inserted_node_id == -1) {  // -1 means input node is from the original node in graph.
    inserted_node_input.orig_node_info.node_name = orig_node_->GetName();
    inserted_node_input.orig_node_info.sliced_id = sliced_id;
    GELOGD("Input node:%s, sliced id:%d, inserted node id:%d, output index:%d", orig_node_->GetNamePtr(),
           sliced_id, inserted_node_input.input_info.inserted_node_id, inserted_node_input.input_info.output_index);
  }
  const auto &output_anchor = step_outputs[inserted_node_input];
  GE_CHECK_NOTNULL(output_anchor, ", input step = %d:%d", inserted_node_input.input_info.inserted_node_id,
                   inserted_node_input.input_info.output_index);
  const auto &sliced_output_node = output_anchor->GetOwnerNode();
  partition_state_->all_nodes_[sliced_output_node->GetName()] = sliced_output_node;
  auto src_node_io = NodeIo{sliced_output_node->GetName(), static_cast<uint32_t>(output_anchor->GetIdx())};
  const std::string &peer_out_node_name = peer_out_node.node_info.orig_node_info.Name();
  for (const auto &input_index : peer_out_node.node_info.input_indexes) {
    auto dst_node_io = NodeIo{peer_out_node_name, input_index};
    GE_CHK_STATUS_RET_NOLOG(partition_state_->node_connections_.RecordSlicedNodeConnection(src_node_io, dst_node_io));
    if (peer_out_node.node_info.orig_node_info.sliced_id == -1) {
      const auto dst_in_anchor =
          partition_state_->all_nodes_[peer_out_node_name]->GetInDataAnchor(static_cast<int32_t>(input_index));
      GE_CHECK_NOTNULL(dst_in_anchor);
      GE_CHECK_NOTNULL(dst_in_anchor->GetPeerOutAnchor());
      GELOGD("Removed edge from [%s:%u]->[%s:%u]", dst_in_anchor->GetPeerOutAnchor()->GetOwnerNode()->GetNamePtr(),
             dst_in_anchor->GetPeerOutAnchor()->GetIdx(), peer_out_node_name.c_str(), input_index);
      GE_CHK_GRAPH_STATUS_RET(GraphUtils::RemoveEdge(dst_in_anchor->GetPeerOutAnchor(), dst_in_anchor),
                              "Failed to remove edge: [%s:%u]->[%s:%u]",
                              dst_in_anchor->GetPeerOutAnchor()->GetOwnerNode()->GetNamePtr(),
                              dst_in_anchor->GetPeerOutAnchor()->GetIdx(), peer_out_node_name.c_str(), input_index);
      partition_state_->node_connections_.RemoveNodeConnection(dst_node_io);
      GE_CHK_GRAPH_STATUS_RET(
          GraphUtils::AddEdge(sliced_output_node->GetOutDataAnchor(static_cast<int32_t>(output_anchor->GetIdx())),
                              dst_in_anchor),
          "Failed to add edge: [%s:%u]->[%s:%u]", sliced_output_node->GetNamePtr(), output_index,
          peer_out_node_name.c_str(), input_index);
      GELOGD("Successful added edge from [%s:%u]->[%s:%u]", sliced_output_node->GetNamePtr(), output_index,
             peer_out_node_name.c_str(), input_index);
    }
  }
  return SUCCESS;
}

Status SliceApplier::ApplyCommSteps(const OutDataAnchorPtr &input_anchor, const int32_t sliced_id,
                                    const std::vector<InsertedNodeInfo> &inserted_nodes_info,
                                    std::map<InsertedNodeInput, OutDataAnchorPtr> &step_outputs) {
  InsertedNodeInput top_step_input{};
  top_step_input.input_info.output_index = input_anchor->GetIdx();
  top_step_input.orig_node_info.node_name = orig_node_->GetName();
  top_step_input.orig_node_info.sliced_id = sliced_id;
  step_outputs.emplace(top_step_input, input_anchor);
  if (inserted_nodes_info.empty()) {
    GELOGD("Node[%s] output:%d, no need insert sliced node", input_anchor->GetOwnerNode()->GetNamePtr(),
           input_anchor->GetIdx());
    return SUCCESS;
  }

  std::map<int32_t, const InsertedNodeInfo *> ordered_comm_steps;
  for (const auto &inserted_node_info : inserted_nodes_info) {
    ordered_comm_steps.emplace(inserted_node_info.id, &inserted_node_info);
    for (const auto &input : inserted_node_info.inputs) {
      if (input.input_info.inserted_node_id == -1) {  // -1 means src node is a node on graph
        InsertedNodeInput step_input{};
        step_input.input_info.output_index = input.input_info.output_index;
        step_input.orig_node_info.node_name = input.orig_node_info.node_name;
        step_input.orig_node_info.sliced_id = input.orig_node_info.sliced_id;
        if ((input.orig_node_info.node_name == orig_node_->GetName()) &&
            (input.orig_node_info.sliced_id == sliced_id)) {
          GELOGD("Node:%s, sliced id:%d has been handled", orig_node_->GetNamePtr(), sliced_id);
          continue;
        }
        const std::string &src_node_name = input.orig_node_info.Name();
        const auto &src_node = partition_state_->all_nodes_[src_node_name];
        GE_CHECK_NOTNULL(src_node, "source node:%s is null", src_node_name.c_str());
        if (step_outputs.emplace(step_input, src_node->GetOutDataAnchor(input.input_info.output_index)).second) {
          GELOGW("Emplace step input [%s, %d, %d] fail", step_input.orig_node_info.Name().c_str(),
                 step_input.input_info.inserted_node_id, step_input.input_info.output_index);
        }
      }
    }
  }
  GE_CHK_STATUS_RET(HandleInsertedNodeInfo(ordered_comm_steps, step_outputs),
                    "Node:%s, sliced id:%d handle inserted node info failed", orig_node_->GetNamePtr(), sliced_id);
  return SUCCESS;
}

Status SliceApplier::HandleInsertedNodeInfo(const std::map<int32_t, const InsertedNodeInfo *> &ordered_comm_steps,
                                            std::map<InsertedNodeInput, OutDataAnchorPtr> &step_outputs) const {
  for (const auto &id_and_inserted_node_info : ordered_comm_steps) {
    const auto &inserted_node_info = *id_and_inserted_node_info.second;
    GELOGD("step_id = %u, comm task type = %s", inserted_node_info.id, inserted_node_info.task.task_type.c_str());
    if (!partition_state_->inserted_nodes_id_to_type_.emplace(inserted_node_info.id, inserted_node_info.task.task_type)
             .second) {
      GELOGD("Inserted node id:%u, comm task type:%s has been handled, skip insert", inserted_node_info.id,
             inserted_node_info.task.task_type.c_str());
      continue;
    }
    std::vector<OutDataAnchorPtr> src_anchors;
    const auto &input_steps = inserted_node_info.inputs;
    for (const auto &input_step : input_steps) {
      GELOGD("Inserted node:%d, input[id:%d, output_index:%d, name:%s, sliced_id:%d]", inserted_node_info.id,
             input_step.input_info.inserted_node_id, input_step.input_info.output_index,
             input_step.orig_node_info.Name().c_str(), input_step.orig_node_info.sliced_id);
      const auto &src_anchor = step_outputs[input_step];
      GE_CHECK_NOTNULL(src_anchor, "source anchor is null, step = %d, input step = %d:%d", inserted_node_info.id,
                       input_step.input_info.inserted_node_id, input_step.input_info.output_index);
      src_anchors.emplace_back(src_anchor);
    }
    NodePtr output_node;
    GE_CHK_STATUS_RET(ApplyCommTask(src_anchors, inserted_node_info.task, inserted_node_info.id, output_node),
                      "Failed to apply comm task, step id = %d", inserted_node_info.id);
    // update output index
    InsertedNodeInput current_step_output;
    current_step_output.input_info.inserted_node_id = inserted_node_info.id;
    for (const auto &out_data_anchor : output_node->GetAllOutDataAnchors()) {
      current_step_output.input_info.output_index = out_data_anchor->GetIdx();
      step_outputs[current_step_output] = out_data_anchor;
    }
  }
  return SUCCESS;
}

Status SliceApplier::ApplyCommTask(const std::vector<OutDataAnchorPtr> &src_anchors, const CommTask &comm_task,
                                   const uint32_t inserted_node_id, NodePtr &output_node) const {
  ReshardTaskContext context;
  context.SetCommTask(&comm_task);
  context.SetLocalPartitionState(partition_state_);
  context.SetSrcAnchors(src_anchors);
  context.SetCommTaskId(inserted_node_id);
  context.SetTaskContextLocalFlag(true);
  auto task_handler = ReshardTaskHandlerFactory::GetInstance().Create(comm_task.task_type, &context);
  GE_CHECK_NOTNULL(task_handler, "Failed to create handler, task type = %s", comm_task.task_type.c_str());
  GE_CHK_STATUS_RET(task_handler->HandleReshardTask(), "Failed to handle reshard task, task type = %s",
                    comm_task.task_type.c_str());
  output_node = context.GetOutputNode();
  GE_CHECK_NOTNULL(output_node, "sliced output node was not set");
  return SUCCESS;
}

Status SliceApplier::CheckParams(const OutputSlicedRes &sliced_info, bool &need_sliced) {
  if (sliced_info.inserted_nodes_info.empty() && sliced_info.peer_out_nodes.empty()) {
    need_sliced = false;
    return SUCCESS;
  }

  // both not empty, check input dependency
  std::set<int32_t> valid_step_ids{-1};
  for (const auto &inserted_node_info : sliced_info.inserted_nodes_info) {
    const auto step_id = inserted_node_info.id;
    GE_CHK_BOOL_RET_STATUS(valid_step_ids.count(step_id) == 0, PARAM_INVALID, "duplicated step id: %u", step_id);
    valid_step_ids.emplace(inserted_node_info.id);
  }

  for (const auto &peer_out_node : sliced_info.peer_out_nodes) {
    GE_CHK_BOOL_RET_STATUS(valid_step_ids.count(peer_out_node.input_info.inserted_node_id) > 0, PARAM_INVALID,
                           "depend step id (%d) not present in comm steps", peer_out_node.input_info.inserted_node_id);
  }

  need_sliced = true;
  return SUCCESS;
}
}  // namespace tp
}  // namespace ge

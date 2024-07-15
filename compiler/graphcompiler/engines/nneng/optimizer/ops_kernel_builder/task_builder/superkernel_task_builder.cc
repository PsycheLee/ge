/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "ops_kernel_builder/task_builder/superkernel_task_builder.h"
#include "common/fe_log.h"
#include "common/scope_allocator.h"
#include "common/op_info_common.h"
#include "ops_kernel_builder/task_builder/task_builder.h"
#include "adapter/common/op_store_adapter_manager.h"
#include "graph_optimizer/json_parser/tbe_json_parse.h"
#include "graph/compute_graph.h"
#include "graph/utils/attr_utils.h"
#include "graph/op_kernel_bin.h"
#include "runtime/stream.h"

namespace fe {
namespace {
const std::string kAttrHasDoneSkp = "_has_done_skp";
const std::string kAttrTaskArgs = "_task_args";
void AddFusionNodes(std::vector<ge::NodePtr> &nodes_vec,
                    std::vector<std::vector<ge::NodePtr>> &fusion_nodes) {
  if (!nodes_vec.empty()) {
    fusion_nodes.push_back(nodes_vec);
    nodes_vec.clear();
  }
}
void ConvertArgsToVec(const void *args, const uint32_t args_size, std::vector<int64_t> &task_args_vec) {
  for (size_t i = 0; i != args_size / sizeof(uint64_t); ++i) {
    uint64_t value = *(reinterpret_cast<uint64_t *>(reinterpret_cast<uintptr_t>(args) + i * sizeof(uint64_t)));
    task_args_vec.push_back(value);
  }
}
void SetFirstOrLastNodeAttr(const ge::OpDescPtr &src_op_desc, const ge::OpDescPtr &dst_op_desc) {
  bool is_first_node = false;
  (void)ge::AttrUtils::GetBool(src_op_desc, ATTR_NAME_IS_FIRST_NODE, is_first_node);
  if (is_first_node) {
    (void)ge::AttrUtils::SetBool(dst_op_desc, ATTR_NAME_IS_FIRST_NODE, true);
  }

  bool is_last_node = false;
  (void)ge::AttrUtils::GetBool(src_op_desc, ATTR_NAME_IS_LAST_NODE, is_last_node);
  if (is_last_node) {
    (void)ge::AttrUtils::SetBool(dst_op_desc, ATTR_NAME_IS_LAST_NODE, true);
  }
}
}

Status SuperkernelTaskBuilder::GenerateKernelTask(const ge::Node &node, const ge::RunContext &context,
                                                  std::vector<domi::TaskDef> &task_defs) {
  int64_t scope_id = 0;
  if (!ScopeAllocator::GetSkpScopeAttr(node.GetOpDesc(), scope_id)) {
    FE_LOGE("Failed to get superkernel plus scope from node[%s, %s].",
            node.GetName().c_str(), node.GetType().c_str());
    return FAILED;
  }
  bool has_skp = false;
  if (ge::AttrUtils::GetBool(node.GetOpDesc(), kAttrHasDoneSkp, has_skp) && has_skp) {
    FE_LOGD("Task has been generated for node[%s, %s].",
            node.GetName().c_str(), node.GetType().c_str());
    return SUCCESS;
  }
  FE_LOGD("Begin to generate superkernel task for node[%s, %s], scope id[%ld].",
          node.GetName().c_str(), node.GetType().c_str(), scope_id);
  std::vector<std::vector<ge::NodePtr>> fusion_nodes;
  if (GetTaskFusionNodes(node, scope_id, fusion_nodes) != SUCCESS) {
    FE_LOGE("Failed to get fusion nodes by node[%s, %s].",
            node.GetName().c_str(), node.GetType().c_str());
    return FAILED;
  }

  TaskBuilderContext task_context;
  if (TaskBuilder::InitTaskContext(context, task_context) != SUCCESS) {
    return FAILED;
  }

  if (GenerateTaskForFusionNodes(fusion_nodes, task_context, task_defs) != SUCCESS) {
    return FAILED;
  }

  FE_LOGD("Finish generating superkernel task for node[%s, %s].", node.GetName().c_str(), node.GetType().c_str());
  return SUCCESS;
}

Status SuperkernelTaskBuilder::GetTaskFusionNodes(const ge::Node &node, const int64_t scope_id,
                                                  std::vector<std::vector<ge::NodePtr>> &fusion_nodes) {
  ge::ComputeGraphPtr graph = node.GetOwnerComputeGraph();
  FE_CHECK_NOTNULL(graph);
  bool has_found_node = false;

  std::vector<ge::NodePtr> nodes_vec;
  for (const ge::NodePtr &node_ptr : graph->GetDirectNode()) {
    if (node_ptr == nullptr) {
      continue;
    }
    if (!has_found_node && node_ptr->GetOpDesc()->GetId() != node.GetOpDesc()->GetId()) {
      continue;
    }
    has_found_node = true;

    int64_t tmp_scopde_id = 0;
    if (ScopeAllocator::GetSkpScopeAttr(node_ptr->GetOpDesc(), tmp_scopde_id)) {
      if (tmp_scopde_id == scope_id) {
        ge::NodePtr memset_node = node_ptr->GetOpDesc()->TryGetExtAttr<ge::NodePtr>(ATTR_NAME_MEMSET_NODE, nullptr);
        if (memset_node != nullptr) {
          // if this node has memset node, this node will not be fusion
          AddFusionNodes(nodes_vec, fusion_nodes);
          nodes_vec.push_back(node_ptr);
          AddFusionNodes(nodes_vec, fusion_nodes);
        } else {
          nodes_vec.push_back(node_ptr);
        }
      } else {
        // the gentask process for another scope id will handle this node
        AddFusionNodes(nodes_vec, fusion_nodes);
      }
    } else {
      if (IsTbeOp(node_ptr->GetOpDesc()) && !IsNoTaskOp(node_ptr)) {
        AddFusionNodes(nodes_vec, fusion_nodes);
      }
    }
  }
  AddFusionNodes(nodes_vec, fusion_nodes);
  return SUCCESS;
}

Status SuperkernelTaskBuilder::GenerateTaskForFusionNodes(const std::vector<std::vector<ge::NodePtr>> &fusion_nodes,
                                                          TaskBuilderContext &task_context,
                                                          std::vector<domi::TaskDef> &task_defs) {
  if (fusion_nodes.empty()) {
    return SUCCESS;
  }

  ScopeNodeIdMap fusion_nodes_map;
  std::map<int64_t, std::vector<domi::TaskDef>> scope_task_defs_map;
  for (const std::vector<ge::NodePtr> &node_vec : fusion_nodes) {
    if (node_vec.empty()) {
      continue;
    }
    if (node_vec.size() == 1) {
      if (TaskBuilder::GenerateKernelTask(*(node_vec[0]), task_context, task_defs) != SUCCESS) {
        FE_LOGE("Failed to generate kernel task for node[%s, %s].", node_vec[0]->GetName().c_str(),
                node_vec[0]->GetType().c_str());
        return FAILED;
      }
      continue;
    }
    // remove the _no_task attr of first node
    (void)node_vec[0]->GetOpDesc()->DelAttr(ge::ATTR_NAME_NOTASK);
    (void)ge::AttrUtils::SetBool(node_vec[0]->GetOpDesc(), kAttrHasDoneSkp, true);
    std::vector<ge::Node *> nodes;
    std::vector<domi::TaskDef> nodes_task_defs;
    for (const ge::NodePtr &node : node_vec) {
      nodes.push_back(node.get());
      SetFirstOrLastNodeAttr(node->GetOpDesc(), node_vec[0]->GetOpDesc());
      domi::TaskDef task_def = {};
      // do gen task for this node, and get task args from task
      if (SetTaskArgsAttr(node, task_context, task_def) != SUCCESS) {
        return FAILED;
      }
      nodes_task_defs.push_back(task_def);
    }
    int64_t scope_id = ScopeAllocator::Instance().AllocateSkpScopeId();
    fusion_nodes_map.emplace(scope_id, nodes);
    scope_task_defs_map.emplace(scope_id, nodes_task_defs);
  }
  if (fusion_nodes_map.empty()) {
    return SUCCESS;
  }

  return DoTaskFusion(fusion_nodes_map, scope_task_defs_map, task_defs);
}

Status SuperkernelTaskBuilder::SetTaskArgsAttr(const ge::NodePtr &node, TaskBuilderContext &task_context,
                                               domi::TaskDef &task_def) {
  task_def.set_stream_id(task_context.stream_id);
  if (TaskBuilder::DoGenerateTask(*node, task_context, task_def) != SUCCESS) {
    return FAILED;
  }
  // set args attr
  vector<int64_t> task_args_vec;
  if (task_def.type() == static_cast<uint32_t>(RT_MODEL_TASK_ALL_KERNEL)) {
    domi::KernelDefWithHandle *kernel_def_with_handle = task_def.mutable_kernel_with_handle();
    FE_CHECK_NOTNULL(kernel_def_with_handle);
    uint32_t args_size = kernel_def_with_handle->args_size();
    const void *args = reinterpret_cast<const void*>(kernel_def_with_handle->args().c_str());
    FE_CHECK_NOTNULL(args);
    ConvertArgsToVec(args, args_size, task_args_vec);
  } else if (task_def.type() == static_cast<uint32_t>(RT_MODEL_TASK_KERNEL)) {
    domi::KernelDef *kernel_def = task_def.mutable_kernel();
    FE_CHECK_NOTNULL(kernel_def);
    uint32_t args_size = kernel_def->args_size();
    const void *args = reinterpret_cast<const void*>(kernel_def->args().c_str());
    FE_CHECK_NOTNULL(args);
    ConvertArgsToVec(args, args_size, task_args_vec);
  } else {
    FE_LOGE("The task type[%u] of node[%s, %s] is invalid.", task_def.type(),
            node->GetName().c_str(), node->GetType().c_str());
    return FAILED;
  }

  (void)ge::AttrUtils::SetListInt(node->GetOpDesc(), kAttrTaskArgs, task_args_vec);
  FE_LOGD("Set task args[%s] for node[%s, %s].", StringUtils::IntegerVecToString(task_args_vec).c_str(),
          node->GetName().c_str(), node->GetType().c_str());
  return SUCCESS;
}

Status SuperkernelTaskBuilder::DoTaskFusion(const ScopeNodeIdMap &fusion_nodes_map,
                                            const std::map<int64_t, std::vector<domi::TaskDef>> &scope_task_defs_map,
                                            std::vector<domi::TaskDef> &task_defs) {
  OpStoreAdapterPtr op_store_adapter =
          OpStoreAdapterManager::Instance(AI_CORE_NAME).GetOpStoreAdapter(EN_IMPL_HW_TBE);
  FE_CHECK_NOTNULL(op_store_adapter);
  CompileResultMap compile_ret_map;
  Status status = op_store_adapter->TaskFusion(fusion_nodes_map, compile_ret_map);
  if (status != SUCCESS) {
    return FAILED;
  }
  // parse json file, and set attr on first node
  for (const std::pair<int64_t, std::vector<ge::Node *>> &nodes_pair : fusion_nodes_map) {
    ge::Node *first_node = nodes_pair.second[0];
    auto iter = compile_ret_map.find(nodes_pair.first);
    if (iter == compile_ret_map.end() || iter->second.empty()) {
      FE_LOGE("Failed to find json file after task fusion for node[%s, %s].",
              first_node->GetName().c_str(), first_node->GetType().c_str());
      return FAILED;
    }

    // clear buffer attr
    for (const ge::Node *node : nodes_pair.second) {
      if (node == nullptr) {
        continue;
      }
      (void)node->GetOpDesc()->DelAttr(ge::ATTR_NAME_TBE_KERNEL_BUFFER);
      (void)node->GetOpDesc()->DelAttr(ge::ATTR_NAME_TBE_KERNEL_NAME);
      (void)node->GetOpDesc()->DelExtAttr(ge::OP_EXTATTR_NAME_TBE_KERNEL);
    }
    FE_LOGD("Task fusion json file of node[%s, %s] is [%s].",
            first_node->GetName().c_str(), first_node->GetType().c_str(), iter->second[0].json_file_path.c_str());
    TbeJsonFileParsePtr parse_ptr = nullptr;
    FE_MAKE_SHARED(parse_ptr = std::make_shared<TbeJsonFileParse>(*first_node),
            return fe::OP_COMPILER_MAKE_SHARED_FAILED);
    FE_CHECK_NOTNULL(parse_ptr);
    if (parse_ptr->PackageTvmJsonInfo(iter->second[0]) != SUCCESS) {
      FE_LOGE("PackageTvmJsonInfo failed for node[%s, %s].", first_node->GetName().c_str(),
              first_node->GetType().c_str());
      return FAILED;
    }

    auto task_iter = scope_task_defs_map.find(nodes_pair.first);
    if (task_iter == scope_task_defs_map.end()) {
      FE_LOGE("Failed to find task def after task fusion for node[%s, %s].",
              first_node->GetName().c_str(), first_node->GetType().c_str());
      return FAILED;
    }

    domi::TaskDef task_def = task_iter->second[0];
    TaskBuilder::StartKernelFusion(first_node->GetOpDesc(), task_def.stream_id(), task_defs);
    if (FillupFusionTask(first_node->GetOpDesc(), task_def) != SUCCESS) {
      return FAILED;
    }
    task_defs.push_back(task_def);
    TaskBuilder::EndKernelFusion(first_node->GetOpDesc(), task_def.stream_id(), task_defs);
  }

  return SUCCESS;
}

Status SuperkernelTaskBuilder::FillupFusionTask(const ge::OpDescPtr &op_desc, domi::TaskDef &task_def) {
  std::string attr_val_kernel_name;
  (void)ge::AttrUtils::GetStr(op_desc, kKernelName, attr_val_kernel_name);
  domi::KernelDef *kernel_def = task_def.mutable_kernel();
  FE_CHECK_NOTNULL(kernel_def);
  kernel_def->set_kernel_name(attr_val_kernel_name);
  FE_LOGD("Set kernel_name[%s] for the kernel_def of node[%s, %s].",
          attr_val_kernel_name.c_str(), op_desc->GetName().c_str(), op_desc->GetType().c_str());
  kernel_def->clear_args();
  kernel_def->clear_args_size();
  FE_LOGD("Set kernel_name[%s] for the kernel_def of node[%s, %s].",
          attr_val_kernel_name.c_str(), op_desc->GetName().c_str(), op_desc->GetType().c_str());
  return SUCCESS;
}
}

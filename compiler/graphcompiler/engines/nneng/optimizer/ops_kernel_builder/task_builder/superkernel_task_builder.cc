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
#include "common/fe_gentask_utils.h"
#include "ops_kernel_builder/task_builder/task_builder.h"
#include "adapter/common/op_store_adapter_manager.h"
#include "graph_optimizer/json_parser/tbe_json_parse.h"
#include "graph/compute_graph.h"
#include "graph/utils/attr_utils.h"
#include "graph/op_kernel_bin.h"
#include "graph/debug/ge_attr_define.h"
#include "runtime/stream.h"
#include "graph/args_format_desc.h"
#include "adapter/tbe_adapter/kernel_launch/tbe_kernel_launch.h"
#include "register/op_ext_gentask_registry.h"
#include <securec.h>


namespace fe {
namespace {
const std::string kAttrHasDoneSkp = "_has_done_skp";
const std::string kAttrTaskArgs = "_task_args";
const size_t kMinSPKSize = 1;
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
              first_node->GetNamePtr(), first_node->GetTypePtr());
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
  return SUCCESS;
}

Status SuperkernelTaskBuilder::DoSubKernelCompile(ge::ComputeGraphPtr &sub_graph) {
  std::vector<ge::NodePtr> buff_fus_compile_failed_nodes;
  CompileInfoParam compile_info(buff_fus_compile_failed_nodes);
  auto sub_nodes = sub_graph->GetAllNodes();
  for (auto &sub_node : sub_nodes) {
    int64_t imply_type = -1;
    if (!ge::AttrUtils::GetInt(sub_node->GetOpDesc(), FE_IMPLY_TYPE, imply_type)) {
      FE_LOGD("[Node %s type %s] is not aicore op, imply_type[%ld], will be skipped.",
               sub_node->GetName().c_str(), sub_node->GetType().c_str(), imply_type);
      continue;
    }
    (void)sub_node->GetOpDesc()->DelAttr("_kernelname");
    (void)sub_node->GetOpDesc()->DelAttr("superkernel_kernelname");
    std::vector<ge::Node *> sub_node_tmp;
    sub_node_tmp.emplace_back(sub_node.get());
    compile_info.fusion_nodes_map.emplace(ScopeAllocator::Instance().AllocateNegScopeId(), sub_node_tmp);
  }
  OpStoreAdapterPtr op_store_adapter =
        OpStoreAdapterManager::Instance(AI_CORE_NAME).GetOpStoreAdapter(EN_IMPL_HW_TBE);
  FE_CHECK_NOTNULL(op_store_adapter);
  FE_LOGI("Start to DoSubKernelCompile, sub node size[%zu].", sub_nodes.size());
  Status status = op_store_adapter->CompileOp(compile_info);
  if (status != SUCCESS) {
    return FAILED;
  }
  for (auto &fusion_item : compile_info.fusion_nodes_map) {
    int64_t scope_id = fusion_item.first;
    ge::Node &node = *((fusion_item.second)[0]);
    ge::OpDescPtr op_desc_ptr = node.GetOpDesc();
    // find the json file path according to scope id
    CompileResultMap::const_iterator json_iter = compile_info.compile_ret_map.find(scope_id);
    if (json_iter == compile_info.compile_ret_map.cend() || json_iter->second.empty()) {
      REPORT_FE_ERROR("[SPK][Compile][CompOpGetTvmJsInfo] Node[%s, %s]: json file of scopeId %ld is not found.",
                      op_desc_ptr->GetName().c_str(), op_desc_ptr->GetType().c_str(), scope_id);
      return FAILED;
    }

    // package tvm json info
    TbeJsonFileParsePtr parse_ptr = nullptr;
    FE_MAKE_SHARED(parse_ptr = std::make_shared<TbeJsonFileParse>(node), return FAILED);
    if (parse_ptr->PackageTvmJsonInfo(json_iter->second[0]) != SUCCESS) {
      REPORT_FE_ERROR("[SPK][Compile][CompOpGetTvmJsInfo] Node[%s, %s]: fail to package tvm json info.",
                      op_desc_ptr->GetName().c_str(), op_desc_ptr->GetType().c_str());
      return FAILED;
    }
  }
  return SUCCESS;
}

Status SuperkernelTaskBuilder::DoSuperKernelCompile(const ge::Node &parent_node, const ScopeNodeIdMap &fusion_nodes_map) {
  OpStoreAdapterPtr op_store_adapter =
          OpStoreAdapterManager::Instance(AI_CORE_NAME).GetOpStoreAdapter(EN_IMPL_HW_TBE);
  FE_CHECK_NOTNULL(op_store_adapter);
  FE_LOGD("Start to DoSuperKernelCompile.");
  CompileResultMap compile_ret_map;
  Status status = op_store_adapter->SuperKernelCompile(fusion_nodes_map, compile_ret_map);
  if (status != SUCCESS) {
    return FAILED;
  }
  // parse json file, and set attr on first node
  for (const std::pair<int64_t, std::vector<ge::Node *>> &nodes_pair : fusion_nodes_map) {
    auto iter = compile_ret_map.find(nodes_pair.first);
    if (iter == compile_ret_map.end() || iter->second.empty()) {
      FE_LOGE("Failed to find json file after task fusion for node[%s, %s].",
              parent_node.GetName().c_str(), parent_node.GetType().c_str());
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
    FE_LOGD("Super kernel json file of node[%s, %s] is [%s].",
            parent_node.GetName().c_str(), parent_node.GetType().c_str(), iter->second[0].json_file_path.c_str());
    TbeJsonFileParsePtr parse_ptr = nullptr;
    ge::Node *parent_node_ptr = const_cast<ge::Node *>(&parent_node);
    FE_MAKE_SHARED(parse_ptr = std::make_shared<TbeJsonFileParse>(*parent_node_ptr), return FAILED);
    FE_CHECK_NOTNULL(parse_ptr);
    if (parse_ptr->PackageTvmJsonInfo(iter->second[0]) != SUCCESS) {
      FE_LOGE("PackageTvmJsonInfo failed for node[%s, %s].", parent_node.GetName().c_str(),
              parent_node.GetType().c_str());
      return FAILED;
    }
  }
  return SUCCESS;
}

bool GetSubGraphByNode(const ge::Node &node, ge::ComputeGraphPtr &sub_graph) {
  sub_graph = node.GetOpDesc()->TryGetExtAttr("_sk_sub_graph", sub_graph);
  return sub_graph != nullptr;
}

Status GetArgFormat(std::vector<domi::TaskDef> &tasks, std::string &args_format) {
  args_format = "";
  for (auto &task_temp : tasks) {
    domi::KernelContext *kernel_context = nullptr;
    if (task_temp.type() == RT_MODEL_TASK_KERNEL) {
      auto kernel_def = task_temp.mutable_kernel();
      FE_CHECK_NOTNULL(kernel_def);
      kernel_context = kernel_def->mutable_context();
    } else if (task_temp.type() == RT_MODEL_TASK_ALL_KERNEL) {
      auto kernel_with_handle = task_temp.mutable_kernel_with_handle();
      FE_CHECK_NOTNULL(kernel_with_handle);
      kernel_context = kernel_with_handle->mutable_context();
    }
    FE_CHECK_NOTNULL(kernel_context);
    args_format = kernel_context->args_format();
    FE_LOGD("GetArgFormat %s ", args_format.c_str());
  }
  return SUCCESS;
}

Status GetArgFormatV2(domi::TaskDef &task_temp, std::string &args_format) {
  args_format = "";
  domi::KernelContext *kernel_context = nullptr;
  if (task_temp.type() == RT_MODEL_TASK_KERNEL) {
    auto kernel_def = task_temp.mutable_kernel();
    FE_CHECK_NOTNULL(kernel_def);
    kernel_context = kernel_def->mutable_context();
  } else if (task_temp.type() == RT_MODEL_TASK_ALL_KERNEL) {
    auto kernel_with_handle = task_temp.mutable_kernel_with_handle();
    FE_CHECK_NOTNULL(kernel_with_handle);
    kernel_context = kernel_with_handle->mutable_context();
  }
  FE_CHECK_NOTNULL(kernel_context);
  args_format = kernel_context->args_format();
  FE_LOGI("GetArgFormat %s ", args_format.c_str());
  return SUCCESS;
}

uint64_t GetAtomicStubFuncId() {
  static std::atomic<uint64_t> global_cmo_id(1);
  return global_cmo_id.fetch_add(1, std::memory_order_relaxed);
}

std::string GetUniqueGraphIdForNode(const ge::OpDescPtr &super_kernel_op_desc) {
  string session_graph_id = "";
  string atomic_id = std::to_string(GetAtomicStubFuncId());
  if (ge::AttrUtils::GetStr(super_kernel_op_desc, ge::ATTR_NAME_SESSION_GRAPH_ID, session_graph_id) && !session_graph_id.empty()) {
    return atomic_id + "_" + session_graph_id + "_" + super_kernel_op_desc->GetName();
  } else {
    return atomic_id + "_" + super_kernel_op_desc->GetName();
  }
}

Status GenTaskForSuperKernel(const ge::Node &node, std::vector<std::vector<domi::TaskDef>> &subTasks,
        const std::vector<ge::Node *> &sub_nodes, std::vector<domi::TaskDef> &tasks) {
  // 获取 super_kernel_args_format
  std::string super_kernel_args_format;
  const auto super_kernel_op_desc = node.GetOpDesc();
  auto shared_node = const_cast<ge::Node *>(&node)->shared_from_this();
  if (sub_nodes.size() < kMinSPKSize) {
    FE_LOGE("sub_nodes:%zu is invalid", sub_nodes.size());
    return FAILED;
  }
  // 添加首个ffts同步地址
  std::string super_kernel_first_addr = "{ffts_addr}";
  auto first_node = const_cast<ge::Node *>(sub_nodes[0])->shared_from_this();
  (void)ge::ArgsFormatDesc::ConvertToSuperKernelArgFormat(
            shared_node, first_node, super_kernel_first_addr, super_kernel_args_format);
  for (uint32_t i = 0; i < subTasks.size(); ++i) {
    const auto sub_kernel_op_desc = sub_nodes[i]->GetOpDesc();
    std::string sub_arg_format;
    auto sub_node = const_cast<ge::Node *>(sub_nodes[i])->shared_from_this();
    for(auto &single_task : subTasks[i]) {
      GetArgFormatV2(single_task, sub_arg_format);
      if (sub_arg_format.empty()) {
        continue;
      }
      auto ret = ge::ArgsFormatDesc::ConvertToSuperKernelArgFormat(
          shared_node, sub_node, sub_arg_format, super_kernel_args_format);
      if (ret != SUCCESS) {
        return FAILED;
      }
    }
  }
  FE_LOGI("Node[%s, %s] full argsformat is [%s].", super_kernel_op_desc->GetNamePtr(),
          super_kernel_op_desc->GetTypePtr(), super_kernel_args_format.c_str());

  // taskdef 拼接
  std::vector<domi::TaskDef> all_tasks;
  for (auto &task : subTasks) {
    std::vector<domi::TaskDef> task_temps(task.begin(), task.end());
    for (auto &task_temp : task_temps) {
      all_tasks.insert(all_tasks.end(), task_temp);
    }
  }
  uint32_t args_size_total = 8; // ffts_addr
  domi::KernelDef *kernel_def_tmp = nullptr;
  for (auto &task_arg : all_tasks) {
    uint32_t args_size;
    if (task_arg.type() != static_cast<uint32_t>(RT_MODEL_TASK_KERNEL)) {
      FE_LOGD("The task type[%u] is not aicore task.", task_arg.type());
      continue;
    }
    kernel_def_tmp = task_arg.mutable_kernel();
    FE_CHECK_NOTNULL(kernel_def_tmp);
    args_size = kernel_def_tmp->args_size();
    args_size_total += args_size;
  }

  void *all_args_buff_total = (void *)malloc(args_size_total);
  FE_LOGD("SPK op[%s, %s] args_size_total:%u", super_kernel_op_desc->GetNamePtr(),
          super_kernel_op_desc->GetTypePtr(), args_size_total);

  if (all_args_buff_total == nullptr) {
    FE_LOGE("malloc fail, args_size:%u", args_size_total);
    return FAILED;
  }
  char tmp_buf[8] = {0x00};
  size_t tmp_buf_size = 8;
  if (memcpy_s((uint8_t *)all_args_buff_total, args_size_total,
                tmp_buf, tmp_buf_size != 0)) {
    FE_LOGE("memcpy first addr failed !");
    free(all_args_buff_total);
    return FAILED;
  }
  int32_t args_size_cur = 8;
  int32_t args_size = 0;
  if (all_tasks.size() < kMinSPKSize) {
    FE_LOGE("all tasks size:%zu is invalid", all_tasks.size());
    return FAILED;
  }
  domi::TaskDef superkernel_task_def = {};
  superkernel_task_def.set_stream_id(all_tasks[0].stream_id());
  for (auto &task_arg : all_tasks) {
    if (task_arg.type() != static_cast<uint32_t>(RT_MODEL_TASK_KERNEL)) {
      FE_LOGD("The task type[%u] is not aicore task.", task_arg.type());
      continue;
    }
    kernel_def_tmp = task_arg.mutable_kernel();
    FE_CHECK_NOTNULL(kernel_def_tmp);
    args_size = kernel_def_tmp->args_size();
    uint8_t sec_ret = 1;
    sec_ret = memcpy_s((uint8_t *)all_args_buff_total + args_size_cur, static_cast<size_t>(args_size_total),
                      kernel_def_tmp->args().data(), static_cast<size_t>(args_size));
    args_size_cur += args_size;

    if (sec_ret != 0) {
      FE_LOGE("memcpy_s fail.");
      free(all_args_buff_total);
      return FAILED;
    }
  }

  // Get block dim
  int32_t block_dim = -1;
  if (ge::AttrUtils::GetInt(super_kernel_op_desc, ge::TVM_ATTR_NAME_BLOCKDIM, block_dim)) {
    block_dim = static_cast<uint32_t>(block_dim);
    FE_LOGD("Get block dim[%d] of node[%s, %s]",
            block_dim, super_kernel_op_desc->GetNamePtr(), super_kernel_op_desc->GetTypePtr());
  }
  std::string stub_func;
  stub_func = GetUniqueGraphIdForNode(super_kernel_op_desc);
  FE_LOGD("Generate stub func[%s] of node[%s, %s]",
          stub_func.c_str(), super_kernel_op_desc->GetNamePtr(), super_kernel_op_desc->GetTypePtr());
  bool launchRel = TbeKernelLaunch::KernelLaunch(stub_func, block_dim, all_args_buff_total, args_size_total, nullptr,
                                                 superkernel_task_def);
  if (!launchRel) {
    FE_LOGE("Node[%s, %s] fill kernel def failed.", super_kernel_op_desc->GetNamePtr(),
            super_kernel_op_desc->GetTypePtr());
    return FAILED;
  }
  FE_LOGD("Node[%s, %s] ready to fill taskdef with argsformat [%s].", super_kernel_op_desc->GetNamePtr(),
          super_kernel_op_desc->GetTypePtr(), super_kernel_args_format.c_str());
  if (TaskBuilder::FillTaskDefAfterGenTask(super_kernel_op_desc, superkernel_task_def,
                                           super_kernel_args_format) != SUCCESS) {
    FE_LOGE("Node[%s, %s] fill super kernel task def fail, argsformat is [%s].", super_kernel_op_desc->GetNamePtr(),
          super_kernel_op_desc->GetTypePtr(), super_kernel_args_format.c_str());
    return FAILED;
  }
  superkernel_task_def.set_type(RT_MODEL_TASK_SUPER_KERNEL);
  tasks.emplace_back(superkernel_task_def);
  free(all_args_buff_total);
  FE_LOGI("Node[%s, %s] finish to gentask for superkernel.", super_kernel_op_desc->GetNamePtr(),
          super_kernel_op_desc->GetTypePtr());
  return SUCCESS;
}

Status SuperkernelTaskBuilder::GenerateSubKernelExtTask(const ge::Node &node, ge::RunContext &context,
    std::vector<domi::TaskDef> &task_defs) {
  bool reg_flag = false;
  FE_TIMECOST_START(GenerateOpExtTask);
  if (GenerateOpExtTask(node, false, task_defs, reg_flag) != SUCCESS) {
    REPORT_FE_ERROR("[GenTask][GenerateOpExtTask] Op[%s][%s] failed gen extra task.", 
                    node.GetNamePtr(), node.GetTypePtr());
    return FAILED;
  }
  FE_TIMECOST_END(GenerateOpExtTask, "GenerateOpExtTask.");
  return SUCCESS;
}

Status SuperkernelTaskBuilder::GenerateSuperKernelTask(const ge::Node &node, 
  ge::RunContext &context, std::vector<domi::TaskDef> &tasks) {
  FE_LOGI("Node[%s, %s] begin gen superkernel task for parentnode.", node.GetNamePtr(), node.GetTypePtr());
  ge::ComputeGraphPtr sub_graph = nullptr;
  if (!GetSubGraphByNode(node, sub_graph)) {
    FE_LOGE("Superkernel node[%s, %s] has no invalid subgragh.",
            node.GetNamePtr(), node.GetTypePtr());
    return FAILED;
  }
  TaskBuilderContext task_context;
  if (TaskBuilder::InitTaskContext(context, task_context) != SUCCESS) {
    REPORT_FE_ERROR("[GenTask][GenerateTask] Op[%s][%s] fail to init context.", 
                  node.GetNamePtr(), node.GetTypePtr());
    return FAILED;
  }
  ScopeNodeIdMap fusion_nodes_map;
  std::vector<ge::Node *> sub_nodes;
  std::vector<std::vector<domi::TaskDef>> sub_tasks;

  std::vector<ge::Node *> super_kernel_nodes;
  int64_t spk_id = 0;
  for (auto &sub_node : sub_graph->GetAllNodes()) {
    FE_LOGD("start to set attr _ascendc_superkernel_scope for node");
    int64_t imply_type = -1;
    if (!ge::AttrUtils::GetInt(sub_node->GetOpDesc(), FE_IMPLY_TYPE, imply_type)) {
      FE_LOGD("[Node %s type %s] is not aicore op, imply_type[%ld], will be skipped.",
        sub_node->GetName().c_str(), sub_node->GetType().c_str(), imply_type);
      continue;
    }
    int64_t spk_scope = static_cast<int64_t>(GetAtomicId());
    auto op_desc = sub_node->GetOpDesc();
    (void)ge::AttrUtils::SetInt(op_desc, "_ascendc_superkernel_scope", spk_scope);
    (void)ge::AttrUtils::SetInt(op_desc, "_ascendc_sp_sub_id", spk_id);
    FE_LOGW("Node[%s, %s] set attr _ascendc_superkernel_scope[%ld] and _ascendc_sp_sub_id[%ld].",
            op_desc->GetNamePtr(), op_desc->GetTypePtr(), spk_scope, spk_id);
    super_kernel_nodes.emplace_back(sub_node.get());
    ++spk_id;
  }

  for (auto &super_kernel_node : super_kernel_nodes) {
    (void)ge::AttrUtils::SetInt(super_kernel_node->GetOpDesc(), "_ascendc_sp_cnt", spk_id);
  }

  if (DoSubKernelCompile(sub_graph) != SUCCESS) {
    REPORT_FE_ERROR("[GenTask][GenerateTask] Op[%s][%s] compile subkernel failed.", node.GetNamePtr(), node.GetTypePtr());
    return FAILED;
  }
  for (auto &sub_node : sub_graph->GetAllNodes()) {
    int64_t imply_type = -1;
    if (!ge::AttrUtils::GetInt(sub_node->GetOpDesc(), FE_IMPLY_TYPE, imply_type)) {
      FE_LOGD("[Node %s type %s] is not aicore op, imply_type[%ld], will be skipped.",
              sub_node->GetName().c_str(), sub_node->GetType().c_str(), imply_type);
      continue;
    }
    std::vector<domi::TaskDef> tmp_tasks;
    if (TaskBuilder::GenerateKernelTask(*(sub_node.get()), task_context, tmp_tasks) != SUCCESS) {
      REPORT_FE_ERROR("[GenTask][GenerateTask] Op[%s][%s] failed gen task.", node.GetNamePtr(), node.GetTypePtr());
      return FAILED;
    }
    GenerateSubKernelExtTask(*(sub_node.get()), context, tmp_tasks);
    std::string sub_arg_format;
    GetArgFormat(tmp_tasks, sub_arg_format);
    FE_LOGI("sub_node[%s, %s] finish to gen sub tasks %zu, args_format %s",
      sub_node->GetNamePtr(), sub_node->GetTypePtr(), tmp_tasks.size(), sub_arg_format.c_str());
    sub_tasks.emplace_back(tmp_tasks);
    sub_nodes.emplace_back(sub_node.get());
  }
  int64_t spk_scope = -1;
  fusion_nodes_map.emplace(spk_scope, sub_nodes);
  if (DoSuperKernelCompile(node, fusion_nodes_map) != SUCCESS) {
    REPORT_FE_ERROR("[GenTask][GenerateTask] Op[%s][%s] compile superkernel failed.", node.GetNamePtr(), node.GetTypePtr());
    return FAILED;
  }
  if (GenTaskForSuperKernel(node, sub_tasks, sub_nodes, tasks) != SUCCESS) {
    REPORT_FE_ERROR("[GenTask][GenerateTask] Op[%s][%s] failed gen task.", node.GetNamePtr(), node.GetTypePtr());
    return FAILED;
  }
  FE_LOGI("Node[%s, %s] finish to gen superkernel task for parentnode.", node.GetNamePtr(), node.GetTypePtr());
  return SUCCESS;
}
}
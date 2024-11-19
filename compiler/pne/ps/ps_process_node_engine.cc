/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "pne/ps/ps_process_node_engine.h"

#include "common/debug/ge_log.h"
#include "common/model/ge_root_model.h"
#include "common/omg_util.h"
#include "graph/ge_context.h"
#include "graph/debug/ge_attr_define.h"
#include "external/ge/ge_api_types.h"
#include "pne/manager/process_node_engine_manager.h"
#include "common/util/error_manager/error_manager.h"
#include "exec_runtime/execution_runtime.h"
namespace ge {
namespace {
const std::string ATTR_NAME_SERVING_WORKER_LIST = "_serving_worker_list";
// the same enum is also defined in ps_model_builder.h, need modify synchronously
enum class EmbeddingGraphFlag {
  kLookupGraphFlag,      // lookup graph flag: only for reference
  kCollLookupGraphFlag,  // coll lookup graph flag: only for training
  kCollUpdateGraphFlag,  // coll update graph flag: only for training
  kExportGraphFlag,      // export graph flag
  kEvictGraphFlag,       // evict graph flag
  kImportGraphFlag,      // import graph flag
  kOtherFlag
};
}

const std::string &PsProcessNodeEngine::GetEngineName(const NodePtr &node_ptr) const {
  (void) node_ptr;
  return PNE_ID_PS;
}

Status PsProcessNodeEngine::BuildGraph(ComputeGraphPtr &compute_graph, PneModelPtr &model) {
  // build graph
  GE_CHK_STATUS_RET_NOLOG(NPUProcessNodeEngine::BuildGraph(compute_graph, model));

  auto ge_root_model = std::dynamic_pointer_cast<GeRootModel>(model);
  GE_CHECK_NOTNULL(ge_root_model);
  const auto &root_graph = ge_root_model->GetRootGraph();
  GE_CHECK_NOTNULL(root_graph);

  // get and set embedding graph flag
  const NodePtr embedding_identifier = FindFirstEmbeddingNode(root_graph);
  int32_t embedding_graph_flag = GetEmbeddingGraphFlag(embedding_identifier);
  (void)AttrUtils::SetInt(root_graph, ATTR_NAME_EMBEDDING_GRAPH_FLAG, embedding_graph_flag);
  GELOGI("embedding attr:%s value is %d, root_graph name = %s.",
         ATTR_NAME_EMBEDDING_GRAPH_FLAG.c_str(), embedding_graph_flag, root_graph->GetName().c_str());
  if ((embedding_graph_flag == static_cast<int32_t>(EmbeddingGraphFlag::kOtherFlag)) ||
      (embedding_graph_flag == static_cast<int32_t>(EmbeddingGraphFlag::kExportGraphFlag)) ||
      (embedding_graph_flag == static_cast<int32_t>(EmbeddingGraphFlag::kEvictGraphFlag)) ||
      (embedding_graph_flag == static_cast<int32_t>(EmbeddingGraphFlag::kImportGraphFlag))) {
    return SUCCESS;
  }

  if (embedding_graph_flag == static_cast<int32_t>(EmbeddingGraphFlag::kCollLookupGraphFlag)) {
    int32_t use_counter_filter = -1;
    GE_CHK_BOOL_RET_STATUS(
        AttrUtils::GetInt(embedding_identifier->GetOpDesc(), ATTR_NAME_USE_COUNTER_FILTER, use_counter_filter), FAILED,
        "Failed to get attr[%s] for op[%s].", ATTR_NAME_USE_COUNTER_FILTER.c_str(),
        embedding_identifier->GetName().c_str());
    GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(root_graph, ATTR_NAME_USE_COUNTER_FILTER, use_counter_filter),
                           FAILED, "Failed to set attr[%s], value[%d] for graph[%s].",
                           ATTR_NAME_USE_COUNTER_FILTER.c_str(), use_counter_filter, root_graph->GetName().c_str());
    GELOGI("embedding attr:%s value is %d, root_graph name = %s.",
           ATTR_NAME_MAX_KEY_NUM.c_str(), use_counter_filter, root_graph->GetName().c_str());
  }
  if ((embedding_graph_flag == static_cast<int32_t>(EmbeddingGraphFlag::kCollLookupGraphFlag)) ||
      (embedding_graph_flag == static_cast<int32_t>(EmbeddingGraphFlag::kLookupGraphFlag))) {
    std::vector<int32_t> serving_worker_list;
    GE_CHK_BOOL_RET_STATUS(AttrUtils::GetListInt(embedding_identifier->GetOpDesc(), ATTR_NAME_SERVING_WORKER_LIST,
                                                 serving_worker_list), FAILED, "Failed to get attr:%s for node:%s.",
                           ATTR_NAME_SERVING_WORKER_LIST.c_str(), embedding_identifier->GetName().c_str());
    GE_CHK_BOOL_RET_STATUS(AttrUtils::SetListInt(root_graph, ATTR_NAME_SERVING_WORKER_LIST, serving_worker_list),
                           FAILED, "Failed to set attr[%s] for graph[%s].",
                           ATTR_NAME_SERVING_WORKER_LIST.c_str(), root_graph->GetName().c_str());
  }
  // get and set max key num
  int32_t max_num = -1;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(embedding_identifier->GetOpDesc(), ATTR_NAME_MAX_KEY_NUM, max_num),
                         FAILED, "Failed to get attr[%s] for op[%s].", ATTR_NAME_MAX_KEY_NUM.c_str(),
                         embedding_identifier->GetName().c_str());
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(root_graph, ATTR_NAME_MAX_KEY_NUM, max_num),
                         FAILED, "Failed to set attr[%s], value[%d] for graph[%s].",
                         ATTR_NAME_MAX_KEY_NUM.c_str(), max_num, root_graph->GetName().c_str());
  GELOGI("Embedding attr:%s value is %d, root_graph name = %s.",
         ATTR_NAME_MAX_KEY_NUM.c_str(), max_num, root_graph->GetName().c_str());

  // get and set embedding dim
  int32_t embedding_dim = -1;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(embedding_identifier->GetOpDesc(), ATTR_NAME_EMBEDDING_DIM, embedding_dim),
                         FAILED, "Failed to get attr[%s] for op[%s].",
                         ATTR_NAME_EMBEDDING_DIM.c_str(), embedding_identifier->GetName().c_str());
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(root_graph, ATTR_NAME_EMBEDDING_DIM, embedding_dim),
                         FAILED, "Failed to set attr[%s], value[%d] for graph[%s].",
                         ATTR_NAME_EMBEDDING_DIM.c_str(), embedding_dim, root_graph->GetName().c_str());
  GELOGI("Embedding attr:%s value is %d, root_graph name = %s.",
         ATTR_NAME_EMBEDDING_DIM.c_str(), embedding_dim, root_graph->GetName().c_str());

  // get and set tag_id from node
  int32_t tag_id = -1;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(embedding_identifier->GetOpDesc(), ATTR_NAME_TAG_ID, tag_id),
                         FAILED, "Failed to get attr[%s] for op[%s].",
                         ATTR_NAME_TAG_ID.c_str(), embedding_identifier->GetName().c_str());
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(root_graph, ATTR_NAME_TAG_ID, tag_id),
                         FAILED, "Failed to set attr[%s], value[%d] for graph[%s].",
                         ATTR_NAME_TAG_ID.c_str(), tag_id, root_graph->GetName().c_str());
  GELOGI("Embedding attr:%s value is %d, root_graph name = %s.",
         ATTR_NAME_TAG_ID.c_str(), tag_id, root_graph->GetName().c_str());
  return SUCCESS;
}

Status PsProcessNodeEngine::OptimizeGraph(const std::vector<GeTensor> &inputs, ComputeGraphPtr &compute_graph) {
  (void) AttrUtils::SetBool(compute_graph, ATTR_NAME_NO_NEED_DYNAMIC_SHAPE_PARTITION, true);
  return NPUProcessNodeEngine::OptimizeGraph(inputs, compute_graph);
}

const NodePtr PsProcessNodeEngine::FindFirstEmbeddingNode(const ComputeGraphPtr &root_graph) const {
  // no need to check root_graph not nullptr
  static std::vector<std::string> embedding_nodes = {EMBEDDING_TABLE_FIND, EMBEDDING_TABLE_FIND_AND_INIT,
                                                     EMBEDDING_APPLY_ADAM, EMBEDDING_APPLY_ADAM_W,
                                                     EMBEDDING_APPLY_ADA_GRAD, EMBEDDING_APPLY_SGD,
                                                     EMBEDDING_APPLY_RMSPROP, EMBEDDING_APPLY_FTRL,
                                                     EMBEDDING_TABLE_EXPORT, EMBEDDING_TABLE_EVICT,
                                                     EMBEDDING_TABLE_IMPORT};
  for (const auto &node : root_graph->GetAllNodes()) {
    if (std::find(embedding_nodes.begin(), embedding_nodes.end(), node->GetType()) != embedding_nodes.end()) {
      GELOGD("Find embedding op:%s from root_graph:%s.", node->GetType().c_str(), root_graph->GetName().c_str());
      return node;
    }
  }
  return nullptr;
}

int32_t PsProcessNodeEngine::GetEmbeddingGraphFlag(const NodePtr &embedding_identifier) const {
  if (embedding_identifier == nullptr) {
    return static_cast<int32_t>(EmbeddingGraphFlag::kOtherFlag);
  }
  const auto op_type = embedding_identifier->GetType();
  if (op_type == EMBEDDING_TABLE_FIND) {
    return static_cast<int32_t>(EmbeddingGraphFlag::kLookupGraphFlag);
  }
  if (op_type == EMBEDDING_TABLE_FIND_AND_INIT) {
    return static_cast<int32_t>(EmbeddingGraphFlag::kCollLookupGraphFlag);
  }
  if (op_type == EMBEDDING_TABLE_EXPORT) {
    return static_cast<int32_t>(EmbeddingGraphFlag::kExportGraphFlag);
  }
  if (op_type == EMBEDDING_TABLE_EVICT) {
    return static_cast<int32_t>(EmbeddingGraphFlag::kEvictGraphFlag);
  }
  if ((op_type == EMBEDDING_TABLE_IMPORT) && (!ExecutionRuntime::IsSoc())) {
    return static_cast<int32_t>(EmbeddingGraphFlag::kImportGraphFlag);
  }
  if ((op_type == EMBEDDING_TABLE_IMPORT) && (ExecutionRuntime::IsSoc())) {
    return static_cast<int32_t>(EmbeddingGraphFlag::kOtherFlag);
  }
  return static_cast<int32_t>(EmbeddingGraphFlag::kCollUpdateGraphFlag);
}

REGISTER_PROCESS_NODE_ENGINE(PNE_ID_PS, PsProcessNodeEngine);
} // namespace ge

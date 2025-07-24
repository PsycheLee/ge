/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/passes/embedding_service_pass.h"

#include <numeric>
#include <algorithm>
#include "external/ge/ge_api_types.h"
#include "common/plugin/ge_util.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/ge_inner_error_codes.h"
#include "dflow/inc/data_flow/model/pne_model.h"
#include "graph/ge_context.h"
#include "graph/ge_local_context.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/op_desc_utils_ex.h"
#include "common/omg_util.h"
#include "mmpa/mmpa_api.h"
#include "exec_runtime/execution_runtime.h"
#include "register/optimization_option_registry.h"

namespace ge {
namespace {
  constexpr int32_t kDefaultExecuteTimes = 2;
  constexpr int32_t kMaxExecuteTimes = 16;
  constexpr int32_t kPsLookupModelMultiple = 2;
  constexpr int32_t kMinimalMultiDeviceRankSize = 2;
  constexpr int32_t kRemoteUpdateOpTableIdIndex = 0;
  constexpr int32_t kRemoteUpdateOpKeysIndex = 1;
  constexpr int32_t kRemoteUpdateOpValuesIndex = 2;
  constexpr int32_t kApplyAdamOpGradIndex = 7;
  constexpr int32_t kApplyAdamOpKeysIndex = 8;
  constexpr int32_t kApplyAdamOpGlobalStepIndex = 9;
  constexpr int32_t kApplyAdamWOpGradIndex = 8;
  constexpr int32_t kApplyAdamWOpKeysIndex = 9;
  constexpr int32_t kApplyAdamWOpGlobalStepIndex = 11;
  constexpr int32_t kApplyAdaGradOpGradIndex = 2;
  constexpr int32_t kApplyAdaGradOpKeysIndex = 3;
  constexpr int32_t kApplyAdaGradOpGlobalStepIndex = 4;
  constexpr int32_t kApplySgdOpGradIndex = 2;
  constexpr int32_t kApplySgdOpKeysIndex = 3;
  constexpr int32_t kApplySgdOpGlobalStepIndex = 4;
  constexpr int32_t kApplyRmspropOpGradIndex = 5;
  constexpr int32_t kApplyRmspropOpKeysIndex = 6;
  constexpr int32_t kApplyRmspropOpGlobalStepIndex = 7;
  constexpr int32_t kApplyFtrlOpGradIndex = 5;
  constexpr int32_t kApplyFtrlOpKeysIndex = 6;
  constexpr int32_t kApplyFtrlOpGlobalStepIndex = 7;
  constexpr int32_t kLookupTagId = 0;
  constexpr int32_t kUpdateTagId = 1;
  constexpr int32_t kRemoteUpdateTagIdOffset = 512;
  constexpr int32_t kRemoteUpdateGlobalStepIndex = 7;
  constexpr int32_t kDefaultRankSize = 256;
  constexpr int32_t kEmbeddingTableFindAndInitInputsSize = 2;
  constexpr int32_t kTableIdInputIndex = 0;
  constexpr int32_t kLookupOpKeysIndex = 1;
  // send or receive data in npu kernel
  constexpr int32_t kKernelInsideTransferType = 1;
  constexpr const char *kGroupNamePrefix = "_group_";
  constexpr int32_t kDefaultRankId = 0;
  constexpr int64_t kPsSegmentsShape = 512L;
  constexpr int32_t kDefaultInsertOption = 0;
  constexpr int32_t kMaxRankSizeForEs = 1600;
  constexpr const char *kTFGlobalStep = "global_step";
  constexpr const char *kTFGlobalStepCast = "tf_global_step_cast64";
  constexpr const char *kOpTagAttr = "tag";
  constexpr const char *kHcclWorldGroup = "hccl_world_group";
  constexpr const char *kUseCounterFilter = "use_counter_filter";
  constexpr const char *kEvictAllGatherGroup = "_set_evict_group_0";
  constexpr const char *kServingWorkerList = "_serving_worker_list";
  const std::string ATTR_NAME_PADDING_KEY = "_padding_key";
  const std::string ATTR_NAME_EMBEDDING_FLAGS = "_embedding_flags";
  const std::string FAKE_REMOTE_LOOKUP_UNIQUED = "FakeRemoteLookupUniqued";
  const int32_t kSaveStepIndex = 3;
}

Status EmbeddingServicePass::Run(ComputeGraphPtr graph) {
  GE_CHECK_NOTNULL(graph);
  GELOGI("Begin run EmbeddingServicePass, graph[%s] node size[%zu]", graph->GetName().c_str(),
         graph->GetAllNodesSize());
  GE_DUMP(graph, "BeforeEmbeddingServicePass");
  GE_CHK_GRAPH_STATUS_RET(graph->TopologicalSorting());
  GE_CHK_STATUS_RET_NOLOG(SetListAttrForEsOp(graph));
  GE_CHK_STATUS_RET_NOLOG(SetMaxNumAndExecuteTimes(graph));
  GE_CHK_STATUS_RET(ParseRankIdAndSize(), "Failed to get rank size and rank id from env");
  static int32_t tag_id = 0;
  static int32_t cur_lookup_tag_id = 0;
  static int32_t cur_update_tag_id = 0;
  static int32_t feature_mapping_id = 0;
  int32_t lookup_index = 1;
  for (const auto &node : graph->GetDirectNode()) {
    std::string type;
    GE_CHK_STATUS_RET_NOLOG(GetOriginalType(node, type));
    if ((type == EMBEDDING_TABLE_FIND) || (type == EMBEDDING_TABLE_FIND_AND_INIT) ||
        (type == FAKE_REMOTE_LOOKUP_UNIQUED)) {
      GE_CHK_STATUS_RET_NOLOG(BuildLookupSubgraph(graph, node, tag_id++, lookup_index++, cur_lookup_tag_id));
    } else if ((type == EMBEDDING_APPLY_ADAM) || (type == EMBEDDING_APPLY_ADA_GRAD) ||
               (type == EMBEDDING_APPLY_ADAM_W) || (type == EMBEDDING_APPLY_SGD) ||
               (type == EMBEDDING_APPLY_RMSPROP) || (type == EMBEDDING_APPLY_FTRL)) {
      GE_CHK_STATUS_RET_NOLOG(BuildUpdateSubgraph(graph, node, tag_id++, cur_update_tag_id));
    } else if ((type == EMBEDDING_TABLE_EXPORT) || (type == EMBEDDING_TABLE_EVICT) ||
               ((type == EMBEDDING_TABLE_IMPORT) && (!ExecutionRuntime::IsSoc()))) {
      GE_CHK_STATUS_RET_NOLOG(BuildSaveEvictSubgraph(graph, node));
    } else if (type == EMBEDDING_FEATURE_MAPPING_V2) {
      GE_CHK_STATUS_RET_NOLOG(SetStreamLabelForFM(node, feature_mapping_id++));
    } else if ((type == EMBEDDING_FEATURE_MAPPING_IMPORT) || (type == EMBEDDING_FEATURE_MAPPING_INSERT) ||
               (type == EMBEDDING_FEATURE_MAPPING_FILE_SIZE)) {
      (void)AttrUtils::SetBool(node->GetOpDesc(), ATTR_NO_NEED_CONSTANT_FOLDING, false);
    }
  }
  GE_CHK_STATUS_RET_NOLOG(LinkRemoteLookupAndUpdateNode(cur_lookup_tag_id, cur_update_tag_id));

  ge::EmbeddingServicePassManager::GetInstance().SetMaxNumLimit(-1);
  ge::EmbeddingServicePassManager::GetInstance().SetExecuteTimes(-1);
  ge::EmbeddingServicePassManager::GetInstance().SetEmbeddingDimLimit(-1);
  GE_DUMP(graph, "AfterEmbeddingServicePass");
  GELOGI("End run EmbeddingServicePass");
  return SUCCESS;
}

Status EmbeddingServicePass::ParseRankIdAndSize() {
  const char_t *rank_id_value = nullptr;
  MM_SYS_GET_ENV(MM_ENV_RANK_ID, rank_id_value);
  if (rank_id_value != nullptr) {
    (void)ConvertToInt32(rank_id_value, rank_id_);
    GE_CHECK_GE(rank_id_, 0);
  }
  const char_t *rank_size_value = nullptr;
  MM_SYS_GET_ENV(MM_ENV_RANK_SIZE, rank_size_value);
  if (rank_size_value != nullptr) {
    (void)ConvertToInt32(rank_size_value, rank_size_);
    GE_CHECK_GE(rank_size_, 1);
    GE_CHECK_LE(rank_size_, kMaxRankSizeForEs);
    if (rank_size_ >= kMinimalMultiDeviceRankSize) {
      ps_lookup_tag_id_gap_ = (rank_id_ / (rank_size_ / kPsLookupModelMultiple)) * (rank_size_ / kPsLookupModelMultiple);
    }
  }
  return SUCCESS;
}

Status EmbeddingServicePass::GetIntListAttrFromNode(NodePtr &node) {
  for (auto it = lookup_attr_int_map_.begin(); it != lookup_attr_int_map_.end(); ++it) {
    std::vector<int64_t> int_attrs;
    std::string attr = it->first;
    GE_CHK_BOOL_RET_STATUS(AttrUtils::GetListInt(node->GetOpDesc(), attr, int_attrs), FAILED,
                           "Failed to get attr[%s] from node[%s].", attr.c_str(),
                           node->GetName().c_str());
    int32_t table_id;
    GE_CHK_STATUS_RET(GetTableIdFromInput(node, kTableIdInputIndex, table_id),
                      "Failed to get table_id from %dth input of node[%s].",
                      kTableIdInputIndex, node->GetName().c_str());
    GELOGD("Success to get attr, table_id is %d, attr is %s, attr is %ld", table_id, attr.c_str(), int_attrs[0]);
    for (auto int_attr : int_attrs) {
      (void)it->second.insert({table_id, int_attr});
    }
  }
  return SUCCESS;
}

Status EmbeddingServicePass::GetIntListAttrFromInferNode(NodePtr &node) {
  for (auto it = infer_lookup_attr_int_map_.begin(); it != infer_lookup_attr_int_map_.end(); ++it) {
    std::vector<int64_t> int_attrs;
    std::string attr = it->first;
    GE_CHK_BOOL_RET_STATUS(AttrUtils::GetListInt(node->GetOpDesc(), attr, int_attrs), FAILED,
                           "Failed to get attr[%s] from node[%s].", attr.c_str(),
                           node->GetName().c_str());
    int32_t table_id;
    GE_CHK_STATUS_RET(GetTableIdFromInput(node, kTableIdInputIndex, table_id),
                      "Failed to get table_id from %dth input of node[%s].",
                      kTableIdInputIndex, node->GetName().c_str());
    GELOGD("Success to get attr, table_id is %d, attr is %s, attr value is %ld", table_id, attr.c_str(), int_attrs[0]);
    for (auto int_attr : int_attrs) {
      (void)it->second.insert({table_id, int_attr});
    }
  }
  return SUCCESS;
}

Status EmbeddingServicePass::GetStrListAttrFromNode(NodePtr &node) {
  for (auto it = lookup_attr_str_map_.begin(); it != lookup_attr_str_map_.end(); ++it) {
    std::vector<string> string_attrs;
    std::string attr = it->first;
    GE_CHK_BOOL_RET_STATUS(AttrUtils::GetListStr(node->GetOpDesc(), attr, string_attrs), FAILED,
                           "Failed to get attr[%s] from node[%s].", attr.c_str(),
                           node->GetName().c_str());
    int32_t table_id;
    GE_CHK_STATUS_RET(GetTableIdFromInput(node, kTableIdInputIndex, table_id),
                      "Failed to get table_id from %dth input of node[%s].",
                      kTableIdInputIndex, node->GetName().c_str());
    GELOGD("Success to get attr, table_id is %d, attr is %s, attr value is %s",
           table_id, attr.c_str(), string_attrs[0].c_str());
    for (auto str_attr : string_attrs) {
      (void)it->second.insert({table_id, str_attr});
    }
  }
  return SUCCESS;
}

Status EmbeddingServicePass::GetFloatListAttrFromNode(NodePtr &node) {
  for (auto it = lookup_attr_float_map_.begin(); it != lookup_attr_float_map_.end(); ++it) {
    std::vector<float32_t> float_attrs;
    std::string attr = it->first;
    GE_CHK_BOOL_RET_STATUS(AttrUtils::GetListFloat(node->GetOpDesc(), attr, float_attrs), FAILED,
                           "Failed to get attr[%s] from node[%s].", attr.c_str(),
                           node->GetName().c_str());
    int32_t table_id;
    GE_CHK_STATUS_RET(GetTableIdFromInput(node, kTableIdInputIndex, table_id),
                      "Failed to get table_id from %dth input of node[%s].",
                      kTableIdInputIndex, node->GetName().c_str());
    GELOGD("Success to get attr, table_id is %d, attr is %s, attr value is %f", table_id, attr.c_str(), float_attrs[0]);
    for (auto float_attr : float_attrs) {
      if (attr != "optimizer_params") {
        (void)it->second.insert({table_id, float_attr});
      } else {
        (void)optimizer_params_attr_[table_id].emplace_back(float_attr);
      }
    }
  }
  return SUCCESS;
}

Status EmbeddingServicePass::GetFloatListAttrFromInferNode(NodePtr &node) {
  for (auto it = infer_lookup_attr_float_map_.begin(); it != infer_lookup_attr_float_map_.end(); ++it) {
    std::vector<float32_t> float_attrs;
    std::string attr = it->first;
    GE_CHK_BOOL_RET_STATUS(AttrUtils::GetListFloat(node->GetOpDesc(), attr, float_attrs), FAILED,
                           "Failed to get attr[%s] from node[%s].", attr.c_str(),
                           node->GetName().c_str());
    int32_t table_id;
    GE_CHK_STATUS_RET(GetTableIdFromInput(node, kTableIdInputIndex, table_id),
                      "Failed to get table_id from %dth input of node[%s].",
                      kTableIdInputIndex, node->GetName().c_str());
    for (auto float_attr : float_attrs) {
      (void)it->second.insert({table_id, float_attr});
    }
  }
  return SUCCESS;
}

Status EmbeddingServicePass::SetIntListAttrForNode(NodePtr &node) {
  for (auto it = lookup_attr_int_map_.begin(); it != lookup_attr_int_map_.end(); ++it) {
    std::string attr = it->first;
    std::vector<int64_t> attr_vec;
    for (auto mm : it->second) {
      attr_vec.emplace_back(mm.second);
    }
    GE_CHK_BOOL_RET_STATUS(AttrUtils::SetListInt(node->GetOpDesc(), attr, attr_vec), FAILED,
                           "Failed to get attr[%s] from node[%s].", attr.c_str(),
                           node->GetName().c_str());
  }
  return SUCCESS;
}

Status EmbeddingServicePass::SetIntListAttrForInferNode(NodePtr &node) {
  for (auto it = infer_lookup_attr_int_map_.begin(); it != infer_lookup_attr_int_map_.end(); ++it) {
    std::string attr = it->first;
    std::vector<int64_t> attr_vec;
    for (auto mm : it->second) {
      attr_vec.emplace_back(mm.second);
    }
    GE_CHK_BOOL_RET_STATUS(AttrUtils::SetListInt(node->GetOpDesc(), attr, attr_vec), FAILED,
                           "Failed to get attr[%s] from node[%s].", attr.c_str(),
                           node->GetName().c_str());
  }
  return SUCCESS;
}

Status EmbeddingServicePass::SetStrListAttrForNode(NodePtr &node) {
  for (auto it = lookup_attr_str_map_.begin();
       it != lookup_attr_str_map_.end(); ++it) {
    std::string attr = it->first;
    std::vector<string> attr_vec;
    for (auto mm : it->second) {
      attr_vec.emplace_back(mm.second);
    }
    GE_CHK_BOOL_RET_STATUS(AttrUtils::SetListStr(node->GetOpDesc(), attr, attr_vec), FAILED,
                           "Failed to get attr[%s] from node[%s].", attr.c_str(),
                           node->GetName().c_str());
  }
  return SUCCESS;
}

Status EmbeddingServicePass::SetFloatListAttrForNode(NodePtr &node) {
  for (auto it = lookup_attr_float_map_.begin(); it != lookup_attr_float_map_.end(); ++it) {
    std::string attr = it->first;
    std::vector<float32_t> attr_vec;
    if (attr == "optimizer_params") {
      for (auto mm : optimizer_params_attr_) {
        attr_vec.emplace_back(mm.second[0]);
        attr_vec.emplace_back(mm.second[1]);
      }
      GE_CHK_BOOL_RET_STATUS(AttrUtils::SetListFloat(node->GetOpDesc(), attr, attr_vec), FAILED,
                             "Failed to set attr[%s] from node[%s].", attr.c_str(),
                             node->GetName().c_str());
      continue;
    }
    for (auto mm : it->second) {
      attr_vec.emplace_back(mm.second);
    }
    GE_CHK_BOOL_RET_STATUS(AttrUtils::SetListFloat(node->GetOpDesc(), attr, attr_vec), FAILED,
                           "Failed to set attr[%s] from node[%s].", attr.c_str(),
                           node->GetName().c_str());
  }
  return SUCCESS;
}

Status EmbeddingServicePass::SetFloatListAttrForInferNode(NodePtr &node) {
  for (auto it = infer_lookup_attr_float_map_.begin(); it != infer_lookup_attr_float_map_.end(); ++it) {
    std::string attr = it->first;
    std::vector<float32_t> attr_vec;
    for (auto mm : it->second) {
      attr_vec.emplace_back(mm.second);
    }
    GE_CHK_BOOL_RET_STATUS(AttrUtils::SetListFloat(node->GetOpDesc(), attr, attr_vec), FAILED,
                           "Failed to set attr[%s] from node[%s].", attr.c_str(),
                           node->GetName().c_str());
  }
  return SUCCESS;
}

Status EmbeddingServicePass::GetListAttrFromAdamNode(NodePtr &node) {
  for (auto it = opt_attr_map_.begin(); it != opt_attr_map_.end(); ++it) {
    std::vector<int64_t> int_attrs;
    std::string attr = it->first;
    GE_CHK_BOOL_RET_STATUS(AttrUtils::GetListInt(node->GetOpDesc(), attr, int_attrs), FAILED,
                           "Failed to get attr[%s] from node[%s].", attr.c_str(),
                           node->GetName().c_str());
    int32_t table_id;
    auto in_anchor = node->GetInDataAnchor(0);
    GE_CHECK_NOTNULL(in_anchor);
    auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(peer_out_anchor);
    auto table_id_node = peer_out_anchor->GetOwnerNode();
    GE_CHECK_NOTNULL(table_id_node);
    table_id_node = (table_id_node->GetType() == TABLE_TO_RESOURCE) ? table_id_node : node;
    GE_CHK_STATUS_RET(GetTableIdFromInput(table_id_node, kTableIdInputIndex, table_id),
                      "Failed to get table_id from %dth input of node[%s].",
                      kTableIdInputIndex, node->GetName().c_str());
    for (auto int_attr : int_attrs) {
      (void)it->second.insert({table_id, int_attr});
    }
    GELOGD("Success to get attr, table_id is %d, attr is %s, attr value is %ld", table_id, attr.c_str(), int_attrs[0]);
  }
  return SUCCESS;
}

Status EmbeddingServicePass::GetListAttrFromAdamWNode(NodePtr &node) {
  for (auto it = adamw_attr_map_.begin(); it != adamw_attr_map_.end(); ++it) {
    std::vector<int64_t> int_attrs;
    std::string attr = it->first;
    GE_CHK_BOOL_RET_STATUS(AttrUtils::GetListInt(node->GetOpDesc(), attr, int_attrs), FAILED,
                           "Failed to get attr[%s] from node[%s].", attr.c_str(),
                           node->GetName().c_str());
    int32_t table_id;
    auto in_anchor = node->GetInDataAnchor(0);
    GE_CHECK_NOTNULL(in_anchor);
    auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(peer_out_anchor);
    auto table_id_node = peer_out_anchor->GetOwnerNode();
    GE_CHECK_NOTNULL(table_id_node);
    table_id_node = (table_id_node->GetType() == TABLE_TO_RESOURCE) ? table_id_node : node;
    GE_CHK_STATUS_RET(GetTableIdFromInput(table_id_node, kTableIdInputIndex, table_id),
                      "Failed to get table_id from %dth input of node[%s].",
                      kTableIdInputIndex, node->GetName().c_str());
    for (auto int_attr : int_attrs) {
      (void)it->second.insert({table_id, int_attr});
    }
  }
  return SUCCESS;
}

Status EmbeddingServicePass::SetListAttrForAdamNode(NodePtr &node) {
  for (auto it = opt_attr_map_.begin(); it != opt_attr_map_.end(); ++it) {
    std::string attr = it->first;
    std::vector<int64_t> attr_vec;
    for (auto mm : it->second) {
      attr_vec.emplace_back(mm.second);
    }
    GE_CHK_BOOL_RET_STATUS(AttrUtils::SetListInt(node->GetOpDesc(), attr, attr_vec), FAILED,
                           "Failed to get attr[%s] from node[%s].", attr.c_str(),
                           node->GetName().c_str());
  }
  return SUCCESS;
}

Status EmbeddingServicePass::SetListAttrForAdamWNode(NodePtr &node) {
  for (auto it = adamw_attr_map_.begin(); it != adamw_attr_map_.end(); ++it) {
    std::string attr = it->first;
    std::vector<int64_t> attr_vec;
    for (auto mm : it->second) {
      attr_vec.emplace_back(mm.second);
    }
    GE_CHK_BOOL_RET_STATUS(AttrUtils::SetListInt(node->GetOpDesc(), attr, attr_vec), FAILED,
                           "Failed to get attr[%s] from node[%s].", attr.c_str(),
                           node->GetName().c_str());
  }
  return SUCCESS;
}

Status EmbeddingServicePass::GetListAttrFromOptimizerNode(NodePtr &node) {
  if (node->GetType() == EMBEDDING_APPLY_ADAM_W) {
    GE_CHK_STATUS_RET_NOLOG(GetListAttrFromAdamWNode((node)));
  } else {
    GE_CHK_STATUS_RET_NOLOG(GetListAttrFromAdamNode((node)));
  }
  return SUCCESS;
}

Status EmbeddingServicePass::SetListAttrForOptimizerNode(NodePtr &node) {
  if (node->GetType() == EMBEDDING_APPLY_ADAM_W) {
    GE_CHK_STATUS_RET_NOLOG(SetListAttrForAdamWNode((node)));
  } else {
    GE_CHK_STATUS_RET_NOLOG(SetListAttrForAdamNode((node)));
  }
  return SUCCESS;
}

Status EmbeddingServicePass::SetListAttrForEsOp(const ComputeGraphPtr &graph) {
  static std::vector<std::string> lookup_nodes = {EMBEDDING_TABLE_FIND_AND_INIT, FAKE_REMOTE_LOOKUP_UNIQUED};
  static std::vector<std::string> infer_lookup_nodes = {EMBEDDING_TABLE_FIND};
  static std::vector<std::string> update_nodes = {EMBEDDING_APPLY_ADAM, EMBEDDING_APPLY_ADAM_W,
                                                  EMBEDDING_APPLY_ADA_GRAD, EMBEDDING_APPLY_FTRL,
                                                  EMBEDDING_APPLY_SGD, EMBEDDING_APPLY_RMSPROP};
  std::vector<NodePtr> es_lookup_nodes;
  std::vector<NodePtr> es_infer_lookup_nodes;
  std::vector<NodePtr> es_update_nodes;
  for (auto &node : graph->GetDirectNode()) {
    if (std::find(lookup_nodes.begin(), lookup_nodes.end(), node->GetType()) != lookup_nodes.end()) {
      GE_CHK_STATUS_RET_NOLOG(GetIntListAttrFromNode(node));
      GE_CHK_STATUS_RET_NOLOG(GetStrListAttrFromNode(node));
      GE_CHK_STATUS_RET_NOLOG(GetFloatListAttrFromNode(node));
      es_lookup_nodes.emplace_back(node);
      continue;
    }
    if (std::find(infer_lookup_nodes.begin(), infer_lookup_nodes.end(), node->GetType()) != infer_lookup_nodes.end()) {
      GE_CHK_STATUS_RET_NOLOG(GetIntListAttrFromInferNode(node));
      GE_CHK_STATUS_RET_NOLOG(GetFloatListAttrFromInferNode(node));
      es_infer_lookup_nodes.emplace_back(node);
      continue;
    }
    if (std::find(update_nodes.begin(), update_nodes.end(), node->GetType()) != update_nodes.end()) {
      GE_CHK_STATUS_RET_NOLOG(GetListAttrFromOptimizerNode((node)));
      es_update_nodes.emplace_back(node);
      continue;
    }
  }
  for (auto &node : es_lookup_nodes) {
    GE_CHK_STATUS_RET_NOLOG(SetIntListAttrForNode(node));
    GE_CHK_STATUS_RET_NOLOG(SetStrListAttrForNode(node));
    GE_CHK_STATUS_RET_NOLOG(SetFloatListAttrForNode(node));
  }
  for (auto &node : es_infer_lookup_nodes) {
    GE_CHK_STATUS_RET_NOLOG(SetIntListAttrForInferNode(node));
    GE_CHK_STATUS_RET_NOLOG(SetFloatListAttrForInferNode(node));
  }
  for (auto &node : es_update_nodes) {
    GE_CHK_STATUS_RET_NOLOG(SetListAttrForOptimizerNode((node)));
  }
  return SUCCESS;
}

Status EmbeddingServicePass::GetLookupAttrsFromNode(const NodePtr &node, int32_t &max_num_limit,
                                                    int32_t &embedding_dim_limit) const {
  int32_t attr_max_num = -1;
  int32_t attr_embedding_dim = -1;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_MAX_KEY_NUM, attr_max_num), FAILED,
                         "Failed to get attr[%s] from node[%s].", ATTR_NAME_MAX_KEY_NUM.c_str(),
                         node->GetName().c_str());
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_EMBEDDING_DIM, attr_embedding_dim), FAILED,
                         "Failed to get attr[%s] from node[%s].", ATTR_NAME_EMBEDDING_DIM.c_str(),
                         node->GetName().c_str());
  GELOGD("Success to get max_key_num:%d and embedding_dim:%d from node:%s", attr_max_num, attr_embedding_dim,
         node->GetName().c_str());
  max_num_limit = max_num_limit < attr_max_num ? attr_max_num : max_num_limit;
  embedding_dim_limit = embedding_dim_limit < attr_embedding_dim ? attr_embedding_dim : embedding_dim_limit;
  return SUCCESS;
}

Status EmbeddingServicePass::SetMaxNumAndExecuteTimes(const ComputeGraphPtr &graph) const {
  int32_t max_num_limit = -1;
  int32_t embedding_dim_limit = -1;
  int32_t execute_times = 2;
  int32_t total_table_num = 0;
  bool user_set_execute_times_flag = false;
  static std::vector<std::string> embedding_nodes = {EMBEDDING_TABLE_FIND, EMBEDDING_TABLE_FIND_AND_INIT,
                                                     FAKE_REMOTE_LOOKUP_UNIQUED};
  for (const auto &node : graph->GetDirectNode()) {
    if (std::find(embedding_nodes.begin(), embedding_nodes.end(), node->GetType()) != embedding_nodes.end()) {
      total_table_num++;
      GE_CHK_STATUS_RET_NOLOG(GetLookupAttrsFromNode(node, max_num_limit, embedding_dim_limit));
      int32_t attr_execute_times = -1;
      if (AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_EXECUTE_TIMES, attr_execute_times)) {
        execute_times = attr_execute_times;
        user_set_execute_times_flag = true;
        GELOGD("Success to get execute_times:%d from node:%s", execute_times, node->GetName().c_str());
      }
    }
  }
  std::string option_execute_times;
  int32_t user_execute_times = 2;
  if (GetContext().GetOption(OPTION_EXECUTE_TIMES, option_execute_times) == GRAPH_SUCCESS) {
    (void) ConvertToInt32(option_execute_times, user_execute_times);
  }
  user_execute_times = (user_execute_times == -1) ? kDefaultExecuteTimes : user_execute_times;
  execute_times = user_set_execute_times_flag ? execute_times : user_execute_times;
  GE_CHECK_GE(execute_times, 1);
  // Hccl claims the stream num option can not exceed 8
  if (execute_times > kMaxExecuteTimes) {
    GELOGW("User set option execute_times, value exceeds 16, will limit to 16.");
    execute_times = kMaxExecuteTimes;
  }
  std::map<std::string, std::string> graph_options = GetThreadLocalContext().GetAllGraphOptions();
  int32_t num_per_stream = (total_table_num % execute_times != 0) ? total_table_num / execute_times + 1 :
                                                                  total_table_num / execute_times;
  GE_CHECK_GE(num_per_stream, 0);
  graph_options[OPTION_ES_MAX_REMOTEOP_NUM_PER_STREAM] = std::to_string(num_per_stream);
  graph_options[OPTION_EXECUTE_TIMES] = std::to_string(execute_times);
  GetThreadLocalContext().SetGraphOption(graph_options);
  ge::EmbeddingServicePassManager::GetInstance().SetMaxNumLimit(max_num_limit);
  ge::EmbeddingServicePassManager::GetInstance().SetEmbeddingDimLimit(embedding_dim_limit);
  ge::EmbeddingServicePassManager::GetInstance().SetExecuteTimes(execute_times);
  GELOGI("Success to get max_num_limit: %d and execute_times:%d", max_num_limit, execute_times);
  return SUCCESS;
}

Status EmbeddingServicePass::BuildLookupSubgraph(const ComputeGraphPtr &graph, const NodePtr &lookup_node,
                                                 const int32_t tag_id, const int32_t lookup_index,
                                                 int32_t &cur_lookup_tag_id) {
  int32_t execute_times = ge::EmbeddingServicePassManager::GetInstance().GetExecuteTimes();
  // PS lookup model parallel num: stream_num * 2 (temp)
  if (lookup_index <= execute_times) {
    int32_t ps_lookup_graph_num = ((lookup_node->GetType() == EMBEDDING_TABLE_FIND) || (rank_size_ == 1)) ? 1 : 2;
    for (int32_t lookup_instance_index = 0; lookup_instance_index < ps_lookup_graph_num; lookup_instance_index++) {
      ps_lookup_node_index_ = lookup_instance_index;
      NodePtr new_lookup_node;
      GE_CHK_STATUS_RET(AddLookupSubgraph(graph, lookup_node, new_lookup_node, tag_id),
                        "Failed to add lookup subgraph in graph:%s.", graph->GetName().c_str());
      GE_CHK_STATUS_RET(SetAttrForPsLookupNode(new_lookup_node, cur_lookup_tag_id,
                                               tag_id, lookup_instance_index),
                        "Failed to set attr for ps lookup node in graph:%s.", graph->GetName().c_str());
    }
  }
  // create new remote lookup node
  NodePtr new_remote_lookup_node = nullptr;
  GE_CHK_STATUS_RET(ReplaceLookupNode(graph, lookup_node, new_remote_lookup_node, tag_id),
                    "Failed to replace lookup node:%s in graph:%s.",
                    lookup_node->GetName().c_str(), graph->GetName().c_str());
  // set tag_id and stream label
  if ((lookup_node->GetType() != EMBEDDING_TABLE_FIND_AND_INIT) &&
      (lookup_node->GetType() != FAKE_REMOTE_LOOKUP_UNIQUED)) {
    GE_CHK_STATUS_RET(SetTagAndStreamForRemoteLookup(lookup_node, tag_id, cur_lookup_tag_id),
                      "Failed to replace lookup node:%s in graph:%s.",
                      lookup_node->GetName().c_str(), graph->GetName().c_str());
  } else {
    GE_CHECK_NOTNULL(new_remote_lookup_node);
    GE_CHK_STATUS_RET(SetTagAndStreamForRemoteLookup(new_remote_lookup_node, tag_id, cur_lookup_tag_id),
                      "Failed to replace lookup node:%s in graph:%s.",
                      lookup_node->GetName().c_str(), graph->GetName().c_str());
  }
  return SUCCESS;
}


Status EmbeddingServicePass::SetTagAndStreamForRemoteLookup(const NodePtr &new_remote_lookup_node, const int32_t tag_id,
                                                            int32_t &cur_lookup_tag_id) {
  int32_t execute_times = ge::EmbeddingServicePassManager::GetInstance().GetExecuteTimes();
  int32_t lookup_tag_id = cur_lookup_tag_id + tag_id % execute_times;
  // rely on rank_id, we append tag_id to a value
  lookup_tag_id += (tag_id % execute_times) * execute_times;
  if ((rank_size_ != 1) && (new_remote_lookup_node->GetType() != HCOMREMOTELOOKUP)) {
    lookup_tag_id += ps_lookup_tag_id_gap_;
  }
  // set tag attr
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(new_remote_lookup_node->GetOpDesc(), kOpTagAttr, lookup_tag_id), FAILED,
                         "Failed to set attr[%s] value[%d] for op[%s].",
                         kOpTagAttr, lookup_tag_id, new_remote_lookup_node->GetOpDesc()->GetName().c_str());
  GELOGI("Success to set tag_id value:%d for remote lookup op:%s", lookup_tag_id,
         new_remote_lookup_node->GetOpDesc()->GetName().c_str());

  // set stream label
  // if TFA not set attr execute_times, stream label will not be set
  if (ge::EmbeddingServicePassManager::GetInstance().GetExecuteTimes() != -1) {
    int32_t trans_tag_id = lookup_tag_id;
    if (rank_size_ != 1) {
      trans_tag_id -= ps_lookup_tag_id_gap_;
    }
    GE_CHK_STATUS_RET(SetRemoteLookupStreamLabel(new_remote_lookup_node, trans_tag_id),
                      "Failed to set stream label attr for node[%s].", new_remote_lookup_node->GetName().c_str());
  }
  return SUCCESS;
}

Status EmbeddingServicePass::CreateAndReplaceRemoteLookupNode(const ComputeGraphPtr &graph, const NodePtr &old_node,
                                                              NodePtr &new_node, const std::string &node_type,
                                                              const int32_t tag_id) {
  OpDescPtr old_op_desc = old_node->GetOpDesc();
  GE_CHECK_NOTNULL(old_op_desc);
  // get max num attr
  int32_t max_num = -1;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(old_op_desc, ATTR_NAME_MAX_KEY_NUM, max_num), FAILED,
                         "Failed to get attr[%s] from op[%s].", ATTR_NAME_MAX_KEY_NUM.c_str(),
                         old_op_desc->GetName().c_str());
  // create new op desc
  std::string node_name = node_type + "_" + std::to_string(tag_id);
  auto op_desc = MakeShared<OpDesc>(node_name, node_type);
  GE_CHECK_NOTNULL(op_desc);
  // copy input and output tensor desc from old node
  for (auto &input_desc : old_op_desc->GetAllInputsDesc()) {
    op_desc->AddInputDesc(input_desc);
  }
  for (auto &output_desc : old_op_desc->GetAllOutputsDesc()) {
    op_desc->AddOutputDesc(output_desc);
  }
  // insert new output tensor desc
  op_desc->AddOutputDesc(GeTensorDesc(GeShape({max_num}), FORMAT_ND, DT_INT64));
  op_desc->AddOutputDesc(GeTensorDesc(GeShape({1}), FORMAT_ND, DT_INT64));
  op_desc->AddOutputDesc(GeTensorDesc(GeShape({kPsSegmentsShape}), FORMAT_ND, DT_INT64));
  op_desc->AddOutputDesc(GeTensorDesc(GeShape({1}), FORMAT_ND, DT_INT64));
  // add new node to graph
  new_node = graph->AddNode(op_desc);
  GE_CHECK_NOTNULL(new_node);
  // generate inputs_map and outputs_map between new node and old node
  std::vector<int32_t> inputs_map(old_node->GetAllInAnchors().size());
  std::iota(inputs_map.begin(), inputs_map.end(), 0);
  std::vector<int32_t> outputs_map(old_node->GetAllOutAnchors().size());
  std::iota(outputs_map.begin(), outputs_map.end(), 0);
  // replace node anchors
  GE_CHK_STATUS_RET(GraphUtils::ReplaceNodeAnchors(new_node, old_node, inputs_map, outputs_map),
                    "Failed to replace node anchors, old op[%s], new op[%s].", old_node->GetName().c_str(),
                    new_node->GetName().c_str());
  GE_CHK_STATUS_RET(SetAttrForRemoteLookup(new_node, old_op_desc, op_desc),
                    "Failed to set embedding attr for op[%s].", new_node->GetName().c_str());
  // remove old node from graph
  GE_CHK_STATUS_RET(graph->RemoveNode(old_node),
                    "Remove old node[%s] from graph[%s] failed.",
                    old_node->GetName().c_str(), graph->GetName().c_str());
  GELOGD("Success to add node[%s] to graph[%s], in data anchor num:%zu, out data anchor num:%zu.",
         new_node->GetName().c_str(), graph->GetName().c_str(),
         new_node->GetAllInDataAnchors().size(), new_node->GetAllOutDataAnchors().size());
  return SUCCESS;
}

Status EmbeddingServicePass::SetRemoteLookupStreamLabel(const NodePtr &new_node, const int32_t tag_id) const {
  if (new_node->GetType() == HCOMREMOTELOOKUP) {
    GELOGI("No need to ste stream label for node:%s", new_node->GetName().c_str());
    return SUCCESS;
  }
  int32_t execute_times = ge::EmbeddingServicePassManager::GetInstance().GetExecuteTimes();
  string stream_label = "es_stream" + std::to_string(tag_id % execute_times);
  if (rank_size_ != 1) {
    stream_label += std::to_string((rank_id_ / (rank_size_ / kPsLookupModelMultiple)) * rank_size_);
  }
  GE_CHK_STATUS_RET(SetStreamLabel(new_node, stream_label),
                    "Failed to set stream label:%s to node:%s(%s).", stream_label.c_str(),
                    new_node->GetName().c_str(), new_node->GetType().c_str());
  GELOGI("Success to set stream label:%s to node:%s(%s)", stream_label.c_str(),
         new_node->GetName().c_str(), new_node->GetType().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::SetAttrForRemoteLookup(NodePtr &new_node, const OpDescPtr &old_op_desc,
                                                    const OpDescPtr &op_desc) {
  // set embedding attr
  // here no need to set tag_id, we will set tag_id for remote lookup in the end
  GE_CHK_STATUS_RET(SetEmbeddingAttr(old_op_desc, op_desc, 0),
                    "Failed to set embedding attr for op[%s].", new_node->GetName().c_str());
  // for remoteLookup, set use_counter_filter attr
  // only for HCCL, no use now
  int32_t use_counter_filter = -1;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(old_op_desc, ATTR_NAME_USE_COUNTER_FILTER, use_counter_filter), FAILED,
                         "Failed to get attr[%s] from op[%s].",
                         ATTR_NAME_MAX_KEY_NUM.c_str(), old_op_desc->GetName().c_str());
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, kUseCounterFilter, use_counter_filter), FAILED,
                         "Failed to set attr[%s] value[%d] for op[%s].",
                         kUseCounterFilter, use_counter_filter, op_desc->GetName().c_str());
  constexpr const char *kOpFlagAttr = "flags";
  int32_t flags = use_counter_filter;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, kOpFlagAttr, flags), FAILED,
                         "Failed to set attr[%s] value[%d] for op[%s].",
                         kOpFlagAttr, flags, op_desc->GetName().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::SetEmbeddingAttr(const OpDescPtr &old_op_desc, const OpDescPtr &op_desc,
                                              const int32_t tag_id, int32_t embedding_dim) const {
  // get embedding_dim
  if (embedding_dim == -1) {
    GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(old_op_desc, ATTR_NAME_EMBEDDING_DIM, embedding_dim), FAILED,
                           "Failed to get attr[%s] from op[%s].",
                           ATTR_NAME_EMBEDDING_DIM.c_str(), old_op_desc->GetName().c_str());
  }
  // set process node engines
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(op_desc, ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_NPU), FAILED,
                         "Failed to set attr[%s] value[%s] for op[%s].",
                         ATTR_NAME_PROCESS_NODE_ENGINE_ID.c_str(), PNE_ID_NPU.c_str(), op_desc->GetName().c_str());
  GELOGD("Success to set[%s] value[%s] for op[%s].",
         ATTR_NAME_PROCESS_NODE_ENGINE_ID.c_str(), PNE_ID_NPU.c_str(), op_desc->GetName().c_str());
  // set tag attr
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, kOpTagAttr, tag_id), FAILED,
                         "Failed to set attr[%s] value[%d] for op[%s].",
                         kOpTagAttr, tag_id, op_desc->GetName().c_str());
  GELOGI("Success to set tag_id value:%d for op:%s", tag_id, op_desc->GetName().c_str());
  // set insert_option attr
  constexpr const char *kOpInsertFlagAttr = "insert_flag";
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, kOpInsertFlagAttr, kDefaultInsertOption), FAILED,
                         "Failed to set attr[%s] value[%d] for op[%s].",
                         kOpInsertFlagAttr, kDefaultInsertOption, op_desc->GetName().c_str());
  // set max_num attr
  int32_t max_num = ge::EmbeddingServicePassManager::GetInstance().GetMaxNumLimit();
  constexpr const char *kOpMaxNumAttr = "max_num";
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, kOpMaxNumAttr, max_num), FAILED,
                         "Failed to set attr[%s] value[%d] for op[%s].",
                         kOpMaxNumAttr, max_num, op_desc->GetName().c_str());
  // set max embedding dim
  int32_t max_embedding_dim = ge::EmbeddingServicePassManager::GetInstance().GetEmbeddingDimLimit();
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, ATTR_NAME_EMBEDDING_DIM, max_embedding_dim), FAILED,
                         "Failed to set attr:%s value:%d for node:%s.",
                         ATTR_NAME_EMBEDDING_DIM.c_str(), max_embedding_dim, op_desc->GetName().c_str());
  // set embedding_dim attr
  constexpr const char *kOpEmbeddingDimAttr = "embedding_dim";
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, kOpEmbeddingDimAttr, embedding_dim), FAILED,
                         "Failed to set attr[%s] value[%d] for op[%s].",
                         kOpEmbeddingDimAttr, embedding_dim, op_desc->GetName().c_str());
  // set group attr
  constexpr const char *kOpGroupAttr = "group";
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(op_desc, kOpGroupAttr, kHcclWorldGroup), FAILED,
                         "Failed to set attr[%s] value[%s] for op[%s].",
                         kOpGroupAttr, kHcclWorldGroup, op_desc->GetName().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::GetTableIdFromInput(const NodePtr &node,
                                                 const int32_t input_index, int32_t &table_id) const {
  auto in_anchor = node->GetInDataAnchor(input_index);
  GE_CHECK_NOTNULL(in_anchor);
  auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
  GE_CHECK_NOTNULL(peer_out_anchor);
  auto peer_node = peer_out_anchor->GetOwnerNode();
  GE_CHECK_NOTNULL(peer_node);
  GE_CHECK_NOTNULL(peer_node->GetOpDesc());
  GE_CHK_BOOL_RET_STATUS((peer_node->GetType() == CONSTANT) || (peer_node->GetType() == CONSTANTOP), FAILED,
                         "Node[%s] is not constant op, type[%s].",
                         peer_node->GetName().c_str(), peer_node->GetType().c_str());
  ConstGeTensorPtr ge_tensor = nullptr;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetTensor(peer_node->GetOpDesc(), ATTR_NAME_WEIGHTS, ge_tensor), FAILED,
                         "Failed to get attr[%s] from op[%s].",
                         ATTR_NAME_WEIGHTS.c_str(), peer_node->GetName().c_str());
  GE_CHECK_NOTNULL(ge_tensor);
  GE_CHECK_NOTNULL(ge_tensor->GetData().GetData());
  table_id = *(ge::PtrToPtr<uint8_t, int32_t>(ge_tensor->GetData().GetData()));
  GELOGD("Success to get table_id[%d] from %dth input of node:%s.", table_id, input_index, node->GetName().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::ReplaceRemoteLookupNodeForTrain(const ComputeGraphPtr &graph, const NodePtr &lookup_node,
                                                             NodePtr &new_remote_lookup_node, const int32_t tag_id) {
  // create and replace node
  if (lookup_node->GetType() != EMBEDDING_TABLE_FIND_AND_INIT) {
    GE_CHK_STATUS_RET(CreateAndReplaceRemoteLookupNode(graph, lookup_node, new_remote_lookup_node,
                                                       HCOMCOLLREMOTELOOKUPUNIQUEDANDPAIRED, tag_id),
                      "Failed to create and replace node, type[%s].", HCOMCOLLREMOTELOOKUPUNIQUEDANDPAIRED);
    use_host_unique_ = true;
  } else {
    GE_CHK_STATUS_RET(CreateAndReplaceRemoteLookupNode(graph, lookup_node, new_remote_lookup_node,
                                                       HCOMCOLLREMOTELOOKUPPAIRED, tag_id),
                      "Failed to create and replace node, type[%s].", HCOMCOLLREMOTELOOKUPPAIRED);
  }
  GE_CHECK_NOTNULL(new_remote_lookup_node);
  // record table_id and remote lookup node
  int32_t table_id = 0;
  GE_CHK_STATUS_RET(GetTableIdFromInput(new_remote_lookup_node, kTableIdInputIndex, table_id),
                    "Failed to get table_id from %dth input of node[%s].",
                    kTableIdInputIndex, new_remote_lookup_node->GetName().c_str());
  std::string key_name;
  auto in_anchor = new_remote_lookup_node->GetInDataAnchor(kLookupOpKeysIndex);
  GE_CHECK_NOTNULL(in_anchor);
  auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
  GE_CHECK_NOTNULL(peer_out_anchor);
  auto peer_node = peer_out_anchor->GetOwnerNode();
  GE_CHECK_NOTNULL(peer_node);
  GE_CHECK_NOTNULL(peer_node->GetOpDesc());
  key_name = peer_node->GetName();
  remote_lookup_nodes_.emplace_back(table_id, key_name, new_remote_lookup_node);
  GELOGI("Success to push tuple, node[%s], table_id[%d], key_name[%s]:", new_remote_lookup_node->GetName().c_str(),
         table_id, key_name.c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::ReplaceRemoteLookupNodeForInfer(const ComputeGraphPtr &graph, const NodePtr &lookup_node,
                                                             const int32_t tag_id) {
  (void)graph;
  const InDataAnchorPtr &table_id_data_anchor = lookup_node->GetInDataAnchor(kTableIdInputIndex);
  GE_CHECK_NOTNULL(table_id_data_anchor);
  OutDataAnchorPtr table_id_out_anchor = table_id_data_anchor->GetPeerOutAnchor();
  GE_CHECK_NOTNULL(table_id_out_anchor);
  GE_CHECK_NOTNULL(table_id_out_anchor->GetOwnerNode());

  const InDataAnchorPtr &keys_data_anchor = lookup_node->GetInDataAnchor(kLookupOpKeysIndex);
  GE_CHECK_NOTNULL(keys_data_anchor);
  OutDataAnchorPtr keys_out_anchor = keys_data_anchor->GetPeerOutAnchor();
  GE_CHECK_NOTNULL(keys_out_anchor);
  GE_CHECK_NOTNULL(keys_out_anchor->GetOwnerNode());

  GE_CHK_STATUS_RET(GraphUtils::RemoveEdge(keys_out_anchor, keys_data_anchor),
                    "[Remove][DataEdge] between op:%s and op:%s failed",
                    keys_out_anchor->GetOwnerNode()->GetName().c_str(), lookup_node->GetName().c_str());
  GE_CHK_STATUS_RET(GraphUtils::ReplaceEdgeSrc(table_id_out_anchor, table_id_data_anchor, keys_out_anchor),
                    "[Replace][DataEdge] between op:%s and op:%s failed",
                    table_id_out_anchor->GetOwnerNode()->GetName().c_str(), lookup_node->GetName().c_str());
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(table_id_out_anchor, keys_data_anchor),
                    "[Add][DataEdge] between op:%s and op:%s failed",
                    table_id_out_anchor->GetOwnerNode()->GetName().c_str(), lookup_node->GetName().c_str());
  auto lookup_op_desc = lookup_node->GetOpDesc();
  GE_CHECK_NOTNULL(lookup_op_desc);
  lookup_op_desc->UpdateInputName({{"keys", 0}, {"table_id", 1}});
  OpDescUtilsEx::SetType(lookup_op_desc, HCOMREMOTELOOKUP);
  std::string node_name = std::string(HCOMREMOTELOOKUP) + "_" + std::to_string(tag_id);
  lookup_op_desc->SetName(node_name);
  GE_CHK_STATUS_RET(SetEmbeddingAttr(lookup_op_desc, lookup_op_desc, tag_id),
                    "Failed to set embedding attr for op[%s].", node_name.c_str());
  GELOGD("Success to set fake remote lookup tag id[%d] for op[%s]", tag_id, node_name.c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::ReplaceLookupNode(const ComputeGraphPtr &graph, const NodePtr &lookup_node,
                                               NodePtr &new_remote_lookup_node, const int32_t tag_id) {
  GE_CHECK_NOTNULL(lookup_node);
  if ((lookup_node->GetType() == EMBEDDING_TABLE_FIND_AND_INIT) ||
      (lookup_node->GetType() == FAKE_REMOTE_LOOKUP_UNIQUED)) {
    return ReplaceRemoteLookupNodeForTrain(graph, lookup_node, new_remote_lookup_node, tag_id);
  }
  return ReplaceRemoteLookupNodeForInfer(graph, lookup_node, tag_id);
}

Status EmbeddingServicePass::CreateLookupNode(const ComputeGraphPtr &graph, const NodePtr &original_node,
                                              const int32_t tag_id, NodePtr &node) const {
  std::string node_name = "embedding_lookup_";
  // each lookup node must own different name
  node_name.append(std::to_string(tag_id)).append("_").append(std::to_string(ps_lookup_node_index_));
  OpDescPtr op_desc = nullptr;
  if (original_node->GetType() == FAKE_REMOTE_LOOKUP_UNIQUED) {
    op_desc = MakeShared<OpDesc>(node_name, EMBEDDING_TABLE_FIND_AND_INIT);
    GE_CHECK_NOTNULL(op_desc);
    // copy input and output tensor desc from old node
    GE_CHECK_GE(original_node->GetOpDesc()->GetAllInputsSize(),
                static_cast<size_t>(kEmbeddingTableFindAndInitInputsSize));
    for (int32_t index = 0; index < kEmbeddingTableFindAndInitInputsSize; index++) {
      op_desc->AddInputDesc(original_node->GetOpDesc()->GetInputDesc(static_cast<uint32_t>(index)));
    }
    for (auto &output_desc : original_node->GetOpDesc()->GetAllOutputsDesc()) {
      op_desc->AddOutputDesc(output_desc);
    }
  } else {
    op_desc = OpDescUtils::CopyOpDesc(original_node->GetOpDesc());
    GE_CHECK_NOTNULL(op_desc);
  }
  op_desc->SetName(node_name);
  GE_CHK_BOOL_RET_STATUS(GraphUtils::CopyTensorAttrs(op_desc, original_node) == GRAPH_SUCCESS, FAILED,
                         "Failed to copy tensor attrs from node:%s.", original_node->GetName().c_str());
  node = graph->AddNode(op_desc);
  GE_CHECK_NOTNULL(node);
  return SUCCESS;
}

Status EmbeddingServicePass::SetAttrForPsLookupNode(NodePtr &new_lookup_node, int32_t cur_lookup_tag_id,
                                                    const int32_t tag_id, int32_t lookup_instance_index) const {
  auto op_desc = new_lookup_node->GetOpDesc();
  GE_CHECK_NOTNULL(op_desc);
  int32_t lookup_tag_id = cur_lookup_tag_id +
                          tag_id % ge::EmbeddingServicePassManager::GetInstance().GetExecuteTimes() +
                          lookup_instance_index * (rank_size_ / 2);
  lookup_tag_id += (tag_id % ge::EmbeddingServicePassManager::GetInstance().GetExecuteTimes()) *
                    ge::EmbeddingServicePassManager::GetInstance().GetExecuteTimes();
  GELOGI("Success to generate remote tag is %d for lookup node %s", lookup_tag_id, op_desc->GetName().c_str());
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, ATTR_NAME_TAG_ID, lookup_tag_id), FAILED,
                         "Failed to set attr:%s value:%d for node:%s.",
                         ATTR_NAME_TAG_ID.c_str(), kLookupTagId, op_desc->GetName().c_str());

  int32_t max_num = ge::EmbeddingServicePassManager::GetInstance().GetMaxNumLimit();
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, ATTR_NAME_MAX_KEY_NUM, max_num), FAILED,
                         "Failed to set attr:%s value:%d for node:%s.",
                         ATTR_NAME_MAX_KEY_NUM.c_str(), max_num, op_desc->GetName().c_str());
  int32_t max_embedding_dim = ge::EmbeddingServicePassManager::GetInstance().GetEmbeddingDimLimit();
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, ATTR_NAME_EMBEDDING_DIM, max_embedding_dim), FAILED,
                         "Failed to set attr:%s value:%d for node:%s.",
                         ATTR_NAME_EMBEDDING_DIM.c_str(), max_embedding_dim, op_desc->GetName().c_str());
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(op_desc, ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_PS), FAILED,
                         "Failed to set attr:%s value:%s for node:%s.",
                         ATTR_NAME_PROCESS_NODE_ENGINE_ID.c_str(), PNE_ID_PS.c_str(), op_desc->GetName().c_str());
  std::vector<int32_t> serving_worker_list;
  if (ps_lookup_node_index_ == 0) {
    for (int32_t rank_id = 0; rank_id < rank_size_ / kPsLookupModelMultiple; rank_id++) {
      serving_worker_list.emplace_back(rank_id);
    }
  } else {
    for (int32_t rank_id = rank_size_ / kPsLookupModelMultiple; rank_id < rank_size_; rank_id++) {
      serving_worker_list.emplace_back(rank_id);
    }
  }
  if (rank_size_ == 1) {
    serving_worker_list.emplace_back(0);
  }
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetListInt(op_desc, kServingWorkerList, serving_worker_list), FAILED,
                         "Failed to set attr:%s for node:%s.",
                         kServingWorkerList, op_desc->GetName().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::AddLookupSubgraph(const ComputeGraphPtr &graph, const NodePtr &original_node,
                                               NodePtr &lookup_node, const int32_t tag_id) {
  GE_CHK_STATUS_RET_NOLOG(CreateLookupNode(graph, original_node, tag_id, lookup_node));
  GE_CHECK_GE(original_node->GetAllInDataAnchorsSize(),
              static_cast<uint32_t>(kEmbeddingTableFindAndInitInputsSize));
  for (int32_t input_index = 0UL; input_index < kEmbeddingTableFindAndInitInputsSize; input_index++) {
    const InDataAnchorPtr &in_data_anchor = original_node->GetInDataAnchor(input_index);
    GE_CHECK_NOTNULL(in_data_anchor);
    OutDataAnchorPtr peer_out_anchor = in_data_anchor->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(peer_out_anchor);
    NodePtr original_input_node = peer_out_anchor->GetOwnerNode();
    GE_CHECK_NOTNULL(original_input_node);
    GE_CHK_STATUS_RET_NOLOG(CreateAndLinkInputNodeForLookup(graph, lookup_node,
                                                            original_input_node, tag_id, input_index));
  }
  GE_CHK_STATUS_RET_NOLOG(CreateAndLinkNetOutputForLookup(graph, lookup_node, tag_id));
  GE_CHK_STATUS_RET_NOLOG(ReplaceConstantInputNodeToData(graph, tag_id, 0, lookup_node, false));
  return SUCCESS;
}

Status EmbeddingServicePass::CreateAndLinkInputNodeForLookup(const ComputeGraphPtr &graph,
                                                             const NodePtr &lookup_node,
                                                             const NodePtr &input_node,
                                                             const int32_t tag_id,
                                                             const int32_t input_index) const {
  std::string node_name = "embedding_lookup_input_";
  node_name.append(std::to_string(tag_id)).append("_").append(std::to_string(input_index))
      .append("_").append(std::to_string(ps_lookup_node_index_));
  OpDescPtr op_desc = (input_index == 0) ? OpDescUtils::CopyOpDesc(input_node->GetOpDesc()) :
                                           MakeShared<OpDesc>(node_name, DATA);
  GE_CHECK_NOTNULL(op_desc);
  op_desc->SetName(node_name);
  // set input shape
  if (op_desc->GetType() == DATA) {
    GeTensorDesc tensor_desc;
    GeShape geShape({-1});
    tensor_desc.SetOriginShape(geShape);
    tensor_desc.SetShape(geShape);
    int32_t max_num = ge::EmbeddingServicePassManager::GetInstance().GetMaxNumLimit();
    std::vector<std::pair<int64_t, int64_t>> ranges = {{1, max_num}};
    tensor_desc.SetShapeRange(ranges);
    tensor_desc.SetOriginShapeRange(ranges);
    tensor_desc.SetDataType(DT_INT64);
    op_desc->AddInputDesc(tensor_desc);
    op_desc->AddOutputDesc(tensor_desc);
    GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, ATTR_NAME_DATA_TRANSFER_TYPE, kKernelInsideTransferType),
                           FAILED, "Failed to set attr:%s value:%d for node:%s.",
                           ATTR_NAME_DATA_TRANSFER_TYPE.c_str(), kKernelInsideTransferType,
                           lookup_node->GetName().c_str());
  }
  // set attributes for input node
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(op_desc, ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_PS),
                         FAILED, "Failed to set attr:%s value:%s for op:%s.",
                         ATTR_NAME_PROCESS_NODE_ENGINE_ID.c_str(), PNE_ID_PS.c_str(), op_desc->GetName().c_str());
  NodePtr new_input_node = graph->AddNode(op_desc);
  GE_CHECK_NOTNULL(new_input_node);
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(new_input_node->GetOutDataAnchor(0), lookup_node->GetInDataAnchor(input_index)),
                    "Failed to add edge between op:%s(%s) and op:%s(%s).",
                    new_input_node->GetName().c_str(), new_input_node->GetType().c_str(),
                    lookup_node->GetName().c_str(), lookup_node->GetType().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::CreateAndLinkNetOutputForLookup(const ComputeGraphPtr &graph,
                                                             const NodePtr &lookup_node,
                                                             const int32_t tag_id) const {
  std::string node_name = "embedding_lookup_output_";
  node_name.append(std::to_string(tag_id)).append("_").append(std::to_string(ps_lookup_node_index_));
  OpDescPtr op_desc = MakeShared<OpDesc>(node_name, NETOUTPUT);
  GE_CHECK_NOTNULL(op_desc);
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, ATTR_NAME_DATA_TRANSFER_TYPE, kKernelInsideTransferType),
                         FAILED, "Failed to set attr:%s value:%d for node:%s.", ATTR_NAME_DATA_TRANSFER_TYPE.c_str(),
                         kKernelInsideTransferType, lookup_node->GetName().c_str());
  op_desc->AddInputDesc(lookup_node->GetOpDesc()->GetOutputDesc(0));
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(op_desc, ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_PS), FAILED,
                         "Failed to set attr:%s value:%s for node:%s.",
                         ATTR_NAME_PROCESS_NODE_ENGINE_ID.c_str(), PNE_ID_PS.c_str(), lookup_node->GetName().c_str());
  NodePtr netoutput_node = graph->AddNode(op_desc);
  GE_CHECK_NOTNULL(netoutput_node);
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(lookup_node->GetOutDataAnchor(0), netoutput_node->GetInDataAnchor(0)),
                    "Failed to add edge between op:%s(%s) and op:%s(%s).",
                    lookup_node->GetName().c_str(), lookup_node->GetType().c_str(),
                    netoutput_node->GetName().c_str(), netoutput_node->GetType().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::CopyConstOpDesc(const NodePtr &src_node, OpDescPtr &dst_op_desc) const {
  dst_op_desc = OpDescUtils::CopyOpDesc(src_node->GetOpDesc());
  GE_CHECK_NOTNULL(dst_op_desc);
  GE_CHK_BOOL_RET_STATUS(GraphUtils::CopyTensorAttrs(dst_op_desc, src_node) == GRAPH_SUCCESS,
                         FAILED, "Failed to copy tensor attrs from node:%s to op:%s.",
                         src_node->GetName().c_str(), dst_op_desc->GetName().c_str());
  GeTensorPtr weight = nullptr;
  if (AttrUtils::MutableTensor(src_node->GetOpDesc(), ATTR_NAME_WEIGHTS, weight)) {
    GeTensor copy_weight = weight->Clone();
    GE_CHK_BOOL_RET_STATUS(AttrUtils::SetTensor(dst_op_desc, ATTR_NAME_WEIGHTS, copy_weight),
                           FAILED, "Failed to copy %s for node:%s.",
                           ATTR_NAME_WEIGHTS.c_str(), src_node->GetName().c_str());
  }
  return SUCCESS;
}

Status EmbeddingServicePass::CreateConstNodeForLr(const ComputeGraphPtr &graph,
                                                  const NodePtr &exponential_decay_lr_node,
                                                  const int32_t tag_id) {
  int32_t lr_input_index = 6;
  for (const InDataAnchorPtr &in_data_anchor : exponential_decay_lr_node->GetAllInDataAnchors()) {
    GE_CHECK_NOTNULL(in_data_anchor);
    OutDataAnchorPtr peer_out_anchor = in_data_anchor->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(peer_out_anchor);
    const NodePtr original_input_node = peer_out_anchor->GetOwnerNode();
    GE_CHECK_NOTNULL(original_input_node);
    if ((original_input_node->GetType() != CONSTANT) && (original_input_node->GetType() != CONSTANTOP)) {
      continue;
    }
    NodePtr new_input_node;
    GE_CHK_STATUS_RET_NOLOG(CreateConstNodeForUpdate(graph, original_input_node, tag_id,
                                                     lr_input_index++, new_input_node));
    GE_CHK_STATUS_RET(GraphUtils::ReplaceEdgeSrc(peer_out_anchor, in_data_anchor, new_input_node->GetOutDataAnchor(0)),
                      "Failed to replace edge from %s(%s) to %s(%s), new src:%s(%s).",
                      original_input_node->GetName().c_str(), original_input_node->GetType().c_str(),
                      exponential_decay_lr_node->GetName().c_str(), exponential_decay_lr_node->GetType().c_str(),
                      new_input_node->GetName().c_str(), new_input_node->GetType().c_str());
    if (original_input_node->GetOutDataNodesSize() == 0U) {
      GE_CHK_GRAPH_STATUS_RET(graph->RemoveNode(original_input_node),
                              "Failed to remove node:%s from graph:%s.",
                              original_input_node->GetName().c_str(), graph->GetName().c_str());
      GELOGD("Success to remove node:%s from graph:%s.",
             original_input_node->GetName().c_str(), graph->GetName().c_str());
    }
  }
  return SUCCESS;
}

Status EmbeddingServicePass::BuildInputNodesForUpdate(const ComputeGraphPtr &graph,
                                                      const NodePtr &update_node,
                                                      const NodePtr &remote_update_node,
                                                      const int32_t tag_id) {
  GE_CHK_STATUS_RET(BuildTableIdNodeForUpdate(graph, update_node, remote_update_node, tag_id),
                    "[Build][TableIdNode] failed, node:%s", update_node->GetName().c_str());
  int32_t input_index = 0;
  for (const InDataAnchorPtr &in_data_anchor : update_node->GetAllInDataAnchors()) {
    GE_CHECK_NOTNULL(in_data_anchor);
    OutDataAnchorPtr peer_out_anchor = in_data_anchor->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(peer_out_anchor);
    const NodePtr original_input_node = peer_out_anchor->GetOwnerNode();
    GE_CHECK_NOTNULL(original_input_node);
    if (original_input_node->GetType() == EXPONENTIAL_DECAY_LR) {
      GE_CHK_STATUS_RET_NOLOG(CreateConstNodeForLr(graph, original_input_node, tag_id));
      continue;
    }
    if ((original_input_node->GetType() != CONSTANT) && (original_input_node->GetType() != CONSTANTOP)) {
      continue;
    }
    NodePtr new_input_node;
    GE_CHK_STATUS_RET_NOLOG(CreateConstNodeForUpdate(graph, original_input_node, tag_id,
                                                     input_index++, new_input_node));
    GE_CHK_STATUS_RET(GraphUtils::ReplaceEdgeSrc(peer_out_anchor, in_data_anchor, new_input_node->GetOutDataAnchor(0)),
                      "Failed to replace edge from %s(%s) to %s(%s), new src:%s(%s).",
                      original_input_node->GetName().c_str(), original_input_node->GetType().c_str(),
                      update_node->GetName().c_str(), update_node->GetType().c_str(),
                      new_input_node->GetName().c_str(), new_input_node->GetType().c_str());
    if (original_input_node->GetOutDataNodesSize() == 0U) {
      GE_CHK_GRAPH_STATUS_RET(graph->RemoveNode(original_input_node),
                              "Failed to remove node:%s from graph:%s.",
                              original_input_node->GetName().c_str(), graph->GetName().c_str());
      GELOGD("Success to remove node:%s from graph:%s.",
             original_input_node->GetName().c_str(), graph->GetName().c_str());
    }
  }
  GE_CHK_STATUS_RET(BuildGradNodeForUpdate(graph, update_node, remote_update_node, tag_id),
                    "Failed to build grad data node for update node:%s(%s).",
                    update_node->GetName().c_str(), update_node->GetType().c_str());
  GE_CHK_STATUS_RET(BuildKeysNodeForUpdate(graph, update_node, remote_update_node, tag_id),
                    "Failed to build keys data node for update node:%s(%s).",
                    update_node->GetName().c_str(), update_node->GetType().c_str());
  GE_CHK_STATUS_RET(BuildGlobalStepNodeForUpdate(graph, update_node, remote_update_node),
                    "Failed to build global step data node for update node:%s(%s).",
                    remote_update_node->GetName().c_str(), remote_update_node->GetType().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::BuildGlobalStepNodeForUpdate(const ComputeGraphPtr &graph,
                                                          const NodePtr &update_node,
                                                          const NodePtr &remote_update_node) const {
  NodePtr global_step_node;
  NodePtr cast_node;
  GELOGI("Success to find update node_name:%s", update_node->GetName().c_str());
  global_step_node = graph->FindNode(kTFGlobalStep);
  if (global_step_node != nullptr) {
    cast_node = graph->FindNode(kTFGlobalStepCast);
    if (cast_node == nullptr) {
      // add cast to ensure that the data type of global step is int64
      OpDescPtr cast_op_desc = MakeShared<OpDesc>(kTFGlobalStepCast, CAST);
      GE_CHECK_NOTNULL(cast_op_desc);
      GeTensorDesc tensor_desc(GeShape({1}), FORMAT_ND, DT_INT64);
      cast_op_desc->AddInputDesc(tensor_desc);
      cast_op_desc->AddOutputDesc(tensor_desc);
      cast_node = graph->AddNode(cast_op_desc);
      GE_CHECK_NOTNULL(cast_node);
      GE_CHK_STATUS_RET(GraphUtils::AddEdge(global_step_node->GetOutDataAnchor(0),
                                            cast_node->GetInDataAnchor(0)),
                        "Failed to add edge between op:%s(%s) and op:%s(%s).",
                        global_step_node->GetName().c_str(), global_step_node->GetType().c_str(),
                        cast_node->GetName().c_str(), cast_node->GetType().c_str());
    }
    GE_CHK_STATUS_RET(GraphUtils::AddEdge(cast_node->GetOutDataAnchor(0),
                                          remote_update_node->GetInDataAnchor(kRemoteUpdateGlobalStepIndex)),
                      "Failed to add edge between op:%s(%s) and op:%s(%s).",
                      cast_node->GetName().c_str(), cast_node->GetType().c_str(),
                      remote_update_node->GetName().c_str(), remote_update_node->GetType().c_str());
  }
  return SUCCESS;
}

Status EmbeddingServicePass::ReplaceTableIdInputForUpdate(const ComputeGraphPtr &graph,
                                                          const int32_t tag_id,
                                                          NodePtr &new_table_id_node,
                                                          NodePtr &new_input_resource_node) const {
  std::string resource_node_name = "table_to_resource_";
  resource_node_name.append(std::to_string(tag_id));
  OpDescPtr resource_op_desc = MakeShared<OpDesc>(resource_node_name, TABLE_TO_RESOURCE);
  GE_CHECK_NOTNULL(resource_op_desc);
  GeTensorDesc tensor_desc(GeShape({1}), FORMAT_ND, DT_UINT64);
  resource_op_desc->AddInputDesc(tensor_desc);
  resource_op_desc->AddOutputDesc(tensor_desc);
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(resource_op_desc, ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_PS),
                         FAILED, "Failed to set attr:%s value:%s for node:%s.",
                         ATTR_NAME_PROCESS_NODE_ENGINE_ID.c_str(), PNE_ID_PS.c_str(), resource_node_name.c_str());
  new_input_resource_node = graph->AddNode(resource_op_desc);
  GE_CHECK_NOTNULL(new_input_resource_node);
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(new_table_id_node->GetOutDataAnchor(0),
                                        new_input_resource_node->GetInDataAnchor(0)),
                    "Failed to add edge between op:%s(%s) and op:%s(%s).", new_table_id_node->GetName().c_str(),
                    new_table_id_node->GetType().c_str(), new_input_resource_node->GetName().c_str(),
                    new_input_resource_node->GetType().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::BuildTableIdNodeForUpdate(const ComputeGraphPtr &graph,
                                                       const NodePtr &update_node,
                                                       const NodePtr &remote_update_node,
                                                       const int32_t tag_id) {
  auto in_data_anchor = update_node->GetInDataAnchor(0);
  GE_CHECK_NOTNULL(in_data_anchor);
  OutDataAnchorPtr peer_out_anchor = in_data_anchor->GetPeerOutAnchor();
  GE_CHECK_NOTNULL(peer_out_anchor);
  NodePtr original_input_node = peer_out_anchor->GetOwnerNode();
  GE_CHECK_NOTNULL(original_input_node);
  std::string type;
  GE_CHK_STATUS_RET_NOLOG(GetOriginalType(original_input_node, type));
  NodePtr superior_input_node = original_input_node;
  auto in_anchor = in_data_anchor;
  OutDataAnchorPtr peer_anchor = peer_out_anchor;
  if (type == TABLE_TO_RESOURCE) {
    in_anchor = original_input_node->GetInDataAnchor(0);
    peer_anchor = in_anchor->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(peer_anchor);
    NodePtr table_id_node = peer_anchor->GetOwnerNode();
    GE_CHECK_NOTNULL(table_id_node);
    superior_input_node = table_id_node;
  }
  GE_CHK_BOOL_RET_STATUS(((superior_input_node->GetType() == CONSTANT) ||
                          (superior_input_node->GetType() == CONSTANTOP)),
                         FAILED, "[Check][Node] failed, node:%s.", superior_input_node->GetName().c_str());
  NodePtr new_input_node;
  GE_CHK_STATUS_RET_NOLOG(CreateInputNodeForRemoteUpdate(graph, superior_input_node, tag_id, new_input_node));
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(new_input_node->GetOutDataAnchor(0),
                                        remote_update_node->GetInDataAnchor(kRemoteUpdateOpTableIdIndex)),
                    "Failed to add edge between op:%s(%s) and op:%s(%s).",
                    new_input_node->GetName().c_str(), new_input_node->GetType().c_str(),
                    remote_update_node->GetName().c_str(), remote_update_node->GetType().c_str());
  std::string node_name = "table_id_";
  node_name.append(std::to_string(tag_id));
  OpDescPtr op_desc = OpDescUtils::CopyOpDesc(superior_input_node->GetOpDesc());
  GE_CHECK_NOTNULL(op_desc);
  op_desc->SetName(node_name);
  (void)GraphUtils::CopyTensorAttrs(op_desc, superior_input_node);
  op_desc->AddOutputDesc(superior_input_node->GetOpDesc()->GetOutputDesc(0));
  op_desc->AddInputDesc(superior_input_node->GetOpDesc()->GetInputDesc(0));
  NodePtr new_table_id_node = graph->AddNode(op_desc);
  GE_CHECK_NOTNULL(new_table_id_node);
  if (type != TABLE_TO_RESOURCE) {
    NodePtr new_input_resource_node;
    GE_CHK_STATUS_RET_NOLOG(ReplaceTableIdInputForUpdate(graph, tag_id, new_table_id_node,
                                                         new_input_resource_node));
    GE_CHK_STATUS_RET(GraphUtils::ReplaceEdgeSrc(peer_anchor, in_anchor, new_input_resource_node->GetOutDataAnchor(0)),
                      "[Replace][Edge] from %s to %s failed.", new_input_resource_node->GetName().c_str(),
                      original_input_node->GetName().c_str());
  } else {
    GE_CHK_STATUS_RET(GraphUtils::ReplaceEdgeSrc(peer_anchor, in_anchor, new_table_id_node->GetOutDataAnchor(0)),
                      "[Replace][Edge] from %s to %s failed.", new_table_id_node->GetName().c_str(),
                      original_input_node->GetName().c_str());
  }
  return SUCCESS;
}

Status EmbeddingServicePass::UpdateGradIndexForUpdate(const NodePtr &update_node, int32_t &index) const {
  if (update_node->GetType() == EMBEDDING_APPLY_ADA_GRAD) {
    index = kApplyAdaGradOpGradIndex;
  } else if (update_node->GetType() == EMBEDDING_APPLY_ADAM_W) {
    index = kApplyAdamWOpGradIndex;
  } else if (update_node->GetType() == EMBEDDING_APPLY_SGD) {
    index = kApplySgdOpGradIndex;
  } else if (update_node->GetType() == EMBEDDING_APPLY_RMSPROP) {
    index = kApplyRmspropOpGradIndex;
  } else if (update_node->GetType() == EMBEDDING_APPLY_FTRL) {
    index = kApplyFtrlOpGradIndex;
  }
  return SUCCESS;
}

Status EmbeddingServicePass::BuildGradNodeForUpdate(const ComputeGraphPtr &graph,
                                                    const NodePtr &update_node,
                                                    const NodePtr &remote_update_node,
                                                    const int32_t tag_id) {
  int32_t index = kApplyAdamOpGradIndex;
  GE_CHK_STATUS_RET_NOLOG(UpdateGradIndexForUpdate(update_node, index));

  const InDataAnchorPtr &in_data_anchor = update_node->GetInDataAnchor(index);
  GE_CHECK_NOTNULL(in_data_anchor);
  OutDataAnchorPtr peer_out_anchor = in_data_anchor->GetPeerOutAnchor();
  GE_CHECK_NOTNULL(peer_out_anchor);
  NodePtr original_input_node = peer_out_anchor->GetOwnerNode();
  GE_CHECK_NOTNULL(original_input_node);
  NodePtr data_node;
  GE_CHK_STATUS_RET_NOLOG(CreateDataNodeForUpdate(graph, update_node, tag_id, 0, data_node));
  GE_CHK_STATUS_RET(GraphUtils::ReplaceEdgeSrc(peer_out_anchor, in_data_anchor, data_node->GetOutDataAnchor(0)),
                    "Failed to replace edge from op:%s(%s) to op:%s(%s), new src op:%s(%s).",
                    original_input_node->GetName().c_str(), original_input_node->GetType().c_str(),
                    update_node->GetName().c_str(), update_node->GetType().c_str(),
                    data_node->GetName().c_str(), data_node->GetType().c_str());
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(original_input_node->GetOutDataAnchor(0),
                                        remote_update_node->GetInDataAnchor(kRemoteUpdateOpValuesIndex)),
                    "Failed to add edge between op:%s(%s) and op:%s(%s).",
                    original_input_node->GetName().c_str(), original_input_node->GetType().c_str(),
                    remote_update_node->GetName().c_str(), remote_update_node->GetType().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::UpdateGlobalStepInputForUpdate(const ComputeGraphPtr &graph, const NodePtr &update_node,
                                                            const int32_t tag_id) {
  int32_t global_step_index = kApplyAdamWOpGlobalStepIndex;
  GE_CHK_STATUS_RET_NOLOG(UpdateGlobalStepIndexForUpdate(update_node, global_step_index));
  GE_CHK_STATUS_RET_NOLOG(ReplaceConstantInputNodeToData(graph, tag_id, global_step_index, update_node, false));
  GELOGI("Success to update global step input for update node:%s", update_node->GetName().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::UpdateGlobalStepIndexForUpdate(const NodePtr &update_node, int32_t &index) {
  if ((update_node->GetType() == EMBEDDING_APPLY_ADA_GRAD) || (update_node->GetType() == EMBEDDING_APPLY_SGD)) {
    index = kApplyAdaGradOpGlobalStepIndex;
  } else if (update_node->GetType() == EMBEDDING_APPLY_ADAM) {
    index = kApplyAdamOpGlobalStepIndex;
  } else if ((update_node->GetType() == EMBEDDING_APPLY_RMSPROP) || (update_node->GetType() == EMBEDDING_APPLY_FTRL)) {
    index = kApplyRmspropOpGlobalStepIndex;
  }
  return SUCCESS;
}

Status EmbeddingServicePass::UpdateKeyIndexForUpdate(const NodePtr &update_node, int32_t &index) const {
  if (update_node->GetType() == EMBEDDING_APPLY_ADA_GRAD) {
    index = kApplyAdaGradOpKeysIndex;
  } else if (update_node->GetType() == EMBEDDING_APPLY_ADAM_W) {
    index = kApplyAdamWOpKeysIndex;
  } else if (update_node->GetType() == EMBEDDING_APPLY_SGD) {
    index = kApplySgdOpKeysIndex;
  } else if (update_node->GetType() == EMBEDDING_APPLY_RMSPROP) {
    index = kApplyRmspropOpKeysIndex;
  } else if (update_node->GetType() == EMBEDDING_APPLY_FTRL) {
    index = kApplyFtrlOpKeysIndex;
  }
  return SUCCESS;
}

Status EmbeddingServicePass::BuildKeysNodeForUpdate(const ComputeGraphPtr &graph,
                                                    const NodePtr &update_node,
                                                    const NodePtr &remote_update_node,
                                                    const int32_t tag_id) {
  int32_t index = kApplyAdamOpKeysIndex;
  GE_CHK_STATUS_RET_NOLOG(UpdateKeyIndexForUpdate(update_node, index));

  const InDataAnchorPtr &in_data_anchor = update_node->GetInDataAnchor(index);
  GE_CHECK_NOTNULL(in_data_anchor);
  OutDataAnchorPtr peer_out_anchor = in_data_anchor->GetPeerOutAnchor();
  GE_CHECK_NOTNULL(peer_out_anchor);
  NodePtr original_input_node = peer_out_anchor->GetOwnerNode();
  GE_CHECK_NOTNULL(original_input_node);
  NodePtr data_node;
  GE_CHK_STATUS_RET_NOLOG(CreateDataNodeForUpdate(graph, update_node, tag_id, kUpdateTagId,
                                                  data_node));
  GE_CHK_STATUS_RET(GraphUtils::ReplaceEdgeSrc(peer_out_anchor, in_data_anchor, data_node->GetOutDataAnchor(0)),
                    "Failed to replace edge from op:%s(%s) to op:%s(%s), new src op:%s(%s).",
                    original_input_node->GetName().c_str(), original_input_node->GetType().c_str(),
                    update_node->GetName().c_str(), update_node->GetType().c_str(),
                    data_node->GetName().c_str(), data_node->GetType().c_str());
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(original_input_node->GetOutDataAnchor(0),
                                        remote_update_node->GetInDataAnchor(kRemoteUpdateOpKeysIndex)),
                    "Failed to add edge between op:%s(%s) and op:%s(%s).",
                    original_input_node->GetName().c_str(), original_input_node->GetType().c_str(),
                    remote_update_node->GetName().c_str(), remote_update_node->GetType().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::BuildUpdateSubgraph(const ComputeGraphPtr &graph, const NodePtr &update_node,
                                                 const int32_t tag_id, int32_t &cur_update_tag_id) {
  NodePtr remote_update_node = nullptr;
  GE_CHK_STATUS_RET(CreateRemoteUpdateNode(graph, update_node, tag_id, remote_update_node, cur_update_tag_id),
                    "Failed to create remote update node!");
  GE_CHECK_NOTNULL(remote_update_node);
  GE_CHK_STATUS_RET(BuildInputNodesForUpdate(graph, update_node, remote_update_node, tag_id),
                    "[Build][InputNodes] failed, node:%s", update_node->GetName().c_str());
  GE_CHK_STATUS_RET(BuildOutputNodeForUpdate(graph, update_node, remote_update_node, tag_id),
                    "[Build][OutputNode] failed, node:%s", update_node->GetName().c_str());
  GE_CHK_STATUS_RET(UpdateGlobalStepInputForUpdate(graph, update_node, tag_id),
                    "[Replace][gb] failed, node:%s", update_node->GetName().c_str());
  // record table_id and remote update node
  int32_t max_embedding_dim = ge::EmbeddingServicePassManager::GetInstance().GetEmbeddingDimLimit();
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(update_node->GetOpDesc(), ATTR_NAME_EMBEDDING_DIM, max_embedding_dim),
                         FAILED, "Failed to set attr:%s value:%d for node:%s.",
                         ATTR_NAME_EMBEDDING_DIM.c_str(), max_embedding_dim, update_node->GetName().c_str());
  int32_t table_id = 0;
  GE_CHK_STATUS_RET(GetTableIdFromInput(remote_update_node, kTableIdInputIndex, table_id),
                    "Failed to get table_id from %dth input of node[%s].",
                    kTableIdInputIndex, remote_update_node->GetName().c_str());
  std::string key_name;
  auto in_anchor = remote_update_node->GetInDataAnchor(kRemoteUpdateOpKeysIndex);
  GE_CHECK_NOTNULL(in_anchor);
  auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
  GE_CHECK_NOTNULL(peer_out_anchor);
  auto peer_node = peer_out_anchor->GetOwnerNode();
  GE_CHECK_NOTNULL(peer_node);
  GE_CHECK_NOTNULL(peer_node->GetOpDesc());
  if (use_host_unique_) {
    auto superior_in_anchor = peer_node->GetInDataAnchor(0);
    GE_CHECK_NOTNULL(superior_in_anchor);
    auto superior_peer_out_anchor = superior_in_anchor->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(superior_peer_out_anchor);
    auto superior_peer_node = superior_peer_out_anchor->GetOwnerNode();
    GE_CHECK_NOTNULL(superior_peer_node);
    GE_CHECK_NOTNULL(superior_peer_node->GetOpDesc());
    key_name = superior_peer_node->GetName();
  } else {
    key_name = peer_node->GetName();
  }
  remote_update_nodes_.emplace_back(table_id, key_name, remote_update_node);
  GELOGI("Success to push tuple, node_name[%s], table_id[%d], key_name[%s]:", remote_update_node->GetName().c_str(),
         table_id, key_name.c_str());
  // set tag_id attr to ps update node
  OpDescPtr op_desc = update_node->GetOpDesc();
  GE_CHECK_NOTNULL(op_desc);
  GE_CHK_STATUS_RET_NOLOG(MapTagIdForSameUpdate(table_id, key_name, remote_update_node, op_desc));
  GE_CHK_STATUS_RET(PostProcessForUpdateNode(graph, update_node, remote_update_node, table_id),
                    "Failed to post process for node[%s] from graph[%s].",
                    update_node->GetName().c_str(), graph->GetName().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::MapTagIdForSameUpdate(int32_t table_id, string key_name,
                                                   NodePtr &remote_update_node, OpDescPtr &op_desc) {
  for (const auto &one_remote_lookup_node : remote_lookup_nodes_) {
    int32_t lookup_node_table_id = std::get<0>(one_remote_lookup_node);
    std::string lookup_node_key_name = std::get<1>(one_remote_lookup_node);
    if (lookup_node_table_id == table_id && lookup_node_key_name == key_name) {
      NodePtr remote_lookup_node = std::get<2>(one_remote_lookup_node);
      GE_CHECK_NOTNULL(remote_lookup_node);
      GE_CHK_STATUS_RET_NOLOG(RefreshTagIdForUpdate(remote_lookup_node, remote_update_node, op_desc));
      GELOGI("Success to refresh tag_id for update op[%s].", remote_update_node->GetName().c_str());
    }
  }
  return SUCCESS;
}

Status EmbeddingServicePass::PostProcessForUpdateNode(const ComputeGraphPtr &graph,
                                                      const NodePtr &update_node,
                                                      NodePtr &remote_update_node,
                                                      const int32_t table_id) {
  int32_t update_tag_id = -1;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(update_node->GetOpDesc(), ATTR_NAME_TAG_ID, update_tag_id), FAILED,
                         "Failed to get attr tag_id for op:%s.", update_node->GetName().c_str());
  if (update_tag_ids_.count(update_tag_id) == 1) {
    GE_CHK_STATUS_RET(RemovePsUpdateGraph(graph, update_node),
                      "[Remove][PsLookupGraph] failed, node:%s", update_node->GetName().c_str());
  } else {
    GE_CHK_STATUS_RET_NOLOG(ReplaceConstantInputNodeToData(graph, table_id, 0, update_node, true));
    GELOGD("Success to remove constant table id node into data for node:%s from graph:%s.",
           update_node->GetName().c_str(), graph->GetName().c_str());
  }
  // add control edge to remote update node
  auto in_control_anchor = update_node->GetInControlAnchor();
  GE_CHECK_NOTNULL(in_control_anchor);
  for (const auto &peer_out_anchor : in_control_anchor->GetPeerOutControlAnchors()) {
    GE_CHECK_NOTNULL(peer_out_anchor);
    GE_CHK_STATUS_RET(GraphUtils::ReplaceEdgeDst(peer_out_anchor, in_control_anchor,
                                                 remote_update_node->GetInControlAnchor()),
                      "[Replace][ControlEdge] between op:%s and op:%s failed", update_node->GetName().c_str(),
                      remote_update_node->GetName().c_str());
  }
  if (update_tag_ids_.count(update_tag_id) == 1) {
    GE_CHK_GRAPH_STATUS_RET(graph->RemoveNode(update_node),
                            "Failed to remove node:%s from graph:%s.",
                            update_node->GetName().c_str(), graph->GetName().c_str());
    GELOGD("Success to remove node:%s from graph:%s.",
           update_node->GetName().c_str(), graph->GetName().c_str());
  }
  update_tag_ids_.insert(update_tag_id);
  return SUCCESS;
}

Status EmbeddingServicePass::RemovePsUpdateGraph(const ComputeGraphPtr &graph,
                                                 const NodePtr &update_node) const {
  for (const InDataAnchorPtr &in_data_anchor : update_node->GetAllInDataAnchors()) {
    GE_CHECK_NOTNULL(in_data_anchor);
    OutDataAnchorPtr peer_out_anchor = in_data_anchor->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(peer_out_anchor);
    const NodePtr original_input_node = peer_out_anchor->GetOwnerNode();
    GE_CHECK_NOTNULL(original_input_node);
    if (original_input_node->GetType() == TABLE_TO_RESOURCE) {
      auto superior_in_data_anchor = original_input_node->GetInDataAnchor(kTableIdInputIndex);
      GE_CHECK_NOTNULL(superior_in_data_anchor);
      OutDataAnchorPtr superior_peer_out_anchor = superior_in_data_anchor->GetPeerOutAnchor();
      GE_CHECK_NOTNULL(superior_peer_out_anchor);
      const NodePtr superior_original_input_node = superior_peer_out_anchor->GetOwnerNode();
      GE_CHECK_NOTNULL(superior_original_input_node);
      GE_CHK_GRAPH_STATUS_RET(graph->RemoveNode(superior_original_input_node),
                              "Failed to remove node:%s from graph:%s.",
                              superior_original_input_node->GetName().c_str(), graph->GetName().c_str());
      GE_CHK_GRAPH_STATUS_RET(graph->RemoveNode(original_input_node),
                              "Failed to remove node:%s from graph:%s.",
                              original_input_node->GetName().c_str(), graph->GetName().c_str());
      GELOGD("Success to remove node:%s and node:%s from graph:%s.",
             original_input_node->GetName().c_str(), superior_original_input_node->GetName().c_str(),
             graph->GetName().c_str());
      continue;
    }
    GE_CHK_GRAPH_STATUS_RET(graph->RemoveNode(original_input_node),
                            "Failed to remove node:%s from graph:%s.",
                            original_input_node->GetName().c_str(), graph->GetName().c_str());
    GELOGD("Success to remove node:%s from graph:%s.",
           original_input_node->GetName().c_str(), graph->GetName().c_str());
  }
  return SUCCESS;
}

Status EmbeddingServicePass::GetAndSetExtraAttr(const OpDescPtr &old_op_desc, const OpDescPtr &op_desc) const {
  // get padding_key
  int64_t padding_key = 0;
  (void)AttrUtils::GetInt(old_op_desc, ATTR_NAME_PADDING_KEY, padding_key);
  // get embedding_flags
  int32_t embedding_flags = -1;
  (void)AttrUtils::GetInt(old_op_desc, ATTR_NAME_EMBEDDING_FLAGS, embedding_flags);
  // set padding_key attr
  constexpr const char *kOpPaddingKeyAttr = "padding_key";
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, kOpPaddingKeyAttr, padding_key), FAILED,
                         "Failed to set attr[%s] value[%ld] for op[%s].",
                         kOpPaddingKeyAttr, padding_key, op_desc->GetName().c_str());
  // set embedding_flags attr
  constexpr const char *kOpFlagsAttr = "flags";
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, kOpFlagsAttr, embedding_flags), FAILED,
                         "Failed to set attr[%s] value[%d] for op[%s].",
                         kOpFlagsAttr, embedding_flags, op_desc->GetName().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::CreateConstNodeForUpdate(const ComputeGraphPtr &graph,
                                                      const NodePtr &original_input_node,
                                                      const int32_t tag_id,
                                                      const int32_t input_index,
                                                      NodePtr &new_input_node) {
  std::string node_name = "embedding_update_const_";
  node_name.append(std::to_string(tag_id)).append("_").append(std::to_string(input_index));
  OpDescPtr op_desc;
  GE_CHK_STATUS_RET_NOLOG(CopyConstOpDesc(original_input_node, op_desc));
  op_desc->SetName(node_name);
  new_input_node = graph->AddNode(op_desc);
  GE_CHECK_NOTNULL(new_input_node);
  GELOGD("Success to create const node success for node: %s", original_input_node->GetName().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::BuildOutputNodeForUpdate(const ComputeGraphPtr &graph, const NodePtr &update_node,
                                                      const NodePtr &remote_update_node, const int32_t tag_id) {
  NodePtr original_output_node = nullptr;
  NodePtr original_peer_node = nullptr;
  auto update_node_out_anchor = update_node->GetOutControlAnchor();
  GE_CHECK_NOTNULL(update_node_out_anchor);
  for (const auto &peer_in_anchor : update_node_out_anchor->GetPeerInControlAnchors()) {
    auto peer_node = peer_in_anchor->GetOwnerNode();
    GE_CHECK_NOTNULL(peer_node);
    if (peer_node->GetType() == NETOUTPUT) {
      original_output_node = peer_node;
      original_peer_node = update_node;
      break;
    }
    auto peer_out_anchor = peer_node->GetOutControlAnchor();
    if (peer_out_anchor == nullptr) {
      GELOGW("Node %s has no out control anchor.", peer_node->GetName().c_str());
      continue;
    }
    for (const auto &second_peer_in_anchor : peer_out_anchor->GetPeerInControlAnchors()) {
      auto second_peer_node = second_peer_in_anchor->GetOwnerNode();
      GE_CHECK_NOTNULL(second_peer_node);
      if (second_peer_node->GetType() == NETOUTPUT) {
        original_output_node = second_peer_node;
        original_peer_node = peer_node;
        break;
      }
    }
  }
  GE_CHECK_NOTNULL(original_output_node);
  GE_CHECK_NOTNULL(original_peer_node);
  NodePtr netoutput_node;
  GE_CHK_STATUS_RET_NOLOG(CreateNetOutputForUpdate(graph, tag_id, netoutput_node));
  GE_CHK_STATUS_RET(GraphUtils::ReplaceEdgeDst(original_peer_node->GetOutControlAnchor(),
                                               original_output_node->GetInControlAnchor(),
                                               netoutput_node->GetInControlAnchor()),
                    "Failed to replace edge from op:%s(%s) to op:%s(%s), new dst op:%s(%s).",
                    original_peer_node->GetName().c_str(), original_peer_node->GetType().c_str(),
                    original_output_node->GetName().c_str(), original_output_node->GetType().c_str(),
                    netoutput_node->GetName().c_str(), netoutput_node->GetType().c_str());
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(remote_update_node->GetOutControlAnchor(),
                                        original_output_node->GetInControlAnchor()),
                    "Failed to add edge between op:%s(%s) and op:%s(%s).",
                    remote_update_node->GetName().c_str(), remote_update_node->GetType().c_str(),
                    original_output_node->GetName().c_str(), original_output_node->GetType().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::CreateNetOutputForUpdate(const ComputeGraphPtr &graph,
                                                      const int32_t tag_id,
                                                      NodePtr &netoutput_node) const {
  std::string node_name = "embedding_update_output_";
  node_name.append(std::to_string(tag_id));
  OpDescPtr op_desc = MakeShared<OpDesc>(node_name, NETOUTPUT);
  GE_CHECK_NOTNULL(op_desc);
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, ATTR_NAME_DATA_TRANSFER_TYPE, kKernelInsideTransferType),
                         FAILED, "Failed to set attr:%s value:%d for node:%s.",
                         ATTR_NAME_DATA_TRANSFER_TYPE.c_str(), kKernelInsideTransferType, node_name.c_str());
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(op_desc, ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_PS),
                         FAILED, "Failed to set attr:%s value:%s for node:%s.",
                         ATTR_NAME_PROCESS_NODE_ENGINE_ID.c_str(), PNE_ID_PS.c_str(), node_name.c_str());
  netoutput_node = graph->AddNode(op_desc);
  GE_CHECK_NOTNULL(netoutput_node);
  return SUCCESS;
}

Status EmbeddingServicePass::CreateInputNodeForRemoteUpdate(const ComputeGraphPtr &graph,
                                                            const NodePtr &original_input_node,
                                                            const int32_t tag_id,
                                                            NodePtr &new_input_node) const {
  std::string node_name = "remote_update_table_id_";
  node_name.append(std::to_string(tag_id));
  OpDescPtr op_desc = OpDescUtils::CopyOpDesc(original_input_node->GetOpDesc());
  GE_CHECK_NOTNULL(op_desc);
  op_desc->SetName(node_name);
  (void)GraphUtils::CopyTensorAttrs(op_desc, original_input_node);
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(op_desc, ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_NPU),
                         FAILED, "Failed to set attr:%s value:%s for op:%s.",
                         ATTR_NAME_PROCESS_NODE_ENGINE_ID.c_str(), PNE_ID_NPU.c_str(), node_name.c_str());
  op_desc->AddOutputDesc(original_input_node->GetOpDesc()->GetOutputDesc(0));
  op_desc->AddInputDesc(original_input_node->GetOpDesc()->GetInputDesc(0));
  new_input_node = graph->AddNode(op_desc);
  GE_CHECK_NOTNULL(new_input_node);
  return SUCCESS;
}

Status EmbeddingServicePass::CreateDataNodeForUpdate(const ComputeGraphPtr &graph,
                                                     const NodePtr &update_node, const int32_t tag_id,
                                                     const int32_t input_index, NodePtr &data_node) const {
  std::string node_name = "embedding_update_data_";
  node_name.append(std::to_string(tag_id)).append("_").append(std::to_string(input_index));
  OpDescPtr op_desc = MakeShared<OpDesc>(node_name, DATA);
  GE_CHECK_NOTNULL(op_desc);
  op_desc->SetName(node_name);
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, ATTR_NAME_DATA_TRANSFER_TYPE, kKernelInsideTransferType),
                         FAILED, "Failed to set attr:%s value:%d for node:%s.",
                         ATTR_NAME_DATA_TRANSFER_TYPE.c_str(), kKernelInsideTransferType, node_name.c_str());

  int32_t max_num = ge::EmbeddingServicePassManager::GetInstance().GetMaxNumLimit();
  int32_t embedding_dim = -1;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(update_node->GetOpDesc(), ATTR_NAME_EMBEDDING_DIM, embedding_dim),
                         FAILED, "Failed to get attr:%s from op:%s.",
                         ATTR_NAME_EMBEDDING_DIM.c_str(), update_node->GetName().c_str());
  // set input shape
  GeTensorDesc tensor_desc;
  std::vector<std::pair<int64_t, int64_t>> ranges;
  if (input_index == 1) {
    GeShape geShape({-1});
    tensor_desc.SetOriginShape(geShape);
    tensor_desc.SetShape(geShape);
    tensor_desc.SetDataType(DT_INT64);
    ranges = {{1, max_num * rank_size_}};
  } else {
    GeShape geShape({-1, embedding_dim});
    tensor_desc.SetOriginShape(geShape);
    tensor_desc.SetShape(geShape);
    tensor_desc.SetDataType(DT_FLOAT);
    ranges = {{1, max_num * rank_size_}, {embedding_dim, embedding_dim}};
  }
  tensor_desc.SetShapeRange(ranges);
  tensor_desc.SetOriginShapeRange(ranges);
  op_desc->AddInputDesc(tensor_desc);
  op_desc->AddOutputDesc(tensor_desc);
  // set attributes for input node
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(op_desc, ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_PS),
                         FAILED, "Failed to set attr:%s value:%s for op:%s.",
                         ATTR_NAME_PROCESS_NODE_ENGINE_ID.c_str(), PNE_ID_PS.c_str(), op_desc->GetName().c_str());
  data_node = graph->AddNode(op_desc);
  GE_CHECK_NOTNULL(data_node);
  return SUCCESS;
}

Status EmbeddingServicePass::CreateRemoteUpdateNode(const ComputeGraphPtr &graph, const NodePtr &old_node,
                                                    const int32_t tag_id, NodePtr &new_node,
                                                    int32_t &cur_update_tag_id) {
  (void) cur_update_tag_id;
  auto old_op_desc = old_node->GetOpDesc();
  GE_CHECK_NOTNULL(old_op_desc);
  // create new op desc
  std::string op_type = HCOMCOLLREMOTEUPDATEPAIRED;
  std::string node_name = op_type + "_" + std::to_string(tag_id);
  OpDescPtr op_desc = MakeShared<OpDesc>(node_name, op_type);
  GE_CHECK_NOTNULL(op_desc);
  // get max_num
  int32_t max_num = -1;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(old_op_desc, ATTR_NAME_MAX_KEY_NUM, max_num), FAILED,
                         "Failed to get attr[%s] from op[%s].",
                         ATTR_NAME_MAX_KEY_NUM.c_str(), old_node->GetName().c_str());
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(old_op_desc, ATTR_NAME_MAX_KEY_NUM,
                                           ge::EmbeddingServicePassManager::GetInstance().GetMaxNumLimit()),
                         FAILED, "Failed to get attr[%s] from op[%s].",
                         ATTR_NAME_MAX_KEY_NUM.c_str(), old_node->GetName().c_str());
  // get embedding_dim
  int32_t embedding_dim = -1;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(old_op_desc, ATTR_NAME_EMBEDDING_DIM, embedding_dim), FAILED,
                         "Failed to get attr[%s] from op[%s].",
                         ATTR_NAME_EMBEDDING_DIM.c_str(), old_node->GetName().c_str());
  // insert input tensor desc
  op_desc->AddInputDesc(GeTensorDesc(GeShape({1}), FORMAT_ND, DT_INT32));
  op_desc->AddInputDesc(GeTensorDesc(GeShape({max_num}), FORMAT_ND, DT_INT64));
  op_desc->AddInputDesc(GeTensorDesc(GeShape({max_num, embedding_dim}), FORMAT_ND, DT_FLOAT));
  op_desc->AddInputDesc(GeTensorDesc(GeShape({max_num}), FORMAT_ND, DT_INT64));
  op_desc->AddInputDesc(GeTensorDesc(GeShape({1}), FORMAT_ND, DT_INT64));
  op_desc->AddInputDesc(GeTensorDesc(GeShape({kPsSegmentsShape}), FORMAT_ND, DT_INT64));
  op_desc->AddInputDesc(GeTensorDesc(GeShape({1}), FORMAT_ND, DT_INT64));
  auto global_step_node = graph->FindNode(kTFGlobalStep);
  if (global_step_node != nullptr) {
    op_desc->AddInputDesc(GeTensorDesc(GeShape({1}), FORMAT_ND, DT_INT64));
  }
  // set embedding attr
  // For dffm network, train and eval will repeat, tag_id for lookup
  // should avoid repeat.
  GE_CHK_STATUS_RET(SetEmbeddingAttr(old_op_desc, op_desc, -1, embedding_dim),
                    "Failed to set embedding attr for op[%s].", node_name.c_str());
  GE_CHK_STATUS_RET(GetAndSetExtraAttr(old_op_desc, op_desc),
                    "Failed to set extra attr for op[%s].", node_name.c_str());
  new_node = graph->AddNode(op_desc);
  GE_CHECK_NOTNULL(new_node);
  return SUCCESS;
}

Status EmbeddingServicePass::BuildSaveEvictSubgraph(const ComputeGraphPtr &graph,
                                                    const NodePtr &save_or_evict_node) {
  static int32_t save_evict_index = 0;
  int32_t current_save_evict_index = save_evict_index++;
  std::string group(kGroupNamePrefix);
  group.append(std::to_string(current_save_evict_index));
  GELOGI("Generate group:%s for graph:%s.", group.c_str(), graph->GetName().c_str());
  std::string option_rank_id;
  int32_t rank_id_value = 0;
  if ((GetContext().GetOption(OPTION_EXEC_RANK_ID, option_rank_id) == GRAPH_SUCCESS) && (!option_rank_id.empty())) {
    (void)ConvertToInt32(option_rank_id, rank_id_value);
  }

  NodePtr new_node;
  const auto type = save_or_evict_node->GetType();
  if (type != EMBEDDING_TABLE_EVICT && rank_id_value == 0) {
    auto in_anchor = save_or_evict_node->GetInDataAnchor(kSaveStepIndex);
    GE_CHECK_NOTNULL(in_anchor);
    auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(peer_out_anchor);
    new_node = peer_out_anchor->GetOwnerNode();
    GE_CHECK_NOTNULL(new_node);
    GE_CHK_STATUS_RET_NOLOG(CreateAndLinkInputNodeForSaveRestore(graph, new_node, current_save_evict_index));
  } else {
    GE_CHK_STATUS_RET_NOLOG(CreateConstNodeForSave(graph, current_save_evict_index, new_node));
  }
  GE_CHK_STATUS_RET_NOLOG(CreateNpuSubgraphForEvict(graph, current_save_evict_index, group, new_node, type));
  // replace ps_id const node with data node
  GE_CHK_STATUS_RET_NOLOG(ReplaceConstantInputNodeToData(graph, current_save_evict_index,
                                                         1, save_or_evict_node, false));
  return SUCCESS;
}

Status EmbeddingServicePass::CreateAndLinkInputNodeForSaveRestore(const ComputeGraphPtr &graph,
                                                                  const NodePtr &input_node,
                                                                  const int32_t index) const {
  std::string node_name = "embedding_save_input_";
  node_name.append(std::to_string(index)).append("_").append(std::to_string(0));
  OpDescPtr op_desc = MakeShared<OpDesc>(node_name, DATA);
  GE_CHECK_NOTNULL(op_desc);
  op_desc->SetName(node_name);
  // set input shape
  if (op_desc->GetType() == DATA) {
    GeTensorDesc tensor_desc(GeShape({1}), FORMAT_ND, DT_UINT64);
    op_desc->AddInputDesc(tensor_desc);
    op_desc->AddOutputDesc(tensor_desc);
    GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, ATTR_NAME_DATA_TRANSFER_TYPE, kKernelInsideTransferType),
                           FAILED, "Failed to set attr:%s value:%d for node:%s.",
                           ATTR_NAME_DATA_TRANSFER_TYPE.c_str(), kKernelInsideTransferType,
                           node_name.c_str());
  }
  // set attributes for input node
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(op_desc, ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_PS),
                         FAILED, "Failed to set attr:%s value:%s for op:%s.",
                         ATTR_NAME_PROCESS_NODE_ENGINE_ID.c_str(), PNE_ID_PS.c_str(), op_desc->GetName().c_str());
  NodePtr new_input_node = graph->AddNode(op_desc);
  GE_CHECK_NOTNULL(new_input_node);

  auto out_data_anchor = input_node->GetOutDataAnchor(0);
  GE_CHECK_NOTNULL(out_data_anchor);
  for (const auto &in_data_anchor : out_data_anchor->GetPeerInDataAnchors()) {
    GE_CHECK_NOTNULL(in_data_anchor);
    const auto &peer_node = in_data_anchor->GetOwnerNode();
    GE_CHECK_NOTNULL(peer_node);
    const auto in_index = in_data_anchor->GetIdx();
    auto peer_out_anchor = in_data_anchor->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(peer_out_anchor);
    GE_CHK_STATUS_RET(GraphUtils::RemoveEdge(peer_out_anchor, in_data_anchor),
                      "[Remove][DataEdge] between op:%s and op:%s failed",
                      input_node->GetName().c_str(), peer_node->GetName().c_str());
    GE_CHK_STATUS_RET(GraphUtils::AddEdge(new_input_node->GetOutDataAnchor(0), peer_node->GetInDataAnchor(in_index)),
                      "Failed to add edge between op:%s(%s) and op:%s(%s).",
                      new_input_node->GetName().c_str(), new_input_node->GetType().c_str(),
                      peer_node->GetName().c_str(), peer_node->GetType().c_str());
  }
  return SUCCESS;
}

Status EmbeddingServicePass::CreateNpuSubgraphForSave(const ComputeGraphPtr &graph, const NodePtr &new_node,
                                                      const int32_t index, const std::string &group,
                                                      const std::string &type) {
  std::vector<std::string> comm_group_names {group};
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetListStr(graph, ATTR_NAME_COMM_GROUP_NAMES, comm_group_names), FAILED,
                         "Failed to set attr:%s value:%s for graph:%s.",
                         ATTR_NAME_COMM_GROUP_NAMES.c_str(), group.c_str(), graph->GetName().c_str());
  // restore run before training, avoid checking hccl comm
  const std::string name_suffix = (type == EMBEDDING_TABLE_IMPORT) ? std::to_string(index) + "_NO_CALCULATION" :
                                                                     std::to_string(index);

  NodePtr broadcast_node;
  GE_CHK_STATUS_RET_NOLOG(CreateRemoteSaveNode(graph, name_suffix, HCOMBROADCAST, group, broadcast_node));
  NodePtr gather_node;
  GE_CHK_STATUS_RET_NOLOG(CreateRemoteSaveNode(graph, name_suffix, HCOMGATHER, group, gather_node));
  NodePtr netoutput_node;
  GE_CHK_STATUS_RET_NOLOG(CreateNetOutputForSave(graph, index, netoutput_node));
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(new_node->GetOutDataAnchor(0), broadcast_node->GetInDataAnchor(0)),
                    "Failed to add edge between op:%s(%s) and op:%s(%s).",
                    new_node->GetName().c_str(), new_node->GetType().c_str(),
                    broadcast_node->GetName().c_str(), broadcast_node->GetType().c_str());
  const uint32_t out_data_index = (type == EMBEDDING_TABLE_EVICT) ? 1 : 0;
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(new_node->GetOutDataAnchor(out_data_index), gather_node->GetInDataAnchor(0)),
                    "Failed to add edge between op:%s(%s) and op:%s(%s).",
                    new_node->GetName().c_str(), new_node->GetType().c_str(),
                    gather_node->GetName().c_str(), gather_node->GetType().c_str());
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(broadcast_node->GetOutControlAnchor(), gather_node->GetInControlAnchor()),
                    "Failed to add edge between op:%s(%s) and op:%s(%s).",
                    broadcast_node->GetName().c_str(), broadcast_node->GetType().c_str(),
                    gather_node->GetName().c_str(), gather_node->GetType().c_str());
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(gather_node->GetOutControlAnchor(), netoutput_node->GetInControlAnchor()),
                    "Failed to add edge between op:%s(%s) and op:%s(%s).",
                    gather_node->GetName().c_str(), gather_node->GetType().c_str(),
                    netoutput_node->GetName().c_str(), netoutput_node->GetType().c_str());

  return SUCCESS;
}

Status EmbeddingServicePass::CreateNpuSubgraphForEvict(const ComputeGraphPtr &graph, const int32_t index,
                                                       const std::string &group, const NodePtr &new_node,
                                                       const std::string &type) {
  if (rank_size_ == 1) {
    GE_CHK_STATUS_RET(CreateNpuSubgraphForSave(graph, new_node, index, group, type),
                      "Failed to create npu graph");
  } else {
    GE_CHK_STATUS_RET(CreateNpuGraphWithAllgather(graph, index, group, new_node, type),
                      "Failed to create npu graph");
  }
  return SUCCESS;
}

Status EmbeddingServicePass::CreateAndLinkHcomNode(const ComputeGraphPtr &graph, const int32_t index,
                                                   const std::string &group, const NodePtr &const_node,
                                                   const std::string &type) {
  NodePtr broadcast_node;
  NodePtr gather_node;
  NodePtr const_for_allgather_node;
  NodePtr all_gather_node;
  NodePtr netoutput_node;
  const std::string name_suffix = (type == EMBEDDING_TABLE_IMPORT) ? std::to_string(index) + "_NO_CALCULATION" :
                                                                     std::to_string(index);
  GE_CHK_STATUS_RET_NOLOG(CreateRemoteSaveNode(graph, name_suffix, HCOMBROADCAST, group, broadcast_node));
  GE_CHK_STATUS_RET_NOLOG(CreateRemoteSaveNode(graph, name_suffix, HCOMGATHER, group, gather_node));
  GE_CHK_STATUS_RET_NOLOG(CreateRemoteAllGatherNode(graph, index, HCOMALLGATHER, all_gather_node));
  GE_CHK_STATUS_RET_NOLOG(CreateNetOutputForSave(graph, index, netoutput_node));
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(const_node->GetOutDataAnchor(0), broadcast_node->GetInDataAnchor(0)),
                    "Failed to add edge between op:%s(%s) and op:%s(%s).",
                    const_node->GetName().c_str(), const_node->GetType().c_str(),
                    broadcast_node->GetName().c_str(), broadcast_node->GetType().c_str());
  const uint32_t out_data_index = (const_node->GetType() == CONSTANTOP) ? 1 : 0;
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(const_node->GetOutDataAnchor(out_data_index), gather_node->GetInDataAnchor(0)),
                    "Failed to add edge between op:%s(%s) and op:%s(%s).",
                    const_node->GetName().c_str(), const_node->GetType().c_str(),
                    gather_node->GetName().c_str(), gather_node->GetType().c_str());
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(broadcast_node->GetOutControlAnchor(), gather_node->GetInControlAnchor()),
                    "Failed to add edge between op:%s(%s) and op:%s(%s).",
                    broadcast_node->GetName().c_str(), broadcast_node->GetType().c_str(),
                    gather_node->GetName().c_str(), gather_node->GetType().c_str());
  GE_CHK_STATUS_RET_NOLOG(CreateConstNodeForSave(graph, index + 1, const_for_allgather_node));
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(gather_node->GetOutControlAnchor(),
                                        const_for_allgather_node->GetInControlAnchor()),
                    "Failed to add control edge between op:%s(%s) and op:%s(%s).", gather_node->GetName().c_str(),
                    gather_node->GetType().c_str(), const_for_allgather_node->GetName().c_str(),
                    const_for_allgather_node->GetType().c_str());
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(const_for_allgather_node->GetOutDataAnchor(0), all_gather_node->GetInDataAnchor(0)),
                    "Failed to add edge between op:%s(%s) and op:%s(%s).",
                    const_for_allgather_node->GetName().c_str(), const_for_allgather_node->GetType().c_str(),
                    all_gather_node->GetName().c_str(), all_gather_node->GetType().c_str());
  // allgather  ->  netoutput
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(all_gather_node->GetOutControlAnchor(), netoutput_node->GetInControlAnchor()),
                    "Failed to add edge between op:%s(%s) and op:%s(%s).", all_gather_node->GetName().c_str(),
                    all_gather_node->GetType().c_str(), netoutput_node->GetName().c_str(),
                    netoutput_node->GetType().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::CreateAndLinkAllGatherNode(const ComputeGraphPtr &graph, const int32_t index,
                                                        const NodePtr &new_node) {
  NodePtr netoutput_node;
  GE_CHK_STATUS_RET_NOLOG(CreateNetOutputForSave(graph, index, netoutput_node));
  NodePtr all_gather_node;
  GE_CHK_STATUS_RET_NOLOG(CreateRemoteAllGatherNode(graph, index, HCOMALLGATHER, all_gather_node));
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(new_node->GetOutDataAnchor(0), all_gather_node->GetInDataAnchor(0)),
                    "Failed to add edge between op:%s(%s) and op:%s(%s).",
                    new_node->GetName().c_str(), new_node->GetType().c_str(),
                    all_gather_node->GetName().c_str(), all_gather_node->GetType().c_str());
  // allgather  ->  netoutput
  GE_CHK_STATUS_RET(GraphUtils::AddEdge(all_gather_node->GetOutControlAnchor(), netoutput_node->GetInControlAnchor()),
                    "Failed to add edge between op:%s(%s) and op:%s(%s).", all_gather_node->GetName().c_str(),
                    all_gather_node->GetType().c_str(), netoutput_node->GetName().c_str(),
                    netoutput_node->GetType().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::CreateNpuGraphWithAllgather(const ComputeGraphPtr &graph, const int32_t index,
                                                         const std::string &group, const NodePtr &new_node,
                                                         const std::string &type) {
  std::string option_rank_id;
  int32_t rank_id_value = 0;
  if ((GetContext().GetOption(OPTION_EXEC_RANK_ID, option_rank_id) == GRAPH_SUCCESS) && (!option_rank_id.empty())) {
    (void)ConvertToInt32(option_rank_id, rank_id_value);
  }

  std::string evict_group = kEvictAllGatherGroup;
  std::vector<std::string> comm_group_names {group, evict_group};
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetListStr(graph, ATTR_NAME_COMM_GROUP_NAMES, comm_group_names), FAILED,
                         "Failed to set attr:%s value:%s for graph:%s.",
                         ATTR_NAME_COMM_GROUP_NAMES.c_str(), group.c_str(), graph->GetName().c_str());
  if (rank_id_value == 0) {
    // const -> bcast  -> gather -> allgather
    GE_CHK_STATUS_RET(CreateAndLinkHcomNode(graph, index, group, new_node, type), "CreateAndLinkHcomNode failed");
  } else {
    // const  -> allgather
    GE_CHK_STATUS_RET(CreateAndLinkAllGatherNode(graph, index, new_node), "CreateAndLinkAllGatherNode failed");
  }
  return SUCCESS;
}

Status EmbeddingServicePass::CreateConstNodeForSave(const ComputeGraphPtr &graph,
                                                    const int32_t save_index,
                                                    NodePtr &input_node) const {
  std::string node_name = "embedding_save_input_";
  node_name.append(std::to_string(save_index));
  OpDescPtr op_desc = MakeShared<OpDesc>(node_name, CONSTANTOP);
  GE_CHECK_NOTNULL(op_desc);
  op_desc->SetName(node_name);
  uint64_t value = 0UL;
  GeTensorDesc tensor_desc(GeShape({1}), FORMAT_ND, DT_UINT64);
  GeTensorPtr const_value = MakeShared<GeTensor>(tensor_desc, reinterpret_cast<uint8_t *>(&value), sizeof(uint64_t));
  GE_CHECK_NOTNULL(const_value);
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetTensor(op_desc, ATTR_NAME_WEIGHTS, const_value), FAILED,
                         "Set tensor failed, name:%s", node_name.c_str());
  op_desc->AddOutputDesc(tensor_desc);
  op_desc->AddOutputDesc(tensor_desc);
  input_node = graph->AddNode(op_desc);
  GE_CHECK_NOTNULL(input_node);
  return SUCCESS;
}

Status EmbeddingServicePass::CreateNetOutputForSave(const ComputeGraphPtr &graph,
                                                    const int32_t save_index,
                                                    NodePtr &netoutput_node) const {
  std::string node_name = "embedding_save_output_";
  node_name.append(std::to_string(save_index));
  OpDescPtr op_desc = MakeShared<OpDesc>(node_name, NETOUTPUT);
  GE_CHECK_NOTNULL(op_desc);
  netoutput_node = graph->AddNode(op_desc);
  GE_CHECK_NOTNULL(netoutput_node);
  return SUCCESS;
}

Status EmbeddingServicePass::CreateRemoteAllGatherNode(const ComputeGraphPtr &graph, const int32_t evict_index,
                                                       const std::string &node_type, NodePtr &node) const {
  std::string node_name = node_type + std::to_string(evict_index);
  OpDescPtr op_desc = MakeShared<OpDesc>(node_name, node_type);
  GE_CHECK_NOTNULL(op_desc);
  op_desc->AddInputDesc(GeTensorDesc(GeShape({1}), FORMAT_ND, DT_UINT64));
  op_desc->AddOutputDesc(GeTensorDesc(GeShape({1}), FORMAT_ND, DT_UINT64));
  constexpr const char *kRankSize = "rank_size";
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, kRankSize, rank_size_), FAILED,
                         "Failed to set attr:%s value:%d for op:%s.",
                         kRankSize, kDefaultRankSize, node_name.c_str());
  std::string group = kEvictAllGatherGroup;
  constexpr const char *kGroup = "group";
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(op_desc, kGroup, group), FAILED,
                         "Failed to set attr:%s value:%s for op:%s.",
                         kGroup, group.c_str(), node_name.c_str());
  node = graph->AddNode(op_desc);
  GE_CHECK_NOTNULL(node);
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_NPU),
                         FAILED, "Failed to set attr[%s] value[%s] for op[%s].",
                         ATTR_NAME_PROCESS_NODE_ENGINE_ID.c_str(), PNE_ID_NPU.c_str(),
                         node->GetOpDesc()->GetName().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::CreateRemoteSaveNode(const ComputeGraphPtr &graph, const std::string &name_suffix,
                                                  const std::string &node_type, const std::string &group,
                                                  NodePtr &node) const {
  std::string node_name = node_type + name_suffix;
  OpDescPtr op_desc = MakeShared<OpDesc>(node_name, node_type);
  GE_CHECK_NOTNULL(op_desc);
  op_desc->AddInputDesc(GeTensorDesc(GeShape({1}), FORMAT_ND, DT_UINT64));
  op_desc->AddOutputDesc(GeTensorDesc(GeShape({1}), FORMAT_ND, DT_UINT64));
  constexpr const char *kRootRank = "root_rank";
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, kRootRank, kDefaultRankId), FAILED,
                         "Failed to set attr:%s value:%d for op:%s.",
                         kRootRank, kDefaultRankId, node_name.c_str());
  constexpr const char *kRankSize = "rank_size";
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, kRankSize, kDefaultRankSize), FAILED,
                         "Failed to set attr:%s value:%d for op:%s.",
                         kRankSize, kDefaultRankSize, node_name.c_str());
  constexpr const char *kGroup = "group";
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(op_desc, kGroup, group), FAILED,
                         "Failed to set attr:%s value:%s for op:%s.",
                         kGroup, group.c_str(), node_name.c_str());
  node = graph->AddNode(op_desc);
  GE_CHECK_NOTNULL(node);
  return SUCCESS;
}

Status EmbeddingServicePass::LinkRemoteLookupAndUpdateNode(int32_t &cur_lookup_tag_id,
                                                           int32_t &cur_update_tag_id) const {
  int32_t max_lookup_tag_id = -1;
  int32_t max_update_tag_id = -1;
  for (const auto &one_remote_lookup_node : remote_lookup_nodes_) {
    int32_t table_id = std::get<0>(one_remote_lookup_node);
    std::string key_name = std::get<1>(one_remote_lookup_node);
    int32_t tag_id = -1;
    GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(std::get<2>(one_remote_lookup_node)->GetOpDesc(), kOpTagAttr, tag_id),
                           FAILED, "Failed to get attr tag value:%d for op:%s.",
                           tag_id, std::get<2>(one_remote_lookup_node)->GetOpDesc()->GetName().c_str());
    max_lookup_tag_id = std::max(max_lookup_tag_id, tag_id);
    for (const auto &one_remote_update_node : remote_update_nodes_) {
      int32_t update_node_table_id = std::get<0>(one_remote_update_node);
      std::string update_node_key_name = std::get<1>(one_remote_update_node);
      if (update_node_table_id == table_id && update_node_key_name == key_name) {
        NodePtr remote_lookup_node = std::get<2>(one_remote_lookup_node);
        NodePtr remote_update_node = std::get<2>(one_remote_update_node);
        GE_CHECK_NOTNULL(remote_lookup_node);
        GE_CHECK_NOTNULL(remote_update_node);

        constexpr int32_t kLinkNum = 4;
        constexpr int32_t kLookupNodeOutputOffset = 1;
        constexpr int32_t kUpdateNodeInputOffset = 3;
        for (int32_t index = 0; index < kLinkNum; index++) {
          GE_CHK_STATUS_RET(GraphUtils::AddEdge(remote_lookup_node->GetOutDataAnchor(index + kLookupNodeOutputOffset),
                                                remote_update_node->GetInDataAnchor(index + kUpdateNodeInputOffset)),
                            "Failed to add data edge between op[%s] and op[%s].", remote_lookup_node->GetName().c_str(),
                            remote_update_node->GetName().c_str());
        }
        GELOGI("Success to add data edge between op[%s] and op[%s].", remote_lookup_node->GetName().c_str(),
               remote_update_node->GetName().c_str());
        GE_CHK_STATUS_RET_NOLOG(SetStreamAndParallelGroup(remote_lookup_node, remote_update_node));
        GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(remote_update_node->GetOpDesc(), kOpTagAttr, tag_id), FAILED,
                               "Failed to get attr tag value:%d for op:%s.",
                               tag_id, remote_update_node->GetOpDesc()->GetName().c_str());
        max_update_tag_id = std::max(max_update_tag_id, tag_id);
      }
    }
  }
  GE_CHK_STATUS_RET_NOLOG(StorageMaxTagId(cur_lookup_tag_id, cur_update_tag_id,
                                          max_lookup_tag_id, max_update_tag_id));
  return SUCCESS;
}

Status EmbeddingServicePass::SetStreamAndParallelGroup(NodePtr &remote_lookup_node, NodePtr &remote_update_node) const {
  if (ge::EmbeddingServicePassManager::GetInstance().GetExecuteTimes() != -1) {
    std::string stream_label;
    if (AttrUtils::GetStr(remote_lookup_node->GetOpDesc(), ATTR_NAME_STREAM_LABEL, stream_label) &&
        !stream_label.empty()) {
      GE_CHK_STATUS_RET(SetStreamLabel(remote_update_node, stream_label),
                        "Failed to set stream label:%s to node:%s(%s).", stream_label.c_str(),
                        remote_update_node->GetName().c_str(), remote_update_node->GetType().c_str());
      GELOGI("Success to set stream label:%s to node:%s(%s)", stream_label.c_str(),
             remote_update_node->GetName().c_str(), remote_update_node->GetType().c_str());
    }
    // GE Set parallel group attr, for parallel_group pass.
    std::string group_name = "hcom_op_" + stream_label;
    (void)AttrUtils::SetStr(remote_update_node->GetOpDesc(), ATTR_NAME_PARALLEL_GROUP, group_name);
    (void)AttrUtils::SetStr(remote_lookup_node->GetOpDesc(), ATTR_NAME_PARALLEL_GROUP, group_name);
  }
  return SUCCESS;
}

Status EmbeddingServicePass::StorageMaxTagId(int32_t &cur_lookup_tag_id, int32_t &cur_update_tag_id,
                                             const int32_t max_lookup_tag_id, const int32_t max_update_tag_id) const {
  if ((remote_lookup_nodes_.size() >= 1) && (remote_update_nodes_.size() >= 1)) {
    cur_lookup_tag_id = max_lookup_tag_id + 1;
    cur_update_tag_id = max_update_tag_id + 1;
    if (rank_size_ > 1) {
      cur_lookup_tag_id += (1 - (rank_id_ / (rank_size_ / kPsLookupModelMultiple))) *
                           (rank_size_ / kPsLookupModelMultiple);
    }
    GELOGI("Success to storage max lookup tag_id:%d and update tag_id:%d", cur_lookup_tag_id, cur_update_tag_id);
  }
  return SUCCESS;
}

Status EmbeddingServicePass::RefreshTagIdForUpdate(NodePtr &remote_lookup_node, NodePtr &remote_update_node,
                                                   OpDescPtr &op_desc) const {
  int32_t lookup_tag_id = -1;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(remote_lookup_node->GetOpDesc(), kOpTagAttr, lookup_tag_id), FAILED,
                         "Failed to get attr:%s value:%d for op:%s.",
                         kOpTagAttr, lookup_tag_id, remote_lookup_node->GetName().c_str());
  // todo rank_size_ = 1
  int32_t update_tag_id = lookup_tag_id + kRemoteUpdateTagIdOffset;
  if (rank_size_ != 1) {
    update_tag_id -= ps_lookup_tag_id_gap_;
  }
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(remote_update_node->GetOpDesc(), kOpTagAttr, update_tag_id), FAILED,
                         "Failed to set attr:%s value:%d for op:%s.",
                         kOpTagAttr, update_tag_id, remote_update_node->GetName().c_str());
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, ATTR_NAME_TAG_ID, update_tag_id), FAILED,
                         "Failed to set attr tag_id value:%d for op:%s.",
                         update_tag_id, remote_update_node->GetName().c_str());
  GELOGI("Success to refresh tag id values:%d for op:%s.", update_tag_id, remote_update_node->GetName().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::ReplaceEdgeToDataNode(NodePtr &target_input_node, NodePtr &data_node) const {
  // replace edge from ps_id const node to data node
  for (const auto &out_data_anchor : target_input_node->GetAllOutDataAnchors()) {
    GE_CHECK_NOTNULL(out_data_anchor);
    for (const auto &in_data_anchor : out_data_anchor->GetPeerInDataAnchors()) {
      GE_CHECK_NOTNULL(in_data_anchor);
      const auto &node = in_data_anchor->GetOwnerNode();
      GE_CHECK_NOTNULL(node);
      GE_CHK_STATUS_RET(GraphUtils::ReplaceEdgeSrc(out_data_anchor, in_data_anchor, data_node->GetOutDataAnchor(0)),
                        "Failed to replace edge from op:%s(%s) to op:%s(%s), new src op:%s(%s).",
                        target_input_node->GetName().c_str(), target_input_node->GetType().c_str(),
                        node->GetName().c_str(), node->GetType().c_str(),
                        data_node->GetName().c_str(), data_node->GetType().c_str());
      GELOGD("Success to replace edge from op:%s(%s) to op:%s(%s), new src op:%s(%s).",
             target_input_node->GetName().c_str(), target_input_node->GetType().c_str(), node->GetName().c_str(),
             node->GetType().c_str(), data_node->GetName().c_str(), data_node->GetType().c_str());
    }
  }
  return SUCCESS;
}

Status EmbeddingServicePass::ReplaceConstantInputNodeToData(const ComputeGraphPtr &graph,
                                                            const int32_t node_index,
                                                            const int32_t input_index,
                                                            const NodePtr &es_node,
                                                            bool update_flag) {
  auto in_anchor = es_node->GetInDataAnchor(input_index);
  GE_CHECK_NOTNULL(in_anchor);
  auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
  GE_CHECK_NOTNULL(peer_out_anchor);
  auto target_input_node = peer_out_anchor->GetOwnerNode();
  if (update_flag) {
    auto superior_in_anchor = target_input_node->GetInDataAnchor(input_index);
    GE_CHECK_NOTNULL(superior_in_anchor);
    auto superior_peer_out_anchor = superior_in_anchor->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(superior_peer_out_anchor);
    auto table_id_node = superior_peer_out_anchor->GetOwnerNode();
    target_input_node = table_id_node;
    GELOGD("Success to get constant table id node for update node:%s", es_node->GetName().c_str());
  }
  GE_CHK_BOOL_RET_STATUS((target_input_node->GetType() == CONSTANT) || (target_input_node->GetType() == CONSTANTOP),
                         FAILED, "Node[%s] is not constant op, type[%s].",
                         target_input_node->GetName().c_str(), target_input_node->GetType().c_str());
  // create data node
  std::string new_node_name(es_node->GetType());
  new_node_name.append("_").append(std::to_string(node_index))
      .append("_input_").append(std::to_string(input_index));
  if (es_node->GetType() == EMBEDDING_TABLE_FIND_AND_INIT) {
    new_node_name.append("_").append(std::to_string(ps_lookup_node_index_));
  }
  OpDescPtr op_desc = MakeShared<OpDesc>(new_node_name, DATA);
  GE_CHECK_NOTNULL(op_desc);
  op_desc->SetName(new_node_name);
  GeTensorDesc tensor_desc(GeShape({-1}), FORMAT_ND, DT_INT32);
  op_desc->AddInputDesc(tensor_desc);
  op_desc->AddOutputDesc(tensor_desc);
  NodePtr data_node = graph->AddNode(op_desc);
  GE_CHECK_NOTNULL(data_node);
  GE_CHK_STATUS_RET_NOLOG(ReplaceEdgeToDataNode(target_input_node, data_node));
  // set data transfer attr for data node
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, ATTR_NAME_DATA_TRANSFER_TYPE, kKernelInsideTransferType),
                         FAILED, "Failed to set attr:%s value:%d for node:%s.",
                         ATTR_NAME_DATA_TRANSFER_TYPE.c_str(), kKernelInsideTransferType, new_node_name.c_str());
  // remove old node from graph
  GE_CHK_STATUS_RET(graph->RemoveNode(target_input_node),
                    "Remove old node:%s from graph:%s failed.",
                    target_input_node->GetName().c_str(), graph->GetName().c_str());
  GELOGD("Success to replace node:%s(%s) with node:%s(%s) in graph:%s",
         target_input_node->GetName().c_str(), target_input_node->GetType().c_str(),
         data_node->GetName().c_str(), data_node->GetType().c_str(), graph->GetName().c_str());
  return SUCCESS;
}

Status EmbeddingServicePass::SetStreamLabelForFM(const NodePtr &feature_mapping_node, int32_t node_id) const {
  string stream_label = "feature_mapping" + std::to_string(node_id % 2);
  GE_CHK_STATUS_RET(SetStreamLabel(feature_mapping_node, stream_label),
                    "Failed to [Set][StreamLabel] %s to op:%s(%s).", stream_label.c_str(),
                    feature_mapping_node->GetName().c_str(), feature_mapping_node->GetType().c_str());
  GELOGI("Set stream label:%s to op:%s(%s)", stream_label.c_str(),
         feature_mapping_node->GetName().c_str(), feature_mapping_node->GetType().c_str());
  return SUCCESS;
}

REG_PASS_OPTION("EmbeddingServicePass").LEVELS(OoLevel::kO0);
}  // namespace ge

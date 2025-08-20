/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "fftsplus_graph_rescope.h"
#include "rescope_utils.h"
#include "inc/ffts_log.h"
#include "inc/ffts_utils.h"
#include "common/sgt_slice_type.h"
#include "graph/utils/node_utils.h"
#include <memory>
#include <mutex>
#include <vector>
#include <unordered_set>
#include <nlohmann/json.hpp>
#include "optimizer/cache_optimizer/cache_manager.h"
#include "inc/ffts_utils.h"
#include "engine/engine_manager.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils_ex.h"
#include "graph/ge_context.h"
#include "graph/tuning_utils.h"
#include "inc/ffts_configuration.h"
#include "ge/ge_api_types.h"
#include "common/aicore_util_attr_define.h"
#include "common/aicore_util_constants.h"

namespace ffts {
namespace {
  constexpr uint32_t kMinSize = 5U;
}

size_t FFTSGraphPartition::GetSizeNeglectUselessNodes(const std::vector<ge::NodePtr> &nodes) const {
  size_t ret = 0;
  for (const auto &node : nodes) {
    if (kFFTSUselessNodeTypes.count(node->GetType()) > 0) {
      continue;
    }
    ret++;
  }
  return ret;
}

Status FFTSGraphPartition::StaticSplit(ge::ComputeGraphPtr &graph) {
  FFTS_CHECK(graph == nullptr, FFTS_LOGW("Static graph pointer is nullptr"), return FAILED);
  std::string graph_name = graph->GetName();
  ge::ComputeGraphPtr clone_graph_ptr = RemoveUselessInputNodes(graph, graph_name);
  if (clone_graph_ptr == nullptr) {
    FFTS_LOGW("Preprocess static graph [%s] failed", graph_name.c_str());
    return FAILED;
  }

  std::vector<std::vector<ge::NodePtr>> ffts_nodes;

  // union
  RescopeUtils rescope_utils;
  if (rescope_utils.SplitStaicFFTSSubGraphs(clone_graph_ptr, ffts_nodes) != SUCCESS) {
    FFTS_LOGW("Split static graph [%s] failed", graph_name.c_str());
    return FAILED;
  }
  for (const auto &nodes : ffts_nodes) {
    size_t valid_node_num = GetSizeNeglectUselessNodes(nodes);
    if (valid_node_num < kMinSize) {
      FFTS_LOGD("valid_node_num: %zu", valid_node_num);
      continue;
    }
    if (ConstructNodeMap(graph, nodes) != SUCCESS) {
      FFTS_LOGW("Construct node map failed");
      return FAILED;
    }
  }
  for (const auto &iter : nodeMap_) {
    for (const auto &node : iter.second) {
      if (SetThreadInfo(node, iter.first) != SUCCESS) {
        FFTS_LOGW("Setting thread slice map for node %s failed", node->GetName().c_str());
        return FAILED;
      }
    }
  }
  return SUCCESS;
}

Status FFTSGraphPartition::ConstructNodeMap(const ge::ComputeGraphPtr &graph, const std::vector<ge::NodePtr> &nodes) {
  std::vector<ge::NodePtr> ori_nodes;
  static int scopeid = 0;
  int idx = 0;
  for (const auto &node : nodes) {
    auto oriNode = graph->FindNode(node->GetName());
    if (oriNode == nullptr) {
      FFTS_LOGW("Node [%s] has not been found in graph [%s].", node->GetName().c_str(), graph->GetName().c_str());
      return FAILED;
    }
    FFTS_CHECK(oriNode->GetOpDesc() == nullptr, FFTS_LOGW("Node description is nullptr"), return FAILED);
    const auto &depends = oriNode->GetOpDesc()->GetOpInferDepends();
    if (idx != 0 && !depends.empty()) {
      FFTS_LOGD("It is a second class op:%s", oriNode->GetName().c_str());
      return SUCCESS;
    }
    ori_nodes.push_back(oriNode);
    ++idx;
  }
  uint32_t scope_id = ++scopeid;
  nodeMap_[scope_id] = ori_nodes;
  return SUCCESS;
}

Status FFTSGraphPartition::SetThreadInfo(const ge::NodePtr &node, uint32_t thread_id) const {
  ThreadSliceMap fftsInfo;
  auto op_desc_ptr = node->GetOpDesc();

  fftsInfo.thread_scope_id = thread_id;
  fftsInfo.thread_mode = false;
  fftsInfo.slice_instance_num = 1;
  ThreadSliceMapPtr slice_info_ptr;
  FFTS_MAKE_SHARED(slice_info_ptr = std::make_shared<ThreadSliceMap>(fftsInfo), return FAILED);
  (void)op_desc_ptr->SetExtAttr(kAttrSgtStructInfo, slice_info_ptr);

  FFTS_LOGD("Set node '%s' to FFTS+ subgraph with id: %u.", node->GetName().c_str(), thread_id);
  (void)ge::AttrUtils::SetInt(op_desc_ptr, ge::ATTR_NAME_THREAD_SCOPE_ID, thread_id);
  (void)ge::AttrUtils::SetBool(op_desc_ptr, kTypeFFTSPlus, true);
  (void)ge::AttrUtils::SetInt(op_desc_ptr, kThreadMode, false);
  (void)ge::AttrUtils::SetInt(op_desc_ptr, kThreadId, 0);
  (void)ge::AttrUtils::SetInt(op_desc_ptr, kSliceInstanceNum, 1);
  (void)ge::AttrUtils::SetStr(op_desc_ptr, kOriginalNode, op_desc_ptr->GetName());
  return SUCCESS;
}

ge::ComputeGraphPtr FFTSGraphPartition::RemoveUselessInputNodes(const ge::ComputeGraphPtr &graph,
                                                                const std::string &graph_name) const {
  FFTS_CHECK(graph == nullptr, FFTS_LOGW("Static graph pointer is nullptr"), return nullptr);
  ge::ComputeGraphPtr clone_graph_ptr;

   // clone graph
  FFTS_MAKE_SHARED(clone_graph_ptr = std::make_shared<ge::ComputeGraph>(graph_name), return nullptr);
  std::vector<ge::NodePtr> input_nodes;
  std::vector<ge::NodePtr> output_nodes;
  clone_graph_ptr = ge::GraphUtils::CloneGraph(graph, "", input_nodes, output_nodes);
  if (clone_graph_ptr == nullptr) {
    FFTS_LOGW("Cloning the original compute graph %s failed!", graph_name.c_str());
    return nullptr;
  }

  if (clone_graph_ptr->TopologicalSorting() != ge::GRAPH_SUCCESS) {
    FFTS_LOGW("Clone graph %s topological sort failed!", graph_name.c_str());
    return nullptr;
  }

  for (const auto &node : clone_graph_ptr->GetDirectNode()) {
    if ((kFFTSUselessNodeTypes.count(node->GetType()) > 0 && node->GetInNodes().empty()) ||
        node->GetType() == END) {
      ge::NodeUtils::UnlinkAll(*node);
      (void)ge::GraphUtils::RemoveJustNode(*clone_graph_ptr, node);
    }
  }
  return clone_graph_ptr;
}
}  // namespace ffts+

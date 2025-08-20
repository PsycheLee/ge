/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "inc/ffts_utils.h"
#include <sys/time.h>
#include <sstream>
#include <climits>
#include <cmath>
#include <numeric>
#include "inc/ffts_error_codes.h"
#include "engine/engine_manager.h"
#include "common/util/error_manager/error_manager.h"
#include "platform/platform_info.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "runtime/rt.h"
#include "framework/common/types.h"


namespace ffts {
std::mutex g_report_error_msg_mutex;

FFTSMode GetPlatformFFTSMode() {
  string soc_version = EngineManager::Instance(kFFTSPlusCoreName).GetSocVersion();
  fe::PlatFormInfos platform_infos;
  fe::OptionalInfos opti_compilation_infos;
  auto ret = fe::PlatformInfoManager::Instance().GetPlatformInfos(soc_version, platform_infos,
                                                                  opti_compilation_infos);
  if (ret != SUCCESS) {
    FFTS_LOGW("Failed to retrieve platform information using SOC version [%s].", soc_version.c_str());
    return FFTSMode::FFTS_MODE_NO_FFTS;
  }
  string ffts_mode = "";
  platform_infos.GetPlatformRes(kSocInfo, kFFTSMode, ffts_mode);
  FFTS_LOGD("GetPlatformFFTSMode [%s].", ffts_mode.c_str());
  if (ffts_mode == kFFTSPlus) {
    return FFTSMode::FFTS_MODE_FFTS_PLUS;
  } else if (ffts_mode == kFFTS) {
    return FFTSMode::FFTS_MODE_FFTS;
  }
  return FFTSMode::FFTS_MODE_NO_FFTS;
}

int64_t GetMicroSecondTime() {
  struct timeval tv = {0, 0};
  int ret = gettimeofday(&tv, nullptr);
  if (ret != 0) {
    return 0;
  }
  if (tv.tv_sec < 0 || tv.tv_usec < 0) {
    return 0;
  }
  int64_t micro_multiples = 1000000;
  int64_t second = tv.tv_sec;
  FFTS_INT64_MULCHECK(second, micro_multiples);
  int64_t second_to_micro = second * micro_multiples;
  FFTS_INT64_ADDCHECK(second_to_micro, tv.tv_usec);
  return second_to_micro + tv.tv_usec;
}


void LogErrorMessage(std::string error_code, const std::map<std::string, std::string> &args_map) {
  int result = ErrorManager::GetInstance().ReportErrMessage(error_code, args_map);

  FFTS_LOGE_IF(result != 0, "Faild to call ErrorManager::GetInstance().ReportErrMessage.");
}

std::string RealPath(const std::string &path) {
  if (path.empty()) {
    FFTS_LOGI("The path string is a nullptr.");
    return "";
  }
  if (path.size() >= PATH_MAX) {
    FFTS_LOGI("file path %s is too long!", path.c_str());
    return "";
  }

  // PATH_MAX is the system marco, indicate the maximum length for file path
  // pclint check one param in stack can not exceed 1K bytes
  char resoved_path[PATH_MAX] = {0x00};

  std::string res;

  // path not exists or not allowed to read return nullptr
  // path exists and readable, return the resoved path
  if (realpath(path.c_str(), resoved_path) != nullptr) {
    res = resoved_path;
  } else {
    FFTS_LOGI("Path '%s' does not exist.", path.c_str());
  }
  return res;
}

void DumpGraph(const ge::ComputeGraph &graph, const std::string &suffix) {
  std::shared_ptr<ge::ComputeGraph> compute_graph_ptr = FFTSComGraphMakeShared<ge::ComputeGraph>(graph);
  ge::GraphUtils::DumpGEGraph(compute_graph_ptr, suffix);
}

void DumpSubGraphAndOnnx(const ge::ComputeGraph &graph, const std::string &suffix) {
  for (auto subgraph : graph.GetAllSubgraphs()) {
    DumpGraphAndOnnx(*subgraph, suffix);
  }
}

void DumpGraphAndOnnx(const ge::ComputeGraph &graph, const std::string &suffix) {
  DumpGraph(graph, suffix);
  ge::GraphUtils::DumpGEGraphToOnnx(graph, suffix);
}

bool HasPeerOutNode(const ge::NodePtr &node, const int &anchor_index, ge::NodePtr &peer_out_node) {
  auto in_anchor = node->GetInDataAnchor(anchor_index);
  FFTS_CHECK(in_anchor == nullptr, FFTS_LOGD("The anchor is a nullptr"), return false);
  auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
  FFTS_CHECK(peer_out_anchor == nullptr, FFTS_LOGD("In anchor peer, out anchor is nullptr"), return false);
  peer_out_node = peer_out_anchor->GetOwnerNode();
  FFTS_CHECK(peer_out_node == nullptr, FFTS_LOGD("Peer's outgoing anchor node is null"), return false);
  return true;
}

bool IsSubGraphData(const ge::OpDescPtr &op_desc_ptr) {
  if (op_desc_ptr == nullptr) {
    return false;
  }
  if (op_desc_ptr->GetType() == CONSTANTOP || op_desc_ptr->GetType() == CONSTANT) {
    return true;
  }
  if (op_desc_ptr->GetType() != DATA) {
    return false;
  }
  return op_desc_ptr->HasAttr(ge::ATTR_NAME_PARENT_NODE_INDEX);
}

bool IsSubGraphDataWithControlEdge(const ge::NodePtr &node, uint32_t recurise_cnt) {
  if (recurise_cnt == 0) {
    FFTS_LOGI("Recursive count reduced to 0, will not continue processing.");
    return false;
  }

  ge::OpDescPtr op_desc_ptr = node->GetOpDesc();
  if (op_desc_ptr == nullptr) {
    return false;
  }

  if (IsPhonyOp(op_desc_ptr) || op_desc_ptr->GetType() == CONSTANTOP || op_desc_ptr->GetType() == CONSTANT ||
      op_desc_ptr->GetType() == REFDATA) {
    FFTS_LOGD("Op type: %s, name: %s, recursive_cnt is %u.", op_desc_ptr->GetType().c_str(),
              op_desc_ptr->GetName().c_str(), recurise_cnt);

    for (const auto &in_node : node->GetInAllNodes()) {
      FFTS_CHECK(in_node == nullptr, FFTS_LOGW("in_node is null"), return false);
      auto in_node_desc = in_node->GetOpDesc();
      if (in_node_desc == nullptr) {
        return false;
      }
      FFTS_LOGD("Get node type: %s, name: %s, from node type: %s, name: %s.", op_desc_ptr->GetType().c_str(),
                op_desc_ptr->GetName().c_str(), in_node_desc->GetType().c_str(), in_node_desc->GetName().c_str());

      bool res = IsSubGraphDataWithControlEdge(in_node, recurise_cnt - 1);
      if (!res) {
        return false;
      }
    }
    return true;
  }

  if (op_desc_ptr->GetType() != DATA) {
    return false;
  }
  return op_desc_ptr->HasAttr(ge::ATTR_NAME_PARENT_NODE_INDEX);
}

bool IsPhonyOp(const ge::OpDescPtr &op_desc_ptr) {
  if (op_desc_ptr == nullptr) {
    return false;
  }
  if (op_desc_ptr->HasAttr(ge::ATTR_NAME_NOTASK)) {
    return true;
  }
  return (kPhonyTypes.count(op_desc_ptr->GetType()) != 0);
}

Status IsNoEdge(const ge::NodePtr &parant_node, const ge::NodePtr &child_node) {
  for (auto &out_node : parant_node->GetOutAllNodes()) {
    if (out_node == child_node) {
       FFTS_LOGD("out_node: %s, child_node: %s.",
                 out_node->GetOpDesc()->GetName().c_str(), child_node->GetOpDesc()->GetName().c_str());
      return false;
    }
  }
  return true;
}

bool CheckTypeOnRootGraph(const std::unordered_set<string> &types, ge::NodePtr &parent_node) {
  ge::NodePtr really_parent_node = nullptr;
  if (ge::NodeUtils::GetInNodeCrossPartionedCallNode(parent_node, 0, really_parent_node) != SUCCESS) {
    FFTS_LOGW("[Op %s, type %s]: failed to getInNodeCrossPartionCallNode.",
              parent_node->GetName().c_str(), parent_node->GetType().c_str());
    return false;
  }
  if (really_parent_node != nullptr) {
    std::string node_type = really_parent_node->GetType();
    FFTS_LOGD("Parent_node:%s type:%s really_parent_node:%s type:%s", parent_node->GetName().c_str(),
              parent_node->GetType().c_str(), really_parent_node->GetName().c_str(),
              really_parent_node->GetType().c_str());
    parent_node = really_parent_node;
    return types.count(node_type);
  } else {
    FFTS_LOGD("real parent node for %s is null.", parent_node->GetName().c_str());
  }
  return false;
}

void IsNodeSpecificType(const std::unordered_set<string> &types,
                        ge::NodePtr &node, bool &matched) {
  if (node == nullptr) {
    return;
  }
  auto type = node->GetType();
  auto name = node->GetName();
  matched = types.count(type);
  if (matched) {
    return;
  }
  // if it is placeholder, get its parent node
  if (type == PLACEHOLDER) {
    ge::NodePtr parent_node = nullptr;
    parent_node = node->GetOpDesc()->TryGetExtAttr(ATTR_NAME_PARENT_NODE, parent_node);
    if (parent_node != nullptr) {
      node = parent_node;
      type = parent_node->GetType();
      FFTS_LOGD("The parent node of placeholder [%s] is [%s, %s].", name.c_str(),
                parent_node->GetName().c_str(), parent_node->GetType().c_str());
      ge::NodePtr really_parent_node = parent_node;
      bool parent_node_invalid = (types.find(type) == types.end() &&
          ge::NodeUtils::GetInNodeCrossPartionedCallNode(parent_node, 0, really_parent_node) != SUCCESS);
      if (parent_node_invalid) {
        FFTS_LOGW("[SubGraphOpt][IsNodeSpecType][Op %s, type %s]: failed to getInNodeCrossPartionCallNode.",
                  node->GetName().c_str(), type.c_str());
        return;
      }
      if (really_parent_node != nullptr) {
        node = really_parent_node;
        type = really_parent_node->GetType();
        FFTS_LOGD("Parent node:%s type:%s really parent node:%s type:%s", parent_node->GetName().c_str(),
                  parent_node->GetType().c_str(), really_parent_node->GetName().c_str(),
                  type.c_str());
      }
      matched = types.count(type);
    }
  } else if (IsSubGraphData(node->GetOpDesc())) {
    matched = CheckTypeOnRootGraph(types, node);
  } else {
    FFTS_LOGD("Cannot match any types for node %s and type %s.", node->GetName().c_str(), type.c_str());
  }
}

bool IsPeerOutWeight(ge::NodePtr &node, const int &anchor_index,
                     ge::NodePtr &peer_out_node) {
  if (node == nullptr) {
    return false;
  }
  auto op_desc = node->GetOpDesc();
  std::string peer_out_node_type;
  bool has_other_node = HasPeerOutNode(node, anchor_index, peer_out_node);
  if (has_other_node) {
    FFTS_LOGD("[IsPeerOutWeight] Peer out node is %s.", peer_out_node->GetName().c_str());
       bool matched = false;
    IsNodeSpecificType(kWeightTypes, peer_out_node, matched);
    return matched;
  } else {
    return false;
  }
}

bool IsSubGraphNetOutput(const ge::OpDescPtr &op_desc_ptr) {
  if (op_desc_ptr == nullptr || op_desc_ptr->GetType() != NETOUTPUT) {
    return false;
  }
  for (auto &tensor : op_desc_ptr->GetAllInputsDescPtr()) {
    if (ge::AttrUtils::HasAttr(tensor, ge::ATTR_NAME_PARENT_NODE_INDEX)) {
      return true;
    }
  }
  return false;
}

void GenerateSameAtomicNodesMap(std::vector<ge::NodePtr> &graph_nodes,
                                SameAtomicNodeMap &same_memset_nodes_map) {
  for (auto &node : graph_nodes) {
    ThreadSliceMapPtr slice_info_ptr = nullptr;
    FFTS_CHECK(node == nullptr, FFTS_LOGW("node is null"), return);
    slice_info_ptr = node->GetOpDesc()->TryGetExtAttr(ffts::kAttrSgtStructInfo, slice_info_ptr);
    if (slice_info_ptr == nullptr) {
      continue;
    }
    if (slice_info_ptr->same_atomic_clean_nodes.empty()) {
      continue;
    }
    auto same_memset_nodes = slice_info_ptr->same_atomic_clean_nodes;
    if (same_memset_nodes_map.find(same_memset_nodes) == same_memset_nodes_map.end()) {
      same_memset_nodes_map[same_memset_nodes] = {node};
    } else {
      same_memset_nodes_map[same_memset_nodes].emplace_back(node);
    }
  }
}

void SetBitOne(const uint32_t pos, uint32_t &bm) {
  if (pos > sizeof(uint32_t) * kOneByteBitNum) {
    FFTS_LOGW("Set bit at position %u within the uint32_t range.", pos);
  }
  bm |= static_cast<uint32_t>(0x1U << pos);
}

void SetBitOne(const uint32_t pos, uint64_t &bm) {
  if (pos > sizeof(uint64_t) * kOneByteBitNum) {
    FFTS_LOGW("Set bit to position %u over uint64_t range.", pos);
  }
  bm |= static_cast<uint64_t>(0x1UL << pos);
}

void DeleteNode(ge::NodePtr &node) {
  PrintNode(node);
  (void)ge::GraphUtils::IsolateNode(node, {});
  (void)ge::GraphUtils::RemoveNodeWithoutRelink(node->GetOwnerComputeGraph(), node);
}

void PrintNode(const ge::NodePtr &node) {
  if (CheckLogLevel(static_cast<int32_t>(FFTS), DLOG_DEBUG) != 1) {
    return;
  }
  FFTS_LOGD("===============================printcurrentnode start=================================");
  if (node == nullptr) {
    return;
  }
  FFTS_LOGD("Node name = %s, type = %s.", node->GetName().c_str(), node->GetType().c_str());
  FFTS_LOGD("===============================printcurrentnode end=================================");
}

void PrintNodeAttrExtNode(const ge::NodePtr &node, std::string attrname) {
  if (CheckLogLevel(static_cast<int32_t>(FFTS), DLOG_DEBUG) != 1) {
    return;
  }
  FFTS_LOGD("===============================printnodeattrext start=================================");
  if (node == nullptr) {
    return;
  }
  ge::OpDescPtr op_desc = node->GetOpDesc();
  FFTS_LOGD("Node name = %s, type = %s attrname = %s.", node->GetName().c_str(), node->GetType().c_str(),
            attrname.c_str());
  ge::NodePtr attrnode = nullptr;
  attrnode = op_desc->TryGetExtAttr(attrname, attrnode);
  if (attrnode == nullptr) {
    FFTS_LOGD("Node has not dst attr node");
  } else {
    PrintNode(attrnode);
  }
  FFTS_LOGD("===============================printnodeattrext end=================================");
}

void PrintNodeAttrExtNodes(const ge::NodePtr &node, std::string attrname) {
  if (CheckLogLevel(static_cast<int32_t>(FFTS), DLOG_DEBUG) != 1) {
    return;
  }
  FFTS_LOGD("===============================printnodeattrext start=================================");
  if (node == nullptr) {
    return;
  }
  ge::OpDescPtr op_desc = node->GetOpDesc();
  FFTS_LOGD("Node name = %s, type = %s attrname = %s.", node->GetName().c_str(), node->GetType().c_str(),
            attrname.c_str());
  std::shared_ptr<std::vector<ge::NodePtr>> attrnodes = nullptr;
  attrnodes = op_desc->TryGetExtAttr(attrname, attrnodes);
  if (attrnodes != nullptr && (*attrnodes).size() != 0) {
    for (const auto &attr_node : (*attrnodes)) {
      PrintNode(attr_node);
    }
  } else {
     FFTS_LOGD("Node does not have dst attr nodes");
  }
  FFTS_LOGD("===============================printnodeattrext end=================================");
}

Status UnfoldPartionCallOnlyOneDepth(ge::ComputeGraph& graph, const std::string &node_type) {
  FFTS_LOGD("UnfoldPartionCallOnlyOneDepth graphname = %s node_type = %s", graph.GetName().c_str(), node_type.c_str());
  for (auto &node : graph.GetDirectNode()) {
    FFTS_CHECK_NOTNULL(node);
    if (node->GetType() != node_type) {
      continue;
    }
    FFTS_LOGD("UnfoldPartionCallOnlyOneDepth node_name = %s.", node->GetName().c_str());
    auto func_graph = node->GetOwnerComputeGraph();
    FFTS_CHECK_NOTNULL(func_graph);
    ge::ComputeGraphPtr src_graph = func_graph->TryGetExtAttr("part_src_graph", ge::ComputeGraphPtr());
    FFTS_CHECK_NOTNULL(src_graph);
    auto root_graph = ge::GraphUtils::FindRootGraph(src_graph);
    FFTS_CHECK_NOTNULL(root_graph);
    std::vector<ge::ComputeGraphPtr> sub_graphs = root_graph->GetAllSubgraphs();
    for (const auto &sub_graph : sub_graphs) {
      FFTS_CHECK_NOTNULL(sub_graph);
      if (sub_graph->GetParentNode()->GetName() == node->GetName() &&
          ge::GraphUtils::UnfoldGraph(sub_graph, func_graph, node, nullptr) != ge::GRAPH_SUCCESS) {
        REPORT_FFTS_ERROR("[OptimizeFusedGraph][UnfoldSubGraph] UnfoldSubGraph failed.");
        return FAILED;
      }
    }
  }
  return SUCCESS;
}

bool IsMemoryEmpty(const ge::GeTensorDesc &tensor_desc) {
  auto memory_size_calc_type = static_cast<int64_t>(ge::MemorySizeCalcType::NORMAL);
  (void)ge::AttrUtils::GetInt(tensor_desc, ge::ATTR_NAME_MEMORY_SIZE_CALC_TYPE, memory_size_calc_type);
  return memory_size_calc_type == static_cast<int64_t>(ge::MemorySizeCalcType::ALWAYS_EMPTY);
}

const std::vector<std::string> kRootGraphDataOpSet = {"Data", "RefData"};
bool IsRootGraphData(const std::string &op_node_type) {
  auto iter = std::find(kRootGraphDataOpSet.begin(), kRootGraphDataOpSet.end(), op_node_type);
  if (iter != kRootGraphDataOpSet.end()) {
    return true;
  }
  return false;
}

void CalcAllTensorSize(const ge::NodePtr &node, int64_t &cache_size) {
  FFTS_CHECK(node == nullptr || node->GetOpDesc() == nullptr, FFTS_LOGE("Node is null!"), return);
  ge::OpDescPtr node_desc = node->GetOpDesc();

  for (size_t i = 0; i < node_desc->GetAllInputsSize(); ++i) {
    ge::GeTensorDesc tensor = node_desc->GetInputDesc(static_cast<uint32_t>(i));
    if (tensor.GetShape().IsUnknownShape()) {
      continue;
    }
    std::vector<int64_t> dims = tensor.GetShape().GetDims();
    if (dims.empty()) {
      continue;
    }
    int64_t data_size = std::accumulate(dims.cbegin(), dims.cend(), 1L, std::multiplies<int64_t>());
    if (data_size < 0) {
      FFTS_LOGW("Node %s inputIdx %zu get size failed", node->GetName().c_str(), i);
      return;
    }
    cache_size += data_size;
  }
  for (size_t i = 0; i < node_desc->GetOutputsSize(); ++i) {
    ge::GeTensorDesc tensor = node_desc->GetOutputDesc(static_cast<uint32_t>(i));
    if (tensor.GetShape().IsUnknownShape()) {
      continue;
    }
    std::vector<int64_t> dims = tensor.GetShape().GetDims();
    if (dims.empty()) {
      continue;
    }
    int64_t data_size = std::accumulate(dims.cbegin(), dims.cend(), 1L, std::multiplies<int64_t>());
    if (data_size < 0) {
      FFTS_LOGW("Node %s inputIdx %zu get size failed", node->GetName().c_str(), i);
      return;
    }
    cache_size += data_size;
  }
  FFTS_LOGD("Tensor size of Node %s is %ld", node->GetName().c_str(), cache_size);
  return;
}
}  // namespace ffts

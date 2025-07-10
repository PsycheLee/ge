/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/model/flow_model_deploy_planner.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/passes/feature/graph_slicing_pass.h"

namespace ge {
namespace {
const char *const kGradientsPrefix = "gradients";
const char *const kGraphSliceScope = "NpuGraphSlicing";
const char *const kGraphSliceNum = "SliceNum";
const char *const kDefaultSliceNum = "None";
bool IsAllInputInGraphSlicingScope(const NodePtr &node) {
  if (node->GetInAllNodes().empty()) {
    return false;
  }
  for (const auto &input : node->GetInAllNodes()) {
    if (input == nullptr) {
      continue;
    }
    std::string graph_slice_scope;
    (void)AttrUtils::GetStr(input->GetOpDesc(), ATTR_NAME_GRAPH_SLICE_SCOPE, graph_slice_scope);
    if (graph_slice_scope.empty()) {
      return false;
    }
  }
  return true;
}

bool IsAllOutputInGraphSlicingScope(const NodePtr &node) {
  if (node->GetOutAllNodes().empty()) {
    return false;
  }
  for (const auto &output : node->GetOutAllNodes()) {
    if (output == nullptr) {
      continue;
    }
    std::string graph_slice_scope;
    (void)AttrUtils::GetStr(output->GetOpDesc(), ATTR_NAME_GRAPH_SLICE_SCOPE, graph_slice_scope);
    if (graph_slice_scope.empty()) {
      return false;
    }
  }
  return true;
}

Status SetGraphSlicingAttrToSubgraph(const NodePtr &func_node, const ComputeGraphPtr &graph,
                                     const std::string &scope_name, const std::string &slice_num) {
  for (const auto &subgraph_name : func_node->GetOpDesc()->GetSubgraphInstanceNames()) {
    const auto &subgraph = graph->GetSubgraph(subgraph_name);
    GE_CHECK_NOTNULL(subgraph);
    for (const NodePtr &node : subgraph->GetDirectNode()) {
      GE_CHECK_NOTNULL(node);
      (void)AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_GRAPH_SLICE_SCOPE, scope_name);
      if (!slice_num.empty()) {
        (void)AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_GRAPH_SLICE_NUM, slice_num);
      }
    }
  }
  return SUCCESS;
}

void CompleteNodesScopeAttr(const NodePtr &node, std::string &slice_scope, std::string &slice_num) {
  const std::string &node_name = node->GetName();
  const auto slice_scope_index = node_name.find(kGraphSliceScope);
  const auto gradients_index = node_name.find(kGradientsPrefix);
  if ((slice_scope_index != std::string::npos) && (slice_scope_index < gradients_index) && slice_scope.empty()) {
    const std::vector<std::string> &name_scopes = StringUtils::Split(node_name, '/');
    const size_t kSliceNumIndex = 1U;
    const size_t kSliceScopeIndex = 2U;
    const size_t kValidSize = 3U;
    for (const auto &scope : name_scopes) {
      if (scope.find(kGraphSliceScope) != std::string::npos) {
        // e.g. scope_res:["SliceNum", "2", "NpuGraphSlicing"]
        const std::vector<std::string> &scope_res = StringUtils::Split(scope, '-');
        if ((scope_res.size() != kValidSize) || (scope_res[0U] != kGraphSliceNum)) {
          continue;
        }
        slice_num = scope_res[kSliceNumIndex];
        if (slice_num == kDefaultSliceNum) {
          slice_num.clear();
        }
        (void)AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_GRAPH_SLICE_NUM, slice_num);
        slice_scope = scope_res[kSliceScopeIndex];
        (void)AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_GRAPH_SLICE_SCOPE, slice_scope);
        GELOGI("Complete node:%s attrs, graph slice scope:%s, slice num:%s", node_name.c_str(), slice_scope.c_str(),
               slice_num.c_str());
      }
    }
  }
}
}  // namespace

Status GraphSlicingPass::Run(ComputeGraphPtr graph) {
  GE_CHECK_NOTNULL(graph);
  GE_DUMP(graph, "BeforeGraphSlicing");
  GE_CHK_STATUS_RET(InheritNodesScope(graph), "Inherit nodes scope failed");
  FlowModelDeployPlanner flow_model_deploy_planner;
  GE_CHK_STATUS_RET(flow_model_deploy_planner.SliceGraph(graph), "Slicing graph failed");
  GE_DUMP(graph, "AfterGraphSlicing");
  return SUCCESS;
}

Status GraphSlicingPass::InheritNodesScope(const ComputeGraphPtr &graph) const {
  for (const NodePtr &node : graph->GetDirectNode()) {
    GE_CHECK_NOTNULL(node);
    std::string node_graph_slice_scope;
    std::string node_graph_slice_num;
    (void)AttrUtils::GetStr(node->GetOpDesc(), ATTR_NAME_GRAPH_SLICE_SCOPE, node_graph_slice_scope);
    (void)AttrUtils::GetStr(node->GetOpDesc(), ATTR_NAME_GRAPH_SLICE_NUM, node_graph_slice_num);
    CompleteNodesScopeAttr(node, node_graph_slice_scope, node_graph_slice_num);
    if ((!node->GetOpDesc()->GetSubgraphInstanceNames().empty()) && (!node_graph_slice_scope.empty())) {
      GE_CHK_STATUS_RET(SetGraphSlicingAttrToSubgraph(node, graph, node_graph_slice_scope, node_graph_slice_num),
                        "Set graph slicing attr to subgraph failed");
    }
    if (!node_graph_slice_scope.empty()) {
      continue;
    }
    if ((!IsAllInputInGraphSlicingScope(node)) || (!IsAllOutputInGraphSlicingScope(node))) {
      continue;
    }
    std::string in_node_graph_slicing_scope;
    // Already check vec empty in IsAllInputInGraphSlicingScope and IsAllOutputInGraphSlicingScope func
    GE_CHECK_NOTNULL(node->GetInAllNodes().at(0));
    (void)AttrUtils::GetStr(node->GetInAllNodes().at(0)->GetOpDesc(), ATTR_NAME_GRAPH_SLICE_SCOPE,
                            in_node_graph_slicing_scope);
    std::string out_node_graph_slicing_scope;
    GE_CHECK_NOTNULL(node->GetOutAllNodes().at(0));
    (void)AttrUtils::GetStr(node->GetOutAllNodes().at(0)->GetOpDesc(), ATTR_NAME_GRAPH_SLICE_SCOPE,
                            out_node_graph_slicing_scope);
    if (in_node_graph_slicing_scope != out_node_graph_slicing_scope) {
      GELOGD("node:%s in scope:%s, out scope:%s", node->GetName().c_str(), in_node_graph_slicing_scope.c_str(),
             out_node_graph_slicing_scope.c_str());
      continue;
    }
    std::string graph_slice_num;
    (void)AttrUtils::GetStr(node->GetInAllNodes().at(0)->GetOpDesc(), ATTR_NAME_GRAPH_SLICE_NUM, graph_slice_num);
    if (!graph_slice_num.empty()) {
      (void)AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_GRAPH_SLICE_NUM, graph_slice_num);
    }
    (void)AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_GRAPH_SLICE_SCOPE, in_node_graph_slicing_scope);
  }
  return SUCCESS;
}

REG_PASS_OPTION("GraphSlicingPass").LEVELS(OoLevel::kO3);
}  // namespace ge

/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "graph/graph.h"
#include "utils/graph_utils.h"
#include "utils/graph_utils_ex.h"
#include "common/checker.h"
#include "ge_api_c_wrapper_utils.h"

#include <iostream>

#ifdef __cplusplus

using namespace ge;
using namespace ge::c_wrapper;
extern "C" {
#endif

Graph *GeApiWrapper_Graph_CreateGraph(const char *name) {
  auto graph = new (std::nothrow) ge::Graph(name);
  GE_ASSERT_NOTNULL(graph);
  (void)graph->SetValid();
  return graph;
}
void GeApiWrapper_Graph_DestroyGraph(const Graph *graph) {
  delete graph;
}

GNode **GeApiWrapper_Graph_GetAllNodes(const Graph *graph, size_t *node_num) {
  GE_ASSERT_NOTNULL(graph);
  GE_ASSERT_NOTNULL(node_num);
  return VecGNodesToArray(graph->GetAllNodes(), node_num);
}

const char *GeApiWrapper_Graph_GetName(const Graph *graph) {
  AscendString name;
  GE_ASSERT_GRAPH_SUCCESS(graph->GetName(name));
  return AscendStringToChar(name);
}
graphStatus GeApiWrapper_Graph_GetAttr(const Graph *graph, const char *key, void *attr_value) {
  GE_ASSERT_NOTNULL(graph);
  GE_ASSERT_NOTNULL(key);
  GE_ASSERT_NOTNULL(attr_value);
  auto *av = static_cast<AttrValue *>(attr_value);
  AscendString attr_name(key);
  return graph->GetAttr(attr_name, *av);
}

graphStatus GeApiWrapper_Graph_SetAttr(Graph *graph, const char *key, const void *attr_value) {
  GE_ASSERT_NOTNULL(graph);
  GE_ASSERT_NOTNULL(key);
  GE_ASSERT_NOTNULL(attr_value);
  auto *av = static_cast<const AttrValue *>(attr_value);
  AscendString attr_name(key);
  return graph->SetAttr(attr_name, *av);
}
graphStatus GeApiWrapper_Graph_Dump_To_Onnx(Graph *graph, const char *path, const char *suffix) {
  GE_ASSERT_NOTNULL(graph);
  auto compute_graph = ge::GraphUtilsEx::GetComputeGraph(*graph);
  GE_ASSERT_NOTNULL(compute_graph);
  ge::GraphUtils::DumpGrphToOnnx(*compute_graph, path, suffix);
  return ge::GRAPH_SUCCESS;
}
#ifdef __cplusplus
}
#endif

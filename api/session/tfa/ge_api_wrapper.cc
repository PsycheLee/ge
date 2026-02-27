/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/node_adapter.h"
#include "graph/compute_graph.h"
#include "graph/ge_attr_value.h"
#include "graph/def_types.h"
#include "graph/model.h"

#include "common/checker.h"
#include "framework/omg/omg_inner_types.h"
#include "framework/memory/memory_api.h"

#ifdef __cplusplus
extern "C" {
#endif

void GeApiWrapper_RenameAllNodes(void *graph_ptr, const char *prefix) {
  if (graph_ptr == nullptr || prefix == nullptr) {
    return;
  }
  std::string prefix_str(prefix);
  ge::Graph *graph = static_cast<ge::Graph *>(graph_ptr);
  for (auto &sub_node : graph->GetAllNodes()) {
    auto snode = ge::NodeAdapter::GNode2Node(sub_node);
    auto orig_name = snode->GetNamePtr() == nullptr ? std::string("") : std::string(snode->GetNamePtr());
    auto modi_name = prefix_str + '_' + orig_name;
    snode->GetOpDesc()->SetNamePtr(modi_name.c_str());
  }
}

void GeApiWrapper_SetDomiContextTrainFlag(bool train_flag) {
  // 1 代表 true, 0 代表 false
  domi::GetContext().train_flag = train_flag;
}

ge::Status GeApiWrapper_ModelSaveToString(const ge::Graph &graph,
                                          const std::string &node_name,
                                          std::string &model_str) {
  std::string model_name = "onnx_compute_model_" + node_name;
  ge::Buffer model_buf;
  ge::Model onnx_model(model_name.c_str(), "");
  onnx_model.SetGraph(ge::GraphUtilsEx::GetComputeGraph(graph));
  GE_ASSERT_SUCCESS(onnx_model.Save(model_buf, false),
    "[GEOP] node:%s Onnx Model Serialized Failed.", node_name.c_str());
  model_str = std::string(reinterpret_cast<const char *>(model_buf.GetData()), model_buf.GetSize());
  return ge::SUCCESS;
}

ge::Graph GeApiWrapper_CreateGraphFromComputeGraph(const ge::ComputeGraphPtr &compute_graph) {
  return ge::GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph);
}

size_t GeApiWrapper_GetComputeGraphInputSize(const ge::Graph &graph) {
  return ge::GraphUtilsEx::GetComputeGraph(graph)->GetInputSize();
}

size_t GeApiWrapper_GetComputeGraphOutputSize(const ge::Graph &graph) {
  return ge::GraphUtilsEx::GetComputeGraph(graph)->GetOutputSize();
}

ge::ComputeGraphPtr GeApiWrapper_MakeComputeGraphPtr(const std::string &graph_name) {
  return std::make_shared<ge::ComputeGraph>(graph_name.c_str());
}

size_t GeApiWrapper_GetAllNodesSize(ge::ComputeGraphPtr &graph_ptr) {
  return graph_ptr->GetAllNodesSize();
}

ge::Status GeApiWrapper_InitRdmaPool(size_t size) {
  return ge::InitRdmaPool(size);
}

ge::Status GeApiWrapper_RdmaRemoteRegister(const std::vector<std::pair<uint64_t, uint64_t>> &var_info) {
  std::vector<ge::HostVarInfo> ge_var_info;
  for (const auto& info : var_info) {
    ge::HostVarInfo host_var_info;
    host_var_info.base_addr = info.first;
    host_var_info.var_size = info.second;
    ge_var_info.push_back(host_var_info);
  }
  return ge::RdmaRemoteRegister(ge_var_info);
}

ge::Status GeApiWrapper_GetVarBaseAddrAndSize(const char *var_name, uint64_t &base_addr, uint64_t &var_size) {
  return ge::GetVarBaseAddrAndSize(var_name, base_addr, var_size);
}

ge::Status GeApiWrapper_MallocSharedMemory(const std::string &var_name, const std::vector<int64_t> &dims,
                                           ge::DataType data_type, uint64_t &dev_addr, uint64_t &memory_size) {
  ge::TensorInfo tensor_info;
  tensor_info.var_name = var_name;
  tensor_info.dims = dims;
  tensor_info.data_type = data_type;
  return ge::MallocSharedMemory(tensor_info, dev_addr, memory_size);
}

#ifdef __cplusplus
}
#endif

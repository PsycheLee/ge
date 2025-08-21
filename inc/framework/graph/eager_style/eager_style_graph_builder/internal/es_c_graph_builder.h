/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_ESC_GRAPH_BUILDER_H_
#define AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_ESC_GRAPH_BUILDER_H_
#include <list>
#include <string>
#include "graph/debug/ge_util.h"
#include "graph/graph.h"
#include "common/checker.h"
#include "graph/c_types.h"
#include "es_c_tensor_holder.h"
struct EsCGraphBuilder {
 public:
  EsCGraphBuilder() : EsCGraphBuilder("graph") {}
  explicit EsCGraphBuilder(const char *name);

  EsCTensorHolder *GetTensorHolderFromNode(const ge::GNode &node, int32_t output_index);

  EsCTensorHolder *AppendGraphInput(const ge::char_t *name = nullptr, const ge::char_t *type = nullptr) {
    return AddGraphInput(static_cast<int32_t>(graph_input_indexes_.size()), name, type);
  }
  EsCTensorHolder *AddGraphInput(int32_t index, const ge::char_t *name = nullptr, const ge::char_t *type = nullptr,
                                 C_DataType data_type = C_DT_FLOAT, C_Format format = C_FORMAT_ND,
                                 const int64_t *dims = nullptr, int64_t dim_num = 0);

  ge::Status SetGraphOutput(EsCTensorHolder *tensor, int32_t output_index);

  ge::Graph *GetGraph() {
    return graph_.get();
  }

  std::unique_ptr<ge::Graph> BuildGraph();

  std::string GenerateNodeName(const std::string &node_type) {
    return node_type + "_" + std::to_string(NextNodeIndex());
  }

 private:
  [[nodiscard]] bool IsGraphValid() const;
  EsCTensorHolder *GetTensorHolderFromNodeInner(const ge::GNode &node, int32_t output_index);

 private:
  int64_t NextNodeIndex() {
    return nodes_num_++;
  }

 private:
  std::unique_ptr<ge::Graph> graph_;
  std::list<std::unique_ptr<EsCTensorHolder>> tensors_holder_;
  std::set<int32_t> graph_input_indexes_;
  std::map<int32_t, EsCTensorHolder *> output_indexes_to_tensor_;
  int64_t nodes_num_;  // Node name 自生成计数
};

#endif  // AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_ESC_GRAPH_BUILDER_H_

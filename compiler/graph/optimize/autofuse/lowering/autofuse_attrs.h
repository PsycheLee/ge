/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_AUTOFUSE_ATTRS_H_
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_AUTOFUSE_ATTRS_H_

#include <memory>
#include <vector>

#include "graph/ascend_ir/ascend_ir.h"
#include "loop_common.h"

namespace ge {
struct AutofuseInnerAttrs {
  std::vector<const ge::Node *> origin_nodes;       // Asc节点对应的原始节点，用于Dfx打印、获取融合前ComputeGraph片段等
  std::vector<ge::OutDataAnchor *> output_buffers;  // Asc节点负责写入的原始输出anchor，用于lifting
};

class AutofuseAttrs : public ge::AttrGroupsBase {
 public:
  AutofuseAttrs() = default;
  AutofuseAttrs(const AutofuseAttrs &other) : fuse_type_(other.fuse_type_), asc_graph_(other.asc_graph_) {}
  [[nodiscard]] const std::shared_ptr<AscGraph> &GetAscGraph() const {
    return asc_graph_;
  }

  void SetAscGraph(const std::shared_ptr<AscGraph> &asc_graph, const loop::FuseType fuse_type) {
    asc_graph_ = asc_graph;
    fuse_type_ = fuse_type;
  }

  [[nodiscard]] loop::FuseType GetFuseType() const {
    return fuse_type_;
  }

  void SetOriginNodes(const std::vector<const ge::Node *> &nodes) {
    inner_attrs_.origin_nodes = nodes;
  }

  void SetOriginOutputBuffers(const std::vector<ge::OutDataAnchor *> &buffers) {
    inner_attrs_.output_buffers = buffers;
  }

  [[nodiscard]] const std::vector<ge::OutDataAnchor *> &GetOriginOutputBuffers() const {
    return inner_attrs_.output_buffers;
  }

  [[nodiscard]] const std::vector<const ge::Node *> &GetOriginNodes() const {
    return inner_attrs_.origin_nodes;
  }

  std::unique_ptr<AttrGroupsBase> Clone() override {
    return std::unique_ptr<AutofuseAttrs>(new (std::nothrow) AutofuseAttrs(*this));
  }

 private:
  loop::FuseType fuse_type_ = loop::FuseType::kExtern;
  std::shared_ptr<AscGraph> asc_graph_;  // 融合节点对应的AscIR图
  AutofuseInnerAttrs inner_attrs_;
};
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_AUTOFUSE_ATTRS_H_

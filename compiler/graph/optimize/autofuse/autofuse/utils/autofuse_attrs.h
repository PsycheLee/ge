/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AUTOFUSE_UTILS_AUTOFUSE_ATTRS_H_
#define AUTOFUSE_UTILS_AUTOFUSE_ATTRS_H_

#include <memory>
#include <vector>

#include "graph/ascend_ir/ascend_ir_core/ascend_ir.h"
#include "lowering/loop_common.h"
#include "can_fuse/backend/fusion_decider.h"
#include "autoschedule/axis_group.h"

namespace ge {
// todo,调用schedule后删除
struct AxisGroup {
  std::vector<int64_t> x_group_;
  std::vector<int64_t> y_group_;
  std::vector<int64_t> r_group_;
  std::vector<int64_t> n_group_;
  std::vector<int64_t> axes_order_;
  bool operator==(const AxisGroup &other) const {
    return (x_group_ == other.x_group_) && (y_group_ == other.y_group_) && (r_group_ == other.r_group_) &&
           (n_group_ == other.n_group_) && (axes_order_ == other.axes_order_);
  }
  std::string ToString() const {
    std::ostringstream oss;
    oss << "x_group_: ";
    for (const auto &value : x_group_) {
      oss << value << " ";
    }
    oss << "; y_group_: ";
    for (const auto &value : y_group_) {
      oss << value << " ";
    }
    oss << "; r_group_: ";
    for (const auto &value : r_group_) {
      oss << value << " ";
    }
    oss << "; n_group_: ";
    for (const auto &value : n_group_) {
      oss << value << " ";
    }
    return oss.str();
  }
};

struct AutofuseInnerAttrs {
  std::vector<const ge::Node *> origin_nodes;       // Asc节点对应的原始节点，用于Dfx打印、获取融合前ComputeGraph片段等
  std::vector<ge::OutDataAnchor *> output_buffers;  // Asc节点负责写入的原始输出anchor，用于lifting
  std::set<std::pair<ge::NodePtr, ge::NodePtr>> possible_fusion_nodes;   // 两个fused subgraph融合后可能出现的循环合并的nodes
  std::unique_ptr<FusionDecider> decider;
  std::vector<ge::NodePtr> fused_subgraph_outputs;  // 字图融合记录的保序输出信息
  optimize::autoschedule::AxisGroup axis_group;     // 记录一个子图融合产生的axis group信息
  uint64_t fuse_type;                               // 融合后的type，同步bit位记录融合后的ascgraph类型

  bool IsReduction() const {
    return HasFuseType(loop::FuseType::kReduction);
  }

  bool HasFuseType(const loop::FuseType type) const {
    return (fuse_type & (1UL << static_cast<uint64_t>(type))) != 0UL;
  }
};

class AutoFuseAttrs : public ge::AttrGroupsBase {
 public:
  AutoFuseAttrs() = default;
  AutoFuseAttrs(const AutoFuseAttrs &other) : fuse_type_(other.fuse_type_), asc_graph_(other.asc_graph_) {}
  [[nodiscard]] const std::shared_ptr<ge::AscGraph> &GetAscGraph() const {
    return asc_graph_;
  }

  void SetAscGraph(const std::shared_ptr<ge::AscGraph> &asc_graph, const loop::FuseType fuse_type = loop::FuseType::kExtern) {
    asc_graph_ = asc_graph;
    fuse_type_ = fuse_type;
    inner_attrs_.fuse_type = (1UL << static_cast<uint64_t>(fuse_type));
  }

  [[nodiscard]] const ge::ComputeGraphPtr &GetFuseComputeGraph() const {
    return fused_compute_graph_;
  }

  void SetFuseComputeGraph(const ge::ComputeGraphPtr &fused_compute_graph) {
    fused_compute_graph_ = fused_compute_graph;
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
    return std::unique_ptr<AutoFuseAttrs>(new (std::nothrow) AutoFuseAttrs(*this));
  }

  AutofuseInnerAttrs &GetMutableInterAttrs() {
    return inner_attrs_;
  }

  bool HasFuseType(const loop::FuseType fuse_type) const {
    return ((fuse_type_ == fuse_type) || (inner_attrs_.HasFuseType(fuse_type)));
  }

  uint64_t GetAllFuseType() const {
    return (1UL << static_cast<uint64_t>(fuse_type_)) | static_cast<uint64_t>(inner_attrs_.fuse_type);
  }

 private:
  loop::FuseType fuse_type_ = loop::FuseType::kExtern;
  std::shared_ptr<ge::AscGraph> asc_graph_;  // 融合节点对应的AscIR图
  ge::ComputeGraphPtr fused_compute_graph_;  // 融合后的计算图，concat场景
  AutofuseInnerAttrs inner_attrs_;
};

inline AutoFuseAttrs *GetOrCreateAutoFuseAttrs(const ge::OpDescPtr &op_desc) {
  auto attr = op_desc->GetOrCreateAttrsGroup<AutoFuseAttrs>();
  return attr;
}

inline AutoFuseAttrs *GetOrCreateAutoFuseAttrs(ge::OpDesc* op_desc) {
  auto attr = op_desc->GetOrCreateAttrsGroup<AutoFuseAttrs>();
  return attr;
}

inline AutoFuseAttrs *GetOrCreateAutoFuseAttrs(const ge::ComputeGraphPtr& graph) {
  auto attr = graph->GetOrCreateAttrsGroup<AutoFuseAttrs>();
  return attr;
}

inline AutofuseInnerAttrs &GetInterAttrs(AutoFuseAttrs *attr) {
  return attr->GetMutableInterAttrs();
}

inline uint64_t MergeFuseType(uint64_t fuse_type1, uint64_t fuse_type2) {
  return fuse_type1 | fuse_type2;
}
}  // namespace ge

#endif  // AUTOFUSE_UTILS_AUTOFUSE_ATTRS_H_


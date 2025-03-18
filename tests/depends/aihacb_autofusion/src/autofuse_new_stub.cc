/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "utils/autofuse_attrs.h"
#include "graph/ascend_ir/utils/asc_graph_utils.h"

namespace optimize::autoschedule {
  std::string optimize::autoschedule::AxisGroup::ToString() const {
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
}  // namespace optimize::autoschedule

extern "C" {
int32_t GenAscGraphAxisGroup(const ge::AscGraph &graph, optimize::autoschedule::AxisGroup &axes_group) {
  axes_group.x_group_.push_back(0);
  axes_group.y_group_.push_back(0);
  axes_group.r_group_.push_back(0);
  axes_group.n_group_.push_back(0);
  for (const auto &node : ge::AscGraphUtils::GetComputeGraph(graph)->GetAllNodes()) {
    auto attr = ge::GetOrCreateAutoFuseAttrs(node->GetOpDesc());
    GE_ASSERT_NOTNULL(attr);
    ge::GetInterAttrs(attr).axis_group = axes_group;
  }
  return 0;
}

bool CanMergeAxisGroup(const optimize::autoschedule::AxisGroup &lhs, const optimize::autoschedule::AxisGroup &rhs,
                       optimize::autoschedule::AxisGroup &merged_group) {
  merged_group = lhs;
  return true;
}
}


/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "compiler/graph/optimize/autofuse/utils/autofuse_attrs.h"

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
  return 0;
}

bool CanMergeAxisGroup(const optimize::autoschedule::AxisGroup &lhs, const optimize::autoschedule::AxisGroup &rhs,
                       optimize::autoschedule::AxisGroup &merged_group) {
  return true;
}
}
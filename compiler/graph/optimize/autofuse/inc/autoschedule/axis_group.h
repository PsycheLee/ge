/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef __INC_AUTOSCHEDULE_AXIS_GROUP_H__
#define __INC_AUTOSCHEDULE_AXIS_GROUP_H__

#include <vector>
#include "graph/ascend_ir/ascend_ir_core/ascend_ir_def.h"

namespace optimize::autoschedule {
struct AxisGroup {
  std::vector<ge::AxisId> x_group_;  // 当为了和elemwise的ygroup分开切分时需要放入x_group,比如transpose前和transpose后
  std::vector<ge::AxisId> y_group_;  // elemwise轴的分组
  std::vector<ge::AxisId> r_group_;  // Reduce轴所在分组
  std::vector<ge::AxisId> n_group_;  // 不可切分轴，或者只能作向量化轴
  std::vector<size_t> axes_order_;
  bool operator==(const AxisGroup &other) const {
    return x_group_ == other.x_group_ && y_group_ == other.y_group_ && r_group_ == other.r_group_ &&
           n_group_ == other.n_group_ && axes_order_ == other.axes_order_;
  }

  std::string ToString() const;
};

extern "C" {
using optimize::autoschedule::AxisGroup;

int32_t GenAscGraphAxisGroup(const ge::AscGraph &graph, AxisGroup &axes_group);

bool CanMergeAxisGroup(const AxisGroup &lhs, const AxisGroup &rhs, AxisGroup &merged_group);
}
}  // namespace optimize::autoschedule

#endif

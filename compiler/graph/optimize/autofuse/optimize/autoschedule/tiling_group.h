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

#ifndef __OPTIMIZE_AUTOSCHEDULE_TILING_GROUP_H__
#define __OPTIMIZE_AUTOSCHEDULE_TILING_GROUP_H__

#include <utility>

#include "ascend_ir.h"
#include "ascir.h"

namespace optimize::autoschedule {
struct AxisGroup {
  std::vector<ge::AxisId> x_group_;  // 当为了和elemwise的ygroup分开切分时需要放入x_group,比如transpose前和transpose后
  std::vector<ge::AxisId> y_group_;  // elemwise轴的分组
  std::vector<ge::AxisId> r_group_;  // Reduce轴所在分组
  std::set<ge::AxisId> n_group_;     // 不可切分轴，或者只能作向量化轴
  std::vector<size_t> axes_order_;
  bool operator==(const AxisGroup &other) const {
    return x_group_ == other.x_group_ && y_group_ == other.y_group_ && r_group_ == other.r_group_ &&
           n_group_ == other.n_group_ && axes_order_ == other.axes_order_;
  }
};

enum GroupType : int32_t {
  GROUP_INVALID = 0x0,
  GROUP_X = 0x1,
  GROUP_Y = 0x2,
  GROUP_R = 0x4,
  GROUP_XY = GROUP_X | GROUP_Y,
  GROUP_YR = GROUP_Y | GROUP_R,
  GROUP_XYR = GROUP_X | GROUP_Y | GROUP_R
};

class TilingGroup {
  using AxisGroupGenFunc = std::function<int32_t(ge::AscNode &node, AxisGroup &axes_group)>;
  using AxisGroupMergeFunc = std::function<bool(AxisGroup &lhs_group, AxisGroup &rhs_group)>;

 public:
  TilingGroup() = default;

  /**
   * @brief 算子级别的axes group生成
   * 1. 对于每个节点，根据其compute type生成不同的axes group
   * 2. 将生成的axes group与当前的axes group进行合并生成一个新的axes group
   * 由于Ngroup会前后传播，因此采用的策略是先提取公共的Ngroup作为axis_group的Ngroup，
   * Merge前先每个TilingGroup中XYR中归属Ngroup的轴移除再重新按照XYR三个Group进行merge。
   */
  static int32_t GenTilingGroup(const ascir::ImplGraph &impl_graph, AxisGroup &tiling_group);
  static bool MergeAxesGroup(AxisGroup &target, AxisGroup &src);
  static std::string PrintAxesGroup(const AxisGroup &axes_group);

 private:
  static int32_t GenAxisGroupForSingleNode(ge::AscNode &node, AxisGroup &axes_group);

  static int32_t GenElewiseTilingGroup(ge::AscNode &node, AxisGroup &axes_group);
  static int32_t GenReduceTilingGroup(ge::AscNode &node, AxisGroup &axes_group);
  static int32_t GenTransposeTilingGroup(ge::AscNode &node, AxisGroup &axes_group);
  static int32_t GenConcatTilingGroup(ge::AscNode &node, AxisGroup &axes_group);
  static void NormGroup(AxisGroup &axis_group);
  static bool IsXYREmptyGroup(const AxisGroup &axis_group);
  static GroupType GetGroupType(const AxisGroup &axis_group);
};
}  // namespace optimize::autoschedule

#endif  // __OPTIMIZE_AUTOSCHEDULE_TILING_GROUP_H__

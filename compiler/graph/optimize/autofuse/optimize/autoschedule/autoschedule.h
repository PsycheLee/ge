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

#ifndef __OPTIMIZE_AUTOSCHEDULE_AUTOSCHEDULE_H__
#define __OPTIMIZE_AUTOSCHEDULE_AUTOSCHEDULE_H__

#include <bits/stdint-intn.h>
#include <tuple>
#include <unordered_map>
#include "ascir.h"
#include "tiling_group.h"
#include "ascend_ir/ascend_ir.h"

namespace optimize::autoschedule {
constexpr int32_t kQueueSize = 4;
constexpr int32_t kDefaultGid = 0;
constexpr int32_t kBeforeBrcGid = 1;
constexpr int32_t kAfterReduceGid = 2;
constexpr int32_t kDefaultGroup = -1;
constexpr int32_t kDefaultAxisId = -1;

enum class SchedulePattern : char {
  kScheduleGeneral,    // 通用模板
  kScheduleAlign,      // 对齐模板
  kScheduleInnerAlign  // UB对齐模板
};

class ScheduleUtils {
 public:
  static inline ascir::ComputeType GetComputeType(ascir::NodeView &node_view) {
    return node_view->attr.api.compute_type;
  }

  static inline bool IsElewise(ascir::ComputeType compute_type) {
    return compute_type == ge::ComputeType::kComputeElewise;
  }

  static inline bool IsElewise(ascir::NodeView &node_view) {
    return node_view->attr.api.compute_type  == ge::ComputeType::kComputeElewise;
  }

  static inline bool IsBroadcast(ascir::ComputeType compute_type) {
    return compute_type == ge::ComputeType::kComputeBroadcast;
  }

  static inline bool IsBroadcast(ascir::NodeView &node_view) {
    return node_view->attr.api.compute_type  == ge::ComputeType::kComputeBroadcast;
  }

  static inline bool IsReduce(ascir::ComputeType compute_type) {
    return compute_type == ge::ComputeType::kComputeReduce;
  }

  static inline bool IsReduce(ascir::NodeView &node_view) {
    return node_view->attr.api.compute_type  == ge::ComputeType::kComputeReduce;
  }

  static inline bool IsTranspose(ascir::ComputeType compute_type) {
    return compute_type == ge::ComputeType::kComputeTranspose;
  }

  static inline bool IsTranspose(ascir::NodeView &node_view) {
    return node_view->attr.api.compute_type  == ge::ComputeType::kComputeTranspose;
  }

  static inline bool IsLoad(ascir::ComputeType compute_type) {
    return compute_type == ge::ComputeType::kComputeLoad;
  }

  static inline bool IsLoad(ascir::NodeView &node_view) {
    return node_view->attr.api.compute_type  == ge::ComputeType::kComputeLoad;
  }

  static inline bool IsStore(ascir::ComputeType compute_type) {
    return compute_type == ge::ComputeType::kComputeStore;
  }

  static inline bool IsStore(ascir::NodeView &node_view) {
    return node_view->attr.api.compute_type  == ge::ComputeType::kComputeStore;
  }

  static inline bool IsConcat(ascir::NodeView &node_view) {
    return node_view->attr.api.compute_type  == ge::ComputeType::kComputeConcat;
  }

  static inline bool IsConcat(ascir::ComputeType compute_type) {
    return compute_type == ge::ComputeType::kComputeConcat;
  }

  static inline bool IsGm(ascir::NodeView &node_view) {
    return node_view->attr.api.compute_type == ge::ComputeType::kComputeInvalid;
  }
};

typedef struct TilingCase {
  ascir::AxisId ub_tiling_id_x = kDefaultAxisId;
  ascir::AxisId ub_tiling_id_y = kDefaultAxisId;
  ascir::AxisId ub_tiling_id_r = kDefaultAxisId;
  ascir::AxisId block_tiling_id = kDefaultAxisId;
  bool reduce_is_block = false;
  std::pair<ge::AxisPtr, ge::AxisPtr> ub_tiling_x;
  std::pair<ge::AxisPtr, ge::AxisPtr> ub_tiling_y;
  std::pair<ge::AxisPtr, ge::AxisPtr> ub_tiling_r;
  std::pair<ge::AxisPtr, ge::AxisPtr> block_tling;
  SchedulePattern schedule_pattern = SchedulePattern::kScheduleGeneral;
} TilingCase;

class Scheduler {
 public:
  Scheduler() = delete;
  explicit Scheduler(ascir::ImplGraph &graph, const AxisGroup &axes_group_, TilingCase tiling_case)
      : graph_(graph), axes_group_(axes_group_), tiling_case_(std::move(tiling_case)) {};

  int32_t DoScheduler();
  int32_t Tiling(std::vector<ascir::AxisId> &tile_out_axes);
  int32_t ApplyTiling(const std::vector<ascir::AxisId> &new_sched_axes,
                      const std::vector<ascir::AxisId> &vectorized_axes,
                      const std::vector<size_t> &vectorized_axes_order);
  void Vectorize(std::vector<ascir::AxisId> &vectorized_axes, std::vector<size_t> &vectorized_axes_order);
  void NodeNumber();

 private:
  void UpdateUpGroupId(ge::AscNode &node, int32_t group_id, ascir::ComputeType stop_type);
  void UpdateDownGroupId(ascir::NodeView node, int32_t group_id, ascir::ComputeType stop_type);
  void AssignGroupId();
  void SetGroupId(ascir::NodeView node, int32_t group_id);
  void HasAllMark(ascir::NodeView node, bool &has_mark_group_id);
  void ApplyTilingOneNode(ascir::NodeView &node);
  void ReorderAndAppendVectorizedAxes(ascir::NodeView &node, const std::vector<ascir::AxisId> &vectorized_axes,
                                      const std::vector<size_t> &vectorized_axes_order,
                                      std::vector<ascir::AxisId> &node_new_sched_axes) const;
  int32_t AlignVectorizedStrides(ascir::NodeView &node);
  inline void TileTiling(ascir::AxisId tile_id, std::pair<ge::AxisPtr, ge::AxisPtr> &tiled_axes) {
    if (tile_id != kDefaultAxisId) {
      tiled_axes = graph_.TileSplit(tile_id);
    }
  }

  inline void ApplyTiling(ascir::NodeView &node, ascir::AxisId tile_id,
                          const std::pair<ge::AxisPtr, ge::AxisPtr> &tiled_axes) {
    if (tile_id != kDefaultAxisId) {
      graph_.ApplySplit(node, tiled_axes.first->id, tiled_axes.second->id);
    }
  }

  inline bool HasXGroup() {
    return tiling_case_.ub_tiling_id_x != kDefaultAxisId;
  }

  inline bool HasRGroup() {
    return tiling_case_.ub_tiling_id_r != kDefaultAxisId;
  }

 private:
  struct MemReuseAttr {
    int64_t group_id = -1;
    int64_t depends;
  };
  ascir::ImplGraph &graph_;
  const AxisGroup &axes_group_;
  TilingCase tiling_case_;
  bool is_reuse_input_ = false;
  std::map<ge::AscTensorAttr *, MemReuseAttr> tensor_attr_to_sch_attr_;
};

class AutoSchedule {
 public:
  AutoSchedule() = delete;
  explicit AutoSchedule(ascir::ImplGraph &graph, std::vector<ascir::ImplGraph> &sch_graphs)
      : graph_(graph), sch_graphs_(sch_graphs) {};

  int32_t DoAutoSchedule();
  int32_t MergeContinuousAxis();
  void GenTilingCase(std::vector<TilingCase> &tiling_cases);

 private:
  int32_t MergeContinuousAxisInGroup(std::vector<ascir::AxisId> &group, std::vector<size_t> &axis_order,
                                     const size_t begin_exe_order, std::vector<ge::AxisPtr> &merged_axes);

 private:
  ascir::ImplGraph &graph_;
  std::vector<ascir::ImplGraph> &sch_graphs_;
  AxisGroup axes_group_;
};
}  // namespace optimize::autoschedule

#endif
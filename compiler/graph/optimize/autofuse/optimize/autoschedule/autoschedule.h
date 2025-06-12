/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef OPTIMIZE_AUTOSCHEDULE_AUTOSCHEDULE_H_
#define OPTIMIZE_AUTOSCHEDULE_AUTOSCHEDULE_H_

#include "ascir.h"
#include "tiling_group.h"
#include "ascendc_ir/ascendc_ir_core/ascendc_ir.h"
#include "schedule_result.h"
#include "ascgen_log.h"

namespace optimize::autoschedule {
constexpr int64_t kDefaultAxisId = -1;

enum class SchedulePattern : char {
  SCHEDULE_GENERAL,     // 通用模板
  SCHEDULE_ALIGN,       // 对齐模板
  SCHEDULE_INNER_ALIGN  // UB对齐模板
};

struct TilingCase {
  ascir::AxisId ub_tiling_id_x = kDefaultAxisId;
  ascir::AxisId ub_tiling_id_y = kDefaultAxisId;
  ascir::AxisId ub_tiling_id_r = kDefaultAxisId;
  ascir::AxisId block_tiling_id = kDefaultAxisId;
  ascir::AxisId reduce_outer_id = kDefaultAxisId;
  bool reduce_is_block = false;
  std::pair<ge::AxisPtr, ge::AxisPtr> ub_tiling_x;
  std::pair<ge::AxisPtr, ge::AxisPtr> ub_tiling_y;
  std::pair<ge::AxisPtr, ge::AxisPtr> ub_tiling_r;
  std::pair<ge::AxisPtr, ge::AxisPtr> block_tling;
  SchedulePattern schedule_pattern = SchedulePattern::SCHEDULE_GENERAL;
};

class Scheduler {
 public:
  Scheduler() = delete;
  explicit Scheduler(ascir::ImplGraph &graph, const AxisGroup &axes_group, TilingCase tiling_case,
                     int32_t zero_stride_num = 0, bool is_last_axis_reduce = false)
      : graph_(graph), axes_group_(axes_group), tiling_case_(std::move(tiling_case)), zero_stride_num_(zero_stride_num),
        is_last_axis_reduce_(is_last_axis_reduce) {};

  Status DoScheduler();
  Status Tiling(std::vector<ascir::AxisId> &tile_out_axes);
  Status ApplyTiling(const std::vector<ascir::AxisId> &new_sched_axes,
                     const std::vector<ascir::AxisId> &vectorized_axes,
                     const std::vector<size_t> &vectorized_axes_order);
  void Vectorize(std::vector<ascir::AxisId> &vectorized_axes, std::vector<size_t> &vectorized_axes_order);
  static Status UnAlignTilingCase(ascir::ImplGraph &impl_graph);
  static Status RemoveRedundantBroadcastNode(const ascir::ImplGraph &impl_graph);

 private:
  void RemoveDuplicatedAxisFromGroup();
  void UpdateUpGroupId(ge::AscNode &node, int32_t group_id, ascir::ComputeType stop_type);
  void UpdateDownGroupId(const ascir::NodeView &node, int32_t group_id, ascir::ComputeType stop_type);
  void AssignGroupId();
  void SetGroupId(const ascir::NodeView &node, int32_t group_id);
  void HasAllMark(const ascir::NodeView &node, bool &has_mark_group_id);
  Status ApplyTilingOneNode(ascir::NodeView &node);
  void ReorderAndAppendVectorizedAxes(const ascir::NodeView &node, const std::vector<ascir::AxisId> &vectorized_axes,
                                      const std::vector<size_t> &vectorized_axes_order,
                                      std::vector<ascir::AxisId> &node_new_sched_axes) const;
  Status AlignVectorizedStrides(const ascir::NodeView &node, bool has_reduce, int min_datatype_size) const;
  static Status UnAlignVectorizedStrides(const ascir::NodeView &node);
  static Status ReverseDfsUnAlignNode(ascir::ImplGraph &impl_graph, const ge::NodePtr &ge_node,
                                      std::set<ge::NodePtr> &visited_nodes);
  static Status AddRemovePadNode(const ascir::NodeView &node, ascir::ImplGraph &impl_graph);
  static bool NeedRemovePad(const ascir::NodeView &node);

  void ReorderVectorizeAxes(ge::AscNodePtr &node, bool has_reduce) const;
  Status AlignVectorizedStrides(const ascir::NodeView &node, bool has_reduce, bool is_reduce_after) const;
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
  ascir::ImplGraph &graph_;
  AxisGroup axes_group_;
  TilingCase tiling_case_;
  bool is_reuse_input_ = false;
  int32_t zero_stride_num_ = 0;
  bool is_last_axis_reduce_ = false;
};

class AutoSchedule {
 public:
  AutoSchedule() = delete;
  explicit AutoSchedule(ascir::ImplGraph &graph, std::vector<ascir::ImplGraph> &sch_graphs)
      : graph_(graph), sch_graphs_(sch_graphs) {};

  Status DoAutoSchedule();
  Status MergeContinuousAxis();
  void GenTilingCase(std::vector<TilingCase> &tiling_cases);
  Status PruneTilingCase(std::vector<TilingCase> &tiling_cases) const;
  Status GenUnalignedTilingCase(const ascir::Graph &optimized_graph, const TilingCase &tiling_case,
                                std::vector<ascir::ImplGraph> &unaligned_graphs) const;
  static bool IsUnalignedCaseAlwaysBetter(const ascir::ImplGraph &unaligned_case);

 private:
  Status MergeContinuousAxisInGroup(std::vector<ascir::AxisId> &group, std::vector<size_t> &axis_order,
                                    const size_t begin_axis_order, std::vector<ge::AxisPtr> &merged_axes) const;
  ascir::ImplGraph &graph_;
  std::vector<ascir::ImplGraph> &sch_graphs_;
  AxisGroup axes_group_;
};
}  // namespace optimize::autoschedule

#endif

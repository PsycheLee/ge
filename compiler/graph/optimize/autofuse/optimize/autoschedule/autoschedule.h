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
#include "schedule.h"
#include "ascgen_log.h"
#include "optimize.h"

namespace optimize::autoschedule {

class AutoSchedule {
 public:
  AutoSchedule() = delete;
  explicit AutoSchedule(ascir::ImplGraph &graph, std::vector<ascir::ImplGraph> &sch_graphs,
                        bool is_reduce_first_stage = false,
                        optimize::ReduceTemplateType reduce_template = optimize::ReduceTemplateType::kDefault)
      : graph_(graph),
        sch_graphs_(sch_graphs),
        is_reduce_first_stage_(is_reduce_first_stage),
        reduce_template_(reduce_template) {};

  Status DoAutoSchedule();
  // <graph_id, <dst_var_name, src_var>>
  std::map<size_t, std::map<std::string, ge::Expression>> var_relations_;

 private:
  Status MergeContinuousAxis();
  void GenTilingCase(std::vector<TilingCase> &tiling_cases);
  Status PruneTilingCase(std::vector<TilingCase> &tiling_cases) const;
  Status MergeContinuousAxisInGroup(std::vector<ascir::AxisId> &group, std::vector<size_t> &axis_order,
                                    size_t begin_axis_order, std::vector<ge::AxisPtr> &merged_axes) const;
  Status SelectLoopAxis(ascir::ImplGraph &impl_graph) const;

  ascir::ImplGraph &graph_;
  std::vector<ascir::ImplGraph> &sch_graphs_;
  AxisGroup axes_group_;
  bool is_reduce_first_stage_;
  optimize::ReduceTemplateType reduce_template_;
};
}  // namespace optimize::autoschedule

#endif

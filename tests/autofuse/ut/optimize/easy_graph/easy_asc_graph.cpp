/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "easy_asc_graph.h"
#include "gtest/gtest.h"
#include "ascendc_ir_def.h"
#include "ascgraph_info_complete.h"
#include "schedule_utils.h"

#include <vector>
namespace ge {
using namespace optimize;
EaseAscGraph &EaseAscGraph::Loops(const std::vector<ge::Symbol> &loops) {
  for (size_t i = 0UL; i < loops.size(); ++i) {
    asc_graph_.CreateAxis("z" + std::to_string(i), loops[i]);
  }
  optimize::AscGraphInfoComplete::CompleteApiInfo(asc_graph_);
  return *this;
}

void EaseAscGraph::Build() {
  auto axes = asc_graph_.GetAllAxis();
  std::vector<ge::Expression> repeats;
  std::vector<ge::Expression> strides;
  std::vector<ge::AxisId> axis_ids;

  for (const auto &axis : axes) {
    repeats.push_back(axis->size);
    axis_ids.push_back(axis->id);
  }

  ge::Expression stride = ge::sym::kSymbolOne;
  for (auto iter = repeats.rbegin(); iter != repeats.rend(); ++iter) {
    if (ge::SymbolicUtils::StaticCheckEq(*iter, ge::sym::kSymbolOne) == ge::TriBool::kTrue) {
      strides.push_back(ge::sym::kSymbolZero);
    } else {
      strides.push_back(stride);
      stride = stride * *iter;
    }
  }
  std::reverse(strides.begin(), strides.end());

  for (const auto &node : asc_graph_.GetAllNodes()) {
    node->attr.sched.axis = axis_ids;
    for (auto &output : node->outputs()) {
      output->attr.axis = axis_ids;
      if (ScheduleUtils::IsBuffer(node)) {
        continue;
      }
      output->attr.repeats = repeats;
      output->attr.strides = strides;
      output->attr.vectorized_axis = axis_ids;
      output->attr.vectorized_strides = strides;
    }
  }
}

}  // namespace ge

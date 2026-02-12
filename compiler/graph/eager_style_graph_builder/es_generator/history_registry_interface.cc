/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "history_registry_interface.h"

#include "overload_planner.h"

namespace ge {
namespace es {
namespace history {
OverloadPlan PlanCppOverloads(const IrOpProto &current,
                              const HistoryContext &history,
                              std::vector<std::string> &warnings) {
  OverloadPlanner planner;
  auto plan = planner.Plan(current, history);
  warnings.insert(warnings.end(), plan.warnings.begin(), plan.warnings.end());
  return plan;
}
}  // namespace history
}  // namespace es
}  // namespace ge

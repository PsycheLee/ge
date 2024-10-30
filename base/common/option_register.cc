/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/ge_common/ge_types.h"
#include "common/checker.h"
#include "register/optimization_option_registry.h"

namespace ge {
REG_OPTION(OO_CONSTANT_FOLDING)
    .LEVELS(OoLevel::kO1)
    .DEFAULT_VALUES({{OoLevel::kO1, "true"}, {OoLevel::kO3, "true"}})
    .CHECKER(OoInfoUtils::IsSwitchOptValueValid)
    .VISIBILITY({OoEntryPoint::kSession, OoEntryPoint::kIrBuild, OoEntryPoint::kAtc})
    .SHOW_NAME(OoEntryPoint::kAtc, "oo_constant_folding", OoCategory::kModelTuning)
    .HELP("The switch of constant folding, false: disable; true(default): enable.");

REG_OPTION(OO_DEAD_CODE_ELIMINATION)
    .LEVELS(OoLevel::kO1)
    .DEFAULT_VALUES({{OoLevel::kO1, "true"}, {OoLevel::kO3, "true"}})
    .CHECKER(OoInfoUtils::IsSwitchOptValueValid)
    .VISIBILITY({OoEntryPoint::kSession, OoEntryPoint::kIrBuild, OoEntryPoint::kAtc})
    .SHOW_NAME(OoEntryPoint::kAtc, "oo_dead_code_elimination", OoCategory::kModelTuning)
    .HELP("The switch of dead code elimination, false: disable; true(default): enable.");

bool TopoSortingModeValueChecker(const std::string &opt_value) {
  if (opt_value.empty()) {
    return true;
  }
  std::set<std::string> valid_values = {"0", "1", "2", "3"};
  const auto iter = valid_values.find(opt_value);
  std::string valid_values_str;
  size_t index = 0UL;
  for (const auto &value : valid_values) {
    valid_values_str += value;
    index++;
    if (index < valid_values.size()) {
      valid_values_str += ", ";
    }
  }
  GE_ASSERT_TRUE(iter != valid_values.end(),
      "Value of option topo_sorting_mode: %s is invalid, valid range is: [%s]",
      opt_value.c_str(), valid_values_str.c_str());
  return true;
}

REG_OPTION(OPTION_TOPOSORTING_MODE)
    .LEVELS(OoLevel::kO1)
    .DEFAULT_VALUES({{OoLevel::kO1, "3"}, {OoLevel::kO3, ""}})
    .CHECKER(TopoSortingModeValueChecker)
    .VISIBILITY({OoEntryPoint::kSession, OoEntryPoint::kIrBuild, OoEntryPoint::kAtc})
    .SHOW_NAME(OoEntryPoint::kAtc, "topo_sorting_mode", OoCategory::kModelTuning)
    .HELP("The option of graph topological sort, 0: BFS; 1: DFS(default); 2: RDFS; 3: StableRDFS(stable topo).");
}  // namespace ge

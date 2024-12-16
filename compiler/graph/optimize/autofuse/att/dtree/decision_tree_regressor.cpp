/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "decision_tree_regressor.h"

namespace att {
std::string DecisionTreeRegressor::Serialize(DecisionTreeRegressor &node, std::vector<std::string> &features,
                                             uint32_t tabs) {
  std::string code;
  if ((node.ChildrenNum() == kChildNum) && (node.SplitInfo().size() > 0U)) {
    code += GetTabStr(tabs) + "if (feature_vector[" + std::to_string(node.SplitFeature()) +
            "] <= " + std::to_string(node.SplitInfo()[0]) + ") {\n";
    tabs++;
    code += Serialize(node.Child(0U), features, tabs);
    tabs--;
    code += GetTabStr(tabs) + "}\n" + GetTabStr(tabs) + "else {\n";
    tabs++;
    code += Serialize(node.Child(1U), features, tabs);
    tabs--;
    code += GetTabStr(tabs) + "}\n";
  } else {
    code += GetTabStr(tabs) + "return " + std::to_string(node.Prediction()) + ";\n";
  }
  return code;
}
}  // namespace att
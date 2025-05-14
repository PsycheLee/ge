/**
* Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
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

#ifndef AUTOFUSE_ATT_GEN_MODEL_INFO_REUSE_GROUP_UTILS_EQUIVALENT_GRAPH_RECOGNIZER_H_
#define AUTOFUSE_ATT_GEN_MODEL_INFO_REUSE_GROUP_UTILS_EQUIVALENT_GRAPH_RECOGNIZER_H_

#include "base/model_info.h"
#include "ascendc_ir/ascendc_ir_core/ascendc_ir.h"
namespace att {
class EquivalentGraphRecognizer {
 public:
  EquivalentGraphRecognizer(const ge::AscGraph &graph1, const ge::AscGraph &graph2);
  ~EquivalentGraphRecognizer() = default;
  bool IsEquivalent() const;
 private:
  bool IsAscNodeEquivalent(ge::AscNode &node1, ge::AscNode &node2) const;
  bool IsAscTensorEquivalent(const ge::AscTensorAttr &tensor1, const ge::AscTensorAttr &tensor2) const;
  bool CompareExpression(const ge::Expression &expr1, const ge::Expression &expr2) const;
  bool IsTensorViewEquivalent(const ge::AscTensorAttr &tensor1,
                              const ge::AscTensorAttr &tensor2) const;
  bool CompareExprs(const std::vector<ge::Expression> &exprs1, const std::vector<ge::Expression> &exprs2) const;
  bool CompareAxis(const int64_t node1_axis_id, const int64_t node2_axis_id) const;
  bool IsMemEquivalent(const ge::AscTensorAttr &tensor1, const ge::AscTensorAttr &tensor2) const;
  bool IsInputNodeSame(const ge::AscNodePtr &asc_node1, const ge::AscNodePtr &asc_node2) const;
  ge::AscGraph graph1_;
  ge::AscGraph graph2_;
  std::map<int64_t, ge::AxisPtr> axis_id_to_axis_map1_;
  std::map<int64_t, ge::AxisPtr> axis_id_to_axis_map2_;
};
}
#endif  // AUTOFUSE_ATT_GEN_MODEL_INFO_REUSE_GROUP_UTILS_EQUIVALENT_GRAPH_RECOGNIZER_H_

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

#ifndef ASCGEN_DEV_SRC_OPTIMIZE_TASK_GENERATOR_SCHEDULE_CASE_GENERATOR_H_
#define ASCGEN_DEV_SRC_OPTIMIZE_TASK_GENERATOR_SCHEDULE_CASE_GENERATOR_H_

#include "ascir.h"
#include "ascgen_log.h"

namespace optimize {
class FusionCaseGenerator {
 public:
  virtual ~FusionCaseGenerator() = default;
  virtual Status Generate(ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &graphs) = 0;
};

class ConcatFusionCaseGenerator : public FusionCaseGenerator {
 public:
  Status Generate(ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &graphs) override;

 private:
  static std::vector<ge::AscNodePtr> FindConcatNodes(const ascir::HintGraph &owner_graph);
  static Status ResolveConcatDim(const ge::AscNodePtr &concat_node, size_t &concat_dim, bool &is_first_dim);
  Status ConvertConcatToStores(ascir::HintGraph &owner_graph, const ge::AscNodePtr &concat_node, size_t concat_dim);
  Status Prepare(const ge::AscNodePtr &concat_node, size_t concat_dim);
  Status ReplaceNodes(::ascir::ImplGraph &owner_graph, const ge::AscNodePtr &concat_node,
                      const ge::InDataAnchorPtr &concat_in_anchor);
  static void UpdateAxes(ascir::HintGraph &owner_graph, std::vector<ge::AscNodePtr> &store_nodes, size_t concat_dim);
  Status RemoveUnusedNodes(const ge::AscNodePtr &concat_node) const;
  static void UpdateAxisByPath(::ascir::ImplGraph &owner_graph, const ge::NodePtr &input_node,
                               std::set<ge::Node *> &visited_nodes, const ge::Axis &concat_axis,
                               const ge::Axis &new_axis);

  static Status SplitConcatAxis(ascir::ImplGraph &owner_graph);

  std::vector<std::string> offsets_;
  std::vector<ge::AscNodePtr> new_store_nodes_;
  ge::AscNodePtr ori_store_node_;
  ge::AscNodePtr ori_output_node_;
};
}  // namespace optimize
#endif  // ASCGEN_DEV_SRC_OPTIMIZE_TASK_GENERATOR_SCHEDULE_CASE_GENERATOR_H_

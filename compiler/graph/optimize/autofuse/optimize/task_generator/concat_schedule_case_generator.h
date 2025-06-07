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

#ifndef ASCGEN_DEV_OPTIMIZE_TASK_GENERATOR_CONCAT_SCHEDULE_CASE_GENERATOR_H_
#define ASCGEN_DEV_OPTIMIZE_TASK_GENERATOR_CONCAT_SCHEDULE_CASE_GENERATOR_H_

#include "ascir.h"
#include "ascgen_log.h"
#include "task_generator/schedule_case_generator.h"

namespace optimize {
class ConcatFusionCaseGenerator : public FusionCaseGenerator {
 public:
  Status Generate(ascir::HintGraph &graph,
                  std::vector<ascir::ImplGraph> &graphs,
                  std::vector<std::string> &score_functions) override;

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
  static Status GenerateScoreFuncForUbConcat(const ascir::HintGraph &graph,
                                             const ge::AscNodePtr &concat_node,
                                             size_t concat_dim,
                                             std::string &score_func);
  static Status SplitDataForDifferentConcatDim(ascir::ImplGraph &owner_graph, size_t concat_dim);

  std::vector<ge::Expression> offsets_;
  std::vector<ge::AscNodePtr> new_store_nodes_;
  ge::AscNodePtr ori_store_node_;
  ge::AscNodePtr ori_output_node_;
};

class ConcatScoreFunctionGenerator {
 public:
  ConcatScoreFunctionGenerator(const ascir::HintGraph &graph, ge::AscNodePtr concat_node, uint32_t concat_dim);
  ~ConcatScoreFunctionGenerator() = default;
  Status Generate(std::string &score_func);

 private:
  Status ParseStride();
  Status GenerateForUnaligned();
  Status TryGetScoreByConstExpr(int32_t &score);
  void GenerateReturnValue(int32_t score);

  const ascir::HintGraph *graph_;
  ge::AscNodePtr concat_node_;
  uint32_t concat_dim_;

  const double kMaxUnalignedRate = 0.1;  // TTODO
  const uint32_t kAlignment_ = 32U;
  ge::Expression stride_;
  size_t const_part_stride_ = 0U;
  uint32_t num_inputs_ = 0U;
  uint32_t max_unaligned_input_num_ = 0U;
  int64_t max_unaligned_dim_cnt_ = 0;
  std::stringstream ss_;
};
}  // namespace optimize

#endif  // ASCGEN_DEV_OPTIMIZE_TASK_GENERATOR_CONCAT_SCHEDULE_CASE_GENERATOR_H_

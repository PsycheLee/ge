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

#include "ascir_ops.h"
#include "ascir/meta/ascir.h"
#include "common/ascgen_log.h"
#include "optimize/task_generator/schedule_case_generator.h"

namespace optimize {
class ConcatFusionCaseGenerator : public FusionCaseGenerator {
 public:
  Status Generate(ascir::HintGraph &graph,
                  std::vector<ascir::ImplGraph> &graphs,
                  std::vector<std::string> &score_functions) override;

 private:
  Status AddTemplateForSplitConcat(const ascir::HintGraph &graph, size_t concat_dim, std::vector<ascir::ImplGraph> &graphs);
  Status AddTemplateForSmallTail(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &graphs);
  bool NeedDynSmallTailTemplate(const ge::AscNodePtr &concat_node, size_t concat_dim) const;
  Status GenerateScoreFunctions(const std::vector<ascir::ImplGraph> &graphs,
                                size_t concat_dim,
                                std::vector<std::string> &score_functions) const;
  static std::vector<ge::AscNodePtr> FindConcatNodes(const ascir::HintGraph &owner_graph);
  static Status ResolveConcatDim(const ge::AscNodePtr &concat_node, size_t &concat_dim, bool &is_first_dim);
  Status ConvertConcatToStores(ascir::HintGraph &owner_graph, const ge::AscNodePtr &concat_node, size_t concat_dim);
  Status SplitConcats(ascir::HintGraph &owner_graph, const ge::AscNodePtr &concat_node, size_t concat_dim, bool &split);
  Status Prepare(const ge::AscNodePtr &concat_node, size_t concat_dim);
  Status ReplaceWithStore(::ascir::ImplGraph &owner_graph, const ge::AscNodePtr &concat_node,
                          const ge::InDataAnchorPtr &concat_in_anchor);
  Status ReplaceWithConcat(::ascir::ImplGraph &owner_graph,
                           const ge::AscNodePtr &concat_node,
                           size_t concat_dim,
                           size_t start,
                           size_t end);
  Status RemoveUnusedNodes(const ge::AscNodePtr &concat_node) const;
  static Status UpdateConcatAxis(ascir::ImplGraph &owner_graph,
                                 ge::AscNodePtr &node,
                                 uint32_t concat_dim,
                                 size_t start_index);
  static Status SplitDataForDifferentConcatDim(ascir::ImplGraph &owner_graph,
                                               size_t concat_dim,
                                               bool is_first_dim_concat);
  static ge::Status SetConcatOpAttr(ge::ascir_op::Concat &concat_op,
                                    const ge::AscNodePtr &concat_node,
                                    size_t concat_dim,
                                    size_t start,
                                    size_t end);
  ge::Status SetStoreOpAttr(ge::ascir_op::Store &store_op,
                            const ge::ascir_op::Concat &concat_op,
                            size_t start_index) const;

  std::vector<ge::Expression> offsets_;
  ge::AscNodePtr ori_store_node_;
  ge::AscNodePtr ori_output_node_;
  std::map<ge::AscNodePtr, size_t> concat_node_to_start_index_;
  bool support_small_tail_ = false;
};
}  // namespace optimize

#endif  // ASCGEN_DEV_OPTIMIZE_TASK_GENERATOR_CONCAT_SCHEDULE_CASE_GENERATOR_H_

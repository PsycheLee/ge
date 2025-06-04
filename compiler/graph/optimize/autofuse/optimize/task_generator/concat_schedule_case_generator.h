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
#include "ascir_ops.h"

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
  Status SplitConcats(ascir::HintGraph &owner_graph, const ge::AscNodePtr &concat_node, size_t concat_dim, bool &split);
  Status Prepare(const ge::AscNodePtr &concat_node, size_t concat_dim);
  Status ReplaceNodes(::ascir::ImplGraph &owner_graph, const ge::AscNodePtr &concat_node,
                      const ge::InDataAnchorPtr &concat_in_anchor);
  Status ReplaceWithConcat(::ascir::ImplGraph &owner_graph,
                           const ge::AscNodePtr &concat_node,
                           size_t concat_dim,
                           size_t start,
                           size_t end);
  void UpdateAxes(ascir::HintGraph &owner_graph, std::vector<ge::AscNodePtr> &store_nodes, size_t concat_dim);
  Status RemoveUnusedNodes(const ge::AscNodePtr &concat_node) const;
  static void UpdateAxisByPath(::ascir::ImplGraph &owner_graph, const ge::NodePtr &input_node,
                               std::set<ge::Node *> &visited_nodes, const ge::Axis &concat_axis,
                               const ge::Axis &new_axis);

  static Status SplitConcatAxis(ascir::ImplGraph &owner_graph);
  static Status SplitConcatAxis(ascir::ImplGraph &owner_graph, ge::AscNodePtr &node, size_t start_index);
  static Status GenerateScoreFuncForUbConcat(const ascir::HintGraph &graph,
                                             const ge::AscNodePtr &concat_node,
                                             size_t concat_dim,
                                             std::string &score_func);
  static ge::Status SetStoreOpAttr(ge::ascir_op::Concat &concat_op,
                                   const ge::AscNodePtr &concat_node,
                                   size_t concat_dim,
                                   size_t start,
                                   size_t end);
  ge::Status SetStoreOpAttr(ge::ascir_op::Store &store_op,
                            const ge::ascir_op::Concat &concat_op,
                            size_t start_index) const;

  std::vector<ge::Expression> offsets_;
  std::vector<ge::AscNodePtr> new_store_nodes_;
  ge::AscNodePtr ori_store_node_;
  ge::AscNodePtr ori_output_node_;
  std::map<ge::AscNodePtr, size_t> node_to_start_index_;
  std::map<ge::AscNodePtr, size_t> store_node_to_start_index_;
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

  const double kMaxUnalignedRate = 0.1;  // TTODO
  const uint32_t kAlignment_ = 32U;

  const ascir::HintGraph *graph_;
  ge::AscNodePtr concat_node_;
  uint32_t concat_dim_;
  ge::Expression stride_;
  size_t const_part_stride_ = 0U;
  uint32_t num_inputs_ = 0U;
  std::stringstream ss_;
};

class ConcatGroupPartitioner {
 public:
  struct ConcatGroup {
    size_t start;
    size_t end;
    int32_t group_type;
    int64_t size;
  };

  ConcatGroupPartitioner(ge::AscNodePtr concat_node, size_t concat_dim);

  Status PartitionGroups(std::vector<ConcatGroup> &groups);

 private:
  Status Initialize();
  Status IndexIo();
  void GroupEnd(size_t index_end);
  void GroupStart(int64_t index_start, int32_t group_type, int64_t size);
  static std::vector<ge::NodePtr> FindRootNodes(const ge::NodePtr &node);
  int64_t GetSizeLimitByGroupType(int32_t group_type);
  int32_t GetGroupType(int64_t size) const;
  void MergeSmallGroups(std::vector<ConcatGroup> &groups);
  static bool CanMerge(const ConcatGroup &lhs, const ConcatGroup &rhs);
  void ConvertToDefaultIfTooSmall();

  static constexpr int32_t kGroupTypeDefault = 0;
  static constexpr int32_t kGroupTypeAligned = 1;
  static constexpr int32_t kGroupTypeSmallTail = 2;
  static constexpr int32_t kGroupTypeNone = 3;
  static constexpr int64_t kGroupEltSizeThreshold = 1024 * 4;  // 单个足够大, 不要重复搬运
  static constexpr int64_t kMaxBlockSize = 8192;
  static constexpr int64_t kMaxBlockSizeForSmallTail = 16;
  static constexpr int32_t kSmallTailLimit = 4;

  ge::AscNodePtr concat_node_;
  size_t concat_dim_;
  std::vector<ConcatGroup> groups_;
  int32_t group_type_ = -1;
  int64_t index_start_ = -1;
  int64_t cur_size_ = 0;
  int64_t dtype_size_ = 0;
  int64_t stride_ = 1;
  bool can_use_small_tail = false;
  std::map<std::string, std::set<size_t>> root_to_in_;
  std::set<size_t> multi_ref_input_indices_;
  std::set<std::string> consumed_;
  std::map<int32_t, int64_t> group_type_to_limit_;
};
}  // namespace optimize

#endif  // ASCGEN_DEV_OPTIMIZE_TASK_GENERATOR_CONCAT_SCHEDULE_CASE_GENERATOR_H_

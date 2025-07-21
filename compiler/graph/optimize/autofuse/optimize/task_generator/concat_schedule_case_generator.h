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
  static Status GenerateScoreFuncForUbConcat(const ascir::HintGraph &graph,
                                             const ge::AscNodePtr &concat_node,
                                             size_t concat_dim,
                                             std::string &score_func);
  static Status SplitDataForDifferentConcatDim(ascir::ImplGraph &owner_graph, size_t concat_dim);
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
  void GroupEnd(size_t index_end, int32_t new_group_type);
  void GroupStart(int64_t index_start, int32_t group_type, int64_t size);
  static std::vector<const ge::Node *> FindRootNodes(const ge::Node *node);
  int64_t GetSizeLimitByGroupType(int32_t group_type) const;
  int32_t GetGroupType(int64_t size) const;
  void MergeSmallGroups(std::vector<ConcatGroup> &groups);
  bool CanMerge(const ConcatGroup &lhs, const ConcatGroup &rhs) const;
  void ConvertToDefaultIfTooSmall();
  void UpdateStatus(size_t index, int64_t size);
  bool NeedSubmit(size_t i, int64_t size, int32_t new_group_type) const;

  static constexpr int32_t kGroupTypeDefault = 0;
  static constexpr int32_t kGroupTypeAligned = 1;
  static constexpr int32_t kGroupTypeSmallTail = 2;
  static constexpr int32_t kGroupTypeNone = 3;
  static constexpr int64_t kGroupEltSizeThreshold = 1024 * 4;  // 单个足够大, 不要重复搬运
  static constexpr int64_t kMaxBlockSize = 8192;
  static constexpr int64_t kMaxBlockSizeForSmallTail = 96;
  static constexpr int32_t kSmallTailLimit = 4;

  ge::AscNodePtr concat_node_;
  size_t concat_dim_;
  uint32_t max_input_num_per_group_ = 0U;
  std::vector<ConcatGroup> groups_;
  int32_t group_type_ = -1;
  int64_t index_start_ = -1;
  size_t last_aligned_index_ = 0U;
  int64_t last_aligned_size_ = -1;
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

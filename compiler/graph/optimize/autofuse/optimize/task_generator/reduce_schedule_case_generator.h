/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/


#ifndef REDUCE_SCHDULE_CASE_GENERATOR_H
#define REDUCE_SCHDULE_CASE_GENERATOR_H

#include "ascir.h"
#include "ascgen_log.h"
#include "task_generator/schedule_case_generator.h"
#include "ascir_ops_utils.h"

namespace optimize {
class ReducePartitionCaseGenerator : public FusionCaseGenerator {
public:
  Status Generate(ascir::HintGraph &graph,
                  std::vector<ascir::ImplGraph> &graphs,
                  std::vector<std::string> &score_functions) override;
private:
  Status ReducePartitionPostFusion(ascir::ImplGraph &impl_graph);
  bool IsReduceCastStore(const ge::AscNodePtr &reduce_node);
  Status PartitionByNode(ge::AscNodePtr &src_node, ge::AscNodePtr &dst_node, ascir::ImplGraph &impl_graph);
  bool IsInputNodePartitoned(const std::shared_ptr<ge::Node>& start, const std::shared_ptr<ge::Node>& in_node);
  Status DoCopyAscNodeTensorAttr(const ge::AscNodePtr &src_node, ge::AscNodePtr &dst_node);
  Status FindLoop(const ge::AscNodePtr &start, std::vector<ge::AscNodePtr> &ends);
  bool IsNorm(std::pair<ge::AscNodePtr, ge::AscNodePtr> &loop);
  Status PartitionNorm(ascir::ImplGraph &impl_graph, std::vector<std::pair<ge::AscNodePtr, ge::AscNodePtr>> &loop_start_end);
  void FindAllPathNode(const ge::AscNodePtr& start, const ge::AscNodePtr& end,
                       std::vector<ge::AscNodePtr> &path, std::vector<ge::AscNodePtr> &all_path_nodes);
  Status PartitionLoad(ge::AscNodePtr &src_node, ge::AscNodePtr &dst_node, ascir::ImplGraph &impl_graph);
  bool HasReduce(const ascir::ImplGraph &impl_graph);

  bool partition{false};
};
}

#endif //REDUCE_SCHDULE_CASE_GENERATOR_H

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_GRAPH_COMPILER_ENGINES_NNENG_OPTIMIZER_GRAPH_OPTIMIZER_UB_FUSION_TBE_PASS_FIXPIPE_FUSION_PASS_H_
#define AIR_COMPILER_GRAPH_COMPILER_ENGINES_NNENG_OPTIMIZER_GRAPH_OPTIMIZER_UB_FUSION_TBE_PASS_FIXPIPE_FUSION_PASS_H_

#include <vector>
#include "common/fe_log.h"
#include "common/aicore_util_types.h"
#include "graph_optimizer/buffer_fusion/buffer_fusion_pass_base.h"

namespace fe {
class TbeFixPipeFusionPass : public BufferFusionPassBase {
 public:
  explicit TbeFixPipeFusionPass() {}

  ~TbeFixPipeFusionPass() {}

 protected:
  /*
   * @brief:  define common rules0 ops fusion pattern
   *
   *
   * @return BufferFusionPattern: return all valid patterns.
   */
  vector<BufferFusionPattern *> DefinePatterns() override;

  /*
   * @brief: parse nodes matched in mapping and call DoFusion
   * @param [in] graph: original graph
   * @param [out] mapping: nodes matched by pattern
   * @return bool: fusion status ok or not.
   */
  Status GetFusionNodes(const BufferFusionMapping &mapping, vector<ge::NodePtr> &fusion_nodes) override;

 private:
  void CheckFixPipeNode(const ge::NodePtr &cube_node, vector<ge::NodePtr> &fusion_nodes) const;
  void ChangeFusionOpType(vector<ge::NodePtr> &fusion_nodes, const ge::NodePtr &cube_node) const;
};
}  // namespace fe

#endif  // AIR_COMPILER_GRAPH_COMPILER_ENGINES_NNENG_OPTIMIZER_GRAPH_OPTIMIZER_UB_FUSION_TBE_PASS_FIXPIPE_FUSION_PASS_H_

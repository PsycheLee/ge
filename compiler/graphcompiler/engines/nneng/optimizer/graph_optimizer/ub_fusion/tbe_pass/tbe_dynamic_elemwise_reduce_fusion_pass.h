/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_UB_FUSION_TBE_PASS_TBE_DYNAMIC_ELEMWISE_REDUCE_FUSION_PASS_H_
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_UB_FUSION_TBE_PASS_TBE_DYNAMIC_ELEMWISE_REDUCE_FUSION_PASS_H_

#include "graph_optimizer/buffer_fusion/buffer_fusion_pass_base.h"

namespace fe {

class TbeDynamicElemwiseReduceFusionPass : public BufferFusionPassBase {
 public:
  TbeDynamicElemwiseReduceFusionPass() {}

  ~TbeDynamicElemwiseReduceFusionPass() override {}

 protected:
  /*
   * @brief: define dynamic shape elemwise op fusion pattern
   *
   * pattern
   * 1 (elemwise/broadcast) * 5
   * 2 elemwise(5) -> reduce(1) -> elemwise(5)
   *
   * fusion node: Elemwise, Broadcast, Reduce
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
};

}  // namespace fe

#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_UB_FUSION_TBE_PASS_TBE_DYNAMIC_ELEMWISE_REDUCE_FUSION_PASS_H_

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_BIAS_OPTIMIZE_QUANT_ROLLBACK_AVGPOOL_QUANT_PROCESS_FUSION_PASS_H_
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_BIAS_OPTIMIZE_QUANT_ROLLBACK_AVGPOOL_QUANT_PROCESS_FUSION_PASS_H_

#include "bias_optimize_quant_rollback_base.h"

namespace fe {
class AvgPoolQuantProcessFusionPass : public BiasOptimizeQuantRollbackBase {
 protected:
  Status BiasOptimize(ge::ComputeGraph &graph, ge::NodePtr &cube_node, ge::NodePtr &dequant_node,
                      ge::NodePtr &quant_node, vector<ge::NodePtr> &fusion_nodes) override;
  vector<FusionPattern *> DefinePatterns() override;

  bool SetQuantProcessModeFromStridesKsizeDataformat(QuantProcessMode &quant_process_mode,
                                                     const ge::NodePtr &cube_node) const;

  bool SetQuantProcessModeForUnknownShape(QuantProcessMode &quant_process_mode,
                                          const ge::NodePtr &cube_node) const;

  bool CheckAvgPoolV2QuantRollback(const ge::NodePtr &cube_node, const int64_t &sizeH, const int64_t &sizeW,
                                   const int64_t &stridesH, const int64_t &stridesW) const;

  Status GetQuantProcessMode(ge::NodePtr &quant_node, ge::NodePtr &cube_node,
                             QuantProcessMode &quant_process_mode) override;

  Status QuantRollback(ge::ComputeGraph &graph, ge::NodePtr &cube_node, ge::NodePtr &dequant_ndoe,
                       ge::NodePtr &quant_node, vector<ge::NodePtr> &fusion_nodes) override;

  Status ChangeDequantNodeEdge(ge::ComputeGraph &graph, ge::NodePtr &cube_node, ge::NodePtr &dequant_node) override;

 private:
  Status SetDataTypeOfPooling(const ge::NodePtr &pooling_node) const;

  Status JudgePadAttr(const ge::NodePtr &cube_node, const ge::NodePtr &dequant_node) const;
};
}  // namespace fe

#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_BIAS_OPTIMIZE_QUANT_ROLLBACK_AVGPOOL_QUANT_PROCESS_FUSION_PASS_H_

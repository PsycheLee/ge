/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_BIAS_OPTIMIZE_QUANT_ROLLBACK_CONV2D_QUANT_PROCESS_FUSION_PASS_H_
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_BIAS_OPTIMIZE_QUANT_ROLLBACK_CONV2D_QUANT_PROCESS_FUSION_PASS_H_

#include "bias_optimize_quant_rollback_base.h"

namespace fe {
enum class AIPPFirstConvType {
  NONE_TYPE,
  NEED_ADJUST_TYPE,
  NO_NEED_ADJUST_TYPE
};
class Conv2DQuantProcessFusionPass : public BiasOptimizeQuantRollbackBase {
 protected:
  Status SetDataTypeOfNodes(const ge::NodePtr &cube_node) override;
  ge::NodePtr GetCubeNodeInputNode(const ge::NodePtr &cube_node) const override;

  vector<FusionPattern *> DefinePatterns() override;
  Status GetAippCfgInfo(const ge::NodePtr &aipp_node);
  Status CheckAippVarChn(const ge::NodePtr &aipp_node, bool &equal);
  Status IsAippWithFirstConv(const ge::NodePtr &quant_node, ge::NodePtr &aipp_node);
  Status QuantParamRevise(const ge::NodePtr &quant_node);
  Status GetQuantProcessMode(ge::NodePtr &quant_node, ge::NodePtr &cube_node,
                             QuantProcessMode &quant_process_mode) override;
  Status PostProcAfterOptimize(vector<ge::NodePtr> &fusion_nodes);
  Status Fusion(ge::ComputeGraph &graph, fe::PatternFusionBasePass::Mapping &mapping,
                vector<ge::NodePtr> &fusion_nodes) override;
 private:
  Status GetCoValue(ge::NodePtr &cube_node, int64_t &co) override;

  Status SetPadNodeDataType(const ge::NodePtr &pad_node) const;
  AIPPFirstConvType aipp_with_first_conv_type_ = AIPPFirstConvType::NONE_TYPE;
  float mean_aipp_ = 0.0;
  float scale_rate_ = 0.0;
  ge::NodePtr quant_node_ = nullptr;
  ge::NodePtr dequant_node_ = nullptr;
  ge::NodePtr aipp_node_ = nullptr;
  AippChnInfo aipp_chn_info_;
};
}  // namespace fe

#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_BIAS_OPTIMIZE_QUANT_ROLLBACK_CONV2D_QUANT_PROCESS_FUSION_PASS_H_

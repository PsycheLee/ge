/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_REQUANT_FUSION_PASS_V200_REQUANT_FUSION_PASS_H
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_REQUANT_FUSION_PASS_V200_REQUANT_FUSION_PASS_H

#include <vector>
#include "graph_optimizer/fusion_common/pattern_fusion_base_pass.h"
#include "external/graph/types.h"

namespace fe {
class V200RequantFusionPass : public PatternFusionBasePass {
 protected:
  vector<FusionPattern *> DefinePatterns() override;
  Status Fusion(ge::ComputeGraph &graph, Mapping &mapping, vector<ge::NodePtr> &fusion_nodes) override;

 private:
  ge::NodePtr GetFirstNoConstInput(const ge::NodePtr &node_ptr) const;
  bool NotRemoveLeakyRelu(ge::NodePtr node) const;
  Status CheckConcatInputNode(const ge::NodePtr &concat_node) const;
  Status SetRequantReluFlag(const ge::NodePtr &requant_node, const int8_t &offset_quant, const bool &relu_flag) const;
  Status GetBiasValue(const ge::NodePtr &dequant_node, const string &quant_mode, vector<ge::NodePtr> &cube_nodes,
                      int32_t &bias_size, bool &del_bias_flag, vector<int32_t> &bias_value) const;
  void DealWithCubeNodes(ge::ComputeGraph &graph, vector<ge::NodePtr> &cube_nodes, const bool &del_bias_flag,
                         const bool &no_bias_s9_flag) const;
  Status RefreshNodeDtype(ge::NodePtr &next_node, const ge::DataType &data_type) const;

  Status DealDequantV200(ge::ComputeGraph &graph, vector<ge::NodePtr> &dequant_nodes,
                         vector<ge::NodePtr> &quants, float scale_quant, int8_t offset_quant,
                         vector<ge::NodePtr> &fusion_nodes) const;
  Status DealQuant(ge::ComputeGraph &graph, vector<ge::NodePtr> &quant_nodes) const;
  Status DealQuantScale(vector<ge::NodePtr> &quant_nodes) const;
  Status GetScaleAndOffsetVec(vector<ge::NodePtr> &quants, vector<float> &quant_scale_vec,
                              vector<int64_t> &quant_offset_vec, int &reqscale_size, ge::NodePtr &dequant_node) const;
  bool CheckDequantNotRequant(const vector<ge::NodePtr> &dequants) const;
  Status RequantProcess(ge::ComputeGraph &graph, vector<ge::NodePtr> &dequants,
                        vector<ge::NodePtr> &quants, vector<ge::NodePtr> &relus,
                        float &scale_quant, int8_t &offset_quant,
                        vector<ge::NodePtr> &new_nodes) const;
  Status CheckQuantOp(const ge::NodePtr &node_ptr, vector<ge::NodePtr> &quants, int &quant_num, float &scale_base,
                      int8_t &offset_base) const;
  Status Pattern0Parse(ge::NodePtr dequant_node, vector<ge::NodePtr> &dequants,
                       vector<ge::NodePtr> &quants, vector<ge::NodePtr> &relus, float &scale_quant,
                       int8_t &offset_quant) const;
  Status HandlePattern0(ge::ComputeGraph &graph, ge::NodePtr dequant_node, vector<ge::NodePtr> &new_nodes) const;
  bool IsConcatDimC(const ge::NodePtr &node_ptr, int32_t &dim_attr_value, const uint32_t &const_index) const;
  Status CheckConcatDOpAligned(const ge::NodePtr &concat_node, const ge::DataType &data_type) const;
  Status CheckConcatOpAligned(ge::NodePtr &concat_node, ge::DataType &data_type) const;
  bool IsConstToAttrInput(const ge::NodePtr &concat_node, const ge::NodePtr &const_node) const;
  Status CheckOpInputAligned(ge::NodePtr &concat_node, ge::DataType &data_type) const;
  Status CheckConcatOpInput(const ge::NodePtr &concat_node, vector<ge::NodePtr> &dequants,
                            vector<ge::NodePtr> &relus) const;
  Status CheckConcatOpInput(const ge::NodePtr &concat_node, const ge::NodePtr &relu_node, vector<ge::NodePtr> &dequants,
                            vector<ge::NodePtr> &relus) const;
  Status Pattern1Parse(ge::NodePtr quant_node, vector<ge::NodePtr> &dequants,
                       vector<ge::NodePtr> &quants, vector<ge::NodePtr> &relus, float &scale_quant,
                       int8_t &offset_quant) const;
  Status HandlePattern1(ge::ComputeGraph &graph, ge::NodePtr quant_node, vector<ge::NodePtr> &new_nodes) const;
  bool JudgeCondition(const bool &has_relu, const int &relu_num, const int &direct_out_node_num,
                      const int &quant_num, const int &relu_del) const;

};
}  // namespace fe
#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_REQUANT_FUSION_PASS_V200_REQUANT_FUSION_PASS_H

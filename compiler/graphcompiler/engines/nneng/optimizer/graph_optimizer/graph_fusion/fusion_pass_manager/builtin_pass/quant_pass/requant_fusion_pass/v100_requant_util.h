/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_REQUANT_FUSION_PASS_V100_REQUANT_UTIL_H
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_REQUANT_FUSION_PASS_V100_REQUANT_UTIL_H

#include "common/fe_utils.h"

namespace fe {
Status SetDequantNodeAttr(ge::NodePtr &dequant_node, ge::NodePtr &host_node, const float &scale_quant);
Status DealDequantV100(ge::ComputeGraph &graph, vector<ge::NodePtr> &dequant_nodes,
                       const float &scale_quant, vector<ge::NodePtr> &new_nodes, bool is_4bit_mode = false);
Status DealDequantV100Checkfp16(vector<ge::NodePtr> &dequant_nodes);
Status DealDequantV100CheckArch(ge::NodePtr dequant_node,
                                std::string &quant_mode);
Status DealDequantV100NotCheckArch(ge::NodePtr dequant_node,
                                   const float &scale_quant, vector<ge::NodePtr> &new_nodes);
}  // namespace fe

#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_REQUANT_FUSION_PASS_V100_REQUANT_UTIL_H

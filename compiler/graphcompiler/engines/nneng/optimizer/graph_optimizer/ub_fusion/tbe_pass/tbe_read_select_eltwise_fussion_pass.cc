/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "tbe_read_select_eltwise_fussion_pass.h"
#include <algorithm>
#include <string>
#include <vector>
#include "common/op_info_common.h"
#include "register/graph_optimizer/buffer_fusion/buffer_fusion_pass_registry.h"

namespace fe {
using std::vector;

namespace {
static const char PATTERN_ELTWISE[] = "ElemWise";

static const char OP_TYPE_READ_SELECT[] = "ReadSelect";
}

/*
* @brief:  define read_select and eltwise op fusion pattern
*
*   ReadSelect-->ElemWise

* @return TbeFusionPattern: return all valid patterns.
*/
vector<BufferFusionPattern *> TbeReadSelectEltwiseFusionPass::DefinePatterns() {
  vector<BufferFusionPattern *> patterns;

  string pass_name = "TbeReadSelectEltwiseFusionPass";
  BufferFusionPattern *pattern = new (std::nothrow) BufferFusionPattern(pass_name);
  FE_CHECK((pattern == nullptr),
           REPORT_FE_ERROR("[SubGraphOpt][TbeRdSelcElemFus][DefPtn] new an object failed."), return patterns);
  FE_LOGD("Start to define %s pass pattern.", pass_name.c_str());
  pattern->AddOpDesc(PATTERN_ELTWISE, {OP_PATTERN_ELEMWISE, OP_PATTERN_BROAD_CAST}, TBE_PATTERN_NUM_DEFAULT,
                     TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_STATIC)
      .SetHead({PATTERN_ELTWISE});

  patterns.push_back(pattern);
  FE_LOGD("End to define %s pass pattern.", pass_name.c_str());

  return patterns;
}

/*
* @brief: parse nodes matched in mapping and call DoFusion
* @param [in] graph: original graph
* @param [out] mapping: nodes matched by pattern
* @return bool: fusion status ok or not.
*/
Status TbeReadSelectEltwiseFusionPass::GetFusionNodes(const BufferFusionMapping &mapping,
                                                      vector<ge::NodePtr> &fusion_nodes) {
  FE_LOGD("Begin to do TbeReadSelectEltwiseFusionPass!");
  vector<ge::NodePtr> elemwise_nodes = GetMatchedNodesByDescName(PATTERN_ELTWISE, mapping);

  if (elemwise_nodes.empty()) {
    FE_LOGI("Eltwise UB-fusion Pattern not found.");
    return SUCCESS;
  }

  fusion_nodes = GetMatchedNodes(mapping);

  for (auto elemwise_node : elemwise_nodes) {
    for (auto node_ptr : elemwise_node->GetInAllNodes()) {
      if (node_ptr->GetType() == OP_TYPE_READ_SELECT) {
        fusion_nodes.push_back(node_ptr);
      }
    }
  }
  if (fusion_nodes.size() == 1) {
    fusion_nodes.clear();
  }
  if (!CheckNodesImplConsistent(fusion_nodes)) {
    FE_LOGD("[TbeReadSelectEltwiseFusionPass][GetFusionNodes] op impl not same between all fusion nodes");
    fusion_nodes.clear();
  }
  FE_LOGD("End to do TbeReadSelectEltwiseFusionPass!");
  return SUCCESS;
}

REG_BUFFER_FUSION_PASS("TbeReadSelectEltwiseFusionPass", BUILT_IN_AI_CORE_BUFFER_FUSION_PASS,
                       TbeReadSelectEltwiseFusionPass, FE_PASS);
}  // namespace fe

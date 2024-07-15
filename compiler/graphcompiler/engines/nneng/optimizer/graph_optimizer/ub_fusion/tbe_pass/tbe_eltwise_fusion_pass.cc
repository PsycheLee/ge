/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph_optimizer/ub_fusion/tbe_pass/tbe_eltwise_fusion_pass.h"
#include <string>
#include <vector>
#include "common/platform_utils.h"
#include "common/aicore_util_types.h"
#include "common/aicore_util_constants.h"
#include "register/graph_optimizer/buffer_fusion/buffer_fusion_pass_registry.h"
namespace fe {

static const string PATTERN_ELTWISE1 = "eltwise1";
static const string PATTERN_ELTWISE2 = "eltwise2";
static const string PATTERN_OTHER_INPUT = "otherInput";

/*
 * @brief:  define multi elementwise fusion pattern
 *
 * pattern configuration limit:
 * 1. total min value must be 1 for all head candidated desc.
 * 2. any head candidated desc max value must be 1.
 * 3. output desc can not be itself.
 *
 *    1) ElemWise_1-->ElemWise_2
 *
 * fusion node: ElemWise_1, ElemWise_2
 *
 * @return BufferFusionPattern: return all valid patterns.
 */
vector<BufferFusionPattern *> TbeEltwiseFusionPass::DefinePatterns() {
  vector<BufferFusionPattern *> patterns;

  if (PlatformUtils::Instance().GetIsaArchVersion() == ISAArchVersion::EN_ISA_ARCH_V220) {
    // EN_ISA_ARCH_V220 use automatic buffer fusion
    return patterns;
  }
  const string pass_name = "TbeEltwiseFusion";
  BufferFusionPattern *pattern = new (std::nothrow) BufferFusionPattern(pass_name);

  FE_CHECK((pattern == nullptr),
           REPORT_FE_ERROR("[SubGraphOpt][TbeElemFus][DefPtn] new an object failed."), return patterns);

  FE_LOGD("Start to define %s pass pattern.", pass_name.c_str());

  // define pattern rules
  pattern->AddOpDesc(PATTERN_ELTWISE1, {OP_PATTERN_ELEMWISE, OP_PATTERN_BROAD_CAST}, TBE_PATTERN_NUM_DEFAULT,
                     TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_STATIC)
      .AddOpDesc(PATTERN_ELTWISE2, {OP_PATTERN_ELEMWISE, OP_PATTERN_BROAD_CAST}, TBE_PATTERN_NUM_DEFAULT,
                 TBE_PATTERN_NUM_MAX, TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_STATIC)
      .SetHead({PATTERN_ELTWISE1})
      .SetOutputs(PATTERN_ELTWISE1, {PATTERN_ELTWISE2});

  patterns.push_back(pattern);
  FE_LOGD("End to define %s pass pattern.", pass_name.c_str());
  return patterns;
}

REG_BUFFER_FUSION_PASS("TbeEltwiseFusionPass", BUILT_IN_AI_CORE_BUFFER_FUSION_PASS,
                       TbeEltwiseFusionPass, FE_PASS);
REG_BUFFER_FUSION_PASS("TbeEltwiseFusionPass", BUILT_IN_VECTOR_CORE_BUFFER_FUSION_PASS,
                       TbeEltwiseFusionPass, FE_PASS);
}  // namespace fe

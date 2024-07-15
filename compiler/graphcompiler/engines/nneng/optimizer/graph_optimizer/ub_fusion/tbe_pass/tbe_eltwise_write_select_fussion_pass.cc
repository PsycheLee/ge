/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "tbe_eltwise_write_select_fussion_pass.h"
#include <algorithm>
#include <string>
#include <vector>
#include "register/graph_optimizer/buffer_fusion/buffer_fusion_pass_registry.h"

namespace fe {
using std::vector;

namespace {
static const char PATTERN_ELTWISE[] = "ElemWise";
static const char PATTERN_WRITE_SELECT[] = "write_select";
}

/*
* @brief:  define eltwise and write_select ops fusion pattern
*
*   ElemWise-->WriteSelect

* @return TbeFusionPattern: return all valid patterns.
*/
vector<BufferFusionPattern *> TbeEltwiseWriteSelectFusionPass::DefinePatterns() {
  vector<BufferFusionPattern *> patterns;

  string pass_name = "TbeEltwiseWriteSelectFusionPass";
  BufferFusionPattern *pattern = new (std::nothrow) BufferFusionPattern(pass_name);
  FE_CHECK((pattern == nullptr),
           REPORT_FE_ERROR("[SubGraphOpt][TbeElemWrtSelcFus][DefPtn] new an object failed."), return patterns);
  FE_LOGD("Start to define %s pass pattern.", pass_name.c_str());
  pattern->AddOpDesc(PATTERN_ELTWISE, {OP_PATTERN_ELEMWISE, OP_PATTERN_BROAD_CAST}, TBE_PATTERN_NUM_DEFAULT,
                     TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_STATIC)
      .AddOpDesc(PATTERN_WRITE_SELECT, {OP_PATTERN_WRITE_SELECT}, TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_NUM_DEFAULT,
                 TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_STATIC)
      .SetHead({PATTERN_ELTWISE})
      .SetOutputs(PATTERN_ELTWISE, {PATTERN_WRITE_SELECT});

  patterns.push_back(pattern);
  FE_LOGD("End to define %s pass pattern.", pass_name.c_str());

  return patterns;
}

REG_BUFFER_FUSION_PASS("TbeEltwiseWriteSelectFusionPass", BUILT_IN_AI_CORE_BUFFER_FUSION_PASS,
                       TbeEltwiseWriteSelectFusionPass, FE_PASS);
}  // namespace fe

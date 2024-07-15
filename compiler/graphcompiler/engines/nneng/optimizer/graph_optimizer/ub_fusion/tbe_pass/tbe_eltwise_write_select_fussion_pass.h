/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_UB_FUSION_TBE_PASS_TBE_ELTWISE_WRITE_SELECT_FUSSION_PASS_H_
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_UB_FUSION_TBE_PASS_TBE_ELTWISE_WRITE_SELECT_FUSSION_PASS_H_

#include <vector>
#include "common/fe_log.h"
#include "graph_optimizer/buffer_fusion/buffer_fusion_pass_base.h"
#include "graph_optimizer/graph_fusion/pass.h"

namespace fe {
class TbeEltwiseWriteSelectFusionPass : public BufferFusionPassBase {
 public:
  explicit TbeEltwiseWriteSelectFusionPass() {}

  ~TbeEltwiseWriteSelectFusionPass() override {}

 protected:
  /*
  * @brief:  define eltwise and write_select ops fusion pattern
  *
  *    ElemWise-->WriteSelect
  *
  * @return TbeFusionPattern: return all valid patterns.
  */
  vector<BufferFusionPattern *> DefinePatterns() override;
};
}  // namespace fe

#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_UB_FUSION_TBE_PASS_TBE_ELTWISE_WRITE_SELECT_FUSSION_PASS_H_

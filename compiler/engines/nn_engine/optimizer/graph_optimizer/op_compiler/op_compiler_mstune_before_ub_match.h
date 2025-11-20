/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_OP_COMPILER_OP_COMPILER_MSTUNE_BEFORE_UB_MATCH_H_
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_OP_COMPILER_OP_COMPILER_MSTUNE_BEFORE_UB_MATCH_H_

#include "graph_optimizer/op_compiler/op_compiler.h"

namespace fe {
class OpCompilerMstuneBeforeUbMatch : public OpCompiler {
 public:
  OpCompilerMstuneBeforeUbMatch(const std::string& compiler_name, const std::string &engine_name,
                                const LxFusionOptimizerPtr &lx_fusion_optimizer);

  ~OpCompilerMstuneBeforeUbMatch() override;

  /**
   * @ingroup fe
   * @brief prohibit copy and assign construct
   */
  OpCompilerMstuneBeforeUbMatch(const OpCompilerMstuneBeforeUbMatch &) = delete;

  OpCompilerMstuneBeforeUbMatch &operator=(const OpCompilerMstuneBeforeUbMatch &) = delete;

  Status RunCompileProcess(ge::ComputeGraph& graph) override;
};
}
#endif //FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_OP_COMPILER_OP_COMPILER_MSTUNE_BEFORE_UB_MATCH_H_

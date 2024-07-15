/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_ENGINE_FFTS_PLUS_FFTS_SUBGRAPH_CONVERTER_H_
#define AIR_CXX_RUNTIME_V2_ENGINE_FFTS_PLUS_FFTS_SUBGRAPH_CONVERTER_H_
#include "ffts_plus_common.h"
#include "exe_graph/lowering/value_holder.h"
#include "lowering/placement/placed_lowering_result.h"
#include "graph/node.h"
#include "graph/debug/ge_attr_define.h"
namespace gert {
enum class CommonUpdateIn {
  kInputCtxIds,
  kInputThreadDim,
  kInputWindowSize,
  kNumMax
};

enum class PreThreadOut {
  kThreadDim,  // uint32_t
  kWindowSize,  // uint32_t
  kNumMax
};
ge::Status AllocGraphAllMem(const ge::NodePtr &node, const ge::ComputeGraphPtr &sub_graph,
                            const LowerInput &lower_input, FFTSAllMemPara &all_mem_para);
}
#endif  // AIR_CXX_RUNTIME_V2_ENGINE_FFTS_PLUS_FFTS_SUBGRAPH_CONVERTER_H_

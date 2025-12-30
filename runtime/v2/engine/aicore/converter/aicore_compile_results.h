/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_NODE_CONVERTER_AICORE_COMPILE_RESULTS_H_
#define AIR_CXX_RUNTIME_V2_NODE_CONVERTER_AICORE_COMPILE_RESULTS_H_
#include "exe_graph/lowering/value_holder.h"
#include "exe_graph/lowering/lowering_global_data.h"
namespace gert {
bg::ValueHolderPtr SinkBinForAicore(const ge::NodePtr &node,
                                    const LoweringGlobalData::NodeCompileResult *compile_result);
bg::ValueHolderPtr SinkAtomicBin(const ge::NodePtr &node, const LoweringGlobalData::NodeCompileResult *compile_result);

bg::ValueHolderPtr SinkFFTSAtomicBin(const ge::NodePtr &node);

bg::ValueHolderPtr SinkBinForFFTSAicore(const ge::NodePtr &node, std::vector<bg::ValueHolderPtr> &tiling_ret);

bg::ValueHolderPtr SinkBinForMixAiCore(const ge::NodePtr &node, std::vector<bg::ValueHolderPtr> &tiling_ret);

bg::ValueHolderPtr SinkFFTSStaAutoNodeBin(const ge::NodePtr &node);

bg::ValueHolderPtr ConstructAicoreRegisterInfo(const ge::NodePtr &node, bool is_atomic_node);
}
#endif  // AIR_CXX_RUNTIME_V2_NODE_CONVERTER_AICORE_COMPILE_RESULTS_H_

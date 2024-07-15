/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_NODE_CONVERTER_AICORE_FFTS_NODE_CONVERTER_H_
#define AIR_CXX_RUNTIME_V2_NODE_CONVERTER_AICORE_FFTS_NODE_CONVERTER_H_
#include "graph/node.h"
#include "register/node_converter_registry.h"
#include "register/ffts_node_converter_registry.h"
#include "register/ffts_node_calculater_registry.h"
namespace gert {
enum class FFTSInput {
  kTaskInfo,
  kThreadDim,
  kWindowSize,
  kEnd
};

enum class NodeConstVal {
  CTX_TYPE = 0,
  CTX_ID,
  ATOMIC_CTX_ID,
  PREFETCH_CTX_ID,
  INVALID_CTX_ID,
  WRITEBACK_CTX_ID = 5,
  ORI_WINDOW_SIZE,
  PREFETCH_IDX,
  INVALID_IDX,
  WRITEBACK_IDX,
  kNUM
};

struct AtomicFFTSLowerArg {
  std::vector<bg::ValueHolderPtr> &tiling_ret;
  bg::DevMemValueHolderPtr &workspaces_addrs;
  std::vector<bg::ValueHolderPtr> &output_sizes;
  std::vector<bg::ValueHolderPtr> thread_ret;
  std::vector<bg::DevMemValueHolderPtr> &output_addrs;
  bg::ValueHolderPtr out_mem_type;
  std::vector<bg::ValueHolderPtr> &launch_arg;
  bg::ValueHolderPtr thread_para;
};

LowerResult LoweringFFTSAiCoreNode(const ge::NodePtr &node, const FFTSLowerInput &lower_input);
ge::graphStatus CalcAICoreArgsMem(const ge::NodePtr &node, LoweringGlobalData *global_data, size_t &total_size,
                                  std::unique_ptr<uint8_t[]> &pre_data_ptr);
bg::ValueHolderPtr LaunchFFTSAtomicClean(const ge::NodePtr &node, const FFTSLowerInput &lower_input,
                                         const AtomicFFTSLowerArg &lower_args);
LowerResult LoweringFFTSAiCoreStaNode(const ge::NodePtr &node, const FFTSLowerInput &lower_input);
}
#endif  // AIR_CXX_RUNTIME_V2_NODE_CONVERTER_AICORE_FFTS_NODE_CONVERTER_H_

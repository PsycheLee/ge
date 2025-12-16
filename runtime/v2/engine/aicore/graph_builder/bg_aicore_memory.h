/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_GRAPH_BUILDER_BG_AICORE_MEMORY_H_
#define AIR_CXX_RUNTIME_V2_GRAPH_BUILDER_BG_AICORE_MEMORY_H_
#include "graph_builder/bg_memory.h"
namespace gert {
namespace bg {
DevMemValueHolderPtr AllocShapeBufferMem(TensorPlacement placement, const ge::NodePtr &node,
                                         LoweringGlobalData &global_data);
ValueHolderPtr FreeShapeBufferMem(TensorPlacement placement, const DevMemValueHolderPtr &addr);
DevMemValueHolderPtr AllocAiCoreWorkspaceMem(const ge::NodePtr node, TensorPlacement placement,
                                             const ValueHolderPtr &workspaces_size, LoweringGlobalData &global_data);
}  // namespace bg
}  // namespace gert

#endif  // AIR_CXX_RUNTIME_V2_GRAPH_BUILDER_BG_AICORE_MEMORY_H_

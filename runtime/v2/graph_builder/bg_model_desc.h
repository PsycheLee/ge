/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_GRAPH_BUILDER_BG_MODEL_DESC_H_
#define AIR_CXX_RUNTIME_V2_GRAPH_BUILDER_BG_MODEL_DESC_H_
#include "exe_graph/lowering/value_holder.h"
#include "exe_graph/lowering/lowering_global_data.h"
#include "graph/op_desc.h"
namespace gert {
namespace bg {
ValueHolderPtr GetModelDesc(const LoweringGlobalData &global_data);

ValueHolderPtr GetSpaceRegistry(const LoweringGlobalData &global_data,
                                ge::OppImplVersion opp_impl_version = ge::OppImplVersion::kOpp);

ValueHolderPtr GetSpaceRegistries(const LoweringGlobalData &global_data);

ValueHolderPtr GetFileConstantWeightDir(const LoweringGlobalData &global_data);
}  // namespace bg
}  // namespace gert
#endif  // AIR_CXX_RUNTIME_V2_GRAPH_BUILDER_BG_MODEL_DESC_H_

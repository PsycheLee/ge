/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "rescope_utils.h"
#include "subgraph_union.h"

namespace ffts {
Status RescopeUtils::SplitStaicFFTSSubGraphs(const ge::ComputeGraphPtr &graph,
                                             std::vector<std::vector<ge::NodePtr>> &static_groups) {
  FFTS_CHECK(graph == nullptr, FFTS_LOGE("Static graph pointer is nullptr"), return FAILED);
  SubGraphUnion SubGraphUnion(graph);
  return SubGraphUnion.GetNodeGroups(static_groups);
}
}

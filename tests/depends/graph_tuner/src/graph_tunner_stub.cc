/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "external/ge/ge_api_error_codes.h"
#include "graph/compute_graph.h"
#ifdef __cplusplus
extern "C" {
#endif

namespace tune {
ge::Status FFTSOptimize(const ge::ComputeGraph &compute_graph) {
  return ge::SUCCESS;
}

ge::Status FFTSGraphPreThread(const ge::ComputeGraph &compute_graph) {
  return ge::SUCCESS;
}

ge::Status FFTSNodeThread(const ge::ComputeGraph &compute_graph, const ge::NodePtr &node) {
  return ge::SUCCESS;
}
} // namespace tune
#ifdef __cplusplus
}
#endif

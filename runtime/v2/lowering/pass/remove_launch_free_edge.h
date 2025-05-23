/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_REMOVE_LAUNCH_FREE_EDGE_H
#define CANN_GRAPH_ENGINE_REMOVE_LAUNCH_FREE_EDGE_H
#include "pass.h"
namespace gert {
namespace bg {
class RemoveLaunchFreeEdge : public Pass{
 public:
  ge::graphStatus Run(ge::ExecuteGraph *const graph, bool &changed) override;
};
}  // namespace bg
}  // namespace gert
#endif  // CANN_GRAPH_ENGINE_REMOVE_LAUNCH_FREE_EDGE_H

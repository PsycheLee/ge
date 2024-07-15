/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FFTS_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_RESCOPE_UTILS_H_
#define FFTS_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_RESCOPE_UTILS_H_

#include <map>
#include <memory>
#include <string>
#include <vector>
#include "inc/ffts_utils.h"
#include "inc/ffts_type.h"
#include "inc/ffts_error_codes.h"
#include "graph_tuner/graph_tuner_errorcode.h"
#include "graph/compute_graph.h"
#include "common/optimizer/graph_optimizer.h"
#include "common/sgt_slice_type.h"
#include "common/optimizer/graph_optimizer_types.h"
#include "common/util/error_manager/error_manager.h"
#include "common/ffts_plugin_manager.h"
#include "common/graph_comm.h"

namespace ffts {
class RescopeUtils {
 public:
  static Status SplitStaicFFTSSubGraphs(const ge::ComputeGraphPtr &graph,
                                        std::vector<std::vector<ge::NodePtr>> &static_groups);
};
}

#endif

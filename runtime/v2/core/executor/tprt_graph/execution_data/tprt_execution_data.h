/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef TPRT_EXECUTION_DATA_H
#define TPRT_EXECUTION_DATA_H
#include "core/executor/topological/execution_data/topological_execution_data.h"
#include "core/executor/tprt_graph/executor/schedule/tprt_graph_scheduler.h"

struct TprtExecutionData {
  TopologicalExecutionData topo_ed;
  gert::TprtGraphScheduler *scheduler;
};

#endif  // TPRT_EXECUTION_DATA_H

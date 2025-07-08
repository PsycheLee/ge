/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "pne/cpu/cpu_process_node_engine.h"

#include "pne/manager/process_node_engine_manager.h"
#include "common/util/error_manager/error_manager.h"
namespace ge {
const std::string &CPUProcessNodeEngine::GetEngineName(const NodePtr &node_ptr) const {
  (void) node_ptr;
  return PNE_ID_CPU;
}

REGISTER_PROCESS_NODE_ENGINE(PNE_ID_CPU, CPUProcessNodeEngine);
}  // namespace ge

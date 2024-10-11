/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_IDLE_STATE_H_
#define CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_IDLE_STATE_H_

#include <vector>
#include "ge/ge_api_types.h"
#include "common/llm_inner_types.h"
#include "v2/common.h"
#include "v2/fsm/base_state.h"
#include "v2/comm_entity.h"

namespace llm {
class IdleState : public BaseState {
 public:
  IdleState() noexcept = default;
  ~IdleState() override = default;
  virtual ge::Status Preprocess(CommEntity &entity) override;
  virtual ge::Status Process(CommEntity &entity) override;
  virtual ge::Status Postprocess(CommEntity &entity) override;

  IdleState(const IdleState &) = delete;
  IdleState(const IdleState &&) = delete;
  IdleState &operator=(const IdleState &) = delete;
  IdleState &operator=(const IdleState &&) = delete;
};
}  // namespace llm

#endif  // CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_IDLE_STATE_H_

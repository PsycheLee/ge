/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef TENSOR_MOVE_REMOVE_PASS_H
#define TENSOR_MOVE_REMOVE_PASS_H

#include "ge/fusion/pass/fusion_base_pass.h"

class TensorMoveRemovePass : public ge::fusion::FusionBasePass {
 public:
  ge::Status Run(ge::GraphPtr &graph, ge::CustomPassContext &pass_context) override;
};

#endif  // TENSOR_MOVE_REMOVE_PASS_H

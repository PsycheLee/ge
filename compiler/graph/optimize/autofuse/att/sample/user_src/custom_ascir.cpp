/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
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
#include "generator/ascir_register.h"
using namespace ascir;
namespace att {
// This is a optional file.
// If you want to define self-define op, you should define input/output of op
// for example:
REG_ASC_IR(VfCall1).Inputs({"x1", "x2", "x3", "x4"}).Outputs({"y1", "y2"}).UseFirstInputDataType().UseFirstInputView();
}  // namespace att
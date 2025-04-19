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
#include "ascendc_ir/ascir_register.h"
namespace ge {
namespace ascir {
// 这是一个可选文件
// 你如果希望自定义算子，需要在这个文件中定义算子的原型定义（包括算子的输入/输出/属性等）
// 比如新增一个VfCall节点:
REG_ASC_IR(VfCall1).Inputs({"x1", "x2", "x3", "x4"}).Outputs({"y1", "y2"}).UseFirstInputDataType().UseFirstInputView();
// 另外，增加自定义AscendC api类型后，需要同步增加perf里性能公式的注册
}  // namespace att
}
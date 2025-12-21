/**
* Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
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

#ifndef ASCIR_CODEGEN_V2_H
#define ASCIR_CODEGEN_V2_H

#include "ascir_registry.h"

namespace ge {
namespace ascir {
class AscIrCodegenV2 : public AscIrCodegen {
public:
  // 返回api call类的名称
  virtual std::string GetMicroApiCallName() const {
    return "";
  }

  // 返回api的名称
  virtual std::string GetMicroApiName() const {
    return "";
  }

  // 微指令api包含的微指令的条数, 如果支持vector function, 该接口返回值才有意义
  virtual uint32_t GetMicroInstNum() const {
    return 1U;
  }
};
}  // namespace ascir
}  // namespace ge
#endif  // ASCIR_CODEGEN_V2_H

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_INC_PASS_H_
#define GE_INC_PASS_H_

#include <memory>

#include "framework/common/fmk_error_codes.h"

namespace ge {
/// @ingroup domi_omg
/// @brief pass
template <typename T>
class Pass {
 public:
  virtual ~Pass() {}

  /// run pass
  virtual Status Run(std::shared_ptr<T>) = 0;
};
}  // namespace ge

#endif  // GE_INC_PASS_H_

/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "es_tensor_holder.h"
#include "es_c_graph_builder.h"
#include "es_c_tensor_holder.h"
#include "graph/gnode.h"
#include "graph/ge_error_codes.h"

#ifdef _MSC_VER
#define WEAK_SYMBOL __declspec(selectany)
#else
#define WEAK_SYMBOL __attribute__((weak))
#endif

namespace ge::es {
WEAK_SYMBOL EsTensorHolder Add(const EsTensorHolder &x1, const EsTensorHolder &x2) {
  (void)x1;
  (void)x2;
  GE_ASSERT(false, "Weak symbol implementation called, try to install `opp` package and link `generated esb`");
}

WEAK_SYMBOL EsTensorHolder Sub(const EsTensorHolder &x1, const EsTensorHolder &x2) {
  (void)x1;
  (void)x2;
  GE_ASSERT(false, "Weak symbol implementation called, try to install `opp` package and link `generated esb`");
}

WEAK_SYMBOL EsTensorHolder Mul(const EsTensorHolder &x1, const EsTensorHolder &x2) {
  (void)x1;
  (void)x2;
  GE_ASSERT(false, "Weak symbol implementation called, try to install `opp` package and link `generated esb`");
}

WEAK_SYMBOL EsTensorHolder Div(const EsTensorHolder &x1, const EsTensorHolder &x2) {
  (void)x1;
  (void)x2;
  GE_ASSERT(false, "Weak symbol implementation called, try to install `opp` package and link `generated esb`");
}
GNode *EsTensorHolder::GetProducer() {
  GE_ASSERT_NOTNULL(tensor_holder_);
  return &(tensor_holder_->GetProducer());
}
EsTensorHolder EsTensorHolder::operator+(const EsTensorHolder &other) const {
  return Add(tensor_holder_, other.tensor_holder_);
}
EsTensorHolder EsTensorHolder::operator-(const EsTensorHolder &other) const {
  return Sub(tensor_holder_, other.tensor_holder_);
}
EsTensorHolder EsTensorHolder::operator*(const EsTensorHolder &other) const {
  return Mul(tensor_holder_, other.tensor_holder_);
}
EsTensorHolder EsTensorHolder::operator/(const EsTensorHolder &other) const {
  return Div(tensor_holder_, other.tensor_holder_);
}
}  // namespace ge::es
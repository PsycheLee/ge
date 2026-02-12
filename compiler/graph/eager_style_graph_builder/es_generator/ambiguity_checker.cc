/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ambiguity_checker.h"

namespace ge {
namespace es {
namespace history {
std::pair<int, int> AmbiguityChecker::CallRange(const Signature &sig) {
  int required = 0;
  for (const auto &param : sig.params) {
    if (!param.has_default) {
      ++required;
    }
  }
  return {required, static_cast<int>(sig.params.size())};
}

bool AmbiguityChecker::HasCallRangeOverlap(const Signature &a, const Signature &b) {
  const auto range_a = CallRange(a);
  const auto range_b = CallRange(b);
  return !(range_a.second < range_b.first || range_b.second < range_a.first);
}

bool AmbiguityChecker::HasPotentialAmbiguityByTypicalArgs(const Signature &a, const Signature &b) {
  if (!HasCallRangeOverlap(a, b)) {
    return false;
  }
  const size_t min_size = std::min(a.params.size(), b.params.size());
  if (min_size == 0U) {
    return true;
  }
  for (size_t i = 0U; i < min_size; ++i) {
    const auto tokens_a = TypicalTokens(a.params[i].kind);
    const auto tokens_b = TypicalTokens(b.params[i].kind);
    bool has_intersection = false;
    for (const auto &token : tokens_a) {
      if (tokens_b.count(token) > 0U) {
        has_intersection = true;
        break;
      }
    }
    if (!has_intersection) {
      return false;
    }
  }
  return true;
}

std::set<std::string> AmbiguityChecker::TypicalTokens(ParamCxxKind kind) {
  switch (kind) {
    case ParamCxxKind::kEsTensorLikeRef:
    case ParamCxxKind::kTensorHolderRef:
      return {"tensor"};
    case ParamCxxKind::kTensorHoldersVecRef:
      return {"tensor_vec"};
    case ParamCxxKind::kInt64:
      return {"int", "number"};
    case ParamCxxKind::kFloat:
      return {"float", "number"};
    case ParamCxxKind::kBool:
      return {"bool"};
    case ParamCxxKind::kCString:
      return {"string"};
    case ParamCxxKind::kNullptrT:
      return {"nullptr"};
    default:
      return {};
  }
}
}  // namespace history
}  // namespace es
}  // namespace ge

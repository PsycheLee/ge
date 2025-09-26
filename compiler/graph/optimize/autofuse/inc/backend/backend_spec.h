/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AUTOFUSE_BACKEND_SPEC_H
#define AUTOFUSE_BACKEND_SPEC_H
#include <cstdint>
#include <memory>

namespace optimize {

struct GatherSpec {
  bool enable_non_tail_gather;
};

struct BackendSpec {
  static std::unique_ptr<BackendSpec> GetInstance();
  uint32_t concat_max_input_num;
  int32_t concat_alg; // 0: by transpose
  GatherSpec gather_spec;
  uint32_t max_load_num;
};
}  // namespace optimize

#endif  // AUTOFUSE_BACKEND_SPEC_H
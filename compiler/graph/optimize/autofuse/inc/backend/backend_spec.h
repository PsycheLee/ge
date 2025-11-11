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
  bool enable_reduce_gather_fusion;
  bool enable_gather_concat_fusion;
};

struct PgoSpec {
  bool need_ffts;
};

enum class TransposeMode : uint32_t {
  TRANSPOSE_MODE_NORMAL = 0,
  TRANSPOSE_MODE_UNNORMAL = 1,
};

enum class SocVersion {
  V1,
  V2
};

struct BackendSpec {
  static std::unique_ptr<BackendSpec> GetInstance();
  uint32_t concat_max_input_num;
  int32_t concat_alg; // 0: by transpose
  GatherSpec gather_spec;
  bool lowering_split;
  SocVersion current_soc_version;
  uint32_t max_load_num;
  uint32_t transpose_mode; // 0: normal模式（A2/3不走NDDMA模板）; 1: 非normal模式 A5
  uint32_t set_local_memory_size = 8 * 1024;
  uint32_t max_group_num_per_compile_unit = 5;
  PgoSpec pgo_spec;
};
}  // namespace optimize

#endif  // AUTOFUSE_BACKEND_SPEC_H
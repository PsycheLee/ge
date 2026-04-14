/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_ATT_GENERATOR_STABLE_STABLE_CODEGEN_CONTEXT_H_
#define COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_ATT_GENERATOR_STABLE_STABLE_CODEGEN_CONTEXT_H_

#include <string>

namespace ge {
namespace autofuse {
namespace att {

struct StableCodegenContext {
  std::string cache_dir;
  std::string common_src_dir;
  std::string stable_version;
  std::string compiler_id;
  std::string abi_tag;
  std::string compile_flags_digest;
};

}  // namespace att
}  // namespace autofuse
}  // namespace ge

#endif  // COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_ATT_GENERATOR_STABLE_STABLE_CODEGEN_CONTEXT_H_

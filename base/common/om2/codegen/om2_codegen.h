/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_OM2_CODEGEN_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_OM2_CODEGEN_H_

#include <array>
#include <string>
#include <vector>
#include <unordered_map>
#include "ge_common/ge_api_types.h"
#include "graph/compute_graph.h"
#include "exe_graph/runtime/tensor.h"
#include "common/model/ge_model.h"
#include "common/om2/codegen/task_code_generator/task_code_generator.h"
#include "common/om2/codegen/code_generator_factory.h"
#include "common/om2/codegen/ast/ast_nodes.h"
#include "common/om2/codegen/ast/ast_context.h"
#include "framework/common/ge_inner_error_codes.h"
#include "common/om2/codegen/om2_code_printer.h"

namespace ge {
// Runtime parameters extracted from model
struct Om2RuntimeParam {
  uint32_t stream_num = 0U;
  uint32_t notify_num = 0U;
  uint32_t event_num = 0U;
  uint32_t label_num = 0U;
  uint32_t kernel_bin_num = 0U;
};

// Context for om2 code generation
struct Om2CodegenContext {
  ge::GeModelPtr ge_model;
  Om2RuntimeParam runtime_param;
  std::string runtime_ws_dir;
  std::vector<TaskCodeGeneratorPtr> task_code_generator_list;
  std::unordered_map<std::string, uint32_t> func_handle_indices;
  AstContext ast_ctx;
};

using Program = std::array<std::vector<AstNode *>, static_cast<size_t>(GeneratedFileIndex::kEnd)>;

class Om2Codegen {
 public:
  ~Om2Codegen();
  Status Om2CodegenAndCompile(const GeModelPtr &ge_model, std::vector<std::string> &output_file_paths);

 private:
  std::string ws_dir_;
  bool is_code_compiled_;
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_OM2_CODEGEN_H_
/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_TASK_CODE_GENERATOR_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_TASK_CODE_GENERATOR_H_

#include <vector>
#include "common/om2/codegen/ast/ast_nodes.h"
#include "common/om2/codegen/ast/ast_context.h"
#include "graph/op_desc.h"
#include "proto/task.pb.h"

namespace ge {
constexpr int64_t kInvalidOpIndex = -1;

// Runtime parameters extracted from model
struct Om2RuntimeParam {
  uint64_t mem_size = 0U;
  uint64_t weight_size = 0U;
  uint32_t stream_num = 0U;
  uint32_t notify_num = 0U;
  uint32_t event_num = 0U;
  uint32_t label_num = 0U;
  uint32_t kernel_bin_num = 0U;
};

struct TaskDistributionContext {
  AstContext &ast_ctx;
  std::vector<AstNode *> &nodes;
  const OpDescPtr op_desc;
  const domi::TaskDef &task_def;
  int64_t op_index;
  std::unordered_map<std::string, uint32_t> &func_handle_indices;
};

struct TaskDistributionImplContext {
  AstContext &ast_ctx;
  std::vector<AstNode *> &nodes;
};

struct ArgsInfo {
  vector<uint64_t> args_sizes;
  vector<uint64_t> args_offset;
  vector<uint64_t> io_addr_offset;
  uint64_t host_args_len = 0U;
};

struct TaskArgsContext {
  AstContext &ast_ctx;
  std::vector<AstNode *> &nodes;
  const OpDescPtr op_desc;
  const domi::TaskDef &task_def;
  uint64_t aicpu_task_index;
  ArgsInfo &args_info;
  std::unordered_map<int64_t, std::string> &data_offset_to_varname;
  std::unordered_map<int64_t, std::string> &weight_offset_to_varname;
  int64_t op_index;
  Om2RuntimeParam runtime_param;
};

class TaskCodeGenerator {
public:
  TaskCodeGenerator() = default;

  virtual Status GenTaskDistributionCode(TaskDistributionContext &context) = 0;

  virtual Status GenDistributionImplCode(TaskDistributionImplContext &context) = 0;

  virtual Status GenArgsCode(TaskArgsContext &context) {
    (void)context;
    return SUCCESS;
  }

  virtual int64_t ParseOpIndex(const domi::TaskDef &task_def) {
    (void)task_def;
    return -1L;
  }
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_TASK_CODE_GENERATOR_H_
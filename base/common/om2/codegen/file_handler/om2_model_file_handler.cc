/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/om2/codegen/file_handler/om2_model_file_handler.h"

namespace ge {
Om2ModelFileHandler::Om2ModelFileHandler(AstBuildContext &ast, const Om2Document &om2_doc,
                                         const std::vector<TaskCodeHandlerPtr> &task_code_handlers)
    : FileHandler(ast, om2_doc, task_code_handlers),
      host_weight_mem_ptr_(ast_.Var("void *", "host_weight_mem_ptr_")),
      model_handle_(ast_.Var("aclmdlRI", "model_handle_")),
      bin_handles_(ast_.Var("std::vector<aclrtBinHandle>", "bin_handles_")),
      func_handles_(ast_.Var("std::vector<aclrtFuncHandle>", "func_handles_")),
      stream_list_(ast_.Var("std::vector<aclrtStream>", "stream_list_")),
      notify_list_(ast_.Var("std::vector<aclrtNotify>", "notify_list_")),
      event_list_(ast_.Var("std::vector<aclrtEvent>", "event_list_")),
      label_list_(ast_.Var("std::vector<aclrtLabel>", "label_list_")),
      aclrt_label_list_(ast_.Var("aclrtLabelList", "aclrt_label_list_")),
      total_dev_mem_ptr_(ast_.Var("void *", "total_dev_mem_ptr_")),
      total_weight_mem_ptr_(ast_.Var("void *", "total_weight_mem_ptr_")),
      is_stream_list_bind_(ast_.Var("bool", "is_stream_list_bind_")),
      bin_info_map_(ast_.Var("std::unordered_map<std::string, BinDataInfo>", "bin_info_map_")),
      args_table_(ast_.Var("Om2ArgsTable", "args_table_")),
      session_id_(ast_.Var("uint64_t *", "session_id_")),
      kernel_id_(ast_.Var("uint64_t", "kernel_id_")),
      dev_ext_info_mem_ptrs_(ast_.Var("std::vector<void *>", "dev_ext_info_mem_ptrs_")) {}
}  // namespace ge

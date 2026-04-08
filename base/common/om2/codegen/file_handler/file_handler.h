/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_FILE_HANDLER_FILE_HANDLER_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_FILE_HANDLER_FILE_HANDLER_H_

#include <string>
#include <vector>
#include "common/om2/codegen/ast/ast_build_context.h"
#include "common/om2/codegen/code_handler_factory.h"
#include "common/om2/codegen/om2_codegen.h"
#include "common/om2/codegen/om2_codegen_types.h"

namespace ge {
class FileHandler {
 public:
  FileHandler(AstBuildContext &ast, const Om2Document &om2_doc,
              const std::vector<TaskCodeHandlerPtr> &task_code_handlers)
      : ast_(ast), om2_doc_(om2_doc), task_code_handlers_(task_code_handlers) {}
  virtual ~FileHandler() = default;

 protected:
  ExprRef ChkStatus(Arg expr) { return ast_.Call("OM2_CHK_STATUS", {expr}); }
  ExprRef ChkNotNull(Arg expr) { return ast_.Call("OM2_CHK_NOTNULL", {expr}); }
  ExprRef ChkTrue(Arg expr) { return ast_.Call("OM2_CHK_TRUE", {expr}); }
  ExprRef GetAddr(Arg mem_ptr, Arg offset) { return ast_.Call("GET_ADDR", {mem_ptr, offset}); }
  ExprRef MakeGuard(const std::string &guard_name, Arg callback) { return ast_.Call("OM2_MAKE_GUARD", {guard_name, callback}); }

  ExprRef AclrtBinaryLoadFromData(Arg bin_data, Arg bin_size, Arg load_options, Arg bin_handle) {
    return ast_.Call("aclrtBinaryLoadFromData", {bin_data, bin_size, load_options, bin_handle});
  }
  ExprRef AclrtBinaryLoadFromFile(Arg file_path, Arg load_options, Arg bin_handle) {
    return ast_.Call("aclrtBinaryLoadFromFile", {file_path, load_options, bin_handle});
  }
  ExprRef AclrtBinaryGetFunction(Arg bin_handle, Arg kernel_name, Arg func_handle) {
    return ast_.Call("aclrtBinaryGetFunction", {bin_handle, kernel_name, func_handle});
  }
  ExprRef AclrtRegisterCpuFunc(Arg bin_handle, Arg func_name, Arg kernel_name, Arg func_handle) {
    return ast_.Call("aclrtRegisterCpuFunc", {bin_handle, func_name, kernel_name, func_handle});
  }
  ExprRef AclmdlRIBuildBegin(Arg model_handle, Arg priority) { return ast_.Call("aclmdlRIBuildBegin", {model_handle, priority}); }
  ExprRef AclmdlRIBuildEnd(Arg model_handle, Arg stream) { return ast_.Call("aclmdlRIBuildEnd", {model_handle, stream}); }
  ExprRef AclmdlRIDestroy(Arg model_handle) { return ast_.Call("aclmdlRIDestroy", {model_handle}); }
  ExprRef AclmdlRIBindStream(Arg model_handle, Arg stream, Arg stream_flag) {
    return ast_.Call("aclmdlRIBindStream", {model_handle, stream, stream_flag});
  }
  ExprRef AclmdlRIUnbindStream(Arg model_handle, Arg stream) {
    return ast_.Call("aclmdlRIUnbindStream", {model_handle, stream});
  }
  ExprRef AclmdlRIExecute(Arg model_handle, Arg timeout) { return ast_.Call("aclmdlRIExecute", {model_handle, timeout}); }
  ExprRef AclmdlRIExecuteAsync(Arg model_handle, Arg stream) {
    return ast_.Call("aclmdlRIExecuteAsync", {model_handle, stream});
  }
  ExprRef AclrtMallocAlign32(Arg dev_ptr, Arg size, Arg policy) {
    return ast_.Call("aclrtMallocAlign32", {dev_ptr, size, policy});
  }
  ExprRef AclrtMalloc(Arg dev_ptr, Arg size, Arg policy) { return ast_.Call("aclrtMalloc", {dev_ptr, size, policy}); }
  ExprRef AclrtMemcpy(Arg dst, Arg dest_max, Arg src, Arg count, Arg kind) {
    return ast_.Call("aclrtMemcpy", {dst, dest_max, src, count, kind});
  }
  ExprRef AclrtCreateStreamWithConfig(Arg stream, Arg priority, Arg stream_flag) {
    return ast_.Call("aclrtCreateStreamWithConfig", {stream, priority, stream_flag});
  }
  ExprRef AclrtCreateNotify(Arg notify, Arg notify_flag) { return ast_.Call("aclrtCreateNotify", {notify, notify_flag}); }
  ExprRef AclrtCreateEventWithFlag(Arg event, Arg event_flag) {
    return ast_.Call("aclrtCreateEventWithFlag", {event, event_flag});
  }
  ExprRef AclrtCreateLabel(Arg label) { return ast_.Call("aclrtCreateLabel", {label}); }
  ExprRef AclrtCreateLabelList(Arg label_list, Arg label_num, Arg rt_label_list) {
    return ast_.Call("aclrtCreateLabelList", {label_list, label_num, rt_label_list});
  }
  ExprRef AclrtDestroyLabel(Arg label) { return ast_.Call("aclrtDestroyLabel", {label}); }
  ExprRef AclrtDestroyLabelList(Arg rt_label_list) { return ast_.Call("aclrtDestroyLabelList", {rt_label_list}); }
  ExprRef AclrtDestroyEvent(Arg event) { return ast_.Call("aclrtDestroyEvent", {event}); }
  ExprRef AclrtDestroyNotify(Arg notify) { return ast_.Call("aclrtDestroyNotify", {notify}); }
  ExprRef AclrtDestroyStream(Arg stream) { return ast_.Call("aclrtDestroyStream", {stream}); }
  ExprRef AclrtBinaryUnLoad(Arg bin_handle) { return ast_.Call("aclrtBinaryUnLoad", {bin_handle}); }
  ExprRef AclrtFree(Arg dev_ptr) { return ast_.Call("aclrtFree", {dev_ptr}); }
  ExprRef AclrtLaunchKernelV2(Arg func_handle, Arg block_dim, Arg args, Arg args_size, Arg config, Arg stream) {
    return ast_.Call("aclrtLaunchKernelV2", {func_handle, block_dim, args, args_size, config, stream});
  }
  ExprRef MemcpyS(Arg dst, Arg dst_max, Arg src, Arg count) { return ast_.Call("memcpy_s", {dst, dst_max, src, count}); }

  AstBuildContext &ast_;
  const Om2Document &om2_doc_;
  const std::vector<TaskCodeHandlerPtr> &task_code_handlers_;
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_FILE_HANDLER_FILE_HANDLER_H_

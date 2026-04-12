/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/om2/codegen/handler/file_code_handler/load_and_run_file_code_handler.h"

#include <unordered_set>

#include "common/om2/codegen/handler/task_code_handler/task_code_handler.h"

namespace ge {
namespace {
constexpr uint32_t kAicpuArgsExtInfoAddrOffset = 12U;
constexpr uint32_t kAicpuArgsioAddrOffset = 20U;
}

LoadAndRunFileCodeHandler::LoadAndRunFileCodeHandler(AstBuildContext &ast) : Om2ModelClassCodeHandler(ast) {}

std::vector<DeclNode *> LoadAndRunFileCodeHandler::BuildAnonymousNamespaceItems(
    const Om2Document &om2_doc, const std::vector<TaskCodeHandlerPtr> &task_code_handlers) {
  std::vector<DeclNode *> items = {
      ast_.Field("constexpr const size_t", "max_launch_cfg_num = 8UL"),
      ast_.Field("constexpr int64_t", "kDImEndFlag = std::numeric_limits<int64_t>::min()"),
      BuildLaunchKernelCfgHolder(),
      BuildLaunchKernelConfig(),
      BuildAssembleLaunchConfig(),
      BuildKernelTaskDistribute(),
  };
  if (om2_doc.aicpu_task_count > 0U) {
    items.push_back(ast_.Field("constexpr uint32_t", "kAicpuArgsExtInfoAddrOffset", ast_.UInt(kAicpuArgsExtInfoAddrOffset)));
    items.push_back(ast_.Field("constexpr uint32_t", "kAicpuArgsio_addr_offset", ast_.UInt(kAicpuArgsioAddrOffset)));
    items.push_back(BuildUpdateExtInfoSession());
    items.push_back(BuildAssembleAicpuExtInfo());
    items.push_back(BuildAssembleAicpuArgs());
    items.push_back(BuildAicpuKernelTaskDistribute());
  }
  (void)AppendTaskHelperDecls(items, task_code_handlers);
  return items;
}

StructDecl *LoadAndRunFileCodeHandler::BuildLaunchKernelCfgHolder() {
  return ast_.Struct("LaunchKernelCfgHolder", {
      ast_.Field("aclrtLaunchKernelCfg", "cfg{}"),
      ast_.Field("aclrtLaunchKernelAttr", "attrs[max_launch_cfg_num]"),
  });
}

StructDecl *LoadAndRunFileCodeHandler::BuildLaunchKernelConfig() {
  return ast_.Struct("LaunchKernelConfig", {
      ast_.Field("uint8_t", "schedule_mode{0U}"),
      ast_.Field("aclrtEngineType", "engine_type{ACL_RT_ENGINE_TYPE_AIC}"),
      ast_.Field("uint32_t", "block_dim_offset{0U}"),
      ast_.Field("bool", "is_block_task_prefetch{false}"),
      ast_.Field("bool", "is_data_dump{false}"),
      ast_.Field("uint16_t", "time_out{0U}"),
      ast_.Field("uint32_t", "local_memory_size{0U}"),
  });
}

FunctionDef *LoadAndRunFileCodeHandler::BuildAssembleLaunchConfig() {
  auto holder = ast_.Var("LaunchKernelCfgHolder &", "holder");
  auto launch_config = ast_.Var("const LaunchKernelConfig &", "launch_config");
  auto actual_cfg_num = ast_.Var("size_t", "actual_cfg_num");
  auto attrs = holder.Attr("attrs").Get();
  std::vector<BodyItem> body = {
      ast_.VarDecl(actual_cfg_num, "0UL"),
      ast_.Assign(attrs[actual_cfg_num].Attr("id"), "ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE"),
      ast_.Assign(attrs[actual_cfg_num].Attr("value").Attr("schemMode"), launch_config.Attr("schedule_mode")),
      ast_.PostInc(actual_cfg_num),
      ast_.Assign(attrs[actual_cfg_num].Attr("id"), "ACL_RT_LAUNCH_KERNEL_ATTR_ENGINE_TYPE"),
      ast_.Assign(attrs[actual_cfg_num].Attr("value").Attr("engineType"), launch_config.Attr("engine_type")),
      ast_.PostInc(actual_cfg_num),
      ast_.Assign(attrs[actual_cfg_num].Attr("id"), "ACL_RT_LAUNCH_KERNEL_ATTR_BLOCKDIM_OFFSET"),
      ast_.Assign(attrs[actual_cfg_num].Attr("value").Attr("blockDimOffset"), launch_config.Attr("block_dim_offset")),
      ast_.PostInc(actual_cfg_num),
      ast_.Assign(attrs[actual_cfg_num].Attr("id"), "ACL_RT_LAUNCH_KERNEL_ATTR_BLOCK_TASK_PREFETCH"),
      ast_.Assign(attrs[actual_cfg_num].Attr("value").Attr("isBlockTaskPrefetch"),
                  ast_.StaticCast("uint8_t", launch_config.Attr("is_block_task_prefetch"))),
      ast_.PostInc(actual_cfg_num),
      ast_.Assign(attrs[actual_cfg_num].Attr("id"), "ACL_RT_LAUNCH_KERNEL_ATTR_DATA_DUMP"),
      ast_.Assign(attrs[actual_cfg_num].Attr("value").Attr("isDataDump"),
                  ast_.StaticCast("uint8_t", launch_config.Attr("is_data_dump"))),
      ast_.PostInc(actual_cfg_num),
      ast_.Assign(attrs[actual_cfg_num].Attr("id"), "ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT"),
      ast_.Assign(attrs[actual_cfg_num].Attr("value").Attr("timeout"), launch_config.Attr("time_out")),
      ast_.PostInc(actual_cfg_num),
      ast_.Assign(holder.Attr("cfg").Attr("attrs"), attrs[0].Addr()),
      ast_.Assign(holder.Attr("cfg").Attr("numAttrs"), actual_cfg_num),
  };
  return ast_.DefineFunction("AssembleLaunchConfig", {holder, launch_config}, "void", ast_.Body(body));
}

FunctionDef *LoadAndRunFileCodeHandler::BuildKernelTaskDistribute() {
  auto io_addrs = ast_.Var("const std::vector<uint64_t> &", "io_addrs");
  auto args_info = ast_.Var("ArgsInfo *", "args_info");
  auto func_handle = ast_.Var("aclrtFuncHandle", "func_handle");
  auto block_dim = ast_.Var("uint32_t", "block_dim");
  auto stream = ast_.Var("aclrtStream", "stream");
  auto config = ast_.Var("aclrtLaunchKernelCfg *", "config");
  return ast_.DefineFunction("KernelTaskDistribute", {io_addrs, args_info, func_handle, block_dim, stream, config},
                             "aclError", {
                                 ChkNotNull(args_info),
                                 ChkStatus(MemcpyS(args_info.Arrow("host_addr"), args_info.Arrow("size"),
                                                   io_addrs.Attr("data")(),
                                                   io_addrs.Attr("size")() * ast_.Sizeof("uint64_t"))),
                                 ChkStatus(AclrtLaunchKernelV2(func_handle, block_dim, args_info.Arrow("dev_addr"),
                                                              args_info.Arrow("size"), config, stream)),
                                 ast_.Return("ACL_SUCCESS"),
                             });
}

FunctionDef *LoadAndRunFileCodeHandler::BuildUpdateExtInfoSession() {
  auto ext_info = ast_.Var("uint8_t *", "extInfo");
  auto session_info_offset = ast_.Var("size_t", "session_info_offset");
  auto session_id = ast_.Var("uint64_t *", "session_id");
  auto kernel_id = ast_.Var("uint64_t *", "kernel_id");
  auto session_info = ast_.Var("AicpuSessionInfo *", "session_info");
  return ast_.DefineFunction("UpdateExtInfoSession", {ext_info, session_info_offset, session_id, kernel_id}, "aclError", {
      ast_.VarDecl(session_info, ast_.ReinterpretCast("AicpuSessionInfo *", ext_info[session_info_offset].Addr())),
      ast_.Assign(session_info.Arrow("sessionId"), ast_.Deref(session_id)),
      ast_.Assign(session_info.Arrow("kernelId"), ast_.Deref(kernel_id)),
      ast_.Assign(session_info.Arrow("sessFlag"), true),
      ast_.PostInc(ast_.Deref(kernel_id)),
      ast_.Return("ACL_SUCCESS"),
  });
}

FunctionDef *LoadAndRunFileCodeHandler::BuildAssembleAicpuExtInfo() {
  auto ext_info = ast_.Var("uint8_t *", "ext_info");
  auto ext_info_len = ast_.Var("size_t", "ext_info_len");
  auto session_info_offset = ast_.Var("int32_t", "session_info_offset");
  auto session_id = ast_.Var("uint64_t *", "session_id");
  auto kernel_id = ast_.Var("uint64_t *", "kernel_id");
  auto dev_ext_info_mem_ptrs = ast_.Var("std::vector<void *> &", "dev_ext_info_mem_ptrs");
  auto index = ast_.Var("size_t", "index");
  auto tmp_ext_info = ast_.Var("std::unique_ptr<uint8_t[]>", "tmp_ext_info");
  auto dev_ptr = ast_.Var("void *", "dev_ptr");
  return ast_.DefineFunction("AssembleAicpuExtInfo",
                             {ext_info, ext_info_len, session_info_offset, session_id, kernel_id,
                              dev_ext_info_mem_ptrs, index},
                             "aclError", {
                                 ast_.VarDecl(tmp_ext_info, ast_.Call("std::make_unique<uint8_t[]>", {ext_info_len})),
                                 MemcpyS(tmp_ext_info.Attr("get")(), ext_info_len, ext_info, ext_info_len),
                                 ast_.If(session_info_offset != -1, {
                                     ChkStatus(ast_.Call("UpdateExtInfoSession",
                                                         {tmp_ext_info.Attr("get")(), session_info_offset, session_id, kernel_id})),
                                 }),
                                 ast_.VarDecl(dev_ptr, nullptr),
                                 ChkStatus(AclrtMallocAlign32(dev_ptr.Addr(), ext_info_len, "ACL_MEM_MALLOC_HUGE_FIRST")),
                                 ChkStatus(AclrtMemcpy(dev_ptr, ext_info_len, tmp_ext_info.Attr("get")(),
                                                       ext_info_len, "ACL_MEMCPY_HOST_TO_DEVICE")),
                                 ast_.Assign(dev_ext_info_mem_ptrs[index], dev_ptr),
                                 ast_.Return("ACL_SUCCESS"),
                             });
}

FunctionDef *LoadAndRunFileCodeHandler::BuildAssembleAicpuArgs() {
  auto args = ast_.Var("uint8_t *", "args");
  auto args_len = ast_.Var("size_t", "args_len");
  auto ext_info_addr = ast_.Var("void *", "ext_info_addr");
  auto ext_info_len = ast_.Var("size_t", "ext_info_len");
  auto io_addr = ast_.Var("std::vector<uint64_t> &", "io_addr");
  auto target_args_ptr = ast_.Var("void *", "target_args_ptr");
  auto tmp_args = ast_.Var("std::unique_ptr<uint8_t[]>", "tmp_args");
  auto aicpu_param_head = ast_.Var("const auto", "aicpu_param_head");
  auto ext_info_addr_value = ast_.Var("uint64_t", "ext_info_addr_value");
  auto addrs_size = ast_.Var("size_t", "addrs_size");
  return ast_.DefineFunction("AssembleAicpuArgs", {args, args_len, ext_info_addr, ext_info_len, io_addr, target_args_ptr},
                             "aclError", {
                                 ast_.VarDecl(tmp_args, ast_.Call("std::make_unique<uint8_t[]>", {args_len})),
                                 MemcpyS(tmp_args.Attr("get")(), args_len, args, args_len),
                                 ast_.VarDecl(aicpu_param_head,
                                              ast_.ReinterpretCast("AicpuParamHead *", tmp_args.Attr("get")())),
                                 ast_.Assign(aicpu_param_head.Arrow("extInfoLength"),
                                             ast_.StaticCast("uint32_t", ext_info_len)),
                                 ast_.VarDecl(ext_info_addr_value, ast_.ReinterpretCast("uint64_t", ext_info_addr)),
                                 MemcpyS(tmp_args.Attr("get")() + "kAicpuArgsExtInfoAddrOffset", ast_.Sizeof("uint64_t"),
                                         ext_info_addr_value.Addr(), ast_.Sizeof("uint64_t")),
                                 ast_.VarDecl(addrs_size, ast_.Sizeof("uint64_t") * io_addr.Attr("size")()),
                                 MemcpyS(tmp_args.Attr("get")() + "kAicpuArgsio_addr_offset", addrs_size,
                                         io_addr.Attr("data")(), addrs_size),
                                 MemcpyS(target_args_ptr, args_len, tmp_args.Attr("get")(), args_len),
                                 ast_.Return("ACL_SUCCESS"),
                             });
}

FunctionDef *LoadAndRunFileCodeHandler::BuildAicpuKernelTaskDistribute() {
  auto args = ast_.Var("const std::vector<uint8_t> &", "args");
  auto args_info = ast_.Var("ArgsInfo *", "args_info");
  auto func_handle = ast_.Var("aclrtFuncHandle", "func_handle");
  auto block_dim = ast_.Var("uint32_t", "block_dim");
  auto stream = ast_.Var("aclrtStream", "stream");
  auto config = ast_.Var("aclrtLaunchKernelCfg *", "config");
  return ast_.DefineFunction("AicpuKernelTaskDistribute", {args, args_info, func_handle, block_dim, stream, config},
                             "aclError", {
                                 ChkNotNull(args_info),
                                 ChkStatus(MemcpyS(args_info.Arrow("host_addr"), args_info.Arrow("size"),
                                                   args.Attr("data")(), args.Attr("size")())),
                                 ChkStatus(AclrtLaunchKernelV2(func_handle, block_dim, args_info.Arrow("dev_addr"),
                                                              args_info.Arrow("size"), config, stream)),
                                 ast_.Return("ACL_SUCCESS"),
                             });
}

Status LoadAndRunFileCodeHandler::AppendTaskHelperDecls(std::vector<DeclNode *> &items,
                                                        const std::vector<TaskCodeHandlerPtr> &task_code_handlers) {
  std::unordered_set<ModelTaskType> model_task_types;
  for (const auto &task_code_handler : task_code_handlers) {
    GE_ASSERT_NOTNULL(task_code_handler);
    if (!model_task_types.insert(task_code_handler->GetTaskType()).second) {
      continue;
    }
    GE_ASSERT_SUCCESS(task_code_handler->RenderDistHelper(items));
  }
  return SUCCESS;
}

MethodDef *LoadAndRunFileCodeHandler::BuildLoadMethod(const Om2Document &om2_doc,
                                                      const std::vector<TaskCodeHandlerPtr> &task_code_handlers) {
  std::vector<BodyItem> body;
  (void)BuildLoadBody(body, om2_doc, task_code_handlers);
  return ast_.DefineMethod("Om2Model", "Load", {}, "aclError", body);
}

Status LoadAndRunFileCodeHandler::BuildLoadBody(std::vector<BodyItem> &body, const Om2Document &om2_doc,
                                                const std::vector<TaskCodeHandlerPtr> &task_code_handlers) {
  body.push_back(dev_ext_info_mem_ptrs_.Attr("resize")(static_cast<int>(om2_doc.aicpu_task_count)));
  for (const auto &entry : om2_doc.const_inputs) {
    body.push_back(ast_.VarDecl("auto", entry.var_name, constants_[static_cast<int>(entry.const_index)]));
  }
  for (const auto &task_code_handler : task_code_handlers) {
    GE_ASSERT_NOTNULL(task_code_handler);
    GE_ASSERT_SUCCESS(task_code_handler->RenderDistribution(body));
  }
  body.push_back(ChkStatus(AclmdlRIBuildEnd(model_handle_, nullptr)));
  body.push_back(ast_.Return("ACL_SUCCESS"));
  return SUCCESS;
}

MethodDef *LoadAndRunFileCodeHandler::BuildRunAsyncMethod(const Om2Document &om2_doc) {
  std::vector<BodyItem> body;
  (void)BuildRunAsyncBody(body, om2_doc);
  auto exe_stream = ast_.Var("aclrtStream &", "exe_stream");
  auto input_count = ast_.Var("size_t", "input_count");
  auto input_data = ast_.Var("void **", "input_data");
  auto output_count = ast_.Var("size_t", "output_count");
  auto output_data = ast_.Var("void **", "output_data");
  return ast_.DefineMethod("Om2Model", "RunAsync", {exe_stream, input_count, input_data, output_count, output_data},
                           "aclError", body);
}

Status LoadAndRunFileCodeHandler::BuildRunAsyncBody(std::vector<BodyItem> &body, const Om2Document &om2_doc) {
  auto input_count = ast_.Var("size_t", "input_count");
  auto input_data = ast_.Var("void **", "input_data");
  auto output_count = ast_.Var("size_t", "output_count");
  auto output_data = ast_.Var("void **", "output_data");
  auto exe_stream = ast_.Var("aclrtStream &", "exe_stream");
  body.push_back(ast_.If((input_count != "om2::INPUT_NUM") || (output_count != "om2::OUTPUT_NUM"), {
      ast_.Return("ACL_ERROR_FAILURE"),
  }));
  uint32_t input_data_index = 0U;
  uint32_t output_data_index = 0U;
  for (const auto &entry : om2_doc.model_io.entries) {
    const auto tensor_var_name = (entry.is_input ? "input_data_" : "output_data_") +
                                 std::to_string(entry.is_input ? input_data_index++ : output_data_index++) + "_tensor";
    auto tensor = ast_.Var("auto", tensor_var_name);
    body.push_back(ast_.VarDecl(tensor, ast_.ReinterpretCast("gert::Tensor *",
                                                             (entry.is_input ? input_data : output_data)[static_cast<int>(entry.index)])));
    if (entry.is_addr_refreshable) {
      body.push_back(ChkStatus(args_table_.Attr("UpdateHostArgs")(static_cast<int>(entry.update_host_args_index),
                                                                  ast_.ReinterpretCast("uintptr_t",
                                                                                       tensor.Arrow("GetAddr")()))));
    } else {
      // TODO: fallback to memcpy-based IO memory sinking for non-refreshable model IO.
    }
  }
  body.push_back(ast_.BlankLine());
  body.push_back(ChkStatus(args_table_.Attr("CopyArgsToDevice")()));
  body.push_back(ChkStatus(AclmdlRIExecuteAsync(model_handle_, exe_stream)));
  body.push_back(ast_.BlankLine());
  body.push_back(ast_.Return("ACL_SUCCESS"));
  return SUCCESS;
}

MethodDef *LoadAndRunFileCodeHandler::BuildRunMethod(const Om2Document &om2_doc) {
  std::vector<BodyItem> body;
  (void)BuildRunBody(body, om2_doc);
  auto input_count = ast_.Var("size_t", "input_count");
  auto input_data = ast_.Var("void **", "input_data");
  auto output_count = ast_.Var("size_t", "output_count");
  auto output_data = ast_.Var("void **", "output_data");
  return ast_.DefineMethod("Om2Model", "Run", {input_count, input_data, output_count, output_data}, "aclError", body);
}

Status LoadAndRunFileCodeHandler::BuildRunBody(std::vector<BodyItem> &body, const Om2Document &om2_doc) {
  auto input_count = ast_.Var("size_t", "input_count");
  auto input_data = ast_.Var("void **", "input_data");
  auto output_count = ast_.Var("size_t", "output_count");
  auto output_data = ast_.Var("void **", "output_data");
  body.push_back(ast_.If((input_count != "om2::INPUT_NUM") || (output_count != "om2::OUTPUT_NUM"), {
      ast_.Return("ACL_ERROR_FAILURE"),
  }));
  uint32_t input_data_index = 0U;
  uint32_t output_data_index = 0U;
  for (const auto &entry : om2_doc.model_io.entries) {
    const auto tensor_var_name = (entry.is_input ? "input_data_" : "output_data_") +
                                 std::to_string(entry.is_input ? input_data_index++ : output_data_index++) + "_tensor";
    auto tensor = ast_.Var("auto", tensor_var_name);
    body.push_back(ast_.VarDecl(tensor, ast_.ReinterpretCast("gert::Tensor *",
                                                             (entry.is_input ? input_data : output_data)[static_cast<int>(entry.index)])));
    if (entry.is_addr_refreshable) {
      body.push_back(ChkStatus(args_table_.Attr("UpdateHostArgs")(static_cast<int>(entry.update_host_args_index),
                                                                  ast_.ReinterpretCast("uintptr_t",
                                                                                       tensor.Arrow("GetAddr")()))));
    } else {
      // TODO: fallback to memcpy-based IO memory sinking for non-refreshable model IO.
    }
  }
  body.push_back(ast_.BlankLine());
  body.push_back(ChkStatus(args_table_.Attr("CopyArgsToDevice")()));
  body.push_back(ChkStatus(AclmdlRIExecute(model_handle_, -1)));
  body.push_back(ast_.BlankLine());
  body.push_back(ast_.Return("ACL_SUCCESS"));
  return SUCCESS;
}
}  // namespace ge

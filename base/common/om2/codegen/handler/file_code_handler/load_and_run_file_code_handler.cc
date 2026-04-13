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

#include <typeindex>
#include <unordered_set>

#include "common/om2/codegen/handler/task_code_handler/task_code_handler.h"

namespace ge {
LoadAndRunFileCodeHandler::LoadAndRunFileCodeHandler(AstBuildContext &ast) : Om2ModelClassCodeHandler(ast) {}

std::vector<DeclNode *> LoadAndRunFileCodeHandler::BuildAnonymousNamespaceItems(
    const Om2Document &om2_doc, const std::vector<TaskCodeHandlerPtr> &task_code_handlers) {
  (void)om2_doc;
  std::vector<DeclNode *> items;
  std::unordered_set<std::type_index> helper_types;
  for (const auto &task_code_handler : task_code_handlers) {
    GE_ASSERT_NOTNULL(task_code_handler);
    if (!helper_types.insert(std::type_index(typeid(*task_code_handler))).second) {
      continue;
    }
    GE_ASSERT_SUCCESS(task_code_handler->RenderDistHelper(items));
  }
  return items;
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
    std::string tensor_var_name = "";
    std::string addr_var_name = "";
    if (entry.is_input) {
      tensor_var_name = "input_data_" + std::to_string(input_data_index) + "_tensor";
      addr_var_name = "dev_input" + std::to_string(input_data_index) + "_ptr";
      input_data_index++;
    } else {
      tensor_var_name = "output_data_" + std::to_string(output_data_index) + "_tensor";
      addr_var_name = "dev_output" + std::to_string(output_data_index) + "_ptr";
      output_data_index++;
    }
    auto tensor = ast_.Var("auto", tensor_var_name);
    body.push_back(ast_.VarDecl(tensor, ast_.ReinterpretCast("gert::Tensor *",
                                                             (entry.is_input ? input_data : output_data)[static_cast<int>(entry.index)])));
    if (entry.is_addr_refreshable) {
      body.push_back(ChkStatus(args_table_.Attr("UpdateHostArgs")(static_cast<int>(entry.update_host_args_index),
                                                                  ast_.ReinterpretCast("uintptr_t",
                                                                                       tensor.Arrow("GetAddr")()))));
    } else {
      auto dev_addr = ast_.Var("auto", addr_var_name);
      body.push_back(ast_.VarDecl(dev_addr, GetAddr(ast_.Var("void *", "total_dev_mem_ptr_"), entry.memory_offset)));
      body.push_back(ChkStatus(AclrtMemcpyAsync(dev_addr, tensor.Arrow("GetSize")(), tensor.Arrow("GetAddr")(),
                                                tensor.Arrow("GetSize")(), "ACL_MEMCPY_DEVICE_TO_DEVICE", exe_stream)));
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
    std::string tensor_var_name = "";
    std::string addr_var_name = "";
    if (entry.is_input) {
      tensor_var_name = "input_data_" + std::to_string(input_data_index) + "_tensor";
      addr_var_name = "dev_input" + std::to_string(input_data_index) + "_ptr";
      input_data_index++;
    } else {
      tensor_var_name = "output_data_" + std::to_string(output_data_index) + "_tensor";
      addr_var_name = "dev_output" + std::to_string(output_data_index) + "_ptr";
      output_data_index++;
    }
    auto tensor = ast_.Var("auto", tensor_var_name);
    body.push_back(ast_.VarDecl(tensor, ast_.ReinterpretCast("gert::Tensor *",
                                                             (entry.is_input ? input_data : output_data)[static_cast<int>(entry.index)])));
    if (entry.is_addr_refreshable) {
      body.push_back(ChkStatus(args_table_.Attr("UpdateHostArgs")(static_cast<int>(entry.update_host_args_index),
                                                                  ast_.ReinterpretCast("uintptr_t",
                                                                                       tensor.Arrow("GetAddr")()))));
    } else {
      auto dev_addr = ast_.Var("auto", addr_var_name);
      body.push_back(ast_.VarDecl(dev_addr, GetAddr(ast_.Var("void *", "total_dev_mem_ptr_"), entry.memory_offset)));
      body.push_back(ChkStatus(AclrtMemcpy(dev_addr, tensor.Arrow("GetSize")(), tensor.Arrow("GetAddr")(),
                                                tensor.Arrow("GetSize")(), "ACL_MEMCPY_DEVICE_TO_DEVICE")));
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

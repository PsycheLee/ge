/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "aclnn_op_execute_kernel.h"
#include "common/checker.h"
#include "register/kernel_registry.h"
#include "exe_graph/runtime/extended_kernel_context.h"
#include "register/op_impl_space_registry.h"
#include "exe_graph/runtime/op_execute_context.h"
#include "exe_graph/runtime/tiling_context.h"
#include "kernel/memory/multi_stream_mem_block.h"
#include "kernel/common_kernel_impl/tiling.h"
#include "exe_graph/runtime/continuous_vector.h"
#include "mmpa/mmpa_api.h"
#include "exe_graph/runtime/gert_mem_allocator.h"
#include "kernel/kernel_log.h"
#include "common/plugin/ge_util.h"
#include "engine/aicore/converter/autofuse_node_converter.h"

namespace gert {
namespace kernel {
namespace {
class TilingSymbolEvalContext;

using GetTilingDataSize = size_t(*)();
using TilingFunc = ge::graphStatus(*)(TilingSymbolEvalContext *);
}

ge::graphStatus DlopenSoHandles(KernelContext *context) {
  auto so_path = context->GetInputValue<char *>(0);
  GE_ASSERT_NOTNULL(so_path);
  auto so_handle = context->GetOutputPointer<void *>(0);
  GE_ASSERT_NOTNULL(so_handle);
  char real_path[MMPA_MAX_PATH] = {};
  GE_ASSERT_TRUE(mmRealPath(so_path, &real_path[0], MMPA_MAX_PATH) == EN_OK);
  KLOGI("Get so path: %s", real_path);
  auto handle = mmDlopen(real_path, static_cast<int32_t>(MMPA_RTLD_NOW));
  GE_ASSERT_NOTNULL(handle);
  *so_handle = handle;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus DlcloseSoHandles(KernelContext *context) {
  auto so_handle = context->GetInputValue<void *>(0);
  if (so_handle != nullptr) {
    (void)mmDlclose(so_handle);
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus DlsymFunctionFromHandles(KernelContext *context) {
  auto function_name =
      context->GetInputValue<char *>(static_cast<size_t>(DlsymKernelInputIndex::kFuncName));
  GE_ASSERT_NOTNULL(function_name);
  KLOGI("Get function_name: %s", function_name);
  auto so_handle =
      context->GetInputValue<void *>(static_cast<size_t>(DlsymKernelInputIndex::kSoHandles));
  GE_ASSERT_NOTNULL(so_handle);
  auto infer_fun_ptr = context->GetOutputPointer<void *>(0);
  GE_ASSERT_NOTNULL(infer_fun_ptr);
  auto infer_func_handle = mmDlsym(so_handle, function_name);
  GE_ASSERT_NOTNULL(infer_func_handle);
  *infer_fun_ptr = infer_func_handle;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus SymbolTilingKernel(KernelContext *context) {
  // 申请tilingData
  auto input_num = context->GetInputNum();
  GE_ASSERT_TRUE(input_num > static_cast<size_t>(SymbolTilingInputIndex::kEnd));
  const auto input_data_num = input_num - static_cast<size_t>(SymbolTilingInputIndex::kEnd);
  auto launch_arg = context->GetInputValue<RtKernelLaunchArgsEx *>(
      input_data_num + static_cast<size_t>(SymbolTilingInputIndex::kLaunchArg));
  GE_ASSERT_NOTNULL(launch_arg);
  auto tiling_func = context->GetInputValue<TilingFunc>(
      input_data_num + static_cast<size_t>(SymbolTilingInputIndex::kTilingFunc));
  GE_ASSERT_NOTNULL(tiling_func);

  auto tiling_data_av = context->GetOutput(TilingContext::kOutputTilingData);
  GE_ASSERT_NOTNULL(tiling_data_av);
  auto launch_arg_av = context->GetOutput(static_cast<size_t>(TilingExOutputIndex::kRtArg));
  GE_ASSERT_NOTNULL(launch_arg_av);
  tiling_data_av->Set(&launch_arg->GetTilingData(), nullptr);
  launch_arg_av->Set(launch_arg, nullptr);

  GE_ASSERT_SUCCESS(tiling_func(reinterpret_cast<TilingSymbolEvalContext *>(context)));
  auto workspace_size = ((TilingContext *)context)->GetWorkspaceSizes(1);
  GE_ASSERT_NOTNULL(workspace_size);
  auto block_dim =
      context->GetOutputPointer<uint32_t>(static_cast<size_t>(TilingContext::kOutputBlockDim));
  GE_ASSERT_NOTNULL(block_dim);
  KLOGI("workspace size: %u, block dim size: %u", *workspace_size, *block_dim);
  return ge::GRAPH_SUCCESS;
}

REGISTER_KERNEL(DlopenSoHandles).RunFunc(DlopenSoHandles);
REGISTER_KERNEL(DlcloseSoHandles).RunFunc(DlcloseSoHandles);
REGISTER_KERNEL(DlsymFunctionFromHandles).RunFunc(DlsymFunctionFromHandles);
REGISTER_KERNEL(SymbolTiling)
    .RunFunc(SymbolTilingKernel)
    .OutputsCreator(BuildTilingOutputs)
    .ExceptionDumpInfoFiller(FillTilingInfo)
    .TracePrinter(PrintTilingData);
}
}
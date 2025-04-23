/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "aclnn_op_execute_kernel.h"
#include "common/checker.h"
#include "engine/aicore/fe_rt2_common.h"
#include "register/kernel_registry.h"
#include "register/op_impl_space_registry.h"
#include "exe_graph/runtime/op_execute_context.h"
#include "kernel/memory/multi_stream_mem_block.h"
#include "core/executor/multi_thread_topological/executor/schedule/producer/producers/kernel_tags/critical_section_config.h"

namespace gert {
namespace kernel {
ge::graphStatus FindOpExeFunc(KernelContext *context) {
  auto node_type = context->GetInputValue<char *>(0);
  if (node_type == nullptr) {
    GELOGE(ge::PARAM_INVALID, "Failed to find op execute func, node type is nullptr");
    return ge::GRAPH_FAILED;
  }
  auto space_registry = context->GetInputValue<gert::OpImplSpaceRegistry *>(1);
  if (space_registry == nullptr) {
    GELOGE(ge::PARAM_INVALID, "Failed to find op execute func, space registry is nullptr");
    return ge::GRAPH_FAILED;
  }
  auto op_fun_ptr = context->GetOutputPointer<OpImplKernelRegistry::OpExecuteFunc>(0);
  auto functions = space_registry->GetOpImpl(node_type);
  if (functions == nullptr || functions->op_execute_func == nullptr || op_fun_ptr == nullptr) {
    GELOGE(ge::PARAM_INVALID, "Failed to find op execute func, op impl functions is nullptr");
    return ge::GRAPH_FAILED;
  }
  *op_fun_ptr = functions->op_execute_func;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus ExecuteOpFunc(KernelContext *context) {
  OpExecuteContext *op_execute_context = reinterpret_cast<OpExecuteContext *>(context);
  OpImplKernelRegistry::OpExecuteFunc op_execute_func =
      reinterpret_cast<OpImplKernelRegistry::OpExecuteFunc>(op_execute_context->GetOpExecuteFunc());
  FE_ASSERT_NOTNULL(op_execute_func);
  FE_ASSERT_SUCCESS(op_execute_func(op_execute_context));
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CreateBlockMemoryOutput(const ge::FastNode *node, KernelContext *context) {
  (void)node;
  auto block_memory = context->GetOutput(static_cast<size_t>(OpExecuteOutputIndex::kBlockMemory));
  FE_ASSERT_NOTNULL(block_memory);
  auto mem_block_holder = new (std::nothrow) std::vector<memory::MultiStreamMemBlock *>();
  FE_ASSERT_NOTNULL(mem_block_holder);
  // 节省MallocWorkspace时vector添加元素时动态扩容的开销
  mem_block_holder->reserve(1U);
  block_memory->SetWithDefaultDeleter(mem_block_holder);
  return ge::GRAPH_SUCCESS;
}

REGISTER_KERNEL(FindOpExeFunc).RunFunc(FindOpExeFunc);
REGISTER_KERNEL(ExecuteOpFunc)
    .RunFunc(ExecuteOpFunc)
    .OutputsCreator(CreateBlockMemoryOutput)
    .ConcurrentCriticalSectionKey(kKernelUseMemory);
}
}

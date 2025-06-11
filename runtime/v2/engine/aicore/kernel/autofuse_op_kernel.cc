/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "autofuse_op_kernel.h"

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
constexpr size_t kTilingCacheSizePerOp = 24UL;
constexpr size_t kTilingCacheEvictNum = 8UL;

class TilingSymbolEvalContext;
class SymbolTilingParseContext;

using TilingFunc = ge::graphStatus(*)(TilingSymbolEvalContext *);
using GetTilingCacheKey = ge::graphStatus(*)(TilingSymbolEvalContext *);
using TilingParse = ge::graphStatus(*)(SymbolTilingParseContext *);
}

ge::graphStatus DlcloseSoHandles(KernelContext *context) {
  auto so_handle = context->GetInputValue<void *>(0);
  if (so_handle != nullptr) {
    (void)mmDlclose(so_handle);
  }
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

  GE_ASSERT_SUCCESS(RefreshOutputAddr(context, launch_arg));
  GE_ASSERT_SUCCESS(tiling_func(reinterpret_cast<TilingSymbolEvalContext *>(context)));

  // codegen已做对齐
  auto workspace_size = ((TilingContext *)context)->GetWorkspaceSizes(1);
  GE_ASSERT_NOTNULL(workspace_size);
  auto block_dim =
      context->GetOutputPointer<uint32_t>(static_cast<size_t>(TilingContext::kOutputBlockDim));
  GE_ASSERT_NOTNULL(block_dim);
  KLOGI("workspace size: %zu, block dim size: %zu", *workspace_size, *block_dim);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus PrepareSymbolTilingCache(KernelContext *context) {
  auto input_num = context->GetInputNum();
  GE_ASSERT_TRUE(input_num >= static_cast<size_t>(PrepareSymbolTilingCacheInput::kNum));
  auto input_data_num = input_num - static_cast<size_t>(PrepareSymbolTilingCacheInput::kNum);

  auto tiling_func = context->GetInputValue<void *>(
      input_data_num + static_cast<size_t>(TilingFwkDataInput::kTilingFunc));
  GE_ASSERT_NOTNULL(tiling_func);
  auto launch_arg = context->MutableInputPointer<RtKernelLaunchArgsEx>(
      input_data_num + static_cast<size_t>(TilingFwkDataInput::kRtArg));
  GE_ASSERT_NOTNULL(launch_arg);
  const auto tiling_fwk_data = context->GetOutputPointer<CacheableTilingFwkData>(
      static_cast<size_t>(PrepareSymbolTilingCacheOutput::kCacheableFwkData));
  GE_ASSERT_NOTNULL(tiling_fwk_data);
  tiling_fwk_data->fwk_data.tiling_func = tiling_func;
  tiling_fwk_data->fwk_data.launch_arg = launch_arg;

  auto get_tiling_cache_key_func = context->GetInputValue<GetTilingCacheKey>(
      input_data_num + static_cast<size_t>(PrepareSymbolTilingCacheInput::kGetSymbolTilingCacheKeyFunc));
  GE_ASSERT_NOTNULL(get_tiling_cache_key_func);
  GE_ASSERT_SUCCESS(get_tiling_cache_key_func(reinterpret_cast<TilingSymbolEvalContext *>(context)));

  return ge::GRAPH_SUCCESS;
}

ge::graphStatus BuildPrepareSymbolTilingCacheOutput(const ge::FastNode *node, KernelContext *context) {
  (void) node;
  auto input_num = context->GetInputNum();
  GE_ASSERT_TRUE(input_num >= static_cast<size_t>(PrepareSymbolTilingCacheInput::kNum));
  auto input_data_num = input_num - static_cast<size_t>(PrepareSymbolTilingCacheInput::kNum);

  auto all_symbol_num = context->GetInputValue<size_t>(
      input_data_num + static_cast<size_t>(PrepareSymbolTilingCacheInput::kAllSymbolNum));
  auto used_sym_src_av = context->GetOutput(static_cast<size_t>(PrepareSymbolTilingCacheOutput::kUsedSymbolSource));
  GE_ASSERT_NOTNULL(used_sym_src_av);
  auto used_sym_src_holder = ContinuousVector::Create<int64_t>(all_symbol_num);
  GE_ASSERT_NOTNULL(used_sym_src_holder);
  used_sym_src_av->SetWithDefaultDeleter<uint8_t[]>(used_sym_src_holder.release());

  auto fwk_data_av = context->GetOutput(static_cast<size_t>(PrepareSymbolTilingCacheOutput::kCacheableFwkData));
  GE_ASSERT_NOTNULL(fwk_data_av);

  auto tiling_cache_strategy = ge::MakeUnique<TilingCacheLruStrategy>(kTilingCacheSizePerOp, kTilingCacheEvictNum);
  GE_ASSERT_NOTNULL(tiling_cache_strategy);
  auto fwk_data_ptr = new (std::nothrow) CacheableTilingFwkData{
      {nullptr, nullptr},
      TilingCacheManager(std::move(tiling_cache_strategy)),
      0UL};
  GE_ASSERT_NOTNULL(fwk_data_ptr);
  fwk_data_av->SetWithDefaultDeleter(fwk_data_ptr);

  return ge::GRAPH_SUCCESS;
}

ge::graphStatus CacheableSymbolTilingKernel(KernelContext *context){
  auto input_num = context->GetInputNum();
  GE_ASSERT_TRUE(input_num >= static_cast<size_t>(CacheableSymbolTilingInput::kEnd));
  const auto input_data_num = input_num - static_cast<size_t>(CacheableSymbolTilingInput::kEnd);

  auto used_sym_src = context->GetInputPointer<TypedContinuousVector<int64_t>>(
      input_data_num + static_cast<size_t>(CacheableSymbolTilingInput::kUsedSymbolSource));
  GE_ASSERT_NOTNULL(used_sym_src);

  auto cacheable_fwk_data = context->MutableInputPointer<CacheableTilingFwkData>(
      input_data_num + static_cast<size_t>(CacheableSymbolTilingInput::kCacheableFwkData));
  GE_ASSERT_NOTNULL(cacheable_fwk_data);
  auto launch_arg = cacheable_fwk_data->fwk_data.launch_arg;
  auto tiling_func = reinterpret_cast<TilingFunc>(cacheable_fwk_data->fwk_data.tiling_func);
  auto &tiling_cache_mgr = cacheable_fwk_data->tiling_cache_mgr;

  HashBuffer hash_buf;
  if (used_sym_src->GetSize() == 0) {
    hash_buf.AddParamToBuf(-1);
  } else {
    for (size_t i = 0; i < used_sym_src->GetSize(); ++i) {
      auto src_value = used_sym_src->GetData()[i];
      hash_buf.AddParamToBuf(src_value);
    }
  }
  const auto cache_key = hash_buf.GetTilingCacheKey();
  const TilingCache *tiling_cache = tiling_cache_mgr.TryFetchCache(cache_key);
  if (tiling_cache != nullptr) {
    KLOGI("Find cache, start to apply cache.");
    GE_ASSERT_SUCCESS(ApplyTilingCache(context, tiling_cache->GetTilingCacheValue()));
  } else {
    KLOGI("Not find cache, execute tiling and add cache.");
    GE_ASSERT_SUCCESS(RefreshOutputAddr(context, launch_arg));
    GE_ASSERT_SUCCESS(tiling_func(reinterpret_cast<TilingSymbolEvalContext *>(context)));
    GE_ASSERT_SUCCESS(AddTilingCache(context, cache_key, *cacheable_fwk_data));
  }
  // codegen已做对齐
  auto workspace_size = (reinterpret_cast<TilingContext *>(context))->GetWorkspaceSizes(1);
  GE_ASSERT_NOTNULL(workspace_size);
  auto block_dim =
      context->GetOutputPointer<uint32_t>(static_cast<size_t>(TilingContext::kOutputBlockDim));
  GE_ASSERT_NOTNULL(block_dim);
  KLOGI("workspace size: %zu, block dim size: %zu", *workspace_size, *block_dim);
  return ge::GRAPH_SUCCESS;
}

// input: platform, TilingParseFunc
// output: TilingParseData
ge::graphStatus SymbolTilingParseKernel(KernelContext *context) {
  auto tiling_parser_func = context->GetInputValue<TilingParse>(1U);
  GE_ASSERT_NOTNULL(tiling_parser_func);
  GE_ASSERT_SUCCESS(tiling_parser_func(reinterpret_cast<SymbolTilingParseContext *>(context)));
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetAutofuseFuncsKernel(KernelContext *context) {
  auto so_path = context->GetInputValue<char *>(0);
  GE_ASSERT_NOTNULL(so_path);
  auto so_handle = context->GetOutputPointer<void *>(static_cast<size_t>(GetAutofuseFuncsOutput::kAutofuseSo));
  GE_ASSERT_NOTNULL(so_handle);
  auto tiling_func_handle =
      context->GetOutputPointer<void *>(static_cast<size_t>(GetAutofuseFuncsOutput::kTilingFunc));
  GE_ASSERT_NOTNULL(tiling_func_handle);
  auto infer_sahpe_handle =
      context->GetOutputPointer<void *>(static_cast<size_t>(GetAutofuseFuncsOutput::kInferShape));
  GE_ASSERT_NOTNULL(infer_sahpe_handle);
  auto get_tiling_cache_key_handle =
      context->GetOutputPointer<void *>(static_cast<size_t>(GetAutofuseFuncsOutput::kGetTilingCacheKey));
  GE_ASSERT_NOTNULL(get_tiling_cache_key_handle);
  auto tiling_parse_handle =
      context->GetOutputPointer<void *>(static_cast<size_t>(GetAutofuseFuncsOutput::kTilingParse));
  GE_ASSERT_NOTNULL(tiling_parse_handle);

  char real_path[MMPA_MAX_PATH] = {};
  GE_ASSERT_TRUE(mmRealPath(so_path, &real_path[0], MMPA_MAX_PATH) == EN_OK);
  KLOGI("Get so path: %s", real_path);
  auto handle = mmDlopen(real_path, static_cast<int32_t>(MMPA_RTLD_NOW));
  GE_ASSERT_NOTNULL(handle);
  *so_handle = handle;

  auto tiling_func = mmDlsym(handle, "TilingFunc");
  GE_ASSERT_NOTNULL(tiling_func);
  *tiling_func_handle = tiling_func;

  auto infer_shape = mmDlsym(handle, "InferShape");
  GE_ASSERT_NOTNULL(infer_shape);
  *infer_sahpe_handle = infer_shape;

  auto get_tiling_cache_key = mmDlsym(handle, "GetSymbolTilingCacheKey");
  GE_ASSERT_NOTNULL(get_tiling_cache_key);
  *get_tiling_cache_key_handle = get_tiling_cache_key;

  auto tiling_parse = mmDlsym(handle, "TilingParse");
  GE_ASSERT_NOTNULL(tiling_parse);
  *tiling_parse_handle = tiling_parse;

  return ge::GRAPH_SUCCESS;
}

REGISTER_KERNEL(DlcloseSoHandles).RunFunc(DlcloseSoHandles);
REGISTER_KERNEL(SymbolTiling)
    .RunFunc(SymbolTilingKernel)
    .OutputsCreator(BuildTilingOutputs)
    .ExceptionDumpInfoFiller(FillTilingInfo)
    .TracePrinter(PrintTilingData);
REGISTER_KERNEL(PrepareSymbolTilingCache)
    .RunFunc(PrepareSymbolTilingCache)
    .OutputsCreator(BuildPrepareSymbolTilingCacheOutput);
REGISTER_KERNEL(CacheableSymbolTiling)
    .RunFunc(CacheableSymbolTilingKernel)
    .OutputsCreator(BuildTilingOutputs)
    .ExceptionDumpInfoFiller(FillTilingInfo)
    .TracePrinter(PrintTilingData);
REGISTER_KERNEL(SymbolTilingParse).RunFunc(SymbolTilingParseKernel);
REGISTER_KERNEL(GetAutofuseFuncs).RunFunc(GetAutofuseFuncsKernel);
}
}
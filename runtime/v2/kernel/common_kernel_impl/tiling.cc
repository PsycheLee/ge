/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "tiling.h"
#include "register/kernel_registry.h"
#include "register/op_impl_space_registry.h"
#include "graph/utils/math_util.h"
#include "graph/args_format_desc.h"
#include "common/checker.h"
#include "engine/node_converter_utils.h"
#include "exe_graph/runtime/shape_utils.h"
#include "common/dump/kernel_tracing_utils.h"

namespace gert {
namespace kernel {
namespace {
std::vector<std::string> PrintTilingData(const KernelContext *context) {
  const auto tiling_data = context->GetOutputPointer<TilingData *>(TilingContext::kOutputTilingData);
  if ((tiling_data == nullptr) || ((*tiling_data) == nullptr)) {
    return {};
  }
  std::stringstream ss;
  auto addr = (*tiling_data)->GetData();
  auto size = (*tiling_data)->GetDataSize();
  ss << "TilingData size: " << size << " bytes, TilingData: ";
  PrintHex(reinterpret_cast<uint8_t *>(addr), size, ss);
  return {ss.str()};
}

std::vector<std::string> TilingAppendWorkSpaceTracer(const KernelContext *context) {
  auto tiling_ws = context->GetInputPointer<gert::ContinuousVector>(0U);
  GE_ASSERT_NOTNULL(tiling_ws);
  auto known_ws = context->GetInputPointer<gert::ContinuousVector>(1U);
  GE_ASSERT_NOTNULL(known_ws);

  std::stringstream ss;
  ss << "Tiling workspace num: " << tiling_ws->GetSize() << ", known workspace num: " << known_ws->GetSize()
     << ", Tiling append workspace num: " << known_ws->GetSize() << ", append workspace size:[";
  auto ws_concat = const_cast<TypedContinuousVector<int64_t> *>(
      context->GetOutputPointer<TypedContinuousVector<int64_t>>(0U));
  GE_ASSERT_NOTNULL(ws_concat);
  auto ws_data = ws_concat->MutableData();
  for (size_t i = 0UL; i < ws_concat->GetSize(); ++i) {
    ss << ws_data[i];
    if (i != ws_concat->GetSize() - 1UL) {
      ss << " ";
    }
  }
  ss << "]";
  return {ss.str()};
}
}  // namespace

#define FIND_IMPL_FOR_TILING(node_type, func_name, space_registry)                                      \
  auto funcs = (space_registry)->GetOpImpl(node_type);                                                  \
  if (funcs == nullptr || funcs->func_name == nullptr) {                                                \
    funcs = (space_registry)->GetOpImpl("DefaultImpl");                                                 \
    if (funcs == nullptr || funcs->func_name == nullptr) {                                              \
      GELOGE(ge::PARAM_INVALID, "Failed to find func by type %s, func_name %s", node_type, #func_name); \
      return ge::GRAPH_FAILED;                                                                          \
    }                                                                                                   \
  }

ge::graphStatus TilingParse(KernelContext *context) {
  auto node_type = context->GetInputValue<char *>(context->GetInputNum() - 2U);
  auto space_registry = context->GetInputValue<gert::OpImplSpaceRegistry *>(context->GetInputNum() - 1U);
  if (node_type == nullptr) {
    GELOGE(ge::PARAM_INVALID, "Failed to tiling parse, the node type is nullptr");
    return ge::GRAPH_FAILED;
  }
  if (space_registry == nullptr) {
    GELOGE(ge::PARAM_INVALID, "Failed to tiling parse, the registry is nullptr");
    return ge::GRAPH_FAILED;
  }

  FIND_IMPL_FOR_TILING(node_type, tiling_parse, space_registry)
  return funcs->tiling_parse(context);
}

ge::graphStatus BuildTilingParseOutputs(const ge::FastNode *node, KernelContext *context) {
  (void)node;
  auto node_type = context->GetInputValue<char *>(context->GetInputNum() - 2U);
  auto space_registry = context->GetInputValue<gert::OpImplSpaceRegistry *>(context->GetInputNum() - 1U);
  auto av = context->GetOutput(0);
  if (node_type == nullptr || av == nullptr) {
    GELOGE(ge::GRAPH_PARAM_INVALID, "[BuildTilingParseOutputs] para check failed node_type %s", node_type);
    return ge::GRAPH_FAILED;
  }
  if (space_registry == nullptr) {
    GELOGE(ge::PARAM_INVALID, "Failed to tiling parse, the registry is nullptr");
    return ge::GRAPH_FAILED;
  }

  FIND_IMPL_FOR_TILING(node_type, compile_info_creator, space_registry)
  av->Set(funcs->compile_info_creator(), funcs->compile_info_deleter);
  return ge::GRAPH_SUCCESS;
}

REGISTER_KERNEL(TilingParse).RunFunc(TilingParse).OutputsCreator(BuildTilingParseOutputs);

ge::graphStatus FindTilingFunc(KernelContext *context) {
  auto node_type = context->GetInputValue<char *>(0);
  auto space_registry = context->GetInputValue<gert::OpImplSpaceRegistry *>(1);
  auto tiling_fun_ptr = context->GetOutputPointer<OpImplKernelRegistry::TilingKernelFunc>(0);
  if (node_type == nullptr || tiling_fun_ptr == nullptr) {
    return ge::GRAPH_FAILED;
  }
  if (space_registry == nullptr) {
    GELOGE(ge::PARAM_INVALID, "Failed to tiling parse, the registry is nullptr");
    return ge::GRAPH_FAILED;
  }

  FIND_IMPL_FOR_TILING(node_type, tiling, space_registry)
  *tiling_fun_ptr = funcs->tiling;
  return ge::GRAPH_SUCCESS;
}

REGISTER_KERNEL(FindTilingFunc).RunFunc(FindTilingFunc);

ge::graphStatus BuildTilingOutputsAppendWorkspace(const ge::FastNode *node, KernelContext *context) {
  (void)node;

  auto workspace_av = context->GetOutput(0U);
  GE_ASSERT_NOTNULL(workspace_av);

  auto workspace_size = ContinuousVector::Create<size_t>(gert::kDefaultWorkspaceCap);
  GE_ASSERT_NOTNULL(workspace_size);
  workspace_av->SetWithDefaultDeleter<uint8_t[]>(workspace_size.release());
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingAppendWorkspace(KernelContext *context) {
  auto tiling_ws = context->GetInputPointer<gert::ContinuousVector>(0U);
  GE_ASSERT_NOTNULL(tiling_ws);
  std::vector<int64_t> tiling_workspaces(static_cast<const size_t *>(tiling_ws->GetData()),
                                         static_cast<const size_t *>(tiling_ws->GetData()) + tiling_ws->GetSize());

  auto known_ws = context->GetInputPointer<gert::ContinuousVector>(1U);
  GE_ASSERT_NOTNULL(known_ws);
  std::vector<int64_t> known_workspaces(static_cast<const size_t *>(known_ws->GetData()),
                                        static_cast<const size_t *>(known_ws->GetData()) + known_ws->GetSize());
  GE_ASSERT_TRUE(tiling_workspaces.size() <= known_workspaces.size());

  auto ws_concat = context->GetOutputPointer<TypedContinuousVector<int64_t>>(0U);
  GE_ASSERT_NOTNULL(ws_concat);
  ws_concat->SetSize(known_ws->GetSize());

  auto ws_data = ws_concat->MutableData();
  for (size_t i = 0U; i < tiling_ws->GetSize(); ++i) {
    ws_data[i] = tiling_workspaces[i];
  }
  for (size_t i = tiling_ws->GetSize(); i < known_ws->GetSize(); ++i) {
    ws_data[i] = known_workspaces[i];
  }

  return ge::GRAPH_SUCCESS;
}

REGISTER_KERNEL(TilingAppendWorkspace)
    .RunFunc(TilingAppendWorkspace)
    .OutputsCreator(BuildTilingOutputsAppendWorkspace)
    .TracePrinter(TilingAppendWorkSpaceTracer);

static ge::graphStatus AlignWorkspaceSizes(KernelContext *context) {
  auto workspace = context->GetOutputPointer<TypedContinuousVector<size_t>>(TilingContext::kOutputWorkspace);
  if (workspace != nullptr) {
    for (size_t i = 0U; i < workspace->GetSize(); ++i) {
      GE_ASSERT_TRUE(
          !ge::RoundUpOverflow(workspace->MutableData()[i], kAiCoreWorkspaceAlignment, workspace->MutableData()[i]));
    }
  }
  return ge::GRAPH_SUCCESS;
}
ge::graphStatus TilingProc(KernelContext *context, ge::graphStatus &tiling_func_result) {
  auto input_num = context->GetInputNum();
  if (input_num < 1) {
    GELOGE(ge::GRAPH_PARAM_INVALID, "[Tiling] para check failed input_num %" PRId64 "", input_num);
    return ge::GRAPH_FAILED;
  }
  auto tiling_data = reinterpret_cast<TilingContext *>(context)->GetRawTilingData();
  if (tiling_data != nullptr) {
    tiling_data->SetDataSize(0);
  }
  auto tiling_fun = context->GetInputValue<KernelRegistry::KernelFunc>(input_num - 1);
  GE_ASSERT_NOTNULL(tiling_fun);
  tiling_func_result = tiling_fun(context);
  if (tiling_func_result == ge::GRAPH_SUCCESS) {
    return AlignWorkspaceSizes(context);
  } else {
    return ge::GRAPH_SUCCESS;
  }
}

ge::graphStatus FillTilingInfo(const KernelContext *context, ExceptionDumpInfoWrapper &wrapper) {
  const auto tiling_data = context->GetOutputPointer<TilingData *>(TilingContext::kOutputTilingData);
  GE_ASSERT_NOTNULL(tiling_data);
  GE_ASSERT_NOTNULL(*tiling_data);
  wrapper.SetTilingKey(reinterpret_cast<const TilingContext *>(context)->GetTilingKey());
  wrapper.SetTilingData(reinterpret_cast<uintptr_t>((*tiling_data)->GetData()), (*tiling_data)->GetDataSize());
  return ge::SUCCESS;
}

ge::graphStatus Tiling(KernelContext *context) {
  ge::graphStatus tiling_func_result;
  GE_ASSERT_SUCCESS(TilingProc(context, tiling_func_result));
  return tiling_func_result;
}
REGISTER_KERNEL(Tiling)
    .RunFunc(Tiling)
    .OutputsCreator(BuildTilingOutputs)
    .ExceptionDumpInfoFiller(FillTilingInfo)
    .TracePrinter(PrintTilingData);

ge::graphStatus FallibleTiling(KernelContext *context) {
  auto result = context->GetOutputPointer<uint32_t>(TilingContext::kTilingStatus);
  if (result == nullptr) {
    return ge::GRAPH_FAILED;
  }
  ge::graphStatus op_tiling_result;
  GE_ASSERT_SUCCESS(TilingProc(context, op_tiling_result));
  *result = op_tiling_result == ge::GRAPH_SUCCESS ? 0U : 1U;
  return ge::GRAPH_SUCCESS;
}
REGISTER_KERNEL(FallibleTiling)
    .RunFunc(FallibleTiling)
    .OutputsCreator(BuildTilingOutputs)
    .ExceptionDumpInfoFiller(FillTilingInfo)
    .TracePrinter(PrintTilingData);

ge::graphStatus BuildTilingOutputsAppendMemCheck(const ge::FastNode *node, KernelContext *context) {
  (void)node;
  auto extend_kernel_context = reinterpret_cast<ExtendedKernelContext *>(context);
  const size_t input_num = extend_kernel_context->GetComputeNodeInputNum();
  const size_t output_num = extend_kernel_context->GetComputeNodeOutputNum();

  auto input_chain = context->GetInput(input_num + output_num * 2 + 1UL);
  GE_ASSERT_NOTNULL(input_chain);
  auto output_chain = context->GetOutput(0);
  GE_ASSERT_NOTNULL(output_chain);
  output_chain->Set(input_chain->GetValue<void *>(), nullptr);

  return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingAppendMemCheck(KernelContext *context) {
  GE_ASSERT_NOTNULL(context);
  auto extend_kernel_context = reinterpret_cast<ExtendedKernelContext *>(context);
  const size_t input_num = extend_kernel_context->GetComputeNodeInputNum();
  const size_t output_num = extend_kernel_context->GetComputeNodeOutputNum();
  auto tiling_data = context->GetInputPointer<TilingData *>(input_num + output_num * 2);
  GE_ASSERT_NOTNULL(tiling_data);
  GE_ASSERT_NOTNULL(*tiling_data);
  auto ori_param_size = context->GetInputValue<size_t>(input_num + output_num * 2 + 2UL);
  auto workspace = context->GetInputPointer<TypedContinuousVector<int64_t>>(input_num + output_num * 2 + 1UL);
  GE_ASSERT_NOTNULL(workspace);

  // TilingAppendMemCheck 输入排布顺序 input/output/output_sizes/tiling_data/workspace/ori_op_param_size/in_args_sizes/out_args_sizes
  const size_t in_args_sizes_idx = input_num + output_num * 2 + 3UL;
  const size_t out_args_sizes_idx = input_num + output_num * 2 + 4UL;
  auto in_args_sizes = context->GetInputPointer<gert::ContinuousVector>(in_args_sizes_idx);
  auto out_args_sizes = context->GetInputPointer<gert::ContinuousVector>(out_args_sizes_idx);
  std::vector<int64_t> in_args_vec(static_cast<const int64_t *>(in_args_sizes->GetData()),
                                   static_cast<const int64_t *>(in_args_sizes->GetData()) + in_args_sizes->GetSize());
  std::vector<int64_t> out_args_vec(static_cast<const int64_t *>(out_args_sizes->GetData()),
                                    static_cast<const int64_t *>(out_args_sizes->GetData()) + out_args_sizes->GetSize());

  // padding
  if (ori_param_size > 0UL) {
    // tik场景下TilingAppendMem添加的数据需要从偏移为ori_param_size的地址开始添加，此处需要将DataSize设置成ori_param_size
    GELOGD("[TilingAppendMemCheck]Tiling data need append memcheck data in offset: %zu", ori_param_size);
    GE_ASSERT_TRUE((*tiling_data)->GetDataSize() <= ori_param_size);
    (*tiling_data)->SetDataSize(ori_param_size);
  } else {
    int64_t aligned_size =
        (((*tiling_data)->GetDataSize() + sizeof(int64_t) - 1LL) / sizeof(int64_t)) * sizeof(int64_t);
    (*tiling_data)->SetDataSize(aligned_size);
  }

  size_t tiling_capcity = (*tiling_data)->GetCapacity();
  size_t append_dfx_size = (in_args_vec.size() + out_args_vec.size() + workspace->GetSize()) * sizeof(int64_t);
  GELOGD("[TilingAppendMemCheck] capacity:%zu datasize:%zu, append_dfx_size:%zu", (*tiling_data)->GetCapacity(), (*tiling_data)->GetDataSize(), append_dfx_size);

  int64_t* append_dfx_size_ptr = ge::PtrToPtr<void, int64_t>((*tiling_data)->Expand(append_dfx_size));
  GE_ASSERT_NOTNULL(append_dfx_size_ptr);
  size_t dfx_size_index = 0ULL;
  // input
  size_t io_shape_no = 0UL;
  for (size_t i = 0UL; i < in_args_vec.size(); i++) {
    if (in_args_vec[i] > 0L) {  // 二级指针场景 append arg size
      GELOGD("[TilingAppendMemCheck]Append input arg size, index: %zu, tensor_size: %llu", i, in_args_vec[i]);
      append_dfx_size_ptr[dfx_size_index++] = in_args_vec[i];
      io_shape_no++;
      continue;
    } else if (in_args_vec[i] == -1L) {   // 可选输入未选场景 tiling data后的size用0占位 ioshape中没有对应的shape ioshape的index不需要自加
      GELOGD("[TilingAppendMemCheck]Append optional input size 0, index: %zu", i);
      append_dfx_size_ptr[dfx_size_index++] = 0L;
      continue;
    }
    // 非二级指针 append tensor size
    GE_ASSERT_TRUE(io_shape_no <= input_num,
                  "[TilingAppendMemCheck]Get input fail index: %zu, input num: %zu.", io_shape_no, input_num);
    auto input_shape = context->GetInputPointer<StorageShape>(io_shape_no);
    GE_ASSERT_NOTNULL(input_shape);
    const CompileTimeTensorDesc *io_desc = nullptr;
    io_desc = extend_kernel_context->GetInputDesc(io_shape_no);
    GE_ASSERT_NOTNULL(io_desc);
    uint64_t tensor_size = 0UL;
    auto in_shape = input_shape->GetStorageShape();
    GE_ASSERT_SUCCESS(CalcAlignedSizeByShape(in_shape, io_desc->GetDataType(), tensor_size));
    GELOGD("[TilingAppendMemCheck]Append input tensor size, index: %zu, tensor_size: %llu", i, tensor_size);
    append_dfx_size_ptr[dfx_size_index++] = static_cast<int64_t>(tensor_size);
    if (in_shape.GetDimNum() == 0U) {
      io_shape_no++;
      continue;
    }
    if (tiling_capcity - (*tiling_data)->GetDataSize() > (sizeof(int64_t) * (in_shape.GetDimNum() + 1))) {
      GE_ASSERT_SUCCESS((*tiling_data)->Append(in_shape.GetDimNum()));
      GE_ASSERT_SUCCESS((*tiling_data)->Append(&in_shape[0], in_shape.GetDimNum()));
    }
    io_shape_no++;
  }
  // output
  io_shape_no = 0UL;
  for (size_t i = 0UL; i < out_args_vec.size(); i++) {
    if (out_args_vec[i] > 0LL) {  // 二级指针场景 append arg size
      GELOGD("[TilingAppendMemCheck]Append output arg size, index: %zu, tensor_size: %llu", i, out_args_vec[i]);
      append_dfx_size_ptr[dfx_size_index++] = out_args_vec[i];
      io_shape_no++;
      continue;
    } else if (out_args_vec[i] == -1L) {   // 可选输出未选场景 tiling data后的size用0占位 ioshape中没有对应的shape ioshape的index不需要自加
      GELOGD("[TilingAppendMemCheck]Append optional output size 0, index: %zu", i);
      append_dfx_size_ptr[dfx_size_index++] = 0L;
      continue;
    }
    // 非二级指针 append tensor size
    GE_ASSERT_TRUE(io_shape_no <= output_num,
                   "[TilingAppendMemCheck]Get output fail index: %zu, input num: %zu.", io_shape_no, output_num);
    auto output_shape = context->GetInputPointer<StorageShape>(input_num + io_shape_no);
    GE_ASSERT_NOTNULL(output_shape);
    auto out_shape = output_shape->GetStorageShape();
    auto tensor_size = context->GetInputPointer<uint64_t>(input_num + output_num + io_shape_no);
    GELOGD("[TilingAppendMemCheck]Append output tensor size, index: %zu, tensor_size: %llu", i, *tensor_size);
    append_dfx_size_ptr[dfx_size_index++] = static_cast<int64_t>(*tensor_size);
    if (out_shape.GetDimNum() == 0) {
      io_shape_no++;
      continue;
    }
    if (tiling_capcity - (*tiling_data)->GetDataSize() > (sizeof(int64_t) * (out_shape.GetDimNum() + 1))) {
      GE_ASSERT_SUCCESS((*tiling_data)->Append(out_shape.GetDimNum()));
      GE_ASSERT_SUCCESS((*tiling_data)->Append(&out_shape[0], out_shape.GetDimNum()));
    }
    io_shape_no++;
  }
  // workspace
  for (size_t i = 0UL; i < workspace->GetSize(); ++i) {
    GELOGD("[TilingAppendMemCheck]Append workspace size, index: %zu, workspaces: %lld",
        i, workspace->GetData()[i]);
    append_dfx_size_ptr[dfx_size_index++] = static_cast<int64_t>(workspace->GetData()[i]);
  }
  // append total size
  (*tiling_data)->Append(static_cast<int64_t>((*tiling_data)->GetDataSize()));
  GELOGD("[TilingAppendMemCheck]tiling data total size: %lld", (*tiling_data)->GetDataSize());
  return ge::GRAPH_SUCCESS;
}
REGISTER_KERNEL(TilingAppendMemCheck)
    .RunFunc(TilingAppendMemCheck)
    .OutputsCreator(BuildTilingOutputsAppendMemCheck);
}  // namespace kernel
}  // namespace gert
